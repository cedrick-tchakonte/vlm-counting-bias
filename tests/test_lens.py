"""Readout: job selection, the trace statistic on planted data, and the hooks on a toy network."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from vlm_counting_bias import config as C
from vlm_counting_bias import lens as L
from vlm_counting_bias import readout as R
from vlm_counting_bias.analysis import read_manifest

ROOT = Path(__file__).resolve().parents[1]
LAYERS = 6


def test_select_jobs_keeps_single_digit_core_counting_jobs():
    jobs = read_manifest(ROOT / "data/jobs_manifest.csv")
    sel = R.select_jobs(jobs)
    assert set(sel["condition"]) == set(R.CONDITIONS)
    assert set(sel["topic"]) == set(C.CORE_TOPICS)
    assert sel["ground_truth"].str.fullmatch(r"\d").all()
    assert sel["expected_bias"].str.fullmatch(r"\d?").all()
    assert 1000 < len(sel) < 1400
    raw = pd.read_csv(ROOT / "data/jobs_manifest.csv", low_memory=False)  # numbers parsed, NaN biases
    assert len(R.select_jobs(raw)) == len(sel)


def _items(rng, bias_slope=0.0, planted=0.0, shift=0.0, n_fam=60, n_ctl=80) -> pd.DataFrame:
    """Animals-like data: prior 4, truth 5, answered 4; controls with 4 legs answered 4.

    ``planted`` raises the true count on failed items; ``shift`` raises every larger count on them.
    """
    rows = []
    for f in range(n_fam):
        for _ in range(4):
            lp = rng.normal(0, 1, (LAYERS, 10)) + bias_slope * np.arange(10)
            lp[:, 4] += 3
            lp[LAYERS // 2 :, 5] += planted
            lp += shift * np.arange(10)
            rows.append(
                {
                    "condition": "count_main",
                    "topic": "Animals",
                    "cluster": f"f{f}",
                    "y": 5,
                    "b": 4,
                    "pred": 4.0,
                    "lp": lp.tolist(),
                }
            )
    for c in range(n_ctl):
        lp = rng.normal(0, 1, (LAYERS, 10)) + bias_slope * np.arange(10)
        lp[:, 4] += 3
        rows.append(
            {
                "condition": "count_orig",
                "topic": "Animals",
                "cluster": f"o{c}",
                "y": 4,
                "b": np.nan,
                "pred": 4.0,
                "lp": lp.tolist(),
            }
        )
    return pd.DataFrame(rows)


def _trace(d: pd.DataFrame, kind: str = "wins", n_boot: int = 2000) -> dict:
    cf, ctl = L.split_items(d)
    return L.trace(cf, ctl, kind, n_boot=n_boot)


def test_null_intervals_cover_zero_at_the_nominal_rate():
    runs = [_trace(_items(np.random.default_rng(seed)), n_boot=1000) for seed in range(30)]
    assert runs[0]["n_failed"] == 240 and runs[0]["n_controls"] == 80 and runs[0]["n_clusters"] == 60
    covered = np.mean([r["lo"][-1] <= 0 <= r["hi"][-1] for r in runs])
    assert covered >= 0.85
    assert abs(np.mean([r["point"][-1] for r in runs])) < 0.03


def test_a_preference_for_larger_numbers_is_cancelled_by_the_control():
    r = _trace(_items(np.random.default_rng(1), bias_slope=0.8))
    assert r["failed"][-1] > 0.75 and r["expected"][-1] > 0.75  # raw shares alone would mislead
    assert np.all(np.abs(r["point"]) < 0.1)


def test_planted_trace_is_found_in_the_layers_where_it_is():
    r = _trace(_items(np.random.default_rng(2), planted=1.5))
    assert np.all(r["lo"][LAYERS // 2 :] > 0)
    assert r["lo"][0] < 0 < r["hi"][0]
    assert L.verdict(r["lo"][-1], r["hi"][-1]) == "latent trace"
    nats = _trace(_items(np.random.default_rng(2), planted=1.5), "nats")
    assert nats["point"][-1] == pytest.approx(1.5, abs=0.3)


def test_post_hoc_checks_tell_a_specific_trace_from_a_shift_to_larger_numbers():
    specific = L.post_hoc(*L.split_items(_items(np.random.default_rng(4), planted=1.5)), n_boot=500)
    assert specific["overshoot_lo"] > 0
    assert specific["placebo_lo"] < 0 < specific["placebo_hi"]
    shift = L.post_hoc(*L.split_items(_items(np.random.default_rng(5), shift=0.8)), n_boot=500)
    assert _trace(_items(np.random.default_rng(5), shift=0.8))["lo"][-1] > 0  # the main trace is fooled
    assert shift["placebo_lo"] > 0 and shift["overshoot_hi"] < 0
    assert shift["placebo_n"] == shift["overshoot_n"] == 240


def test_the_same_photo_check_removes_what_differs_between_photos():
    rng = np.random.default_rng(8)
    rows = []
    for k in range(60):
        photo = 3 * rng.normal(0, 1, 10)  # digits this photo favours, edited or not
        shared = {
            "topic": "Animals",
            "detail": f"animal{k}",
            "qtype": "Q1",
            "px": 768,
            "y": 5,
            "b": 4,
            "delta": 1,
        }
        for condition, planted in (("count_main", 0.5), ("count_orig", 0.0)):
            lp = photo + rng.normal(0, 0.1, 10) + planted * (np.arange(10) == 5)
            rows.append({**shared, "condition": condition, "lp": [lp.tolist()]})
    d = pd.DataFrame(rows)
    cf, ctl = d[d["condition"] == "count_main"], d[d["condition"] == "count_orig"]
    r = L.trace_same_photo(pd.concat([cf, cf.assign(px=384), cf.assign(qtype="Q2")]), ctl, n_boot=500)
    assert r["n"] == 60  # one item per photo
    assert r["trace_nats"] == pytest.approx(0.5, abs=0.06)
    assert r["trace_nats_lo"] > 0.4 and r["trace_nats_hi"] < 0.6
    assert r["placebo_nats_lo"] < 0 < r["placebo_nats_hi"]


def test_intervals_do_not_depend_on_row_order():
    animals = _items(np.random.default_rng(6), planted=0.5)
    flags = _items(np.random.default_rng(7)).assign(topic="Flags")
    d = pd.concat([animals, flags.assign(cluster="g" + flags["cluster"])])
    forward = _trace(d.reset_index(drop=True), n_boot=300)
    backward = _trace(d.iloc[::-1].reset_index(drop=True), n_boot=300)
    for key in ("point", "lo", "hi"):
        np.testing.assert_allclose(forward[key], backward[key], rtol=1e-9)


def test_control_out_of_range_is_ignored():
    ctl = pd.DataFrame({"y": [0, 4, 9], "lp": [np.zeros((2, 10)).tolist()] * 3})
    v = L.control_values(ctl, 1, "wins")
    assert np.isnan(v[0]).all() and np.isnan(v[2]).all() and (v[1] == 0.5).all()


def test_verdicts():
    assert L.verdict(0.01, 0.2) == "latent trace"
    assert L.verdict(-0.2, -0.01) == "true count disfavoured"
    assert L.verdict(-0.1, 0.1) == "no detectable trace"


def test_controls_shared_by_two_offsets_are_counted_once():
    d = _items(np.random.default_rng(3))
    extra = d[d["condition"] == "count_main"].head(40).assign(y=6, cluster=lambda x: x["cluster"] + "b")
    r = _trace(pd.concat([d, extra], ignore_index=True), n_boot=200)
    assert r["n_failed"] == 280 and r["n_controls"] == 80


torch = pytest.importorskip("torch")
nn = torch.nn
VOCAB = ["{", "}", *[str(k) for k in range(10)], "a", "b"]


class Batch(dict):
    def to(self, device):
        return self


class Tokenizer:
    def convert_tokens_to_ids(self, t: str) -> int:
        return VOCAB.index(t)

    def decode(self, ids: list[int]) -> str:
        return "".join(VOCAB[i] for i in ids)


class Processor:
    tokenizer = Tokenizer()

    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        return "a" * len(messages[0]["content"][1]["text"])

    def __call__(self, text, images, padding, return_tensors):
        ids = [[VOCAB.index(ch) for ch in t] for t in text]
        width = max(map(len, ids))
        pad = VOCAB.index("b")
        return Batch(input_ids=torch.tensor([[pad] * (width - len(x)) + x for x in ids]))


class Block(nn.Module):
    """Returns the residual stream, like a transformer decoder layer."""

    def __init__(self):
        super().__init__()
        self.f = nn.Linear(8, 8)

    def forward(self, h):
        return h + torch.tanh(self.f(h))


class Text(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(len(VOCAB), 8)
        self.layers = nn.ModuleList(Block() for _ in range(3))
        self.norm = nn.LayerNorm(8)


class Inner(nn.Module):
    def __init__(self):
        super().__init__()
        self.language_model = Text()


class Toy(nn.Module):
    device = "cpu"

    def __init__(self):
        super().__init__()
        self.model = Inner()
        self.lm_head = nn.Linear(8, len(VOCAB))

    def forward(self, input_ids, use_cache, logits_to_keep):
        lm = self.model.language_model
        h = lm.embed(input_ids)
        for layer in lm.layers:
            h = layer(h)
        return type("Out", (), {"logits": self.lm_head(lm.norm(h))[:, -logits_to_keep:]})


def test_readout_matches_the_model_output_and_reads_every_layer():
    torch.manual_seed(0)
    model, proc = Toy().eval(), Processor()
    recs = R.readout_batch(model, proc, [None, None], ["xx", "xxxxx"])
    assert len(recs) == 2
    for r in recs:
        assert np.array(r["lp"]).shape == (3, 10)
        assert r["prefix_token"] == "{"
        assert r["lens_check"] < 1e-5
        assert np.all(np.array(r["lp"]) <= 0)
    assert not [h for layer in model.model.language_model.layers for h in layer._forward_hooks.values()]


def test_digit_ids_rejects_multi_token_digits():
    class Bad(Tokenizer):
        def decode(self, ids):
            return "x"

    assert R.digit_ids(Tokenizer()) == [VOCAB.index(str(k)) for k in range(10)]
    with pytest.raises(ValueError):
        R.digit_ids(Bad())
