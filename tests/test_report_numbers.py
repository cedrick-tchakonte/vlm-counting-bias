"""Report numbers recomputed from the raw answers, without any code of the package."""

import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SUMMARY, SUMMARY_LENS = ROOT / "results/summary.json", ROOT / "results/summary_lens.json"
CORE = ("Animals", "Logos", "Flags")
WORDS = {
    "leg": "legs? limbs? foot feet paws? hoof hooves",
    "star_point": "points? star prongs? arms? spokes? tips?",
    "prong": "prongs? trident tines? points? spikes? tooth teeth",
    "circle": "circles? rings? loops?",
    "curve": "curves? swoosh(es)? checks? ticks? strokes?",
    "stripe": "stripes? bands? bars? lines?",
    "star": "stars?",
    "light": "lights? lamps? circles? bulbs?",
    "row": "rows? squares? ranks? lines?",
}

pytestmark = pytest.mark.skipif(not SUMMARY.exists(), reason="no results")


def mean(values) -> float:
    return float(np.mean(list(values)))


def interval(*samples, n_boot: int = 4000) -> list[float]:
    """95% interval of a ratio, or of a difference of two ratios, over resampled image families."""
    rng, draws = np.random.default_rng(1), []
    for pairs in samples:
        families = defaultdict(lambda: np.zeros(2))
        for family, num, den in pairs:
            families[family] += (num, den)
        sums = np.array(list(families.values()))
        total = sums[rng.integers(0, len(sums), (n_boot, len(sums)))].sum(axis=1)
        draws.append(total[:, 0] / total[:, 1])
    return list(np.percentile(draws[0] - draws[1] if len(draws) == 2 else draws[0], [2.5, 97.5]))


class Recount:
    def __init__(self, model: str):
        with open(ROOT / "data/jobs_manifest.csv", newline="") as f:
            jobs = {j["job_id"]: j for j in csv.DictReader(f)}
        self.rows = defaultdict(list)
        for line in (ROOT / f"results/raw/{model}.jsonl").read_text().splitlines():
            rec = json.loads(line)
            row = {**jobs[rec["job_id"]], "text": rec["response"], "hit": rec["hit_max_tokens"]}
            braces = re.findall(r"\{([^{}]*)\}", row["text"])
            row["answer"] = int(braces[-1]) if braces and braces[-1].strip().isdigit() else None
            if row["condition"].startswith(("count", "synth_count")):
                row["y"] = int(row["ground_truth"])
                row["b"] = int(row["expected_bias"]) if row["expected_bias"] else None
            self.rows[row["condition"]].append(row)

    @staticmethod
    def family(row) -> str:
        task, sub, number, detail = row["row_id"].split("-")[:4]
        if row["split"] == "original":
            return f"original {task} {sub} {number}"
        return f"{task} {sub} " + (re.sub(r"_\d+$", "", detail) if task == "flags" else number)

    @staticmethod
    def species(row) -> str:
        """The unmodified photo of a species is the one its edited image was made from."""
        return row["row_id"].split("-")[3].replace("_", "") if row["topic"] == "Animals" else ""

    def table(self, condition: str, value, px: str | None = None, core: bool = False) -> dict:
        """value(row) by image and question; the resolution is part of the key unless ``px`` is given."""
        out = {}
        for r in self.rows[condition]:
            if (px is None or r["px"] == px) and (not core or r["topic"] in CORE):
                p = r["row_id"].split("-")
                out[(*p[:4], p[5], None if px else p[6])] = (self.family(r), value(r))
        return out

    def gain(self, a: dict, b: dict) -> tuple[float, list[float]]:
        assert a.keys() == b.keys()
        pairs = [(a[k][0], a[k][1] - b[k][1], 1) for k in a]
        return mean(d for _, d, _ in pairs), interval(pairs)

    def h1(self, rows) -> tuple[int, int, list]:
        wrong = [r for r in rows if r["answer"] is not None and r["answer"] != r["y"]]
        prior = [r["answer"] == r["b"] for r in wrong]
        sym = [r["answer"] == 2 * r["y"] - r["b"] for r in wrong]
        pairs = [(self.family(r), p, p + s) for r, p, s in zip(wrong, prior, sym, strict=True)]
        return sum(prior), sum(sym), pairs

    @staticmethod
    def said(word: str, row) -> bool:
        return re.match(rf"[^a-z]*{word}\b", row["text"].lower()) is not None

    def names_the_edit(self, row) -> bool:
        """The pre-registered probe code: "Yes", and the counted element named in the explanation."""
        text = row["text"]
        words = "|".join(WORDS[row["element"]].split())
        explanation = text.split("}", 1)[1] if "}" in text else text
        return self.said("yes", row) and re.search(rf"\b({words})\b", explanation.lower()) is not None


@pytest.fixture(scope="module", params=["qwen3vl-2b", "qwen3vl-4b"])
def case(request):
    summary = json.loads(SUMMARY.read_text())["models"][request.param]
    return Recount(request.param), summary, request.param


def same_interval(found: list[float], lo: float, hi: float) -> bool:
    return found == pytest.approx([lo, hi], abs=0.012)  # other seed, fewer resamples


@pytest.mark.parametrize(
    "split, key, target", [("orig", "acc", "y"), ("main", "acc", "y"), ("main", "bias", "b")]
)
def test_rates_by_topic(case, split, key, target):
    recount, summary, _ = case
    rows = recount.rows[f"count_{split}"]
    assert mean(r["answer"] == r[target] for r in rows) == pytest.approx(summary[f"{key}_{split}"]["est"])
    for topic, n in summary[f"n_{split}_by_topic"].items():
        same = [r["answer"] == r[target] for r in rows if r["topic"] == topic]
        assert len(same) == n
        assert mean(same) == pytest.approx(summary[f"{key}_{split}_by_topic"][topic])


def test_h1(case):
    recount, summary, _ = case
    main = recount.rows["count_main"]
    n_prior, n_sym, pairs = recount.h1(main)
    h1 = summary["h1"]
    assert (n_prior, n_sym) == (h1["n_prior"], h1["n_sym"])
    assert n_prior / len(pairs) == pytest.approx(h1["prior_of_wrong"])
    assert same_interval(interval(pairs), h1["share_lo"], h1["share_hi"])
    single = recount.h1([r for r in main if r["qtype"] == "Q1" and r["px"] == "768"])
    assert single[:2] == (summary["h1_one_per_image"]["n_prior"], summary["h1_one_per_image"]["n_sym"])


@pytest.mark.parametrize("key, px", [("h2", "768"), ("h2_allpx", None)])
def test_h2(case, key, px):
    recount, summary, _ = case
    h2 = summary[key]
    prior = {r["row_id"] for r in recount.rows["count_main"] if r["answer"] == r["b"]}
    failed = [
        (recount.family(r), recount.names_the_edit(r), 1)
        for r in recount.rows["probe_cf"]
        if r["row_id"] in prior and px in (None, r["px"])
    ]
    normal = [(recount.family(r), recount.names_the_edit(r), 1) for r in recount.rows["probe_orig"]]
    assert (len(failed), len(normal)) == (h2["n_failed_prior"], h2["n_orig"])
    assert mean(x for _, x, _ in failed) == pytest.approx(h2["det_est"])
    assert mean(x for _, x, _ in normal) == pytest.approx(h2["fa_est"])
    assert same_interval(interval(failed), h2["det_lo"], h2["det_hi"])
    assert same_interval(interval(normal), h2["fa_lo"], h2["fa_hi"])
    assert same_interval(interval(failed, normal), h2["diff_lo"], h2["diff_hi"])
    before = {recount.species(r): recount.names_the_edit(r) for r in recount.rows["probe_orig"]}
    gaps = [
        (recount.species(r), int(recount.names_the_edit(r)) - int(before[recount.species(r)]), 1)
        for r in recount.rows["probe_cf"]
        if r["row_id"] in prior and px in (None, r["px"]) and r["topic"] == "Animals"
    ]
    same = h2["same_photo"]
    assert (len(gaps), mean(g for _, g, _ in gaps)) == (same["n"], pytest.approx(same["diff"]))
    assert same_interval(interval(gaps), same["diff_lo"], same["diff_hi"])


def test_rates_quoted_with_h2(case):
    recount, summary, _ = case
    h2, rows = summary["h2"], recount.rows
    prior = {r["row_id"] for r in rows["count_main"] if r["answer"] == r["b"] and r["px"] == "768"}
    leading = [recount.said("no", r) for r in rows["q3_cf"] if r["row_id"].replace("-q3-", "-q1-") in prior]
    assert len(leading) == h2["n_failed_prior"]
    assert mean(leading) == pytest.approx(h2["q3_says_no_failed"])
    assert mean(recount.said("yes", r) for r in rows["probe_orig"]) == pytest.approx(h2["any_orig"])
    failed = [r for r in rows["probe_cf"] if r["row_id"] in prior]
    for answers, key in ((failed, "det_by_topic"), (rows["probe_orig"], "fa_by_topic")):
        for topic, value in h2[key].items():
            found = mean(recount.names_the_edit(r) for r in answers if r["topic"] == topic)
            assert found == pytest.approx(value)
    assert mean(recount.said("yes", r) for r in failed) == pytest.approx(h2["any_failed"])
    right = {r["row_id"] for r in rows["count_main"] if r["answer"] == r["y"] and r["px"] == "768"}
    counted = [r for r in rows["probe_cf"] if r["row_id"] in right]
    assert len(counted) == h2["n_correct"]
    assert {r["topic"] for r in counted} == {"Logos", "Flags"}  # the report says so
    assert mean(recount.names_the_edit(r) for r in counted) == pytest.approx(h2["det_on_correct"])


def test_answers_readable_and_truncated(case):
    recount, _, model = case
    stored = {q["condition"]: q for q in json.loads(SUMMARY.read_text())["quality"][model]}
    for condition, rows in recount.rows.items():
        assert mean(r["hit"] for r in rows) == pytest.approx(stored[condition]["hit_max_tokens"])
        if condition.startswith(("count", "synth_count")):
            assert all(r["answer"] is not None for r in rows)


def test_synthetic_images(case):
    recount, summary, _ = case
    for cue in ("familiar", "cue_removed"):
        rows = [r for r in recount.rows["synth_count"] if r["cue"] == cue and r["n"] != r["canonical"]]
        assert len(rows) == 32
        right = mean(r["answer"] == r["y"] for r in rows)
        assert right == pytest.approx(summary["synthetic"][f"acc_modified_{cue}"])
        n_prior, _, pairs = recount.h1(rows)
        assert n_prior / sum(n for *_, n in pairs) == pytest.approx(
            summary["synthetic"][f"h1_{cue}"]["share"]
        )
    for key, unchanged in (("probe_det_modified", False), ("probe_fa_canonical", True)):
        answers = [
            r for r in recount.rows["synth_probe"] if (r["synth_condition"] == "canonical") is unchanged
        ]
        found = mean(recount.names_the_edit(r) for r in answers)
        assert found == pytest.approx(summary["synthetic"][key])


def test_h3_and_h4(case):
    recount, summary, _ = case
    t, h4 = recount.table, summary["h4"]

    def right(r):
        return int(r["answer"] == r["y"])

    def prior(r):
        return int(r["answer"] == r["b"])

    base, instruction = t("count_main", right, "384", True), t("count_instr", right, "384", True)
    assert mean(v for _, v in base.values()) == pytest.approx(h4["baseline_acc"])
    no_background, high_res = t("count_nobg", right, "384", True), t("count_main", right, "1152", True)
    expected = [
        (t("count_title", right), t("count_main", right), summary["h3"]),
        (t("count_title", prior), t("count_main", prior), summary["h3_bias"]),
        (no_background, base, h4["gain_bg"]),
        (instruction, base, h4["gain_instr"]),
        (high_res, base, h4["gain_res"]),
        (no_background, instruction, h4["h4a_bg_vs_instr"]),
        (high_res, instruction, h4["h4b_res_vs_instr"]),
        (t("count_nobg", right, core=True), t("count_main", right, core=True), h4["gain_bg_allpx"]),
        (t("count_instr", right, core=True), t("count_main", right, core=True), h4["gain_instr_allpx"]),
    ]
    for a, b, stored in expected:
        diff, bounds = recount.gain(a, b)
        assert diff == pytest.approx(stored["diff"])
        assert same_interval(bounds, stored["diff_lo"], stored["diff_hi"])


OFFSETS = {  # digits compared around the answer, for an edit of +d or -d
    "trace": lambda d: (d, -d),
    "placebo": lambda d: (d + np.sign(d), -d - np.sign(d)),
    "overshoot": lambda d: (d, d + np.sign(d)),
}


class Readout:
    """The exploratory readout: digit comparisons on failed images minus the same ones on controls."""

    def __init__(self, recount: Recount, model: str):
        jobs = {r["job_id"]: r for c in ("count_main", "count_orig") for r in recount.rows[c]}
        self.answers, self.failed, self.controls = [], [], defaultdict(list)
        self.edited, self.before = [], {}  # animals: 768 px and first wording, and their unmodified photo
        for line in (ROOT / f"results/lens/{model}_lens.jsonl").read_text().splitlines():
            rec = json.loads(line)
            r, lp = jobs[rec["job_id"]], np.array(rec["lp"])
            self.answers.append((r["answer"], int(lp[-1].argmax())))
            if r["condition"] == "count_orig" and r["answer"] == r["y"]:
                self.controls[r["topic"]].append((r["y"], lp))
                self.before[recount.species(r)] = lp
            elif r["condition"] == "count_main" and r["answer"] == r["b"] and 0 <= 2 * r["b"] - r["y"] <= 9:
                self.failed.append((recount.family(r), (r["topic"], r["y"] - r["b"]), r["b"], lp))
                if (r["topic"], r["px"], r["qtype"]) == ("Animals", "768", "Q1"):
                    self.edited.append((recount.species(r), r["b"], r["y"] - r["b"], lp))

    @staticmethod
    def compare(name: str, kind: str, answer: int, delta: int, digits) -> float:
        hi, lo = (int(answer + o) for o in OFFSETS[name](delta))
        if not (0 <= hi <= 9 and 0 <= lo <= 9):
            return np.nan
        a, b = digits[hi], digits[lo]
        return a - b if kind == "nats" else (a > b) + 0.5 * (a == b)

    def gaps(self, name: str, kind: str, layer: int = -1) -> tuple[list, dict]:
        """(family, group, value) of each usable failed image, and the control values of each group."""
        normal = {}
        for topic, d in {group for _, group, _, _ in self.failed}:
            values = np.array([self.compare(name, kind, y, d, lp[layer]) for y, lp in self.controls[topic]])
            if np.isfinite(values).any():
                normal[topic, d] = values
        items = [
            (family, g, self.compare(name, kind, b, g[1], lp[layer])) for family, g, b, lp in self.failed
        ]
        return [i for i in items if i[1] in normal and np.isfinite(i[2])], normal

    def same_photo(self, name: str, kind: str) -> list:
        """Last layer: the comparison on the edited photo minus the same one on the photo before the edit."""
        return [
            (
                s,
                self.compare(name, kind, b, d, lp[-1]) - self.compare(name, kind, b, d, self.before[s][-1]),
                1,
            )
            for s, b, d, lp in self.edited
        ]

    def estimate(self, name: str, kind: str, layer: int = -1) -> tuple[float, float]:
        items, normal = self.gaps(name, kind, layer)
        return mean(v for *_, v in items), mean(np.nanmean(normal[g]) for _, g, _ in items)

    def bounds(self, name: str, kind: str, n_boot: int = 2000) -> list[float]:
        """Failed images resampled by family, control images within their topic."""
        items, normal = self.gaps(name, kind)
        rng = np.random.default_rng(1)

        def redraw(n):
            return rng.multinomial(n, np.full(n, 1 / n), n_boot)

        families = {f: i for i, f in enumerate(dict.fromkeys(f for f, _, _ in items))}
        weight = redraw(len(families))[:, [families[f] for f, _, _ in items]]
        images = {topic: redraw(len(c)) for topic, c in self.controls.items()}
        expected = {}
        for (topic, d), v in normal.items():
            ok = np.isfinite(v)
            total = images[topic][:, ok].sum(axis=1).astype(float)
            total[total == 0] = np.nan  # no usable control in this draw
            expected[topic, d] = images[topic][:, ok] @ v[ok] / total
        gap = np.array([v for *_, v in items]) - np.stack([expected[g] for _, g, _ in items], axis=1)
        return list(np.nanpercentile((weight * gap).sum(axis=1) / weight.sum(axis=1), [2.5, 97.5]))


def test_readout(case):
    recount, _, model = case
    stored, r = json.loads(SUMMARY_LENS.read_text())[model], Readout(recount, model)
    assert (len(r.answers), len(r.failed)) == (stored["n_items"], stored["n_failed"])
    same_digit = mean(answer == top for answer, top in r.answers if answer <= 9)
    assert same_digit == pytest.approx(stored["top_digit_matches_answer"])
    true_lp = np.median([lp[-1][b + g[1]] for _, g, b, lp in r.failed])
    assert true_lp == pytest.approx(stored["lp_true_median_nats"])
    outranks = (stored["outrank_failed"], stored["outrank_expected"])
    assert r.estimate("trace", "wins") == pytest.approx(outranks)
    for name in OFFSETS:
        for kind, key in (("wins", name), ("nats", f"{name}_nats")):
            lo, hi = stored[f"{key}_lo"], stored[f"{key}_hi"]
            assert np.subtract(*r.estimate(name, kind)) == pytest.approx(stored[key], abs=1e-6), key
            assert r.bounds(name, kind) == pytest.approx([lo, hi], abs=0.06 * (hi - lo)), key
            gaps, same = r.same_photo(name, kind), stored["same_photo"]
            lo, hi = same[f"{key}_lo"], same[f"{key}_hi"]
            assert (len(gaps), mean(g for _, g, _ in gaps)) == (same["n"], pytest.approx(same[key], abs=1e-6))
            assert interval(gaps) == pytest.approx([lo, hi], abs=max(0.012, 0.08 * (hi - lo))), key
    by_layer = [np.subtract(*r.estimate("trace", "wins", k)) for k in range(stored["n_layers"])]
    assert int(np.argmax(by_layer)) + 1 == stored["max_layer"]
