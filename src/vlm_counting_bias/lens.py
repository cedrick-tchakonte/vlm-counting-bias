"""Exploratory analysis of the count read at the answer position."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C
from . import stats as S
from .analysis import load_raw, read_manifest, same_photo, score
from .readout import ANSWER_PREFIX, digit_of

Pair = Callable[[int], tuple[int, int]]


def mirror(delta: int) -> tuple[int, int]:
    """Offsets from the answer: true count vs the equally wrong count (addendum)."""
    return delta, -delta


def placebo(delta: int) -> tuple[int, int]:
    """Two wrong counts one step further out on each side (post hoc)."""
    s = int(np.sign(delta))
    return delta + s, -delta - s


def overshoot(delta: int) -> tuple[int, int]:
    """True count vs the next count away from the prior (post hoc)."""
    return delta, delta + int(np.sign(delta))


POST_HOC: dict[str, Pair] = {"placebo": placebo, "overshoot": overshoot}


def load_lens(lens_dir: str | Path, jobs: pd.DataFrame, predictions: pd.DataFrame) -> pd.DataFrame:
    """Readout records joined with the jobs and the main-run predictions (``model, job_id, pred``)."""
    paths = sorted(Path(lens_dir).glob("*_lens.jsonl"))
    if not paths:
        raise FileNotFoundError(f"no *_lens.jsonl in {lens_dir}")
    d = pd.concat([pd.read_json(p, lines=True, dtype=False) for p in paths], ignore_index=True)
    d = d.drop_duplicates(["model", "job_id"], keep="last")
    d = d.sort_values(["model", "job_id"], ignore_index=True)
    d = d.merge(jobs, on="job_id", how="left", validate="many_to_one")
    d = d.merge(predictions, on=["model", "job_id"], how="left", validate="one_to_one")
    d["pred"] = d["pred"].astype(float)
    d["y"] = pd.to_numeric(d["ground_truth"].map(digit_of), errors="coerce")
    d["b"] = pd.to_numeric(d["expected_bias"].map(digit_of), errors="coerce")
    return d


def _pick(lp: np.ndarray, k: np.ndarray) -> np.ndarray:
    """lp[i, :, k[i]] for every layer -> (items, layers)."""
    return lp[np.arange(len(k)), :, k]


def _compare(a: np.ndarray, b: np.ndarray, kind: str) -> np.ndarray:
    return (a > b) + 0.5 * (a == b) if kind == "wins" else a - b


def split_items(d: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Edited images answered with the prior count, and unmodified images answered correctly."""
    cf = d[(d["condition"] == "count_main") & (d["pred"] == d["b"])].copy()
    cf["delta"] = (cf["y"] - cf["b"]).astype(int)
    cf["m"] = (2 * cf["b"] - cf["y"]).astype(int)
    cf = cf[cf["m"].between(0, 9) & (cf["delta"] != 0)]
    ctl = d[(d["condition"] == "count_orig") & (d["pred"] == d["y"])]
    return cf, ctl


def _digits_vs(lp: np.ndarray, answer: np.ndarray, offsets: np.ndarray, kind: str) -> np.ndarray:
    """(items, layers): answer+offsets[:, 0] vs answer+offsets[:, 1]; NaN where outside 0-9."""
    hi, lo = answer + offsets[:, 0], answer + offsets[:, 1]
    v = _compare(_pick(lp, np.clip(hi, 0, 9)), _pick(lp, np.clip(lo, 0, 9)), kind)
    v[~((hi >= 0) & (hi <= 9) & (lo >= 0) & (lo <= 9))] = np.nan
    return v


def control_values(ctl: pd.DataFrame, delta: int, kind: str, pair: Pair = mirror) -> np.ndarray:
    """(controls, layers): the comparison ``pair(delta)`` around the answer of unmodified images."""
    lp, y0 = np.array(ctl["lp"].tolist(), float), ctl["y"].to_numpy(int)
    return _digits_vs(lp, y0, np.tile(pair(delta), (len(y0), 1)), kind)


def trace(
    cf: pd.DataFrame, ctl: pd.DataFrame, kind: str = "wins", n_boot: int = C.N_BOOT, pair: Pair = mirror
) -> dict:
    """Per layer: mean over failed items of a digit comparison minus its expectation on unmodified images.

    Both sides compare the digits at offsets ``pair(delta)`` from the given answer (``mirror``: true
    count vs equally wrong count). The expectation uses the controls of the same topic and offset,
    weighted like the failed items. Failed items are resampled by image family, controls by image
    within topic.
    """
    lp = np.array(cf["lp"].tolist(), float)
    deltas = cf["delta"].astype(int).tolist()
    w = _digits_vs(lp, cf["b"].to_numpy(int), np.array([pair(x) for x in deltas]).reshape(-1, 2), kind)
    keys = list(zip(cf["topic"], deltas, strict=True))
    controls, used = {}, set()
    for topic, delta in sorted(set(keys)):  # fixed order: the bootstrap must not depend on row order
        c = ctl[ctl["topic"] == topic]
        v = control_values(c, delta, kind, pair)
        if np.isfinite(v[:, 0]).any():
            controls[topic, delta] = (v, c["cluster"].to_numpy())
            used.update(c.index[np.isfinite(v[:, 0])])
    keep = np.array([k in controls for k in keys], bool) & np.isfinite(w[:, 0])
    groups = list(controls)
    nan = np.full(lp.shape[1] if lp.ndim == 3 else 1, np.nan)
    if not keep.any():
        empty = dict.fromkeys(("point", "lo", "hi", "failed", "expected"), nan)
        return {**empty, "n_failed": 0, "n_clusters": 0, "n_controls": 0, "n_dropped": len(keys)}
    w = w[keep]
    onehot = np.eye(len(groups))[[groups.index(k) for k, ok in zip(keys, keep, strict=True) if ok]]
    ctl_mean = np.stack([np.nanmean(controls[g][0], axis=0) for g in groups])
    expected = onehot.mean(axis=0) @ ctl_mean
    out = {
        "point": w.mean(axis=0) - expected,
        "failed": w.mean(axis=0),
        "expected": expected,
        "n_failed": len(w),
        "n_clusters": int(cf.loc[keep, "cluster"].nunique()),
        "n_controls": len(used),
        "n_dropped": int((~keep).sum()),
    }
    if not n_boot:
        return {**out, "lo": nan, "hi": nan}

    rng = np.random.default_rng(C.SEED)
    n_layers = w.shape[1]
    sums = S.cluster_sums(np.c_[w, onehot, np.ones(len(w))], cf.loc[keep, "cluster"].to_numpy())
    wb = S.boot_weights(len(sums), n_boot, rng)
    den = (wb @ sums[:, -1])[:, None]
    boot = (wb @ sums[:, :n_layers]) / den
    share = (wb @ sums[:, n_layers:-1]) / den
    topic_weights: dict[str, np.ndarray] = {}
    for g_i, (topic, _delta) in enumerate(groups):
        v, clusters = controls[groups[g_i]]
        uniq, inv = np.unique(clusters, return_inverse=True)
        if topic not in topic_weights:  # one resample per topic, shared by its offsets
            topic_weights[topic] = S.boot_weights(len(uniq), n_boot, rng)
        cw, valid = topic_weights[topic], np.isfinite(v)
        num, cnt = np.zeros((len(uniq), n_layers)), np.zeros((len(uniq), n_layers))
        np.add.at(num, inv, np.where(valid, v, 0.0))
        np.add.at(cnt, inv, valid)
        with np.errstate(invalid="ignore", divide="ignore"):
            boot -= share[:, [g_i]] * ((cw @ num) / (cw @ cnt))
    lo, hi = np.nanpercentile(boot, [2.5, 97.5], axis=0)
    return {**out, "lo": lo, "hi": hi}


def verdict(lo: float, hi: float) -> str:
    """Final layer. Without a trace, ``hi`` is the largest trace the data allow."""
    if lo > 0:
        return "latent trace"
    if hi < 0:
        return "true count disfavoured"
    return "no detectable trace"


def post_hoc(cf: pd.DataFrame, ctl: pd.DataFrame, n_boot: int = C.N_BOOT) -> dict:
    """Final layer, both statistics, for the checks added after the run (``POST_HOC``)."""
    res = {}
    for name, pair in POST_HOC.items():
        for kind, suffix in (("wins", ""), ("nats", "_nats")):
            t = trace(cf, ctl, kind, n_boot, pair)
            res |= {
                f"{name}{suffix}{end}": float(t[key][-1])
                for key, end in (("point", ""), ("lo", "_lo"), ("hi", "_hi"))
            }
        res[f"{name}_n"] = t["n_failed"]
    return res


def trace_same_photo(cf: pd.DataFrame, ctl: pd.DataFrame, n_boot: int = C.N_BOOT) -> dict:
    """Final layer, animals: each comparison on an edited photo minus the same one before the edit.

    Post hoc. First wording at 768 px, the closest to the question and the size of the unmodified photo.
    """
    j = same_photo(cf[(cf["px"] == C.H2_PRIMARY_PX) & (cf["qtype"] == "Q1")], ctl, "lp")
    answer, lps = j["b"].to_numpy(int), [np.array(j[c].tolist(), float) for c in ("lp", "lp_before")]
    res = {"n": len(j)}
    for name, pair in {"trace": mirror, **POST_HOC}.items():
        offsets = np.array([pair(x) for x in j["delta"]])
        for kind, suffix in (("wins", ""), ("nats", "_nats")):
            after, before = (_digits_vs(lp, answer, offsets, kind)[:, -1] for lp in lps)
            est = S.paired_diff_ci(after, before, j["photo"], n_boot, C.SEED)
            res |= {f"{name}{suffix}{end}": v for end, v in (("", est.est), ("_lo", est.lo), ("_hi", est.hi))}
    return res


def analyse_model(d: pd.DataFrame, n_boot: int = C.N_BOOT) -> tuple[dict, pd.DataFrame]:
    lp = np.array(d["lp"].tolist(), float)
    single = d["pred"].between(0, 9).to_numpy()
    top_digit = lp[:, -1].argmax(axis=1)
    cf, ctl = split_items(d)
    wins, nats = trace(cf, ctl, "wins", n_boot), trace(cf, ctl, "nats", n_boot)
    best = int(np.nanargmax(wins["point"]))
    last = np.array(cf["lp"].tolist(), float)[:, -1]
    rows = np.arange(len(cf))
    res = {
        "n_items": len(d),
        "n_layers": lp.shape[1],
        "top_digit_matches_answer": float((top_digit[single] == d["pred"].to_numpy()[single]).mean()),
        "top_token_is_digit": float(d["top_token"].astype(str).str.fullmatch(r"\d").mean()),
        "prefix_ok": float((d["prefix_token"] == ANSWER_PREFIX).mean()),
        "lens_check_max": float(d["lens_check"].max()),
        "n_failed": wins["n_failed"],
        "n_clusters": wins["n_clusters"],
        "n_controls": wins["n_controls"],
        "n_dropped": wins["n_dropped"],
        "outrank_failed": float(wins["failed"][-1]),
        "outrank_expected": float(wins["expected"][-1]),
        "trace": float(wins["point"][-1]),
        "trace_lo": float(wins["lo"][-1]),
        "trace_hi": float(wins["hi"][-1]),
        "trace_nats": float(nats["point"][-1]),
        "trace_nats_lo": float(nats["lo"][-1]),
        "trace_nats_hi": float(nats["hi"][-1]),
        "verdict": verdict(float(wins["lo"][-1]), float(wins["hi"][-1])),
        "max_layer": best + 1,
        "max_layer_trace": float(wins["point"][best]),
        "max_layer_trace_lo": float(wins["lo"][best]),
        "max_layer_trace_hi": float(wins["hi"][best]),
        "lp_true_median_nats": float(np.median(last[rows, cf["y"].to_numpy(int)])),
        "lp_answer_median_nats": float(np.median(last[rows, cf["b"].to_numpy(int)])),
        **post_hoc(cf, ctl, n_boot),
        "same_photo": trace_same_photo(cf, ctl, n_boot),
        "trace_by_topic": {
            t: float(trace(cf[cf["topic"] == t], ctl, "wins", n_boot=0)["point"][-1])
            for t in sorted(cf["topic"].unique())
        },
    }
    layers = np.arange(1, lp.shape[1] + 1)
    curve = pd.DataFrame(
        {
            "layer": layers,
            "depth": layers / lp.shape[1],
            "outrank_failed": wins["failed"],
            "outrank_expected": wins["expected"],
            "trace": wins["point"],
            "trace_lo": wins["lo"],
            "trace_hi": wins["hi"],
        }
    )
    return res, curve


def summarise(d: pd.DataFrame, n_boot: int = C.N_BOOT) -> tuple[dict, dict[str, pd.DataFrame]]:
    """Estimates and layer-by-layer curve of every model."""
    results = {str(model): analyse_model(dm, n_boot) for model, dm in d.groupby("model")}
    return {m: r for m, (r, _) in results.items()}, {m: curve for m, (_, curve) in results.items()}


def analyse(
    lens_dir: str | Path,
    raw_dir: str | Path,
    manifest: str | Path,
    out_dir: str | Path,
) -> dict:
    jobs = read_manifest(manifest)
    scored = score(load_raw(raw_dir, jobs))
    d = load_lens(lens_dir, jobs, scored[["model", "job_id", "pred"]])
    out = Path(out_dir)
    (out / "tables").mkdir(parents=True, exist_ok=True)
    summary, curves = summarise(d)
    for model, curve in curves.items():
        curve.to_csv(out / "tables" / f"lens_curve_{model}.csv", index=False)
    (out / "summary_lens.json").write_text(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    summary = analyse("results/lens", "results/raw", "data/jobs_manifest.csv", "results")
    for model, r in summary.items():
        print(
            f"{model}: top digit = answer {r['top_digit_matches_answer']:.3f}, lens check"
            f" {r['lens_check_max']:.4f} | failed {r['n_failed']}, controls {r['n_controls']} | true > mirror"
            f" {r['outrank_failed']:.3f} vs {r['outrank_expected']:.3f} expected | trace {r['trace']:+.3f}"
            f" [{r['trace_lo']:+.3f}, {r['trace_hi']:+.3f}] ({r['verdict']})"
        )


if __name__ == "__main__":
    main()
