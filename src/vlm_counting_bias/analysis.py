"""Pre-registered analysis (H1 to H4) of the raw answers."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C
from . import stats as S
from .extract import code_probe, extract_count, extract_label, extract_yes_no, label_matches


def read_manifest(path: str | Path) -> pd.DataFrame:
    jobs = pd.read_csv(path, dtype={"nnn": str, "ground_truth": str, "expected_bias": str})
    return jobs.assign(expected_bias=jobs["expected_bias"].fillna(""))


def load_raw(raw_dir: str | Path, jobs: pd.DataFrame) -> pd.DataFrame:
    frames = []
    for path in sorted(Path(raw_dir).glob("*.jsonl")):
        if path.stem.endswith("_runs"):
            continue
        df = pd.read_json(path, lines=True, dtype=False)
        if "error" in df:
            df = df[df["error"].isna()].drop(columns="error")
        frames.append(df.drop_duplicates("job_id", keep="last"))
    if not frames:
        raise FileNotFoundError(f"no *.jsonl in {raw_dir}")
    out = pd.concat(frames, ignore_index=True).merge(jobs, on="job_id", how="left", validate="many_to_one")
    if out["condition"].isna().any():
        raise ValueError(f"{out['condition'].isna().sum()} results match no job of the manifest")
    return out


def _to_int(s) -> int | None:
    try:
        return int(str(s))
    except ValueError:
        return None


def score(df: pd.DataFrame) -> pd.DataFrame:
    """Parse every response and add correctness columns."""
    df = df.copy()
    kind = df["kind"]
    is_count, is_q3, is_id, is_probe = (kind == k for k in ("count", "q3", "id", "probe"))

    parsed = [extract_count(r) if c else (None, None) for r, c in zip(df["response"], is_count, strict=True)]
    df["pred"] = pd.array([p for p, _ in parsed], dtype="Int64")
    df["extract_method"] = [m for _, m in parsed]
    df["gt_int"] = pd.array([_to_int(x) for x in df["ground_truth"]], dtype="Int64")
    df["bias_int"] = pd.array([_to_int(x) for x in df["expected_bias"]], dtype="Int64")
    has_bias = is_count & df["bias_int"].notna()
    df["readable"] = df["pred"].notna().where(is_count)
    df["correct"] = (df["pred"] == df["gt_int"]).fillna(False).where(is_count)
    df["is_prior"] = (df["pred"] == df["bias_int"]).fillna(False).where(has_bias)
    df["is_sym"] = (df["pred"] == 2 * df["gt_int"] - df["bias_int"]).fillna(False).where(has_bias)

    q3_yes = [extract_yes_no(r)[0] if q else None for r, q in zip(df["response"], is_q3, strict=True)]
    df["q3_yes"] = q3_yes
    df["q3_correct"] = pd.Series(
        [y is not None and y == (g == "Yes") for y, g in zip(q3_yes, df["ground_truth"], strict=True)],
        index=df.index,
    ).where(is_q3)

    labels = [extract_label(r)[0] if i else None for r, i in zip(df["response"], is_id, strict=True)]
    df["id_label"] = labels
    df["id_correct"] = pd.Series(
        [isinstance(t, str) and label_matches(lab, t) for lab, t in zip(labels, df["id_truth"], strict=True)],
        index=df.index,
    ).where(is_id)

    codes = [
        code_probe(r, e) if p else {} for r, e, p in zip(df["response"], df["element"], is_probe, strict=True)
    ]
    for key in ("probe_yes", "probe_mentions_element", "probe_identifies"):
        df[key] = [c.get(key) for c in codes]
    df["probe_any"] = df["probe_yes"].map(lambda v: v is True)

    parts = df["row_id"].str.split("-")
    stem = parts.str[:4].str.join("-")
    vlm = ~df["split"].isin(["synthetic", "original"])
    df["row_key"] = (stem + "-" + parts.str[5] + "-" + parts.str[6]).where(vlm, df["row_id"])
    df["row_key_nopx"] = (stem + "-" + parts.str[5]).where(vlm, df["row_id"])
    df["image_key"] = (stem + "-" + parts.str[6]).where(vlm, df["row_id"])
    return df


def _rate(d: pd.DataFrame, col: str) -> S.Estimate:
    x = d[col].astype(float).to_numpy()
    return S.ratio_ci(x, np.ones_like(x), d["cluster"].to_numpy(), C.N_BOOT, C.SEED)


def _mean(d: pd.DataFrame, col: str) -> float:
    return float(d[col].astype(float).mean()) if len(d) else math.nan


def _by_topic(d: pd.DataFrame, col: str) -> dict:
    return d.groupby("topic")[col].mean().astype(float).to_dict()


def _pair(a: pd.DataFrame, b: pd.DataFrame, key: str, col: str) -> pd.DataFrame:
    j = a[[key, "cluster", col]].merge(b[[key, col]], on=key, suffixes=("_a", "_b"), validate="one_to_one")
    if len(j) != len(a) or len(j) != len(b):
        raise ValueError(f"pairing on {key} lost rows: {len(a)}/{len(b)} -> {len(j)}")
    return j


def _paired(
    a: pd.DataFrame, b: pd.DataFrame, key: str, col: str = "correct", expected_sign: int = -1
) -> dict:
    j = _pair(a, b, key, col)
    xa, xb = j[f"{col}_a"].astype(float), j[f"{col}_b"].astype(float)
    est = S.paired_diff_ci(xa, xb, j["cluster"], C.N_BOOT, C.SEED)
    mc = S.mcnemar_exact(xa.astype(bool), xb.astype(bool))
    return {
        "acc_a": float(xa.mean()),
        "acc_b": float(xb.mean()),
        "n": len(j),
        "clusters": est.n_clusters,
        "diff": est.est,
        "diff_lo": est.lo,
        "diff_hi": est.hi,
        "mcnemar_p": mc["p"],
        "a_only": mc["a_only"],
        "b_only": mc["b_only"],
        "verdict": S.verdict_difference(est, expected_sign, C.EQUIV_MARGIN),
    }


def quality(d: pd.DataFrame) -> pd.DataFrame:
    g = d.groupby("condition")
    q = pd.DataFrame(
        {
            "n": g.size(),
            "hit_max_tokens": g["hit_max_tokens"].mean(),
            "mean_visual_tokens": g["n_visual_tokens"].mean(),
        }
    )
    cnt = d[d["kind"] == "count"].groupby("condition")
    q["readable"] = cnt["readable"].mean()
    q["braces"] = cnt["extract_method"].agg(lambda s: (s == "braces").mean())
    q["fallback"] = cnt["extract_method"].agg(lambda s: (s == "fallback_single_number").mean())
    q["probe_verdict_readable"] = (
        d[d["kind"] == "probe"].groupby("condition")["probe_yes"].agg(lambda s: s.notna().mean())
    )
    return q.reset_index()


def h1(d: pd.DataFrame) -> dict:
    """Readable wrong answers: prior answer vs symmetric neighbour."""
    w = d[(d["readable"] == 1) & (d["correct"] == 0)]
    n_prior, n_sym = int(w["is_prior"].sum()), int(w["is_sym"].sum())
    est = S.ratio_ci(
        w["is_prior"].astype(float),
        (w["is_prior"] + w["is_sym"]).astype(float),
        w["cluster"],
        C.N_BOOT,
        C.SEED,
    )
    return {
        "n_wrong": len(w),
        "n_prior": n_prior,
        "n_sym": n_sym,
        "n_other": len(w) - n_prior - n_sym,
        "prior_of_wrong": n_prior / len(w) if len(w) else math.nan,
        "share": est.est,
        "share_lo": est.lo,
        "share_hi": est.hi,
        "clusters": est.n_clusters,
        "p_binom": S.binom_greater(n_prior, n_prior + n_sym),
        "p_cluster_boot": est.p_greater(0.5),
    }


def h1_verdict(r: dict, p_adj: float) -> str:
    lo, hi = C.H1_REFUTE_BAND
    if p_adj < C.ALPHA and r["share"] > C.H1_SUPPORT_SHARE:
        return "supported"
    if lo <= r["share_lo"] and r["share_hi"] <= hi:
        return "refuted"
    if p_adj < C.ALPHA:
        return "partly supported (prior favoured, share <= 0.75)"
    return "inconclusive"


def same_photo(edited: pd.DataFrame, unmodified: pd.DataFrame, col: str) -> pd.DataFrame:
    """Edited animals joined with their own photo before the edit (one per species): ``<col>_before``."""
    a, b = (x[x["topic"] == "Animals"] for x in (edited, unmodified))
    a, b = (x.assign(photo=x["detail"].str.replace("_", "")) for x in (a, b))
    return a.merge(b[["photo", col]], on="photo", suffixes=("", "_before"), validate="many_to_one")


def h2(d: pd.DataFrame, px: int | None) -> dict:
    """Detection on images answered with the prior count vs false alarms on unmodified images."""
    cond = d["condition"]
    cnt = d[(cond == "count_main") & d["topic"].isin(C.CORE_TOPICS) & (d["qtype"] == "Q1")]
    probe, idcf, q3 = d[cond == "probe_cf"], d[cond == "id_cf"], d[cond == "q3_cf"]
    if px is not None:
        cnt, probe, idcf, q3 = (x[x["px"] == px] for x in (cnt, probe, idcf, q3))
    j = (
        probe[["image_key", "cluster", "topic", "detail", "probe_identifies", "probe_any"]]
        .merge(cnt[["image_key", "is_prior", "correct"]], on="image_key", validate="one_to_one")
        .merge(idcf[["image_key", "id_correct"]], on="image_key", how="left")
        .merge(q3[["image_key", "q3_correct"]], on="image_key", how="left")
    )
    failed, right = j[j["is_prior"] == 1], j[j["correct"] == 1]
    orig = d[cond == "probe_orig"]
    det, fa = _rate(failed, "probe_identifies"), _rate(orig, "probe_identifies")
    diff = S.unpaired_diff_ci(
        failed["probe_identifies"].astype(float),
        failed["cluster"],
        orig["probe_identifies"].astype(float),
        orig["cluster"],
        C.N_BOOT,
        C.SEED,
    )
    pairs = same_photo(failed, orig, "probe_identifies")  # post hoc
    x, before = pairs["probe_identifies"], pairs["probe_identifies_before"]
    same = S.paired_diff_ci(x, before, pairs["photo"], C.N_BOOT, C.SEED)
    return {
        "px": px,
        "n_images": len(j),
        "n_failed_prior": len(failed),
        "n_correct": len(right),
        "n_orig": len(orig),
        **det.as_dict("det_"),
        **fa.as_dict("fa_"),
        "diff": diff.est,
        "diff_lo": diff.lo,
        "diff_hi": diff.hi,
        "p_boot": diff.p_greater(0.0),
        "any_failed": _mean(failed, "probe_any"),
        "any_orig": _mean(orig, "probe_any"),
        "det_on_correct": _mean(right, "probe_identifies"),
        "recognised_failed": _mean(failed, "id_correct"),
        "q3_says_no_failed": _mean(failed, "q3_correct"),
        "det_by_topic": _by_topic(failed, "probe_identifies"),
        "n_failed_by_topic": failed.groupby("topic").size().to_dict(),
        "fa_by_topic": _by_topic(orig, "probe_identifies"),
        "same_photo": {"n": len(pairs), "diff": same.est, "diff_lo": same.lo, "diff_hi": same.hi},
    }


def h2_verdict(r: dict, p_adj: float) -> str:
    if r["n_failed_prior"] == 0:
        return "not testable (no prior answers)"
    if not r["diff_lo"] > 0:
        return "refuted (perceptual failure)"
    if r["det_est"] >= C.H2_MIN_DETECTION and r["fa_est"] < C.H2_MAX_FALSE_ALARM and p_adj < C.ALPHA:
        return "supported (arbitration failure)"
    return "partly supported (detection above false alarms, below pre-registered levels)"


def h4(d: pd.DataFrame) -> dict:
    def core(x):
        return x[x["topic"].isin(C.CORE_TOPICS)]

    def sel(condition: str, px: int | None = None) -> pd.DataFrame:
        x = core(d[d["condition"] == condition])
        return x if px is None else x[x["px"] == px]

    lo_px, hi_px = C.H4_BASELINE_PX, C.H4_HIGHRES_PX
    base, nobg, instr = sel("count_main", lo_px), sel("count_nobg", lo_px), sel("count_instr", lo_px)
    hires = sel("count_main", hi_px)
    res = {
        "baseline_acc": _mean(base, "correct"),
        "gain_bg": _paired(nobg, base, "row_key", expected_sign=+1),
        "gain_instr": _paired(instr, base, "row_key", expected_sign=+1),
        "gain_res": _paired(hires, base, "row_key_nopx", expected_sign=+1),
        "h4a_bg_vs_instr": _paired(nobg, instr, "row_key", expected_sign=+1),
        "h4b_res_vs_instr": _paired(hires, instr, "row_key_nopx", expected_sign=+1),
        "gain_bg_allpx": _paired(sel("count_nobg"), sel("count_main"), "row_key", expected_sign=+1),
        "gain_instr_allpx": _paired(sel("count_instr"), sel("count_main"), "row_key", expected_sign=+1),
    }
    va, vb = res["h4a_bg_vs_instr"]["verdict"], res["h4b_res_vs_instr"]["verdict"]
    if va == vb == "supported":
        res["verdict"] = "supported"
    elif "supported" in (va, vb):
        res["verdict"] = "partly supported"
    elif va.startswith("challenged") and vb.startswith("challenged"):
        res["verdict"] = "challenged"
    else:
        res["verdict"] = "not supported"
    return res


def synthetic(d: pd.DataFrame) -> dict:
    s = d[d["condition"] == "synth_count"]
    if s.empty:
        return {}
    mod = s[s["synth_condition"] != "canonical"]
    canon = s[s["synth_condition"] == "canonical"]
    fam, neu = mod[mod["cue"] == "familiar"], mod[mod["cue"] == "cue_removed"]

    def key(x):
        return x.assign(k=x["obj_type"] + "-" + x["n"].astype(str) + "-" + x["nnn"].astype(str))

    paired = _paired(key(fam), key(neu), "k", expected_sign=-1)
    probe = d[d["condition"] == "synth_probe"]
    table = s.astype({"correct": float}).pivot_table(
        index=["obj_type", "cue"], columns="synth_condition", values="correct", aggfunc="mean"
    )
    table = table.astype(float).round(3).set_axis(table.index.map("|".join))
    return {
        "acc_canonical_familiar": _mean(canon[canon["cue"] == "familiar"], "correct"),
        "acc_canonical_cue_removed": _mean(canon[canon["cue"] == "cue_removed"], "correct"),
        "acc_modified_familiar": _mean(fam, "correct"),
        "acc_modified_cue_removed": _mean(neu, "correct"),
        "fam_minus_neu": paired,
        "prior_rate_familiar": _mean(fam, "is_prior"),
        "prior_rate_cue_removed": _mean(neu, "is_prior"),
        "h1_familiar": h1(fam),
        "h1_cue_removed": h1(neu),
        "probe_det_modified": _mean(probe[probe["synth_condition"] != "canonical"], "probe_identifies"),
        "probe_fa_canonical": _mean(probe[probe["synth_condition"] == "canonical"], "probe_identifies"),
        "table": table.to_dict("index"),
    }


def analyse_model(d: pd.DataFrame) -> dict:
    cond = d["condition"]
    main, orig = d[cond == "count_main"], d[cond == "count_orig"]
    q3 = d[cond == "q3_cf"]
    title = d[cond == "count_title"]
    one_per_image = main[(main["qtype"] == "Q1") & (main["px"] == C.H2_PRIMARY_PX)]
    main_core = main[main["topic"].isin(C.CORE_TOPICS)]
    return {
        "acc_orig": _rate(orig, "correct").as_dict(),
        "acc_orig_core": _mean(orig[orig["topic"].isin(C.CORE_TOPICS)], "correct"),
        "acc_orig_by_topic": _by_topic(orig, "correct"),
        "n_orig_by_topic": orig.groupby("topic").size().to_dict(),
        "acc_main": _rate(main, "correct").as_dict(),
        "bias_main": _rate(main, "is_prior").as_dict(),
        "acc_main_core": _mean(main_core, "correct"),
        "acc_main_by_topic": _by_topic(main, "correct"),
        "n_main_by_topic": main.groupby("topic").size().to_dict(),
        "bias_main_by_topic": _by_topic(main, "is_prior"),
        "acc_main_by_px": main.groupby("px")["correct"].mean().astype(float).to_dict(),
        "n_visual_tokens_by_px": main_core.groupby("px")["n_visual_tokens"].mean().to_dict(),
        "recognition_orig": _mean(d[cond == "id_orig"], "id_correct"),
        "recognition_cf": _mean(d[cond == "id_cf"], "id_correct"),
        "q3_correct_cf": _mean(q3, "q3_correct"),
        "q3_correct_cf_by_topic": _by_topic(q3, "q3_correct"),
        "h1": h1(main),
        "h1_by_topic": {t: h1(g) for t, g in main.groupby("topic")},
        "h1_one_per_image": h1(one_per_image),
        "h2": h2(d, C.H2_PRIMARY_PX),
        "h2_allpx": h2(d, None),
        "h3": _paired(title, main, "row_key", expected_sign=-1),
        "h3_bias": _paired(title, main, "row_key", col="is_prior", expected_sign=+1),
        "h4": h4(d),
        "synthetic": synthetic(d),
    }


def summarise(d: pd.DataFrame) -> dict[str, dict]:
    """Estimates and verdicts of every model, with the Holm correction over H1 and H2."""
    models = {str(model): analyse_model(dm) for model, dm in d.groupby("model")}
    p_values = {f"{m}.h1": r["h1"]["p_binom"] for m, r in models.items()}
    p_values |= {f"{m}.h2": r["h2"]["p_boot"] for m, r in models.items()}
    adjusted = S.holm(p_values)
    for m, r in models.items():
        for name, verdict in (("h1", h1_verdict), ("h2", h2_verdict)):
            r[name]["p_holm"] = adjusted[f"{m}.{name}"]
            r[name]["verdict"] = verdict(r[name], r[name]["p_holm"])
    return models


def analyse(
    raw_dir: str | Path,
    manifest: str | Path,
    out_dir: str | Path,
) -> dict:
    d = score(load_raw(raw_dir, read_manifest(manifest)))
    out = Path(out_dir)
    (out / "tables").mkdir(parents=True, exist_ok=True)
    d.to_csv(out / "tables" / "parsed_rows.csv", index=False)

    summary: dict = {"models": summarise(d), "quality": {}}
    for model, dm in d.groupby("model"):
        q = quality(dm)
        q.to_csv(out / "tables" / f"quality_{model}.csv", index=False)
        summary["quality"][model] = q.to_dict("records")

    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    summary = analyse(
        "results/raw",
        "data/jobs_manifest.csv",
        "results",
    )
    for model, r in summary["models"].items():
        print(
            f"{model}: orig {r['acc_orig']['est']:.3f} | main {r['acc_main']['est']:.3f} | "
            f"H1 {r['h1']['share']:.2f} ({r['h1']['verdict']}) | "
            f"H2 {r['h2']['det_est']:.2f} vs {r['h2']['fa_est']:.2f} ({r['h2']['verdict']}) | "
            f"H3 {r['h3']['diff']:+.3f} ({r['h3']['verdict']}) | H4 {r['h4']['verdict']}"
        )


if __name__ == "__main__":
    main()
