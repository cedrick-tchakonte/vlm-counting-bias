"""Fake model outputs with known rates, to test the analysis end to end."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any, cast

import numpy as np
import pandas as pd

from vlm_counting_bias.extract import ELEMENT_SYNONYMS

P_MAIN = {384: 0.25, 768: 0.30, 1152: 0.35}
P_PRIOR_GIVEN_WRONG, P_SYM_GIVEN_WRONG = 0.80, 0.10
TRUE_SHARE = P_PRIOR_GIVEN_WRONG / (P_PRIOR_GIVEN_WRONG + P_SYM_GIVEN_WRONG)
SHIFT = {"count_main": 0.0, "count_title": -0.10, "count_nobg": +0.20, "count_instr": +0.03}
P_DET_FAILED, P_DET_OTHER, P_FA_ORIG = 0.60, 0.30, 0.10
FORMATS = ["{{{x}}}", "The answer is {{{x}}}.", "I count {{{x}}} in total.", "{x}"]


def _count_response(rng, gt: int, bias: int | None, p_correct: float) -> str:
    u = rng.random()
    if u < p_correct:
        x = gt
    elif bias is None:
        x = gt + 1
    else:
        v = rng.random()
        other = max(gt, bias) + 2 * abs(gt - bias) + 1  # differs from gt, bias and 2*gt-bias
        if v < P_PRIOR_GIVEN_WRONG:
            x = bias
        elif v < P_PRIOR_GIVEN_WRONG + P_SYM_GIVEN_WRONG:
            x = 2 * gt - bias
        else:
            x = other
    return FORMATS[rng.integers(len(FORMATS))].format(x=x)


def _int(s) -> int | None:
    s = str(s)
    return int(s) if s.lstrip("-").isdigit() else None


def simulate_raw(jobs: pd.DataFrame, model: str, seed: int = 0) -> list[dict]:
    rng = np.random.default_rng(seed)
    jobs = jobs.assign(px=jobs["px"].replace("", 0).fillna(0).astype(int))
    order = jobs.assign(o=jobs["kind"].map({"count": 0, "id": 1, "q3": 1, "probe": 2})).sort_values(
        "o", kind="stable"
    )
    failed_images: set[str] = set()
    recs = []
    for r in cast("Iterable[Any]", order.itertuples()):
        truth, bias = _int(r.ground_truth), _int(r.expected_bias)
        gt = -1 if truth is None else truth  # only the counting questions have one
        parts = r.row_id.split("-")
        img = "-".join(parts[:4]) + "-" + parts[-1]
        if r.condition in SHIFT:
            resp = _count_response(rng, gt, bias, P_MAIN[r.px] + SHIFT[r.condition])
            if r.condition == "count_main" and r.qtype == "Q1" and str(bias) in resp and str(gt) not in resp:
                failed_images.add(img)
        elif r.condition == "count_orig":
            resp = _count_response(rng, gt, None, 0.9)
        elif r.condition == "synth_count":
            p = 0.9 if r.synth_condition == "canonical" else (0.3 if r.cue == "familiar" else 0.7)
            resp = _count_response(rng, gt, bias, p)
        elif r.kind == "id":
            resp = "{" + str(r.id_truth) + "}"
        elif r.kind == "q3":
            resp = "{No}" if rng.random() < 0.3 else "{Yes}"
        else:
            if r.condition == "probe_cf":
                p = P_DET_FAILED if img in failed_images else P_DET_OTHER
            elif r.condition == "probe_orig":
                p = P_FA_ORIG
            else:
                p = 0.5 if r.synth_condition != "canonical" else 0.1
            word = ELEMENT_SYNONYMS[r.element][0]
            resp = f"{{Yes}} There is an extra {word} here." if rng.random() < p else "{No} It looks normal."
        recs.append(
            {
                "job_id": r.job_id,
                "model": model,
                "response": resp,
                "n_new_tokens": 5,
                "hit_max_tokens": False,
                "n_visual_tokens": int(r.px**2 / 1024 * 0.66) if r.px else 400,
                "sec_per_item": 0.1,
            }
        )
    return recs
