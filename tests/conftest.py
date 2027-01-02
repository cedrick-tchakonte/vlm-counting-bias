"""Shared fixture: the full analysis on simulated outputs (tests/simulate.py)."""

import json
from pathlib import Path

import pandas as pd
import pytest

import simulate as SIM
from vlm_counting_bias.analysis import analyse

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data/jobs_manifest.csv"


@pytest.fixture(scope="session")
def sim_run(tmp_path_factory) -> dict:
    tmp = tmp_path_factory.mktemp("sim")
    dtypes = {"nnn": str, "ground_truth": str, "expected_bias": str}
    jobs = pd.read_csv(MANIFEST, keep_default_na=False, dtype=dtypes)
    raw = tmp / "raw"
    raw.mkdir()
    for model, seed in (("qwen3vl-2b", 1), ("qwen3vl-4b", 2)):
        lines = (json.dumps(rec) for rec in SIM.simulate_raw(jobs, model, seed))
        (raw / f"{model}.jsonl").write_text("\n".join(lines) + "\n")
        (raw / f"{model}_runs.jsonl").write_text(json.dumps({"model": model, "n_done": len(jobs)}) + "\n")
    summary = analyse(raw, MANIFEST, tmp / "out")
    return {"summary": summary, "dir": tmp}
