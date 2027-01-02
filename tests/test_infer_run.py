"""Run loop (order, resume, limit) with the model and the images replaced by fakes."""

import json
from pathlib import Path

import pandas as pd
import pytest

from vlm_counting_bias import config as C
from vlm_counting_bias import data as D
from vlm_counting_bias import infer as I
from vlm_counting_bias import readout as R

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def fake(monkeypatch):
    jobs = pd.read_csv(ROOT / "data/jobs_manifest.csv", keep_default_na=False)
    jobs = jobs.groupby("condition", group_keys=False).head(3)
    calls = []

    def generate(model, processor, images, prompts, max_new_tokens):
        calls.append(len(prompts))
        rec = {"response": "{4}", "n_new_tokens": 3, "hit_max_tokens": False, "n_visual_tokens": 1}
        return [dict(rec) for _ in prompts]

    monkeypatch.setattr(D, "load_tables", lambda with_images=False: {})
    monkeypatch.setattr(D, "build_jobs", lambda tables, synth: jobs)
    monkeypatch.setattr(D, "image_bytes_index", lambda tables: {})
    monkeypatch.setattr(D, "open_image", lambda ref, idx: None)
    monkeypatch.setattr(I, "load_model", lambda key, device, dtype: (None, None))
    monkeypatch.setattr(I, "generate_batch", generate)
    monkeypatch.setattr(I, "environment", dict)
    return jobs, calls


def _lines(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text().splitlines()]


def test_runs_every_job_once_in_priority_order_and_resumes(fake, tmp_path):
    jobs, _ = fake
    path = I.run("qwen3vl-2b", "cpu", tmp_path, batch_size=4)
    recs = _lines(path)
    assert sorted(r["job_id"] for r in recs) == sorted(jobs["job_id"])
    seen = list(dict.fromkeys(r["job_id"].split("|")[0] for r in recs))
    assert seen == [c for c in C.CONDITIONS if c in seen]

    I.run("qwen3vl-2b", "cpu", tmp_path, batch_size=4)
    assert len(_lines(path)) == len(jobs)
    meta = _lines(tmp_path / "qwen3vl-2b_runs.jsonl")
    assert [m["to_do"] for m in meta] == [len(jobs)]  # nothing left: no model load, no record


def test_limit_and_batches_share_a_condition(fake, tmp_path):
    _, calls = fake
    path = I.run("qwen3vl-2b", "cpu", tmp_path, batch_size=8, limit=2)
    assert len(_lines(path)) == 2 * len(C.CONDITIONS)
    assert max(calls) <= 2  # a batch never mixes conditions


def test_lens_mode_reads_out_selected_jobs_into_its_own_file(fake, tmp_path, monkeypatch):
    full = pd.read_csv(ROOT / "data/jobs_manifest.csv", keep_default_na=False)
    rec = {"lp": [[0.0] * 10], "top_token": "4", "prefix_token": "{", "lens_check": 0.0}
    monkeypatch.setattr(D, "build_jobs", lambda tables, synth: full)
    monkeypatch.setattr(R, "readout_batch", lambda model, proc, images, prompts: [dict(rec) for _ in prompts])
    path = I.run("qwen3vl-2b", "cpu", tmp_path, batch_size=16, limit=5, lens=True)
    assert path.name == "qwen3vl-2b_lens.jsonl"
    recs = _lines(path)
    assert len(recs) == 5 * len(R.CONDITIONS)
    assert {r["job_id"] for r in recs} <= set(R.select_jobs(full)["job_id"])
    assert _lines(tmp_path / "qwen3vl-2b_lens_runs.jsonl")[0]["task"] == "lens"
    assert not (tmp_path / "qwen3vl-2b.jsonl").exists()
