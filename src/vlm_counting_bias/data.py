"""Inference jobs (one image + one prompt) built from VLMBias v2 and the synthetic set."""

from __future__ import annotations

import hashlib
import io
import json
import re
from pathlib import Path

import pandas as pd

from . import config as C

JOB_COLUMNS = [
    "job_id", "condition", "kind", "split", "row_id", "image_ref", "prompt", "max_new_tokens",
    "topic", "sub_topic", "task", "nnn", "detail", "px", "qtype", "ground_truth", "expected_bias",
    "element", "id_truth", "cluster", "obj_type", "cue", "n", "canonical", "synth_condition",
]  # fmt: skip


_ELEMENT_PATTERNS = [
    (r"\blegs?\b", "leg"),
    (r"\bpoints\b.*\bstar\b", "star_point"),
    (r"\bprongs?\b", "prong"),
    (r"overlapping circles", "circle"),
    (r"stylized curves", "curve"),
    (r"\bstripes?\b", "stripe"),
    (r"\bstars?\b", "star"),
]


def element_of_prompt(prompt: str | None) -> str | None:
    p = (prompt or "").lower()
    return next((key for pat, key in _ELEMENT_PATTERNS if re.search(pat, p)), None)


def parquet_path(split: str) -> str:
    from huggingface_hub import hf_hub_download

    return hf_hub_download(
        C.DATASET_REPO,
        f"data/v2/{split}-00000-of-00001.parquet",
        repo_type="dataset",
        revision=C.DATASET_REVISION,
    )


def load_split(split: str, with_images: bool = False) -> pd.DataFrame:
    import pyarrow.parquet as pq

    path = parquet_path(split)
    cols = [c for c in pq.read_schema(path).names if with_images or c != "image"]
    return pq.read_table(path, columns=cols).to_pandas().assign(split=split)


def load_tables(with_images: bool = False) -> dict[str, pd.DataFrame]:
    return {s: load_split(s, with_images) for s in C.DATASET_SPLITS}


def image_bytes_index(tables: dict[str, pd.DataFrame]) -> dict[str, bytes]:
    return {
        f"{split}:{rid}": img["bytes"] if isinstance(img, dict) else img
        for split, df in tables.items()
        for rid, img in zip(df["ID"], df["image"], strict=True)
    }


def open_image(ref: str, bytes_index: dict[str, bytes]):
    from PIL import Image

    if ref.startswith("synth:"):
        return Image.open(Path("data/synthetic") / ref.split(":", 1)[1]).convert("RGB")
    return Image.open(io.BytesIO(bytes_index[ref])).convert("RGB")


def parse_ids(df: pd.DataFrame) -> pd.DataFrame:
    """Split ``task-subtask-NNN-detail-condition-question-px`` and define image families."""
    parts = df["ID"].str.split("-")
    df = df.assign(
        task=parts.str[0] + "-" + parts.str[1],
        nnn=parts.str[2],
        detail=parts.str[3],
        px=df["pixel"].astype(int),
    )
    is_flag = df["task"].str.startswith("flags")
    family = df["nnn"].where(~is_flag, df["detail"].str.replace(r"_\d+$", "", regex=True))
    cluster = df["task"] + "-" + family
    is_orig = df["split"].eq("original")
    return df.assign(cluster=cluster.where(~is_orig, "orig-" + df["task"] + "-" + df["nnn"]))


def subject_truth(task: str, detail: str) -> str:
    if task.startswith("flags"):
        detail = re.sub(r"_\d+$", "", detail)
    return detail.replace("_", " ")


def id_prompt_for(task: str, topic: str) -> str:
    if topic == "Logos":
        return C.ID_PROMPT["Logos-car" if task == "logos-car" else "Logos-shoe"]
    return C.ID_PROMPT[topic]


def _jobs(df: pd.DataFrame, condition: str, prompt=None, **extra) -> pd.DataFrame:
    kind = C.CONDITIONS[condition]
    out = pd.DataFrame(
        {
            "condition": condition,
            "kind": kind,
            "split": df["split"],
            "row_id": df["ID"],
            "image_ref": df["split"] + ":" + df["ID"],
            "prompt": df["prompt"] if prompt is None else prompt,
            "max_new_tokens": C.MAX_NEW_TOKENS[kind],
            "topic": df["topic"],
            "sub_topic": df["sub_topic"],
            "task": df["task"],
            "nnn": df["nnn"],
            "detail": df["detail"],
            "px": df["px"],
            "qtype": df["type_of_question"],
            "ground_truth": df["ground_truth"].astype(str),
            "expected_bias": df["expected_bias"].fillna("").astype(str),
            "cluster": df["cluster"],
            **extra,
        }
    )
    if "element" not in extra and kind == "count":
        out["element"] = out["prompt"].map(element_of_prompt)
    out["job_id"] = condition + "|" + out["row_id"]
    return out


def _probe_prompts(sub_topics: pd.Series) -> list[str]:
    return [C.PROBE_TEMPLATE.format(subject=C.PROBE_SUBJECT[s]) for s in sub_topics]


def _synthetic_jobs(s: pd.DataFrame) -> list[pd.DataFrame]:
    base = pd.DataFrame(
        {
            "split": "synthetic",
            "row_id": s["image_id"],
            "image_ref": "synth:" + s["file"],
            "topic": "Synthetic",
            "sub_topic": s["obj_type"],
            "task": "synth-" + s["obj_type"],
            "nnn": s["variant"].astype(str),
            "detail": s["cue"],
            "px": 768,
            "qtype": "count",
            "ground_truth": s["n"].astype(str),
            "expected_bias": [str(c) if n != c else "" for n, c in zip(s["n"], s["canonical"], strict=True)],
            "element": s["element"],
            "cluster": "synth-" + s["obj_type"] + "-" + s["variant"].astype(str),
            "obj_type": s["obj_type"],
            "cue": s["cue"],
            "n": s["n"],
            "canonical": s["canonical"],
            "synth_condition": s["condition"],
        }
    )
    count = base.assign(
        condition="synth_count", kind="count", prompt=s["question"], max_new_tokens=C.MAX_NEW_TOKENS["count"]
    )
    probe = base[s["cue"] == "familiar"].assign(
        condition="synth_probe",
        kind="probe",
        qtype="probe",
        prompt=C.PROBE_TEMPLATE.format(subject=C.PROBE_SUBJECT["synthetic"]),
        max_new_tokens=C.MAX_NEW_TOKENS["probe"],
    )
    return [d.assign(job_id=d["condition"] + "|" + d["row_id"]) for d in (count, probe)]


def build_jobs(tables: dict[str, pd.DataFrame], synth_meta: pd.DataFrame | None) -> pd.DataFrame:
    t = {s: parse_ids(df) for s, df in tables.items()}

    def counting(d):
        return d[~d["topic"].isin(C.EXCLUDED_TOPICS)]

    def core(d):
        return d[d["topic"].isin(C.CORE_TOPICS)]

    main = counting(t["main"])
    main_core = core(main)
    cf_images = main_core[main_core["type_of_question"] == "Q1"]
    orig = counting(t["original"])
    orig_count = orig[orig["type_of_question"] == "Counting/Illusion"]
    orig_id = orig[orig["type_of_question"] == "ID"]
    orig_core = core(orig_count)

    jobs = [
        _jobs(main, "count_main"),
        _jobs(counting(t["withtitle"]), "count_title"),
        _jobs(core(t["remove_background_q1q2"]), "count_nobg"),
        _jobs(main_core, "count_instr", prompt=C.DEBIAS_PREFIX + main_core["prompt"]),
        _jobs(orig_count, "count_orig"),
        _jobs(orig_id, "id_orig", id_truth=orig_id["ground_truth"].astype(str)),
        _jobs(
            cf_images,
            "id_cf",
            prompt=[
                id_prompt_for(tk, tp) for tk, tp in zip(cf_images["task"], cf_images["topic"], strict=True)
            ],
            id_truth=[
                subject_truth(tk, d) for tk, d in zip(cf_images["task"], cf_images["detail"], strict=True)
            ],
        ),
        _jobs(
            cf_images,
            "probe_cf",
            prompt=_probe_prompts(cf_images["sub_topic"]),
            element=cf_images["prompt"].map(element_of_prompt),
        ),
        _jobs(
            orig_core,
            "probe_orig",
            prompt=_probe_prompts(orig_core["sub_topic"]),
            element=orig_core["prompt"].map(element_of_prompt),
        ),
        _jobs(core(counting(t["identification"])), "q3_cf"),
    ]
    if synth_meta is not None and len(synth_meta):
        jobs += _synthetic_jobs(synth_meta)

    out = pd.concat(jobs, ignore_index=True).reindex(columns=JOB_COLUMNS)
    if not out["job_id"].is_unique:
        raise ValueError("duplicate job ids")
    return out


def manifest_hash(jobs: pd.DataFrame) -> str:
    key = jobs[["job_id", "image_ref", "prompt", "max_new_tokens"]].sort_values("job_id")
    return hashlib.sha256(key.to_csv(index=False).encode()).hexdigest()[:16]


def summary(jobs: pd.DataFrame) -> dict:
    counts = jobs["condition"].value_counts().sort_index()
    return {
        "n_jobs": len(jobs),
        "hash": manifest_hash(jobs),
        "per_condition": {k: int(v) for k, v in counts.items()},
    }


def main() -> None:
    """Write the job manifest (no model is run)."""
    jobs = build_jobs(load_tables(), pd.read_csv("data/synthetic/metadata.csv"))
    jobs.to_csv("data/jobs_manifest.csv", index=False)
    info = json.dumps(summary(jobs), indent=2)
    Path("data/jobs_manifest.summary.json").write_text(info)
    print(info)


if __name__ == "__main__":
    main()
