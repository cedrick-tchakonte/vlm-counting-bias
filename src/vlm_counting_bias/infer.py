"""Run a model on the jobs (GPU, Kaggle); an interrupted run can be resumed."""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from . import config as C
from . import data as D
from . import readout as R


def load_model(model_key: str, device: str, dtype):
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    name, revision = C.MODELS[model_key]
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        name, revision=revision, dtype=dtype, device_map={"": device}, attn_implementation="sdpa"
    ).eval()
    processor = AutoProcessor.from_pretrained(name, revision=revision)
    processor.tokenizer.padding_side = "left"
    return model, processor


def chat_texts(processor, prompts: list[str]) -> list[str]:
    """One user turn (image, then prompt) per prompt, ending with the assistant header."""
    messages = [
        [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": p}]}] for p in prompts
    ]
    return [processor.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in messages]


def generate_batch(model, processor, images, prompts: list[str], max_new_tokens: int) -> list[dict]:
    import torch

    texts = chat_texts(processor, prompts)
    inputs = processor(text=texts, images=images, padding=True, return_tensors="pt").to(model.device)
    with torch.inference_mode():
        out = model.generate(
            **inputs, max_new_tokens=max_new_tokens, do_sample=False, temperature=None, top_p=None, top_k=None
        )
    new = out[:, inputs["input_ids"].shape[1] :]
    responses = processor.batch_decode(new, skip_special_tokens=True, clean_up_tokenization_spaces=False)

    pad_id = processor.tokenizer.pad_token_id
    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, list | tuple) else [eos])
    merge = getattr(processor.image_processor, "merge_size", 2)
    n_visual = (inputs["image_grid_thw"].prod(dim=1) // merge**2).tolist()

    records = []
    for i, response in enumerate(responses):
        tokens = [t for t in new[i].tolist() if t != pad_id]
        ended = any(t in eos for t in tokens)
        records.append(
            {
                "response": response,
                "n_new_tokens": len(tokens),
                "hit_max_tokens": len(tokens) >= max_new_tokens and not ended,
                "n_visual_tokens": int(n_visual[i]),
            }
        )
    return records


def environment() -> dict:
    import torch
    import transformers

    env = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "platform": platform.platform(),
    }
    if torch.cuda.is_available():
        env["gpu"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    return env


def _done_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    done = set()
    for line in path.read_text().splitlines():
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if "error" not in rec:
            done.add(rec["job_id"])
    return done


def _progress(model_key: str, n_done: int, total: int, t0: float) -> None:
    minutes = (time.time() - t0) / 60
    eta = minutes / n_done * (total - n_done)
    print(f"{model_key}: {n_done}/{total} | {minutes:.0f} min | ETA {eta:.0f} min", flush=True)


def run(
    model_key: str,
    device: str,
    out_dir: str | Path,
    batch_size: int = 8,
    limit: int | None = None,
    lens: bool = False,
) -> Path:
    """Append one JSON line per job to ``<out_dir>/<model_key>[_lens].jsonl``; done jobs are skipped."""
    import torch

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tables = D.load_tables(with_images=True)
    jobs = D.build_jobs(tables, pd.read_csv("data/synthetic/metadata.csv"))
    bytes_index = D.image_bytes_index(tables)

    todo = R.select_jobs(jobs) if lens else jobs
    if limit:
        todo = todo.groupby("condition", group_keys=False).head(limit)
    stem = f"{model_key}_lens" if lens else model_key
    res_path = out / f"{stem}.jsonl"
    done = _done_ids(res_path)
    priority = {c: i for i, c in enumerate(C.CONDITIONS)}
    todo = todo[~todo["job_id"].isin(done)]
    todo = todo.assign(_prio=todo["condition"].map(priority), _px=todo["px"].fillna(0))
    todo = todo.sort_values(["_prio", "_px", "job_id"])

    dtype = torch.float16  # the T4 has no native bf16
    meta = {
        "model": model_key,
        "task": "lens" if lens else "generate",
        "hf_name": C.MODELS[model_key][0],
        "hf_revision": C.MODELS[model_key][1],
        "dataset_revision": C.DATASET_REVISION,
        "device": device,
        "dtype": str(dtype),
        "batch_size": batch_size,
        "manifest": D.summary(jobs),
        "already_done": len(done),
        "to_do": len(todo),
        "limit": limit,
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "environment": environment(),
    }
    print(json.dumps({k: meta[k] for k in ("model", "device", "dtype", "to_do", "already_done")}), flush=True)
    if todo.empty:
        return res_path

    model, processor = load_model(model_key, device, dtype)
    t0, n_done = time.time(), 0
    with open(res_path, "a") as fh:
        for _, group in todo.groupby(["_prio", "_px"], sort=False):
            rows = group.to_dict("records")
            i, bs = 0, batch_size
            while i < len(rows):
                chunk = rows[i : i + bs]
                try:
                    images = [D.open_image(r["image_ref"], bytes_index) for r in chunk]
                    tb = time.time()
                    prompts = [r["prompt"] for r in chunk]
                    if lens:
                        recs = R.readout_batch(model, processor, images, prompts)
                    else:
                        max_new = int(chunk[0]["max_new_tokens"])
                        recs = generate_batch(model, processor, images, prompts, max_new)
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    if bs > 1:
                        bs //= 2
                        print(f"OOM, batch size -> {bs}", flush=True)
                        continue
                    err = {"job_id": chunk[0]["job_id"], "model": model_key, "error": "OOM"}
                    fh.write(json.dumps(err) + "\n")
                    i += 1
                    continue
                sec = round((time.time() - tb) / len(chunk), 4)
                for r, rec in zip(chunk, recs, strict=True):
                    rec.update(job_id=r["job_id"], model=model_key, sec_per_item=sec)
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fh.flush()
                i += len(chunk)
                n_done += len(chunk)
                if n_done % 200 < len(chunk):
                    _progress(model_key, n_done, len(todo), t0)

    meta.update(
        finished_utc=datetime.now(timezone.utc).isoformat(),
        n_done=n_done,
        minutes=round((time.time() - t0) / 60, 2),
    )
    with open(out / f"{stem}_runs.jsonl", "a") as fh:
        fh.write(json.dumps(meta) + "\n")
    return res_path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True, choices=list(C.MODELS))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default="results/raw")
    ap.add_argument("--limit", type=int, help="first N jobs per condition (smoke test)")
    ap.add_argument("--lens", action="store_true", help="read out counting jobs instead of generating")
    a = ap.parse_args()
    run(a.model, a.device, a.out, limit=a.limit, lens=a.lens)


if __name__ == "__main__":
    main()
