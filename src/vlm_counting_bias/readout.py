"""Log-probabilities of the digits after every layer (logit lens; GPU, Kaggle)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C

ANSWER_PREFIX = "{"
CONDITIONS = ("count_main", "count_orig")


def digit_of(v) -> int | None:
    s = "" if v is None or (isinstance(v, float) and np.isnan(v)) else str(v).strip()
    s = s.removesuffix(".0")
    return int(s) if len(s) == 1 and s.isdigit() else None


def select_jobs(jobs: pd.DataFrame) -> pd.DataFrame:
    """Counting jobs of the core topics whose true count (and prior count, if any) is one digit."""
    j = jobs[jobs["condition"].isin(CONDITIONS) & jobs["topic"].isin(C.CORE_TOPICS)]
    bias = j["expected_bias"].fillna("").astype(str)
    ok = j["ground_truth"].map(digit_of).notna() & (bias.eq("") | bias.map(digit_of).notna())
    return j[ok]


def text_stack(model):
    """Decoder layers and final norm of the language model."""
    text = model.model.language_model
    return text.layers, text.norm


def digit_ids(tokenizer) -> list[int]:
    ids = [tokenizer.convert_tokens_to_ids(str(k)) for k in range(10)]
    if len(set(ids)) != 10 or [tokenizer.decode([i]) for i in ids] != [str(k) for k in range(10)]:
        raise ValueError("the digits 0-9 are not single tokens")
    return ids


def lens_logprobs(states, norm, lm_head, ids: list[int]):
    """(batch, layers, len(ids)) log-probabilities after each layer (softmax over the full vocabulary)."""
    import torch

    return torch.stack([torch.log_softmax(lm_head(norm(h)).float(), dim=-1)[:, ids] for h in states], dim=1)


def readout_batch(model, processor, images, prompts: list[str]) -> list[dict]:
    import torch

    from .infer import chat_texts

    texts = [t + ANSWER_PREFIX for t in chat_texts(processor, prompts)]
    inputs = processor(text=texts, images=images, padding=True, return_tensors="pt").to(model.device)
    layers, norm = text_stack(model)
    ids = digit_ids(processor.tokenizer)
    states = []

    def keep(_module, _args, output):
        h = output[0] if isinstance(output, tuple) else output
        states.append(h[:, -1].detach().clone())

    hooks = [layer.register_forward_hook(keep) for layer in layers]
    try:
        with torch.inference_mode():
            logits = model(**inputs, use_cache=False, logits_to_keep=1).logits[:, -1].float()
            lens = lens_logprobs(states, norm, model.lm_head, ids)
    finally:
        for hook in hooks:
            hook.remove()
    final = torch.log_softmax(logits, dim=-1)
    check = (final[:, ids] - lens[:, -1]).abs().amax(dim=-1).tolist()
    top, last = final.argmax(dim=-1).tolist(), inputs["input_ids"][:, -1].tolist()
    decode = processor.tokenizer.decode
    return [
        {
            "lp": np.round(lens[i].cpu().numpy(), 3).tolist(),
            "top_token": decode([top[i]]),
            "prefix_token": decode([last[i]]),
            "lens_check": round(check[i], 4),
        }
        for i in range(len(prompts))
    ]
