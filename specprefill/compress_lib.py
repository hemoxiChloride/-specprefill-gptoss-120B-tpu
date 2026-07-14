"""Shared cross-family prompt compression for SpecPrefill V4."""
from __future__ import annotations

import time
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from keep_policy import (
    DEFAULT_SURPRISE_HIGH,
    DEFAULT_SURPRISE_LOW,
    choose_keep,
    chunk_importance,
    compress_text,
    estimate_redundancy,
    resolve_keep,
)

__all__ = [
    "DEFAULT_SURPRISE_HIGH",
    "DEFAULT_SURPRISE_LOW",
    "choose_keep",
    "chunk_importance",
    "compress_prompt",
    "compress_text",
    "estimate_redundancy",
    "load_scorer",
    "resolve_keep",
    "score_attn_lookahead",
    "score_logit",
]



def resolve_device(device: str = "auto") -> str:
    if device != "auto":
        return device
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"

def load_scorer(draft: str, device: str = "auto", *, attn: bool = False):
    tok = AutoTokenizer.from_pretrained(draft)
    device = resolve_device(device)
    dtype = torch.bfloat16 if device != "cpu" else torch.float32
    kw = {"dtype": dtype, "device_map": device}
    if attn:
        kw["attn_implementation"] = "eager"
    model = AutoModelForCausalLM.from_pretrained(draft, **kw).eval()
    return tok, model


def score_logit(model, ids: list[int], device: str = "auto", chunk_size: int = 4096) -> torch.Tensor:
    """Per-token surprise (-logprob) via incremental KV-cache forwards."""
    device = resolve_device(device)
    S = len(ids)
    sur = torch.zeros(S)
    sur[0] = float("inf")
    past = None
    pos = 0
    with torch.no_grad():
        while pos < S:
            end = min(pos + chunk_size, S)
            chunk = torch.tensor([ids[pos:end]], device=device)
            out = model(input_ids=chunk, past_key_values=past, use_cache=True)
            logits = out.logits[0].float()
            past = out.past_key_values
            if end - pos > 1:
                tgt = torch.tensor(ids[pos + 1 : end], device=logits.device)
                blk = logits[: end - pos - 1]
                sur[pos + 1 : end] = -(
                    blk[torch.arange(end - pos - 1), tgt] - torch.logsumexp(blk, dim=-1)
                ).cpu()
            pos = end
            del out, logits, chunk
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    return sur


def _attn_importance_from_queries(
    attn: torch.Tensor,
    n_query: int,
) -> torch.Tensor:
    """attn: [heads, n_query, total_seq] -> per-key importance."""
    per_key = attn.max(dim=0).values.max(dim=0).values
    imp = per_key.clone()
    imp[-n_query:] = float("inf")
    imp[0] = float("inf")
    return imp


def score_attn_lookahead_raw(
    model,
    ids: list[int],
    *,
    n_query: int = 8,
    device: str = "auto",
    chunk_size: int = 4096,
) -> torch.Tensor:
    """Last-layer attention [heads, n_query, total_seq] via KV-cache prefix (O(n_query*S))."""
    S = len(ids)
    prefix_end = S - n_query
    past = None
    pos = 0
    with torch.no_grad():
        while pos < prefix_end:
            end = min(pos + chunk_size, prefix_end)
            chunk = torch.tensor([ids[pos:end]], device=device)
            out = model(input_ids=chunk, past_key_values=past, use_cache=True)
            past = out.past_key_values
            pos = end

        final = torch.tensor([ids[prefix_end:S]], device=device)
        out = model(
            input_ids=final,
            past_key_values=past,
            use_cache=True,
            output_attentions=True,
        )
    attn = out.attentions[-1][0].detach().float().cpu()
    del out, past, final
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return attn


def score_attn_lookahead(
    model,
    ids: list[int],
    *,
    n_query: int = 8,
    device: str = "auto",
    chunk_size: int = 4096,
) -> torch.Tensor:
    """Importance from last-layer attention: last n_query tokens -> all keys."""
    device = resolve_device(device)
    S = len(ids)
    if S < n_query + 4:
        return score_logit(model, ids, device)

    attn = score_attn_lookahead_raw(
        model, ids, n_query=n_query, device=device, chunk_size=chunk_size
    )
    return _attn_importance_from_queries(attn, n_query)


def compress_prompt(
    model,
    tokenizer,
    prompt: str,
    *,
    keep: float | str = 0.3,
    method: str = "logit",
    chunk: int = 8,
    head_frac: float = 0.10,
    tail_frac: float = 0.05,
    device: str = "auto",
    keep_min: float = 0.3,
    keep_max: float = 0.9,
    surprise_low: float = DEFAULT_SURPRISE_LOW,
    surprise_high: float = DEFAULT_SURPRISE_HIGH,
    rag_floor: float = 0.55,
) -> tuple[str, int, int, dict[str, Any]]:
    device = resolve_device(device)
    enc = tokenizer(prompt, return_offsets_mapping=True)
    ids, offs = enc["input_ids"], enc["offset_mapping"]
    if method == "attn":
        t0 = time.perf_counter()
        imp = score_attn_lookahead(model, ids, device=device)
        scoring_ms = (time.perf_counter() - t0) * 1000
    else:
        t0 = time.perf_counter()
        imp = score_logit(model, ids, device=device)
        scoring_ms = (time.perf_counter() - t0) * 1000

    keep_f, meta = resolve_keep(
        keep,
        imp.tolist(),
        prompt,
        chunk=chunk,
        head_frac=head_frac,
        tail_frac=tail_frac,
        keep_min=keep_min,
        keep_max=keep_max,
        surprise_low=surprise_low,
        surprise_high=surprise_high,
        rag_floor=rag_floor,
    )
    comp = compress_text(
        prompt, imp, offs, keep=keep_f, chunk=chunk, head_frac=head_frac, tail_frac=tail_frac
    )
    meta["method"] = method
    meta["full_tokens"] = len(ids)
    meta["comp_tokens"] = len(tokenizer(comp).input_ids)
    meta["char_ratio"] = round(len(comp) / max(len(prompt), 1), 3)
    meta["scoring_ms"] = round(scoring_ms, 1)
    return comp, len(ids), meta["comp_tokens"], meta
