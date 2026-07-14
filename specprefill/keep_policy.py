"""Dynamic keep policy — no torch dependency."""
from __future__ import annotations

import gzip
import math
from typing import Any, Sequence

DEFAULT_SURPRISE_LOW = 1.5
DEFAULT_SURPRISE_HIGH = 4.5


def _as_list(importance: Sequence[float]) -> list[float]:
    return list(importance)


def chunk_importance(importance: Sequence[float], chunk: int = 8) -> list[tuple[float, int]]:
    imp = _as_list(importance)
    S = len(imp)
    nch = (S + chunk - 1) // chunk
    return [(sum(imp[c * chunk : min(S, (c + 1) * chunk)]), c) for c in range(nch)]


def _middle_slice(nch: int, head_frac: float, tail_frac: float) -> slice:
    hf = max(1, round(head_frac * nch))
    tf = max(1, round(tail_frac * nch))
    end = max(hf, nch - tf)
    return slice(hf, end)


def estimate_redundancy(
    importance: Sequence[float],
    prompt: str,
    *,
    chunk: int = 8,
    head_frac: float = 0.10,
    tail_frac: float = 0.05,
) -> dict[str, Any]:
    imp = _as_list(importance)
    S = len(imp)
    nch = max(1, (S + chunk - 1) // chunk)
    mid = _middle_slice(nch, head_frac, tail_frac)

    cscore = chunk_importance(imp, chunk)
    chunk_sums = [s for s, _ in cscore]
    middle = chunk_sums[mid]

    if middle:
        mean_middle_surprise = sum(middle) / len(middle)
        per_token = mean_middle_surprise / chunk
        med = sorted(middle)[len(middle) // 2]
        low_surprise_frac = sum(1 for s in middle if s <= med) / len(middle)
        score_spread = (max(middle) - min(middle)) / max(mean_middle_surprise, 1e-6)
    else:
        mean_middle_surprise = float("inf")
        per_token = float("inf")
        low_surprise_frac = 0.0
        score_spread = 0.0

    body = prompt.split("\n\nQuestion:")[0] if "\n\nQuestion:" in prompt else prompt
    raw = body.encode("utf-8")
    gz = gzip.compress(raw, compresslevel=1) if raw else b""
    gzip_ratio = len(raw) / max(len(gz), 1)

    is_rag_shape = "\n\nQuestion:" in prompt and "\n\nAnswer:" in prompt

    return {
        "n_chunks": nch,
        "mean_middle_chunk_surprise": mean_middle_surprise,
        "mean_middle_token_surprise": per_token,
        "middle_low_surprise_frac": low_surprise_frac,
        "middle_score_spread": round(score_spread, 3),
        "gzip_ratio": round(gzip_ratio, 3),
        "is_rag_shape": is_rag_shape,
    }


def choose_keep(
    redundancy: dict[str, Any],
    *,
    keep_min: float = 0.3,
    keep_max: float = 0.9,
    surprise_low: float = DEFAULT_SURPRISE_LOW,
    surprise_high: float = DEFAULT_SURPRISE_HIGH,
    rag_floor: float = 0.55,
) -> float:
    pt = redundancy["mean_middle_token_surprise"]
    if not math.isfinite(pt):
        surprise_red = 0.0
    else:
        surprise_red = 1.0 - max(0.0, min(1.0, (pt - surprise_low) / max(surprise_high - surprise_low, 1e-6)))

    gzip_red = max(0.0, min(1.0, (redundancy["gzip_ratio"] - 1.2) / 2.0))
    combined = 0.75 * surprise_red + 0.25 * gzip_red

    keep = keep_max - combined * (keep_max - keep_min)
    if redundancy["is_rag_shape"]:
        keep = max(keep, rag_floor)

    return round(max(keep_min, min(keep_max, keep)), 3)


def resolve_keep(
    keep: float | str,
    importance: Sequence[float],
    prompt: str,
    *,
    chunk: int = 8,
    head_frac: float = 0.10,
    tail_frac: float = 0.05,
    keep_min: float = 0.3,
    keep_max: float = 0.9,
    surprise_low: float = DEFAULT_SURPRISE_LOW,
    surprise_high: float = DEFAULT_SURPRISE_HIGH,
    rag_floor: float = 0.55,
) -> tuple[float, dict[str, Any]]:
    redundancy = estimate_redundancy(
        importance, prompt, chunk=chunk, head_frac=head_frac, tail_frac=tail_frac
    )
    if isinstance(keep, str) and keep.lower() in ("auto", "dynamic"):
        chosen = choose_keep(
            redundancy,
            keep_min=keep_min,
            keep_max=keep_max,
            surprise_low=surprise_low,
            surprise_high=surprise_high,
            rag_floor=rag_floor,
        )
    else:
        chosen = float(keep)
    redundancy["keep_chosen"] = chosen
    return chosen, redundancy


def select_chunk_indices(
    importance: Sequence[float],
    *,
    keep: float,
    chunk: int = 8,
    head_frac: float = 0.10,
    tail_frac: float = 0.05,
) -> list[int]:
    """Return sorted chunk indices to keep (head/tail anchor + top-k middle)."""
    imp = _as_list(importance)
    S = len(imp)
    nch = (S + chunk - 1) // chunk
    cscore = chunk_importance(imp, chunk)
    hf = max(1, round(head_frac * nch))
    tf = max(1, round(tail_frac * nch))
    forced = set(range(hf)) | set(range(nch - tf, nch))
    keepc = max(len(forced), round(keep * nch))
    extra = [c for _, c in sorted(cscore, key=lambda x: -x[0]) if c not in forced]
    return sorted(forced | set(extra[: max(0, keepc - len(forced))]))


def compress_text(
    prompt: str,
    importance: Sequence[float],
    offsets: list,
    *,
    keep: float,
    chunk: int = 8,
    head_frac: float = 0.10,
    tail_frac: float = 0.05,
) -> str:
    imp = _as_list(importance)
    S = len(imp)
    nch = (S + chunk - 1) // chunk
    sel = select_chunk_indices(
        imp, keep=keep, chunk=chunk, head_frac=head_frac, tail_frac=tail_frac
    )
    return " ".join(prompt[offsets[c * chunk][0] : offsets[min(S, (c + 1) * chunk) - 1][1]] for c in sel)
