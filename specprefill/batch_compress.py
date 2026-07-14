#!/usr/bin/env python
"""Batch compress LongBench prompts — logit or attention importance."""
import argparse
import json

from compress_lib import compress_prompt, load_scorer

ap = argparse.ArgumentParser()
ap.add_argument("--draft", required=True)
ap.add_argument("--inp", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--n", type=int, default=20)
ap.add_argument(
    "--keeps",
    default="0.3,0.5",
    help="Comma-separated keep rates, or include 'auto' for dynamic keep",
)
ap.add_argument("--method", choices=["logit", "attn"], default="logit")
ap.add_argument("--chunk", type=int, default=8)
ap.add_argument("--head-frac", type=float, default=0.10)
ap.add_argument("--tail-frac", type=float, default=0.05)
ap.add_argument("--keep-min", type=float, default=0.3)
ap.add_argument("--keep-max", type=float, default=0.9)
ap.add_argument("--surprise-low", type=float, default=1.5)
ap.add_argument("--surprise-high", type=float, default=4.5)
ap.add_argument("--rag-floor", type=float, default=0.55)
ap.add_argument("--device", default="auto")
A = ap.parse_args()
KEEPS = [x.strip() for x in A.keeps.split(",") if x.strip()]

tok, model = load_scorer(A.draft, device=A.device, attn=(A.method == "attn"))
items = [json.loads(l) for l in open(A.inp)][: A.n]
with open(A.out, "w") as f:
    for it in items:
        row = {"id": it["id"], "full": it["text"]}
        for k in KEEPS:
            keep_arg: float | str = k.lower() if k.lower() in ("auto", "dynamic") else float(k)
            comp, _full_tok, _comp_tok, meta = compress_prompt(
                model,
                tok,
                it["text"],
                keep=keep_arg,
                method=A.method,
                chunk=A.chunk,
                head_frac=A.head_frac,
                tail_frac=A.tail_frac,
                keep_min=A.keep_min,
                keep_max=A.keep_max,
                surprise_low=A.surprise_low,
                surprise_high=A.surprise_high,
                rag_floor=A.rag_floor,
                device=A.device,
            )
            key = "kauto" if isinstance(keep_arg, str) else f"k{k}"
            row[key] = comp
            row[f"{key}_meta"] = meta
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        auto_meta = row.get("kauto_meta") or row.get("kdynamic_meta")
        if auto_meta:
            print(
                it["id"],
                f"auto_keep={auto_meta['keep_chosen']}",
                f"surprise={auto_meta['mean_middle_token_surprise']:.2f}",
                flush=True,
            )
        else:
            print(it["id"], "done", flush=True)
print("DONE")
