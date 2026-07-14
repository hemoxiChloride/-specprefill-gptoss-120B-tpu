#!/usr/bin/env python
"""Cross-family scorer — gpt-oss port of xf_scorer_v3.py (deepseekv4 branch).

Algorithm unchanged from rows 63-66: diverse synthetic long-context prompt with a
cache-busting nonce; per-token surprise (-logprob) from a single scorer forward
pass; fixed-size chunk scores = sum of token surprisal; head/tail anchor chunks
always kept; remaining budget filled by top-scoring chunks; selected original
text spans concatenated and re-tokenized with the TARGET model's tokenizer.

Changes vs. reference: --v4tok is now --target-tok (default openai/gpt-oss-120b,
o200k_harmony); device is auto-detected (cuda -> mps -> cpu) so the scorer can
run on the Spark, a Mac, or the TPU VM's host CPU.
"""
import argparse
import json
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--draft", default="Qwen/Qwen3-0.6B")
ap.add_argument("--target-tok", default="openai/gpt-oss-120b",
                help="Target model tokenizer for re-tokenization (o200k_harmony)")
ap.add_argument("--keep", type=float, default=0.3)
ap.add_argument("--chunk", type=int, default=8)
ap.add_argument("--head-frac", type=float, default=0.10)
ap.add_argument("--tail-frac", type=float, default=0.05)
ap.add_argument("--target-chars", type=int, default=64000)
ap.add_argument("--nonce", default="R0")
ap.add_argument("--out", default="/tmp/c.txt")
ap.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
a = ap.parse_args()

if a.device == "auto":
    a.device = ("cuda" if torch.cuda.is_available()
                else "mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()
                else "cpu")

TOPICS = [
    "the prefill phase builds the KV cache and dominates time-to-first-token on long inputs",
    "mixture-of-experts layers route each token to a small subset of expert networks",
    "compressed sparse attention reduces the quadratic cost of long-context prefill",
    "speculative decoding proposes several tokens that the target verifies in one pass",
    "quantization to FP8 lowers memory bandwidth pressure during inference",
    "tensor parallelism splits weight matrices across multiple GPUs over fast links",
    "rotary position embeddings encode relative distances between query and key tokens",
    "retrieval augmented generation injects external documents into the prompt context",
    "the lightning indexer selects the most relevant compressed blocks per query",
    "throughput and latency trade off against memory utilization on a serving node",
    "draft models score token importance so unimportant context can be dropped",
    "continuous batching interleaves requests to keep the accelerators busy",
]
doc, k = [], 0
while len(" ".join(doc)) < a.target_chars:
    doc.append(f"[fact {k}] In configuration {k*7%101}, {TOPICS[k % len(TOPICS)]}; metric={k*131%997}.")
    k += 1
prompt = (f"(session {a.nonce}) " + " ".join(doc) +
          "\n\nQuestion: what dominates time-to-first-token for long prompts and why does dropping context help? Answer concisely.")

dtok = AutoTokenizer.from_pretrained(a.draft)
enc = dtok(prompt, return_offsets_mapping=True)
ids, offs = enc["input_ids"], enc["offset_mapping"]
S = len(ids)
dtype = torch.bfloat16 if a.device != "cpu" else torch.float32
model = AutoModelForCausalLM.from_pretrained(a.draft, dtype=dtype).to(a.device).eval()

if a.device == "cuda":
    torch.cuda.synchronize()
t0 = time.perf_counter()
with torch.no_grad():
    logits = model(torch.tensor([ids], device=a.device)).logits[0]
tgt = torch.tensor(ids, device=logits.device)
sur = torch.empty(S, device=logits.device)
sur[0] = float("inf")
for i in range(0, S - 1, 2048):
    j = min(S - 1, i + 2048)
    blk = logits[i:j].float()
    sur[i + 1:j + 1] = -(blk[torch.arange(j - i), tgt[i + 1:j + 1]] - torch.logsumexp(blk, dim=-1))
imp = sur.float().cpu()
if a.device == "cuda":
    torch.cuda.synchronize()
score_ms = (time.perf_counter() - t0) * 1000
del logits
if a.device == "cuda":
    torch.cuda.empty_cache()

nch = (S + a.chunk - 1) // a.chunk
cscore = [(float(imp[c * a.chunk:min(S, (c + 1) * a.chunk)].sum()), c) for c in range(nch)]
hf = max(1, round(a.head_frac * nch))
tf = max(1, round(a.tail_frac * nch))
forced = set(range(hf)) | set(range(nch - tf, nch))
keepc = max(len(forced), round(a.keep * nch))
extra = [c for _, c in sorted(cscore, key=lambda x: -x[0]) if c not in forced]
sel = sorted(forced | set(extra[:max(0, keepc - len(forced))]))
compressed = f"(session {a.nonce}c) " + " ".join(
    prompt[offs[c * a.chunk][0]: offs[min(S, (c + 1) * a.chunk) - 1][1]] for c in sel)
open(a.out, "w").write(compressed)
open(a.out + ".full", "w").write(prompt)

ttok = AutoTokenizer.from_pretrained(a.target_tok)
print(json.dumps({
    "draft": a.draft.split("/")[-1],
    "device": a.device,
    "draft_tokens": S,
    "keep": a.keep,
    "full_target_tokens": len(ttok(prompt).input_ids),
    "comp_target_tokens": len(ttok(compressed).input_ids),
    "scoring_ms": round(score_ms, 1),
}, ensure_ascii=False))
