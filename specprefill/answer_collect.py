#!/usr/bin/env python
"""Collect target-model answers for full + compressed prompts (gpt-oss port).

Reference behavior preserved: for each row of the compressed JSONL, query the
OpenAI-compatible endpoint once per prompt variant (full, k0.3, k0.5, ...),
temperature 0, and write answers JSONL for score_quality.py.

gpt-oss notes:
- The server applies the harmony chat template from the tokenizer; we send
  plain role/content messages.
- With --reasoning-parser gpt-oss (mainline SGLang), the final-channel answer
  arrives in message.content and chain-of-thought in message.reasoning_content;
  we score message.content. If a server returns only reasoning_content (parser
  differences on other stacks), we fall back to it rather than scoring "".
- Reasoning consumes output tokens: default MAX_TOKENS raised to 256 so the
  final answer isn't truncated by analysis-channel spend. Optionally set
  REASONING_EFFORT=low to bound it (sent via chat_template_kwargs; harmlessly
  ignored by servers that don't support it).
"""
import argparse
import json
import os
import urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("--inp", default="/tmp/lb_comp.jsonl")
ap.add_argument("--out", default="/tmp/lb_ans.jsonl")
ap.add_argument("--url", default=os.environ.get("TARGET_URL", "http://localhost:30000"))
ap.add_argument("--model", default=os.environ.get("TARGET_MODEL", "openai/gpt-oss-120b"))
ap.add_argument("--max-tokens", type=int, default=int(os.environ.get("MAX_TOKENS", "256")))
A = ap.parse_args()
URL = A.url.rstrip("/") + "/v1/chat/completions"
EFFORT = os.environ.get("REASONING_EFFORT", "").strip()


def ans(text: str) -> str:
    body = {
        "model": A.model,
        "messages": [{"role": "user", "content": text}],
        "max_tokens": A.max_tokens,
        "temperature": 0,
        "stream": False,
    }
    if EFFORT:
        body["chat_template_kwargs"] = {"reasoning_effort": EFFORT}
    req = urllib.request.Request(
        URL, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            msg = json.loads(r.read())["choices"][0]["message"]
        content = (msg.get("content") or "").strip()
        if not content:
            content = (msg.get("reasoning_content") or "").strip()
        return content
    except Exception as e:  # noqa: BLE001 - record the failure inline, keep the batch going
        return f"<ERR {e}>"


rows = [json.loads(l) for l in open(A.inp)]
keys = [k for k in rows[0] if k not in ("id",) and not k.endswith("_meta")]
with open(A.out, "w") as f:
    for r in rows:
        o = {"id": r["id"]}
        for k in keys:
            o[k] = ans(r[k])
        f.write(json.dumps(o, ensure_ascii=False) + "\n")
        f.flush()
        print(r["id"], "done", flush=True)
print("ANSWERS_DONE")
