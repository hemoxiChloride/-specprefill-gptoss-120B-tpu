#!/usr/bin/env python3
"""
PAG Assignment #18 — gpt-oss SpecPrefill benchmark (port of run_v4_pag_bench.py).

Phases (identical structure to the rows-63..66 reference):
  prompts : scorer builds full + compressed prompts (run with the server DOWN
            or on another host — reference ran scorer and target sequentially)
  ttft    : max_tokens=1 wall-clock prefill for full vs compressed, one shot
            each (no repeats — prefix caching would fake the 2nd call). Serve
            with caching disabled where possible (--disable-radix-cache on
            SGLang / sgl-jax; --no-enable-prefix-caching on vLLM).
  quality : batch_compress -> answer_collect -> score_quality (ROUGE-L
            comp-vs-full) on LongBench-v2 QA.

Works against any OpenAI-compatible server: mainline SGLang on the Spark,
sgl-jax on TPU (stand-in model), or vLLM-TPU with gpt-oss-120b-bf16.

Examples:
  # Spark, real gpt-oss-120b (MXFP4), scorer co-hosted:
  python run_gptoss_pag_bench.py --phase all --url http://spark-d3db:30000 \
      --model openai/gpt-oss-120b --keep 0.3

  # TPU sgl-jax stand-in (Qwen3-30B-A3B): target tokenizer/model overridden:
  python run_gptoss_pag_bench.py --phase all --url http://127.0.0.1:30000 \
      --model Qwen/Qwen3-30B-A3B --target-tok Qwen/Qwen3-30B-A3B

  # TPU vLLM, gpt-oss-120b BF16:
  python run_gptoss_pag_bench.py --phase all --url http://127.0.0.1:8000 \
      --model lmsys/gpt-oss-120b-bf16
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent
CACHE = Path(os.environ.get("PAG_PROMPT_CACHE", "/tmp/pag_prompt_cache"))


def _utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _post_json(url: str, body: dict, timeout: float = 900.0) -> dict:
    req = Request(url, data=json.dumps(body).encode(),
                  headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def prefill_s(url: str, prompt: str, model: str) -> tuple[float, int]:
    """Wall-clock prefill for max_tokens=1 — matches the PAG method notes."""
    body = {"model": model, "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 1, "temperature": 0, "stream": False}
    t0 = time.perf_counter()
    resp = _post_json(f"{url.rstrip('/')}/v1/chat/completions", body)
    dt = time.perf_counter() - t0
    usage = resp.get("usage", {})
    return dt, int(usage.get("prompt_tokens", -1))


def _warmup(url: str, model: str) -> None:
    para = ("Distributed inference systems balance throughput and latency. "
            "The prefill phase dominates time-to-first-token for long prompts. ")
    doc = (para * 40) + "\n\nQuestion: summarize in one sentence."
    prefill_s(url, doc, model)


def run_scorer(args, keep: float, chars: int, nonce: str, out: Path) -> dict:
    cmd = [sys.executable, str(ROOT / "xf_scorer_gptoss.py"),
           "--draft", args.draft, "--target-tok", args.target_tok,
           "--keep", str(keep), "--target-chars", str(chars),
           "--nonce", nonce, "--out", str(out), "--device", args.scorer_device]
    env = os.environ.copy()
    if args.scorer_gpu:
        env["CUDA_VISIBLE_DEVICES"] = args.scorer_gpu
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env, check=True)
    return json.loads(proc.stdout.strip().splitlines()[-1])


def phase_prompts(args, stamp: str) -> list[dict]:
    CACHE.mkdir(parents=True, exist_ok=True)
    rows = []
    lengths = [("L16K", 64000), ("L32K", 128000)]
    if args.lengths:
        wanted = {x.strip().upper() for x in args.lengths.split(",")}
        lengths = [l for l in lengths if l[0] in wanted]
    for label, chars in lengths:
        nonce = f"pag_{stamp}_{label}"
        tmp = CACHE / f"{label}_{nonce}.txt"
        meta = run_scorer(args, args.keep, chars, nonce, tmp)
        row = {"label": label, "nonce": nonce, "target_chars": chars,
               "scorer_s": round(meta["scoring_ms"] / 1000.0, 2),
               "draft_tokens": meta.get("draft_tokens"),
               "full_target_tokens": meta.get("full_target_tokens"),
               "comp_target_tokens": meta.get("comp_target_tokens"),
               "full_path": str(tmp) + ".full", "comp_path": str(tmp)}
        rows.append(row)
        (CACHE / f"{label}_{nonce}.json").write_text(json.dumps(
            {"meta": meta,
             "full": Path(row["full_path"]).read_text(encoding="utf-8"),
             "compressed": tmp.read_text(encoding="utf-8")}, ensure_ascii=False),
            encoding="utf-8")
        print(f"[prompts] {label}: scorer={row['scorer_s']}s "
              f"draft_tok={row['draft_tokens']} "
              f"target_tok full={row['full_target_tokens']} comp={row['comp_target_tokens']}",
              flush=True)
    (CACHE / "manifest.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return rows


def phase_ttft(args, stamp: str) -> list[dict]:
    manifest = json.loads((CACHE / "manifest.json").read_text(encoding="utf-8"))
    _warmup(args.url, args.model)
    results = []
    for row in manifest:
        data = json.loads((CACHE / f"{row['label']}_{row['nonce']}.json").read_text(encoding="utf-8"))
        # One shot per prompt — no repeats (prefix/radix cache would fake it)
        full_s, full_tok = prefill_s(args.url, data["full"], args.model)
        comp_s, comp_tok = prefill_s(args.url, data["compressed"], args.model)
        scorer_s = row["scorer_s"]
        e2e = scorer_s + comp_s
        results.append({
            "label": row["label"], "keep": args.keep,
            "full_prefill_s": round(full_s, 2), "full_prompt_tokens": full_tok,
            "scorer_s": scorer_s,
            "compressed_prefill_s": round(comp_s, 2), "compressed_prompt_tokens": comp_tok,
            "e2e_compressed_s": round(e2e, 2),
            "speedup_vs_full": round(full_s / e2e, 2) if e2e else 0,
            "improvement_pct": round((1 - e2e / full_s) * 100, 1) if full_s else None,
        })
        print(json.dumps(results[-1], indent=2), flush=True)
    return results


def phase_quality(args, out_dir: Path) -> dict | None:
    inp = Path(args.quality_prompts)
    if not inp.exists():
        print(f"[quality] prompts file not found: {inp} — skipping", flush=True)
        return None
    comp_path = out_dir / "lb_comp.jsonl"
    ans_path = out_dir / "lb_ans.jsonl"
    env = os.environ.copy()
    if args.scorer_gpu:
        env["CUDA_VISIBLE_DEVICES"] = args.scorer_gpu
    subprocess.run([sys.executable, str(ROOT / "batch_compress.py"),
                    "--draft", args.draft, "--inp", str(inp), "--out", str(comp_path),
                    "--n", str(args.quality_n), "--keeps", args.quality_keeps,
                    "--device", args.scorer_device],
                   check=True, env=env)
    subprocess.run([sys.executable, str(ROOT / "answer_collect.py"),
                    "--inp", str(comp_path), "--out", str(ans_path),
                    "--url", args.url, "--model", args.model],
                   check=True)
    proc = subprocess.run([sys.executable, str(ROOT / "score_quality.py"), str(ans_path)],
                          capture_output=True, text=True, check=True)
    print(proc.stdout, flush=True)
    means_line = [ln for ln in proc.stdout.splitlines() if ln.startswith("MEAN ROUGE-L")]
    means = json.loads(means_line[0].split(":", 1)[1].strip().replace("'", '"')) if means_line else {}
    return {"means_rouge_l": means, "answers": str(ans_path)}


def main() -> None:
    ap = argparse.ArgumentParser(description="PAG #18 gpt-oss SpecPrefill benchmark")
    ap.add_argument("--phase", choices=["prompts", "ttft", "quality", "all"], default="all")
    ap.add_argument("--url", default=os.environ.get("TARGET_URL", "http://127.0.0.1:30000"))
    ap.add_argument("--model", default=os.environ.get("TARGET_MODEL", "openai/gpt-oss-120b"))
    ap.add_argument("--target-tok", default=None,
                    help="Tokenizer for re-tokenization; defaults to --model")
    ap.add_argument("--draft", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--scorer-device", default="auto")
    ap.add_argument("--scorer-gpu", default="", help="CUDA_VISIBLE_DEVICES for scorer, if CUDA")
    ap.add_argument("--keep", type=float, default=0.3)
    ap.add_argument("--lengths", default="", help="e.g. L16K or L16K,L32K (default both)")
    ap.add_argument("--output", default="results")
    ap.add_argument("--quality-prompts", default=str(ROOT / "prompts" / "longbench_L16000.jsonl"))
    ap.add_argument("--quality-keeps", default="0.3,0.5")
    ap.add_argument("--quality-n", type=int, default=20)
    ap.add_argument("--platform-note", default="", help="free text recorded in the summary")
    args = ap.parse_args()
    if not args.target_tok:
        args.target_tok = args.model

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = _utc_stamp()

    ttft_results: list[dict] = []
    quality = None
    if args.phase in ("prompts", "all"):
        phase_prompts(args, stamp)
    if args.phase in ("ttft", "all"):
        ttft_results = phase_ttft(args, stamp)
    if args.phase in ("quality", "all"):
        quality = phase_quality(args, out_dir)

    summary = {
        "timestamp": stamp,
        "assignment": "#18 gpt-oss-120B SpecPrefill on TPU (BF16 deviation approved)",
        "model": args.model,
        "endpoint": args.url,
        "scorer": args.draft,
        "keep": args.keep,
        "platform_note": args.platform_note,
        "ttft": ttft_results,
        "quality": quality,
        "pag_reference_rows_63_66": {
            "L16K_full_s": 10.46, "L16K_e2e_comp_s": 3.79,
            "L32K_full_s": 21.54, "L32K_e2e_comp_s": 8.07,
            "rouge_l_k0.3": 0.35, "rouge_l_k0.5": 0.46,
        },
    }
    out_path = out_dir / f"pag_bench_{stamp}.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nWrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
