# specprefill_gptoss — SpecPrefill port for PAG Assignment #18

Port of the rows-63–66 pipeline (specprefill-poc-1, `deepseekv4` branch) from
DeepSeek-V4-Flash/SGLang-GPU to gpt-oss-120B on TPU. Text-compression path
only. Algorithm untouched; only target endpoint/tokenizer/device handling
changed.

Validated in this package:
- `score_quality.py` (unchanged) reproduces rows 65–66 exactly (ROUGE-L
  0.35 @ k0.3, 0.46 @ k0.5) from the reference repo's own answers file.
- `run_gptoss_pag_bench.py` TTFT phase verified end-to-end against a stub
  OpenAI-compatible server (correct one-shot measurement, usage parsing,
  speedup math, reference-shaped summary JSON).
- Everything runs client-side over HTTP; nothing here needs to run on the
  serving host or on ARM.

## Files
- `xf_scorer_gptoss.py` — cross-family scorer (Qwen3-0.6B) → chunk top-k +
  head/tail anchors → re-tokenize with target tokenizer. `--target-tok`
  defaults to `openai/gpt-oss-120b` (o200k_harmony). `--device auto`
  (cuda→mps→cpu).
- `run_gptoss_pag_bench.py` — 3-phase driver (prompts / ttft / quality),
  reference-compatible results JSON, `pag_reference_rows_63_66` embedded for
  side-by-side comparison.
- `batch_compress.py`, `compress_lib.py`, `keep_policy.py` — quality-pipeline
  compression (device-flexible; algorithm unchanged).
- `answer_collect.py` — answers via `/v1/chat/completions`; scores
  `message.content` (harmony final channel), falls back to
  `reasoning_content`; optional `REASONING_EFFORT=low`.
- `score_quality.py` — ROUGE-L comp-vs-full (unchanged from reference).
- `prompts/longbench_L16000.jsonl` — the reference's LongBench-v2 QA prompts.

Client deps: `pip install torch transformers` (scorer only; the driver itself
is stdlib-only).

## The scorer runs SEQUENTIALLY, like the reference
Rows 63–66 ran the scorer while SGLang was stopped, then served for the TTFT
phase. Same here: `--phase prompts` first (server can be down), then
`--phase ttft`. Scorer time is recorded separately and added into
`e2e_compressed_s`, matching the PAG row format
("scorer 0.90 + prefill 2.89").

## Track C — Spark, real gpt-oss-120b (pipeline validation vs true target)
Server (on spark-d3db; note the :spark image tag):
```bash
docker run --gpus all --shm-size 32g -p 30000:30000 \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  --env "HF_TOKEN=..." --ipc=host \
  lmsysorg/sglang:spark \
  python3 -m sglang.launch_server \
    --model-path openai/gpt-oss-120b --host 0.0.0.0 --port 30000 \
    --reasoning-parser gpt-oss --tool-call-parser gpt-oss \
    --disable-radix-cache
```
Client (Mac or any x86 box with torch+transformers):
```bash
python run_gptoss_pag_bench.py --phase all \
  --url http://spark-d3db:30000 --model openai/gpt-oss-120b \
  --keep 0.3 --platform-note "Spark GB10, MXFP4, validation-not-deliverable"
```
Then rerun `--phase quality --quality-keeps 0.5` or pass `--keeps 0.3,0.5`
(quality phase does both by default).

## Track A — TPU + sgl-jax + Qwen3-30B-A3B (assignment engine, stand-in model)
Server (on the TPU VM, Python 3.12):
```bash
uv venv --python 3.12 && source .venv/bin/activate && uv pip install sglang-jax
JAX_COMPILATION_CACHE_DIR=/tmp/jit_cache \
python -u -m sgl_jax.launch_server \
  --model-path Qwen/Qwen3-30B-A3B --trust-remote-code \
  --tp-size=8 --device=tpu --dtype=bfloat16 \
  --mem-fraction-static=0.8 --chunked-prefill-size=2048 \
  --disable-radix-cache --download-dir=/tmp --port 30000
```
Client (override BOTH model and tokenizer to the stand-in):
```bash
python run_gptoss_pag_bench.py --phase all \
  --url http://TPU_VM:30000 --model Qwen/Qwen3-30B-A3B \
  --target-tok Qwen/Qwen3-30B-A3B --keep 0.3 \
  --platform-note "TPU v6e-8, sgl-jax, stand-in MoE for methodology validation"
```
This yields SpecPrefill TTFT ratios ON TPU with the assignment's engine —
label clearly as methodology validation, not the #18 deliverable.

## Track B — TPU + vLLM-TPU + gpt-oss-120b BF16 (assignment model, deviated engine)
Server (separate venv; ~224 GB download — check `df -h` first; start early):
```bash
uv venv vllm_env --python 3.12 && source vllm_env/bin/activate
uv pip install vllm-tpu
vllm serve lmsys/gpt-oss-120b-bf16 --tensor_parallel_size 8 \
  --max-model-len 32768 --no-enable-prefix-caching --port 8000
```
(32768, not 131072: ~224 GiB weights on 256 GB HBM leaves ~30 GB for KV;
32K is all rows 63–64 need. If OOM, drop --max-num-seqs and retry; record
the max context that fits — that IS a finding.)
Client:
```bash
python run_gptoss_pag_bench.py --phase all \
  --url http://TPU_VM:8000 --model lmsys/gpt-oss-120b-bf16 \
  --keep 0.3 --platform-note "TPU v6e-8, vLLM-TPU nightly, BF16; engine deviation from SGLang"
```
If this serves, these are the closest-to-deliverable numbers achievable
today: gpt-oss-120B, TPU, documented deviations (engine, precision).

## Honest-TTFT rules (all tracks)
- Serve with caching OFF: `--disable-radix-cache` (SGLang/sgl-jax) or
  `--no-enable-prefix-caching` (vLLM).
- The driver measures each prompt ONCE (reference behavior); nonce prefixes
  additionally bust any cache. If timings look implausibly fast, check the
  cache flag landed.
- keep=0.3 and keep=0.5 TTFT runs are separate invocations of
  `--phase prompts` + `--phase ttft` with `--keep 0.5`.

## What to bring back for the PAG row
The `results/pag_bench_*.json` files from each track — they embed the
rows-63–66 reference numbers for direct comparison — plus the serving
command used (flags matter for methodology notes) and any OOM/context-fit
findings from Track B.
