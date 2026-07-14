# CLAUDE.md

Persistent context for Claude working on this project. Read this in full before
writing any code or making any plan changes. Last major revision: 2026-07-14
(v4 — pivoted from sgl-jax build to vLLM-TPU; supersedes v3 and all earlier
patch files. The sgl_jax_gptoss_port_plan.md file is now OBSOLETE — delete it
from project knowledge or ignore it entirely; nothing in it applies anymore.)

## Assignment identity

- **Assignment #18** (PAG tracker, "Repeat PAG efforts" section, row 19)
- **Owner:** Hemakshi Chitte
- **Algorithm:** Speculative Prefill (rows 63–66 methodology)
- **Model:** gpt-oss-120B — **BF16** (deviation #1, approved 2026-07-11: TPU
  v6e has no native FP8 compute — native FP8 is v7/Ironwood, per Google's own
  docs. Does not affect the SpecPrefill speedup ratio: baseline and optimized
  run at identical precision; the measured effect is token-count reduction,
  not arithmetic speed.)
- **Platform:** Google Cloud TPU v6e-8 (Trillium), project `main-entropy-
  495701-p6` (display name "runara-development" — use the ID, not the name,
  for gcloud commands), `gcp-dev-tpu-v6e-1-asia-northeast1-b`, zone
  `asia-northeast1-b`, software `v2-alpha-tpuv6e`
- **Inference engine:** **vLLM-TPU** (`tpu-inference` backend) — **deviation
  #2, decided 2026-07-14.** Originally SGLang; sgl-jax (SGLang's TPU engine)
  does not support gpt-oss (confirmed: no gpt_oss.py, open roadmap issue #407,
  no linked PR). Building it ourselves was scoped (see "Superseded strategy"
  below) but the owner decided speed matters more than staying on SGLang —
  vLLM-TPU already has a merged JAX gpt-oss implementation (PR #861). This
  needs team sign-off as a documented methodology deviation from rows 63–66,
  which used SGLang.
- **Reference PAG rows:** 63–66 (DeepSeek-V4-Flash-FP8, Nvidia, SGLang)

Siblings (same methodology, different hardware, NOT our scope): #16 Nvidia
GPUs, #17 MI300X, #19 Trainium.

## ⚙ CURRENT STRATEGY (v4, 2026-07-14)

**Serve gpt-oss-120B-BF16 on vLLM-TPU on our v6e-8, then run the existing
SpecPrefill client pipeline against it.** No engine-building required — this
is now a serve-and-benchmark task, not a porting project. See "Current
status" below for exactly where execution stands.

### Superseded strategy (do not act on this — kept only for context)
Between 2026-07-11 and 2026-07-14 the plan was to build gpt-oss support
directly into sgl-jax (upstreamable, issue #407), with milestones M0–M6
(scoping, skeleton, correctness-vs-Spark-oracle, scale to 120B, benchmark,
upstream PR). This was abandoned for speed — vLLM-TPU already has the model
support we would have had to build. The file `sgl_jax_gptoss_port_plan.md`
describes that abandoned effort in engineering detail; it is OBSOLETE,
remove it from project knowledge. `build_plan.md` (this project's other file)
has been rewritten for the vLLM path — the old milestone-based sgl-jax
version is gone.

## What rows 63–66 measured (ground truth — unchanged)

| Row | Keep | Metric | Baseline | Optimized |
|---|---|---|---|---|
| 63 | 0.3 | TTFT prefill @ L=16K, max_tokens=1, diverse+nonce | 10.46 s (14410 tok) | 3.79 s (4572 tok; scorer 0.90 + prefill 2.89) |
| 64 | 0.3 | TTFT prefill @ L=32K | 21.54 s (28762 tok) | 8.07 s (9120 tok; scorer 1.78 + prefill 6.29) |
| 65 | 0.3 | ROUGE-L comp-vs-full, LongBench-v2 QA L16K | 1.00 | 0.35 |
| 66 | 0.5 | ROUGE-L comp-vs-full, LongBench-v2 QA L16K | 1.00 | 0.46 |

Method: cross-family SpecPrefill — Qwen3-0.6B scorer (HF Transformers, SDPA)
→ logit-surprise chunk top-k (chunk=8) + head/tail anchors (10%/5%) →
re-tokenize selected text spans with the target's tokenizer → serve via
standard /v1/chat/completions. Text-compression path ONLY.

## Client-side SpecPrefill port: DONE, unaffected by the engine switch

`specprefill_gptoss.zip` contains: `xf_scorer_gptoss.py` (device-flexible,
--target-tok defaults openai/gpt-oss-120b), `run_gptoss_pag_bench.py`
(3-phase driver — prompts/ttft/quality — works against ANY OpenAI-compatible
endpoint, so the vLLM switch requires zero client code changes, just point
--url/--model at the vLLM server), `batch_compress.py` / `compress_lib.py` /
`keep_policy.py` / `answer_collect.py` / `score_quality.py`, plus
`prompts/longbench_L16000.jsonl`. Validated: score_quality reproduces rows
65–66 exactly (0.35/0.46) from reference data; TTFT phase verified against a
stub server. First live run against real gpt-oss-120b still pending —
happens once the vLLM server is up (next step after this doc update).

Known gap, still applies: harmony final-channel extraction in
answer_collect.py may be needed depending on what vLLM-TPU returns in
message.content vs reasoning_content — check on first real run.

## gpt-oss-120b architecture facts (VERIFIED against official config.json)

36 layers; hidden 2880; intermediate 2880; 128 experts, top-4, expert biases,
clamped-SwiGLU activation; GQA 64 Q heads / 8 KV heads, head_dim 64;
alternating sliding-window(128)/full attention; learned attention sinks per
layer; rope_theta 150000, YaRN ×32, max_pos 131072; vocab 201088
(o200k_harmony). Native checkpoint: MXFP4 experts, 60.8 GiB, 116.83B total /
5.13B active params.

**Checkpoint actually in use: `lmsys/gpt-oss-120b-bf16`.** IMPORTANT
correction to earlier assumptions: this is NOT a pure-BF16 223GB checkpoint —
its own `model.safetensors.index.json` metadata states `total_size:
118996527744` bytes ≈ **110.8 GiB actual on-disk size**, confirmed by our own
download (111GB, 36 shards, matches exactly). HF lists its tensor types as
BF16 **and F8_E5M2** — some tensors (likely large MoE expert weights) are
stored at 8-bit, not 16-bit, which is why the footprint is roughly half of
the naive 240GB estimate. This is GOOD NEWS for the TPU memory-fit question
(previously worried this would be tight) — ~111GB weights vs 256GB v6e-8 HBM
leaves much more KV-cache headroom than previously feared. Re-verify actual
per-token KV cost and max context empirically once serving (should easily
support 32K, likely much more).

## Environment facts — UPDATED 2026-07-14, several corrections to earlier notes

- **TPU v6e-8:** 8 × 32 GB HBM = 256 GB, confirmed working (`jax.devices()`
  showed 8 TpuDevice via vllm-tpu's own startup log: "TPU info: ... v6e-8 |
  num_chips=8"). BF16(+F8_E5M2) 120b weights ≈ 111 GiB actual — plenty of KV
  headroom, better than the old ~224GB estimate assumed.
- **Disk layout — CHANGED from earlier plan.** The boot disk (`/dev/root`,
  ~97GB) is used by the whole team and stays near-full (currently ~95GB
  used, ~2.7GB free) — DO NOT plan to use it for models/downloads/caches.
  **`gcloud ... tpu-vm attach-disk` DOES NOT WORK on this TPU generation**
  (confirmed: both `pd-balanced` and `pd-ssd` attach attempts failed with
  gRPC code 13 "internal error"; `gcloud compute instances attach-disk` also
  fails, "instance not found" — v6e's node architecture doesn't expose
  standard GCE instance semantics the way newer TPU7x/Ironwood VMs do).
  **Working solution:** ask the team's IT owner (James) to attach a disk at
  the host/infra level — he added a 1TB disk pre-mounted at **`/mnt/extra`**
  (`/dev/nvme0n2`, ext4, writable by `hemakshi`). All project work now lives
  under **`/mnt/extra/asgn18/`**, symlinked to `~/asgn18` for convenience.
  Structure: `models/` (checkpoints), `results/` (benchmark output + logs),
  `specprefill/` (client pipeline). Set `HF_HOME=/mnt/extra/hf_cache` and
  `UV_CACHE_DIR=/mnt/extra/uv_cache` in any new shell (add to `~/.bashrc`)
  BEFORE installing packages or downloading anything — the boot disk cannot
  absorb them.
- **`gctpu` modprobe error: confirmed red herring**, not investigated further
  since it never actually blocked anything real (v6e uses userspace libtpu +
  /dev/vfio, no such kernel module exists on this generation).
- **Downloading HF models: use plain `curl`, NOT the `hf`/`huggingface-cli`
  downloader or vLLM's built-in auto-download.** Both hung indefinitely on
  this VM for large multi-file repos (root cause unclear — possibly the xet
  storage backend). Plain `curl -sL <resolve-url> -o file` works but hits
  **intermittent, non-fatal `SignatureError: invalid key pair id` failures**
  on individual files (looks like sporadic bad luck against HF's CDN edge/
  signing infrastructure — roughly 1 in 3-4 files needs 2-8 retries; some
  succeed first try). **Do NOT add an Authorization header for public
  repos** — doing so caused the SAME signature error on every single file,
  100% failure rate (confirmed by direct A/B test); dropping the header let
  ~30% succeed immediately and the rest via retry. Working pattern: loop
  over the repo's file list from `/api/models/<repo>`, curl each file with
  no auth header, check actual downloaded byte size (not curl's exit code —
  failed responses return HTTP 200 with a small JSON error body baked into
  the file), retry with backoff up to ~8x if the file is suspiciously small
  or contains "SignatureError"/"Auth failed" text. This worked reliably for
  all 36 shards of gpt-oss-120b-bf16 (~111GB) over about 2 hours.
- **vLLM-TPU install:** `uv venv --python 3.12`, `uv pip install vllm-tpu`
  (installs jax/jaxlib/libtpu/tpu-inference transitively; confirmed working
  version tpu-inference==0.24.0, vllm-tpu==0.24.0 as of 2026-07-14). REMEMBER
  `UV_CACHE_DIR` on `/mnt/extra` before installing — torch alone is several
  GB and will fail mid-extract on the boot disk.
- **`/tmp/tpu_logs` permission errors:** harmless if seen — likely another
  user's leftover directory with restrictive ownership; vLLM keeps working
  past the logging failures. Not worth fixing unless it recurs and actually
  blocks something (fix would be `TPU_LOG_DIR` env var to a writable path).
- **Stale TPU lock:** if you see `jax.errors.JaxRuntimeError: ABORTED: The
  TPU is already in use...`, check for zombie/leftover processes first
  (`ps aux | grep -i "EngineCore\|APIServer\|vllm"`, kill any found — note
  killing the EngineCore PID alone may leave a zombie; kill the parent
  `vllm serve` / APIServer PID too), THEN `sudo rm -f /tmp/libtpu_lockfile`
  if still stuck after processes are confirmed dead.
- **Other machines (tailscale):** an **H100 SXM (vast.ai, ~$2.38/hr)** is
  available and already running an SGLang image — good as a GPU-side oracle
  or for pipeline validation with the REAL gpt-oss-120b (MXFP4, single card,
  day-0 mainline SGLang support), NOT needed for the TPU deliverable itself.
  **STOP IT WHEN NOT ACTIVELY USING IT** — cost adds up fast.
  `spark-d3db` DGX Spark GB10, 128GB unified, ARM, online — same oracle role,
  cheaper, but ARM means our x86 client scripts don't run ON it (fine, they
  don't need to — only the server needs to be on ARM, drive it over HTTP).
  `gcp-dev-h100-1-asia-east1-c` (a DIFFERENT, GCP-hosted H100) offline 24+
  days — not the same machine as the vast.ai H100 above, don't confuse them.

## Checkpoints available (clarify provenance before using)

- **`lmsys/gpt-oss-120b-bf16`** — IN USE, fully downloaded to
  `/mnt/extra/models/gpt-oss-120b-bf16`, ~111GB, verified against the
  checkpoint's own index metadata. This is what we're serving.
- **`daeunj/gpt-oss-120b-modelopt-nvfp4`** (teammate's repo) — NVFP4/W4A16,
  built for RTX PRO 6000 / SM120 (Blackwell) + TensorRT-LLM. **Not usable on
  TPU v6e** (needs Blackwell FP4 tensor cores). Relevant only if the team
  later does GPU-side quantization work (assignment #16 territory, not #18)
  — e.g. on the Spark or a Blackwell card. Base: `twhitworth/gpt-oss-120b-
  fp16` → finetuned `twhitworth/gpt-oss-120b-fp16` → this NVFP4 quant.
- **`hchitte/gpt-oss-120b-mxfp4-fused` & `-fused`** — still not directly
  inspected; owner's own repos, check size/config.json when convenient, but
  no longer blocking anything since lmsys's checkpoint is already in hand
  and working.

## Current status (as of 2026-07-14, this session)

1. ✅ TPU health confirmed, vllm-tpu installed and detecting all 8 chips
2. ✅ `/mnt/extra` 1TB disk in place (via James, host-level attach — the
   gcloud attach-disk API path is a dead end on this TPU generation)
3. ✅ `lmsys/gpt-oss-120b-bf16` fully downloaded and verified (~111GB, 36/36
   shards + all config/tokenizer files present)
4. ⏳ **NEXT STEP:** launch `vllm serve lmsys/gpt-oss-120b-bf16
   --tensor-parallel-size 8 --max-model-len 32768 --no-enable-prefix-caching
   --port 8000` pointed at the LOCAL downloaded path (not re-downloading),
   confirm it actually serves `/v1/chat/completions`, then point
   `run_gptoss_pag_bench.py` at it for real numbers.
5. Not yet done: results repo / git setup for sharing outputs with the team
   (in progress this session).

## Reference materials in this project

1. `specprefill-poc-1-deepseekv4/` (zip) — THE source of rows 63–66. Already
   ported (see above).
2. `specprefill-poc-1-main/` (zip) — earlier version, scaffold reference
   only, wrong algorithm for rows 63–66.
3. `blockwise-gptq-main/` (zip) + guide PDF — CUDA-only GPTQ pipeline. Out of
   scope (BF16 decision means nothing to quantize for THIS assignment); kept
   for reference only re: the daeunj NVFP4 checkpoint above, if that thread
   ever gets picked up.

## Still open / to verify

1. Does vLLM-TPU's `/v1/chat/completions` return harmony final-channel
   content directly in `message.content`, or does it need the same
   final-channel extraction mainline SGLang needs via
   `--reasoning-parser gpt-oss`? Check on first real request.
2. Actual max context / KV headroom at TP=8 with the real ~111GB footprint
   (should be much roomier than previously feared — measure, don't assume).
3. Results repo: not yet created — see build_plan.md for the setup plan.
4. `hchitte/gpt-oss-120b-mxfp4-fused` & `-fused` contents — no longer
   blocking, low priority.

## Working conventions

- Results JSON stays in the reference repo's shape (the ported driver does
  this) so numbers slot into the PAG sheet like rows 63–66 did.
- Every deviation from the rows-63–66 method gets written down when it
  happens. Current approved/in-flight list: (1) BF16 instead of FP8 —
  approved; (2) vLLM-TPU instead of SGLang — decided by owner 2026-07-14,
  needs explicit team sign-off/documentation in the final report.
- New open questions go in this file, not silently resolved by assumption.
- This file (CLAUDE.md) and build_plan.md are the only plan documents now —
  `sgl_jax_gptoss_port_plan.md` is obsolete, remove from project knowledge.
