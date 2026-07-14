# build_plan.md (v4, 2026-07-14)

Assignment #18 — SpecPrefill (rows 63–66 methodology) on **gpt-oss-120B
(BF16)**, TPU v6e-8, **vLLM-TPU** (engine deviation from original SGLang
spec, decided 2026-07-14 — see CLAUDE.md for rationale). This replaces the
old sgl-jax build plan entirely; no milestone here builds an inference
engine, we're serving and benchmarking against one that already works.

Approved/decided deviations from original spec:
1. **BF16 instead of FP8** (v6e has no native FP8 compute) — approved.
2. **vLLM-TPU instead of SGLang** (sgl-jax has no gpt-oss support; building
   it was scoped as a 2-4 week effort and abandoned for speed) — decided by
   owner, needs explicit team sign-off in the final report.

Nothing else changes: Qwen3-0.6B scorer, logit-surprise chunk top-k +
anchors, re-tokenization, keep 0.3/0.5, L=16K/32K, max_tokens=1 TTFT +
ROUGE-L on LongBench-v2 QA.

---

## Phase 1 — Environment (DONE as of 2026-07-14)

- [x] TPU health confirmed: 8 chips visible to JAX via vllm-tpu
- [x] Disk blocker resolved: `/mnt/extra` 1TB disk (host-attached by IT, not
      via the broken `gcloud tpu-vm attach-disk` API — see CLAUDE.md)
- [x] vllm-tpu installed (`uv venv` + `uv pip install vllm-tpu`, caches
      pointed at `/mnt/extra`)
- [x] `lmsys/gpt-oss-120b-bf16` downloaded and verified (~111GB, 36/36
      shards, all config/tokenizer files present — see CLAUDE.md for the
      download method that actually worked, plain curl with retries)

## Phase 2 — Serve the model (CURRENT STEP)

- [ ] Launch vLLM pointed at the LOCAL checkpoint path (not a re-download):
      `vllm serve /mnt/extra/models/gpt-oss-120b-bf16 --tensor-parallel-size 8
      --max-model-len 32768 --no-enable-prefix-caching --port 8000`
      (or however vllm-tpu wants a local path specified — check `vllm serve
      --help` if `--model` vs positional path differs from expectation)
- [ ] Confirm server actually starts (past model loading, past JAX
      compilation — can take several minutes for a 120B MoE, be patient
      before assuming it's stuck)
- [ ] Smoke-test `/v1/chat/completions` with a trivial curl request —
      confirm it returns a real completion, not an error
- [ ] Check response format: does `message.content` contain the final
      answer directly, or is there harmony channel markup / does content
      come back empty with text in `reasoning_content`? This determines
      whether `answer_collect.py` needs a harmony-extraction patch before
      Phase 4.
- [ ] Note actual startup time and any flags that mattered (context length
      that worked, any OOM at 32768 requiring adjustment) — write findings
      into CLAUDE.md's "Still open" section once resolved

**Exit:** server answers real chat completions reliably.

## Phase 3 — Results repository (parallel with Phase 2, or right after)

- [ ] Create a git repo for the team to see results in (see setup commands
      below — either on the TPU VM and pushed to GitHub/GitLab, or cloned
      locally and results copied over)
- [ ] Structure: `specprefill/` (the ported client, already built),
      `results/` (benchmark JSON output), `docs/` (copies of CLAUDE.md,
      build_plan.md so the repo is self-explanatory to teammates), `README.md`
      (what this is, how to reproduce, current status)
- [ ] Push after Phase 4's first real numbers land, not before (no point
      pushing an empty results folder)

## Phase 4 — Benchmark (the actual #18 numbers)

Use `specprefill_gptoss.zip`'s `run_gptoss_pag_bench.py` as-is:
- [ ] If Phase 2 found a harmony-extraction gap, patch answer_collect.py
      first (only affects the quality phase, not TTFT)
- [ ] `--phase prompts` then `--phase ttft` at keep=0.3: L16K + L32K,
      max_tokens=1, ONE shot per prompt (no repeats — cache would fake it;
      confirm `--no-enable-prefix-caching` actually landed on the server)
- [ ] Repeat TTFT at keep=0.5 if wanted (reference reported 0.3 for TTFT
      rows; 0.5 is the quality-focused keep rate)
- [ ] `--phase quality` at keeps 0.3,0.5 on longbench_L16000.jsonl (n=20)
- [ ] Sanity-check: scorer_s and prefill_s reported separately; speedup =
      full_s / (scorer_s + comp_prefill_s), matching rows-63–66 format
- [ ] Archive results JSONs into the repo's `results/` folder

**Exit:** TTFT rows (L16K, L32K @ keep 0.3) + ROUGE-L rows (0.3, 0.5) exist,
committed to the results repo.

## Phase 5 — Report

- [ ] Fill assignment #18 PAG row
- [ ] Methodology notes, BOTH deviations documented explicitly:
      (1) BF16 not FP8 — hardware limitation, approved, doesn't affect ratio
      (2) vLLM-TPU not SGLang — sgl-jax lacks gpt-oss support, building it
      was scoped at 2-4 weeks, team chose speed; note this is a genuine
      engine difference (different serving stack, different kernel
      implementations) so absolute numbers aren't directly comparable to
      rows 63-66's SGLang-on-GPU numbers the way a same-engine comparison
      would be — the SPEEDUP RATIO is still the meaningful cross-hardware
      comparison point.
- [ ] Note the checkpoint precision correction (lmsys/gpt-oss-120b-bf16 is
      ~111GB, mixed BF16/F8_E5M2, not pure 240GB BF16 as initially assumed)
- [ ] Update CLAUDE.md with final numbers and anything the MI300X/Trainium
      sibling owners should know

---

## Risk register (v4)
1. **vLLM-TPU gpt-oss support quality** — confirmed to exist (PR #861) but
   research flagged it as nightly/in-progress rather than fully validated
   stable-release. Watch for correctness issues, not just startup success.
2. **Harmony channel handling** — unknown until Phase 2's smoke test; may
   need a small client-side patch, not a blocker, just don't skip checking.
3. **Context length ceiling** — should be much better than feared given the
   real ~111GB footprint, but hasn't been empirically measured yet at TP=8.
4. **Engine-comparability caveat** — vLLM and SGLang have different kernels/
   schedulers; absolute TTFT numbers reflect engine choice as well as
   hardware and algorithm. State this plainly in the report so nobody reads
   more into a raw number than it supports.
