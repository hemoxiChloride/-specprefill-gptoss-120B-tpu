# Assignment #18 — SpecPrefill on gpt-oss-120B, TPU v6e-8

Speculative Prefill benchmark (rows 63–66 methodology) reproduced for
gpt-oss-120B on Google Cloud TPU v6e-8.

## Status
Checkpoint downloaded and verified (~111GB, lmsys/gpt-oss-120b-bf16).
vLLM-TPU installed. Server launch + first benchmark run: in progress.
See `docs/CLAUDE.md` for full context and `docs/build_plan.md` for the
phased plan and current step.

## Deviations from the original spec (both need team sign-off — see docs/CLAUDE.md)
1. **BF16 instead of FP8** — TPU v6e has no native FP8 compute.
2. **vLLM-TPU instead of SGLang** — SGLang's TPU engine (sgl-jax) doesn't
   support gpt-oss; building that support was scoped and abandoned for
   time. vLLM-TPU has working gpt-oss support already.

## Structure
- `specprefill/` — the ported client pipeline (scorer, compression,
  benchmark driver, quality scoring). Works against any OpenAI-compatible
  endpoint.
- `results/` — benchmark output JSONs (populated once real runs happen).
- `docs/` — full project context and plan.

## Reproducing
See `specprefill/README.md` for exact serve + run commands once the vLLM
server is up.
