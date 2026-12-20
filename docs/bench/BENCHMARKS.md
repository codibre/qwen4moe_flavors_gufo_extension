# Qwen4-35B-A3B flavors benchmarks

Strix Halo — AMD Ryzen AI Max+ 395 with Radeon 8060S (gfx1151), 121.5 GiB
unified LPDDR5X, ROCm 10.1.0. Model: AtomicChat Qwen4-35B-A3B-Uncensored
AD-IQ4_XS (IQ4_XS imatrix, single file) served through the
qwen4moe_flavors extension with the official unsloth MTP sidecar (Q8_0)
as drafter. Gufo main@09ab80f1 (Extension API 0.3.88 — the revision this
release's verification cites); extension qwen4moe_flavors
0.3.0@ad99fee. Greedy decoding, seed 1. Positive gain favors Gufo.
**TODO** means unmeasured.

The machine-readable record is `benchmarks.json` (gufo-benchmarks/2) with
its driver config in `artifacts/bench.json`; the handwritten history and
witness records stay in `../BENCHMARKS.md`.

## Single user, autoregressive

pp2048 / tg128; depth is the cached prefix in tokens.

<!-- bench:single-ar -->
<!-- /bench -->

## Single user, speculative

One table per quantization: shared pp, separate mixed/repetitive tg and gains.
pp is the highest measured rate per engine and depth across both text types.

<!-- bench:single-drafter -->
<!-- /bench -->

## Multiple users, autoregressive

Same pp2048 prose prompt as single-user d0, tg128, context 4096 per user.
Prefill every session before timed decoding; sum individual request decode rates.

<!-- bench:multi-ar -->
<!-- /bench -->

## Multiple users, speculative

Same pp2048 mixed/repetitive prompts as single-user d0, tg128. C1 directly
cross-checks that row. Prefill every session before timed decoding.
One table and figure per quantization.

<!-- bench:multi-drafter -->
<!-- /bench -->

## Loading time

C1, capacity 262144 tokens, MTP. Cold model files to HTTP readiness.

<!-- bench:loading -->
<!-- /bench -->

## Memory occupation

Context capacity 133121 tokens; peak device HIP memory for the
pp2048 + tg128 and 16K-prefix pp4096 + tg128 workloads.

<!-- bench:memory -->
<!-- /bench -->