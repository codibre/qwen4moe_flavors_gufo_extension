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
| Qwen4-35B-A3B Uncensored AD-IQ4_XS AR<br>Depth (tokens) | Gufo pp (tok/s) | llama.cpp pp (tok/s) | Gain | Gufo tg (tok/s) | llama.cpp tg (tok/s) | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 2355.91 | TODO | TODO | 50.07 | TODO | TODO |
| 4,096 | 2087.24 | TODO | TODO | 48.76 | TODO | TODO |
| 8,192 | 2029.61 | TODO | TODO | 48.63 | TODO | TODO |
| 12,288 | 2028.85 | TODO | TODO | 48.56 | TODO | TODO |
| 16,384 | 1963.84 | TODO | TODO | 48.48 | TODO | TODO |
| 32,768 | 1900.54 | TODO | TODO | 48.32 | TODO | TODO |
| 65,536 | 1803.44 | TODO | TODO | 47.99 | TODO | TODO |
| 131,072 | 1496.22 | TODO | TODO | 46.57 | TODO | TODO |
<!-- /bench -->

## Single user, speculative

One table per quantization: shared pp, separate mixed/repetitive tg and gains.
pp is the highest measured rate per engine and depth across both text types.

<!-- bench:single-drafter -->
| Qwen4-35B-A3B Uncensored AD-IQ4_XS MTP<br>Depth (tokens) | Gufo pp (tok/s) | llama.cpp pp (tok/s) | Gain pp | Gufo tg mixed (tok/s) | llama.cpp tg mixed (tok/s) | Gain mixed | Gufo tg repetitive (tok/s) | llama.cpp tg repetitive (tok/s) | Gain repetitive |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 2377.73 | TODO | TODO | 82.38 | TODO | TODO | 242.67 | TODO | TODO |
| 4,096 | 2016.36 | TODO | TODO | 76.05 | TODO | TODO | 248.22 | TODO | TODO |
| 8,192 | 2025.12 | TODO | TODO | 75.54 | TODO | TODO | 249.26 | TODO | TODO |
| 12,288 | 1945.97 | TODO | TODO | 74.52 | TODO | TODO | 246.33 | TODO | TODO |
| 16,384 | 1873.95 | TODO | TODO | 74.93 | TODO | TODO | 246.16 | TODO | TODO |
| 32,768 | 1861.36 | TODO | TODO | 62.14 | TODO | TODO | 232.99 | TODO | TODO |
| 65,536 | 1653.87 | TODO | TODO | 71.91 | TODO | TODO | 232.61 | TODO | TODO |
| 131,072 | 1385.25 | TODO | TODO | 72.13 | TODO | TODO | 218.67 | TODO | TODO |
<!-- /bench -->

## Multiple users, autoregressive

Same pp2048 prose prompt as single-user d0, tg128, context 4096 per user.
Prefill every session before timed decoding; sum individual request decode rates.

<!-- bench:multi-ar -->
| Qwen4-35B-A3B Uncensored AD-IQ4_XS AR<br>Users | Gufo AR (tok/s) | llama.cpp AR (tok/s) | Gain |
| ---: | ---: | ---: | ---: |
| 1 | TODO | TODO | TODO |
| 2 | TODO | TODO | TODO |
| 4 | TODO | TODO | TODO |
| 6 | TODO | TODO | TODO |
| 8 | TODO | TODO | TODO |
<!-- /bench -->

## Multiple users, speculative

Same pp2048 mixed/repetitive prompts as single-user d0, tg128. C1 directly
cross-checks that row. Prefill every session before timed decoding.
One table and figure per quantization.

<!-- bench:multi-drafter -->
| Qwen4-35B-A3B Uncensored AD-IQ4_XS MTP<br>Users | Gufo mixed (tok/s) | llama.cpp mixed (tok/s) | Gain | Gufo repetitive (tok/s) | llama.cpp repetitive (tok/s) | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | TODO | TODO | TODO | TODO | TODO | TODO |
| 2 | TODO | TODO | TODO | TODO | TODO | TODO |
| 4 | TODO | TODO | TODO | TODO | TODO | TODO |
| 6 | TODO | TODO | TODO | TODO | TODO | TODO |
| 8 | TODO | TODO | TODO | TODO | TODO | TODO |
<!-- /bench -->

## Loading time

C1, capacity 262144 tokens, MTP. Cold model files to HTTP readiness.

<!-- bench:loading -->
| Qwen4-35B-A3B Uncensored AD-IQ4_XS<br>Target | Gufo ready (s) | llama.cpp ready (s) | Gain |
| --- | ---: | ---: | ---: |
| AD-IQ4_XS | 5.95 | TODO | TODO |
<!-- /bench -->

## Memory occupation

Context capacity 133121 tokens; peak device HIP memory for the
pp2048 + tg128 and 16K-prefix pp4096 + tg128 workloads.

<!-- bench:memory -->
| Qwen4-35B-A3B Uncensored AD-IQ4_XS AR<br>Workload | Gufo GiB | llama.cpp GiB | Gain |
| --- | ---: | ---: | ---: |
| pp2048 + tg128 | 27.94 | TODO | TODO |
| 16K prefix, pp4096 + tg128 | 32.25 | TODO | TODO |
<!-- /bench -->