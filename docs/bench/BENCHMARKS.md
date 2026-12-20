# Qwen4-35B-A3B flavors benchmarks

Strix Halo — AMD Ryzen AI Max+ 395 with Radeon 8060S (gfx1151), 121.5 GiB
unified LPDDR5X, ROCm 10.1.0. Four served rungs of the qwen4moe_flavors
extension, each with the official unsloth MTP sidecar (Q8_0) as drafter:
AtomicChat Uncensored AD-IQ4_XS, SC117 abliterated-UD UD-IQ4_XS, and
ISTA-DASLab GSQ-RCO IQ3_S / IQ3_XXS. Gufo main@09ab80f1 (Extension API
0.3.88 — the revision this release's verification cites); extension
qwen4moe_flavors 0.3.0@ad99fee. Greedy decoding, seed 1. Positive gain
favors Gufo. **TODO** means unmeasured.

The machine-readable record is `benchmarks.json` (gufo-benchmarks/2) with
its driver config in `artifacts/bench.json`; the handwritten history and
witness records stay in `../BENCHMARKS.md`.


## Single user, autoregressive

pp2048 / tg128; depth is the cached prefix in tokens.


### AtomicChat Uncensored AD-IQ4_XS

<!-- bench:single-ar-ad-iq4-xs -->
| Qwen4-35B-A3B flavors AD-IQ4_XS AR<br>Depth (tokens) | Gufo pp (tok/s) | llama.cpp pp (tok/s) | Gain | Gufo tg (tok/s) | llama.cpp tg (tok/s) | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 2504.70 | TODO | TODO | 50.24 | TODO | TODO |
| 4,096 | 2090.73 | TODO | TODO | 48.71 | TODO | TODO |
| 8,192 | 2041.33 | TODO | TODO | 48.63 | TODO | TODO |
| 12,288 | 2025.13 | TODO | TODO | 48.59 | TODO | TODO |
| 16,384 | 1938.26 | TODO | TODO | 48.60 | TODO | TODO |
| 32,768 | 1941.12 | TODO | TODO | 48.39 | TODO | TODO |
| 65,536 | 1812.45 | TODO | TODO | 48.01 | TODO | TODO |
| 131,072 | 1593.98 | TODO | TODO | 46.95 | TODO | TODO |
<!-- /bench -->


### SC117 abliterated-UD UD-IQ4_XS

<!-- bench:single-ar-ud-iq4-xs -->
| Qwen4-35B-A3B flavors SC117 UD-IQ4_XS AR<br>Depth (tokens) | Gufo pp (tok/s) | llama.cpp pp (tok/s) | Gain | Gufo tg (tok/s) | llama.cpp tg (tok/s) | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 2084.60 | TODO | TODO | 46.15 | TODO | TODO |
| 4,096 | 1846.37 | TODO | TODO | 45.94 | TODO | TODO |
| 8,192 | 1723.69 | TODO | TODO | 45.25 | TODO | TODO |
| 12,288 | 1684.17 | TODO | TODO | 45.31 | TODO | TODO |
| 16,384 | 1622.33 | TODO | TODO | 45.29 | TODO | TODO |
| 32,768 | 1667.14 | TODO | TODO | 45.20 | TODO | TODO |
| 65,536 | 1500.75 | TODO | TODO | 44.99 | TODO | TODO |
| 131,072 | 1391.95 | TODO | TODO | 44.49 | TODO | TODO |
<!-- /bench -->


### ISTA-DASLab GSQ-RCO IQ3_S

<!-- bench:single-ar-iq3-s -->
| Qwen4-35B-A3B flavors ISTA IQ3_S AR<br>Depth (tokens) | Gufo pp (tok/s) | llama.cpp pp (tok/s) | Gain | Gufo tg (tok/s) | llama.cpp tg (tok/s) | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1737.54 | TODO | TODO | 39.95 | TODO | TODO |
| 4,096 | 1579.03 | TODO | TODO | 39.89 | TODO | TODO |
| 8,192 | 1544.93 | TODO | TODO | 39.92 | TODO | TODO |
| 12,288 | 1526.92 | TODO | TODO | 39.84 | TODO | TODO |
| 16,384 | 1520.04 | TODO | TODO | 39.63 | TODO | TODO |
| 32,768 | 1507.65 | TODO | TODO | 39.72 | TODO | TODO |
| 65,536 | 1382.65 | TODO | TODO | 39.53 | TODO | TODO |
| 131,072 | 1250.58 | TODO | TODO | 39.11 | TODO | TODO |
<!-- /bench -->


### ISTA-DASLab GSQ-RCO IQ3_XXS

<!-- bench:single-ar-iq3-xxs -->
| Qwen4-35B-A3B flavors ISTA IQ3_XXS AR<br>Depth (tokens) | Gufo pp (tok/s) | llama.cpp pp (tok/s) | Gain | Gufo tg (tok/s) | llama.cpp tg (tok/s) | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1658.00 | TODO | TODO | 38.92 | TODO | TODO |
| 4,096 | 1517.89 | TODO | TODO | 38.86 | TODO | TODO |
| 8,192 | 1485.71 | TODO | TODO | 38.81 | TODO | TODO |
| 12,288 | 1418.23 | TODO | TODO | 38.72 | TODO | TODO |
| 16,384 | 1419.89 | TODO | TODO | 38.81 | TODO | TODO |
| 32,768 | 1439.19 | TODO | TODO | 38.69 | TODO | TODO |
| 65,536 | 1316.27 | TODO | TODO | 38.47 | TODO | TODO |
| 131,072 | 1223.11 | TODO | TODO | 38.13 | TODO | TODO |
<!-- /bench -->


## Single user, MTP

The same turns with the MTP sidecar drafter serving; mixed and repetitive workloads.


### AtomicChat Uncensored AD-IQ4_XS

<!-- bench:single-drafter-ad-iq4-xs -->
| Qwen4-35B-A3B flavors AD-IQ4_XS MTP<br>Depth (tokens) | Gufo pp (tok/s) | llama.cpp pp (tok/s) | Gain pp | Gufo tg mixed (tok/s) | llama.cpp tg mixed (tok/s) | Gain mixed | Gufo tg repetitive (tok/s) | llama.cpp tg repetitive (tok/s) | Gain repetitive |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 2356.56 | TODO | TODO | 82.25 | TODO | TODO | 244.28 | TODO | TODO |
| 4,096 | 2029.22 | TODO | TODO | 75.85 | TODO | TODO | 246.50 | TODO | TODO |
| 8,192 | 2007.55 | TODO | TODO | 74.92 | TODO | TODO | 249.35 | TODO | TODO |
| 12,288 | 1941.67 | TODO | TODO | 74.74 | TODO | TODO | 245.02 | TODO | TODO |
| 16,384 | 1901.00 | TODO | TODO | 75.04 | TODO | TODO | 247.25 | TODO | TODO |
| 32,768 | 1888.73 | TODO | TODO | 62.20 | TODO | TODO | 233.15 | TODO | TODO |
| 65,536 | 1683.46 | TODO | TODO | 72.12 | TODO | TODO | 234.68 | TODO | TODO |
| 131,072 | 1386.40 | TODO | TODO | 72.34 | TODO | TODO | 219.12 | TODO | TODO |
<!-- /bench -->


### SC117 abliterated-UD UD-IQ4_XS

<!-- bench:single-drafter-ud-iq4-xs -->
| Qwen4-35B-A3B flavors SC117 UD-IQ4_XS MTP<br>Depth (tokens) | Gufo pp (tok/s) | llama.cpp pp (tok/s) | Gain pp | Gufo tg mixed (tok/s) | llama.cpp tg mixed (tok/s) | Gain mixed | Gufo tg repetitive (tok/s) | llama.cpp tg repetitive (tok/s) | Gain repetitive |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1910.93 | TODO | TODO | 64.05 | TODO | TODO | 192.34 | TODO | TODO |
| 4,096 | 1736.41 | TODO | TODO | 51.51 | TODO | TODO | 113.27 | TODO | TODO |
| 8,192 | 1709.42 | TODO | TODO | 69.51 | TODO | TODO | 204.50 | TODO | TODO |
| 12,288 | 1653.07 | TODO | TODO | 71.92 | TODO | TODO | 200.47 | TODO | TODO |
| 16,384 | 1629.71 | TODO | TODO | 67.44 | TODO | TODO | 192.72 | TODO | TODO |
| 32,768 | 1612.36 | TODO | TODO | 66.90 | TODO | TODO | 199.55 | TODO | TODO |
| 65,536 | 1492.11 | TODO | TODO | 69.90 | TODO | TODO | 196.19 | TODO | TODO |
| 131,072 | 1349.13 | TODO | TODO | 69.11 | TODO | TODO | 193.72 | TODO | TODO |
<!-- /bench -->


### ISTA-DASLab GSQ-RCO IQ3_S

<!-- bench:single-drafter-iq3-s -->
| Qwen4-35B-A3B flavors ISTA IQ3_S MTP<br>Depth (tokens) | Gufo pp (tok/s) | llama.cpp pp (tok/s) | Gain pp | Gufo tg mixed (tok/s) | llama.cpp tg mixed (tok/s) | Gain mixed | Gufo tg repetitive (tok/s) | llama.cpp tg repetitive (tok/s) | Gain repetitive |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1691.85 | TODO | TODO | 45.64 | TODO | TODO | 127.11 | TODO | TODO |
| 4,096 | 1560.54 | TODO | TODO | 49.42 | TODO | TODO | 177.12 | TODO | TODO |
| 8,192 | 1536.00 | TODO | TODO | 63.44 | TODO | TODO | 171.99 | TODO | TODO |
| 12,288 | 1523.83 | TODO | TODO | 57.89 | TODO | TODO | 176.56 | TODO | TODO |
| 16,384 | 1457.60 | TODO | TODO | 65.41 | TODO | TODO | 171.95 | TODO | TODO |
| 32,768 | 1420.87 | TODO | TODO | 60.55 | TODO | TODO | 166.55 | TODO | TODO |
| 65,536 | 1377.16 | TODO | TODO | 59.65 | TODO | TODO | 166.85 | TODO | TODO |
| 131,072 | 1216.78 | TODO | TODO | 65.89 | TODO | TODO | 171.11 | TODO | TODO |
<!-- /bench -->


### ISTA-DASLab GSQ-RCO IQ3_XXS

<!-- bench:single-drafter-iq3-xxs -->
| Qwen4-35B-A3B flavors ISTA IQ3_XXS MTP<br>Depth (tokens) | Gufo pp (tok/s) | llama.cpp pp (tok/s) | Gain pp | Gufo tg mixed (tok/s) | llama.cpp tg mixed (tok/s) | Gain mixed | Gufo tg repetitive (tok/s) | llama.cpp tg repetitive (tok/s) | Gain repetitive |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1617.78 | TODO | TODO | 59.61 | TODO | TODO | 167.26 | TODO | TODO |
| 4,096 | 1466.37 | TODO | TODO | 51.97 | TODO | TODO | 62.39 | TODO | TODO |
| 8,192 | 1471.58 | TODO | TODO | 64.96 | TODO | TODO | 62.96 | TODO | TODO |
| 12,288 | 1424.35 | TODO | TODO | 67.74 | TODO | TODO | 57.91 | TODO | TODO |
| 16,384 | 1410.61 | TODO | TODO | 57.57 | TODO | TODO | 167.62 | TODO | TODO |
| 32,768 | 1411.60 | TODO | TODO | 64.93 | TODO | TODO | 170.66 | TODO | TODO |
| 65,536 | 1300.56 | TODO | TODO | 57.21 | TODO | TODO | 169.28 | TODO | TODO |
| 131,072 | 1225.13 | TODO | TODO | 61.14 | TODO | TODO | 61.37 | TODO | TODO |
<!-- /bench -->


## Multiple users, autoregressive

1-8 concurrent users, pp2048 prose prompt, tg128, context 4096 per user; summed decode rates. TODO pending the cross-concurrency exactness investigation.


### AtomicChat Uncensored AD-IQ4_XS

<!-- bench:multi-ar-ad-iq4-xs -->
| Qwen4-35B-A3B flavors AD-IQ4_XS AR<br>Users | Gufo AR (tok/s) | llama.cpp AR (tok/s) | Gain |
| ---: | ---: | ---: | ---: |
| 1 | TODO | TODO | TODO |
| 2 | TODO | TODO | TODO |
| 4 | TODO | TODO | TODO |
| 6 | TODO | TODO | TODO |
| 8 | TODO | TODO | TODO |
<!-- /bench -->


### SC117 abliterated-UD UD-IQ4_XS

<!-- bench:multi-ar-ud-iq4-xs -->
| Qwen4-35B-A3B flavors SC117 UD-IQ4_XS AR<br>Users | Gufo AR (tok/s) | llama.cpp AR (tok/s) | Gain |
| ---: | ---: | ---: | ---: |
| 1 | TODO | TODO | TODO |
| 2 | TODO | TODO | TODO |
| 4 | TODO | TODO | TODO |
| 6 | TODO | TODO | TODO |
| 8 | TODO | TODO | TODO |
<!-- /bench -->


### ISTA-DASLab GSQ-RCO IQ3_S

<!-- bench:multi-ar-iq3-s -->
| Qwen4-35B-A3B flavors ISTA IQ3_S AR<br>Users | Gufo AR (tok/s) | llama.cpp AR (tok/s) | Gain |
| ---: | ---: | ---: | ---: |
| 1 | TODO | TODO | TODO |
| 2 | TODO | TODO | TODO |
| 4 | TODO | TODO | TODO |
| 6 | TODO | TODO | TODO |
| 8 | TODO | TODO | TODO |
<!-- /bench -->


### ISTA-DASLab GSQ-RCO IQ3_XXS

<!-- bench:multi-ar-iq3-xxs -->
| Qwen4-35B-A3B flavors ISTA IQ3_XXS AR<br>Users | Gufo AR (tok/s) | llama.cpp AR (tok/s) | Gain |
| ---: | ---: | ---: | ---: |
| 1 | TODO | TODO | TODO |
| 2 | TODO | TODO | TODO |
| 4 | TODO | TODO | TODO |
| 6 | TODO | TODO | TODO |
| 8 | TODO | TODO | TODO |
<!-- /bench -->


## Multiple users, MTP

Concurrent users with the MTP sidecar drafter. TODO pending the cross-concurrency exactness investigation.


### AtomicChat Uncensored AD-IQ4_XS

<!-- bench:multi-drafter-ad-iq4-xs -->
| Qwen4-35B-A3B flavors AD-IQ4_XS MTP<br>Users | Gufo mixed (tok/s) | llama.cpp mixed (tok/s) | Gain | Gufo repetitive (tok/s) | llama.cpp repetitive (tok/s) | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | TODO | TODO | TODO | TODO | TODO | TODO |
| 2 | TODO | TODO | TODO | TODO | TODO | TODO |
| 4 | TODO | TODO | TODO | TODO | TODO | TODO |
| 6 | TODO | TODO | TODO | TODO | TODO | TODO |
| 8 | TODO | TODO | TODO | TODO | TODO | TODO |
<!-- /bench -->


### SC117 abliterated-UD UD-IQ4_XS

<!-- bench:multi-drafter-ud-iq4-xs -->
| Qwen4-35B-A3B flavors SC117 UD-IQ4_XS MTP<br>Users | Gufo mixed (tok/s) | llama.cpp mixed (tok/s) | Gain | Gufo repetitive (tok/s) | llama.cpp repetitive (tok/s) | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | TODO | TODO | TODO | TODO | TODO | TODO |
| 2 | TODO | TODO | TODO | TODO | TODO | TODO |
| 4 | TODO | TODO | TODO | TODO | TODO | TODO |
| 6 | TODO | TODO | TODO | TODO | TODO | TODO |
| 8 | TODO | TODO | TODO | TODO | TODO | TODO |
<!-- /bench -->


### ISTA-DASLab GSQ-RCO IQ3_S

<!-- bench:multi-drafter-iq3-s -->
| Qwen4-35B-A3B flavors ISTA IQ3_S MTP<br>Users | Gufo mixed (tok/s) | llama.cpp mixed (tok/s) | Gain | Gufo repetitive (tok/s) | llama.cpp repetitive (tok/s) | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | TODO | TODO | TODO | TODO | TODO | TODO |
| 2 | TODO | TODO | TODO | TODO | TODO | TODO |
| 4 | TODO | TODO | TODO | TODO | TODO | TODO |
| 6 | TODO | TODO | TODO | TODO | TODO | TODO |
| 8 | TODO | TODO | TODO | TODO | TODO | TODO |
<!-- /bench -->


### ISTA-DASLab GSQ-RCO IQ3_XXS

<!-- bench:multi-drafter-iq3-xxs -->
| Qwen4-35B-A3B flavors ISTA IQ3_XXS MTP<br>Users | Gufo mixed (tok/s) | llama.cpp mixed (tok/s) | Gain | Gufo repetitive (tok/s) | llama.cpp repetitive (tok/s) | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | TODO | TODO | TODO | TODO | TODO | TODO |
| 2 | TODO | TODO | TODO | TODO | TODO | TODO |
| 4 | TODO | TODO | TODO | TODO | TODO | TODO |
| 6 | TODO | TODO | TODO | TODO | TODO | TODO |
| 8 | TODO | TODO | TODO | TODO | TODO | TODO |
<!-- /bench -->


## Loading time

C1, capacity 262144 tokens, MTP. Cold model files to HTTP readiness; one row
per variant.

<!-- bench:loading -->
| Qwen4-35B-A3B flavors<br>Target | Gufo ready (s) | llama.cpp ready (s) | Gain |
| --- | ---: | ---: | ---: |
| AD-IQ4_XS | 6.42 | TODO | TODO |
| SC117 UD-IQ4_XS | 7.03 | TODO | TODO |
| ISTA IQ3_S | 5.71 | TODO | TODO |
| ISTA IQ3_XXS | 5.50 | TODO | TODO |
<!-- /bench -->


## Memory occupation

Peak device HIP memory per workload.


### AtomicChat Uncensored AD-IQ4_XS

<!-- bench:memory-ad-iq4-xs -->
| Qwen4-35B-A3B flavors AD-IQ4_XS AR<br>Workload | Gufo GiB | llama.cpp GiB | Gain |
| --- | ---: | ---: | ---: |
| pp2048 + tg128 | 27.94 | TODO | TODO |
| 16K prefix, pp4096 + tg128 | 32.25 | TODO | TODO |
<!-- /bench -->


### SC117 abliterated-UD UD-IQ4_XS

<!-- bench:memory-ud-iq4-xs -->
| Qwen4-35B-A3B flavors SC117 UD-IQ4_XS AR<br>Workload | Gufo GiB | llama.cpp GiB | Gain |
| --- | ---: | ---: | ---: |
| pp2048 + tg128 | 27.24 | TODO | TODO |
| 16K prefix, pp4096 + tg128 | 31.55 | TODO | TODO |
<!-- /bench -->


### ISTA-DASLab GSQ-RCO IQ3_S

<!-- bench:memory-iq3-s -->
| Qwen4-35B-A3B flavors ISTA IQ3_S AR<br>Workload | Gufo GiB | llama.cpp GiB | Gain |
| --- | ---: | ---: | ---: |
| pp2048 + tg128 | 23.55 | TODO | TODO |
| 16K prefix, pp4096 + tg128 | 27.86 | TODO | TODO |
<!-- /bench -->


### ISTA-DASLab GSQ-RCO IQ3_XXS

<!-- bench:memory-iq3-xxs -->
| Qwen4-35B-A3B flavors ISTA IQ3_XXS AR<br>Workload | Gufo GiB | llama.cpp GiB | Gain |
| --- | ---: | ---: | ---: |
| pp2048 + tg128 | 22.51 | TODO | TODO |
| 16K prefix, pp4096 + tg128 | 26.82 | TODO | TODO |
<!-- /bench -->
