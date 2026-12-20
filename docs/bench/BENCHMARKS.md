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
| 0 | 2504.70 | 1003.52 | +149.6% | 50.24 | 31.93 | +57.3% |
| 4,096 | 2090.73 | 918.54 | +127.6% | 48.71 | 30.24 | +61.1% |
| 8,192 | 2041.33 | 874.76 | +133.4% | 48.63 | 30.60 | +58.9% |
| 12,288 | 2025.13 | 871.27 | +132.4% | 48.59 | 30.25 | +60.6% |
| 16,384 | 1938.26 | 867.28 | +123.5% | 48.60 | 30.71 | +58.3% |
| 32,768 | 1941.12 | 812.15 | +139.0% | 48.39 | 29.93 | +61.7% |
| 65,536 | 1812.45 | 723.63 | +150.5% | 48.01 | 28.40 | +69.0% |
| 131,072 | 1593.98 | 662.55 | +140.6% | 46.95 | 26.06 | +80.2% |
<!-- /bench -->


### SC117 abliterated-UD UD-IQ4_XS

<!-- bench:single-ar-ud-iq4-xs -->
| Qwen4-35B-A3B flavors SC117 UD-IQ4_XS AR<br>Depth (tokens) | Gufo pp (tok/s) | llama.cpp pp (tok/s) | Gain | Gufo tg (tok/s) | llama.cpp tg (tok/s) | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 2084.60 | 907.55 | +129.7% | 46.15 | 33.59 | +37.4% |
| 4,096 | 1846.37 | 831.28 | +122.1% | 45.94 | 32.54 | +41.2% |
| 8,192 | 1723.69 | 809.31 | +113.0% | 45.25 | 32.77 | +38.1% |
| 12,288 | 1684.17 | 797.23 | +111.3% | 45.31 | 31.97 | +41.7% |
| 16,384 | 1622.33 | 788.33 | +105.8% | 45.29 | 31.46 | +44.0% |
| 32,768 | 1667.14 | 762.32 | +118.7% | 45.20 | 31.50 | +43.5% |
| 65,536 | 1500.75 | 722.03 | +107.9% | 44.99 | 29.46 | +52.7% |
| 131,072 | 1391.95 | 659.47 | +111.1% | 44.49 | 26.95 | +65.1% |
<!-- /bench -->


### ISTA-DASLab GSQ-RCO IQ3_S

<!-- bench:single-ar-iq3-s -->
| Qwen4-35B-A3B flavors ISTA IQ3_S AR<br>Depth (tokens) | Gufo pp (tok/s) | llama.cpp pp (tok/s) | Gain | Gufo tg (tok/s) | llama.cpp tg (tok/s) | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1737.54 | 856.86 | +102.8% | 39.95 | 34.04 | +17.4% |
| 4,096 | 1579.03 | 776.32 | +103.4% | 39.89 | 32.22 | +23.8% |
| 8,192 | 1544.93 | 759.73 | +103.4% | 39.92 | 32.65 | +22.3% |
| 12,288 | 1526.92 | 756.00 | +102.0% | 39.84 | 32.41 | +22.9% |
| 16,384 | 1520.04 | 743.30 | +104.5% | 39.63 | 33.22 | +19.3% |
| 32,768 | 1507.65 | 714.51 | +111.0% | 39.72 | 31.66 | +25.5% |
| 65,536 | 1382.65 | 682.28 | +102.7% | 39.53 | 30.21 | +30.9% |
| 131,072 | 1250.58 | 621.20 | +101.3% | 39.11 | 27.14 | +44.1% |
<!-- /bench -->


### ISTA-DASLab GSQ-RCO IQ3_XXS

<!-- bench:single-ar-iq3-xxs -->
| Qwen4-35B-A3B flavors ISTA IQ3_XXS AR<br>Depth (tokens) | Gufo pp (tok/s) | llama.cpp pp (tok/s) | Gain | Gufo tg (tok/s) | llama.cpp tg (tok/s) | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1658.00 | 840.19 | +97.3% | 38.92 | 34.10 | +14.1% |
| 4,096 | 1517.89 | 766.56 | +98.0% | 38.86 | 32.73 | +18.7% |
| 8,192 | 1485.71 | 753.48 | +97.2% | 38.81 | 32.15 | +20.7% |
| 12,288 | 1418.23 | 748.32 | +89.5% | 38.72 | 32.03 | +20.9% |
| 16,384 | 1419.89 | 743.52 | +91.0% | 38.81 | 31.82 | +22.0% |
| 32,768 | 1439.19 | 716.70 | +100.8% | 38.69 | 31.33 | +23.5% |
| 65,536 | 1316.27 | 677.26 | +94.4% | 38.47 | 29.93 | +28.5% |
| 131,072 | 1223.11 | 620.69 | +97.1% | 38.13 | 27.59 | +38.2% |
<!-- /bench -->


## Single user, MTP

The same turns with the MTP sidecar drafter serving; mixed and repetitive workloads.


### AtomicChat Uncensored AD-IQ4_XS

<!-- bench:single-drafter-ad-iq4-xs -->
| Qwen4-35B-A3B flavors AD-IQ4_XS MTP<br>Depth (tokens) | Gufo pp (tok/s) | llama.cpp pp (tok/s) | Gain pp | Gufo tg mixed (tok/s) | llama.cpp tg mixed (tok/s) | Gain mixed | Gufo tg repetitive (tok/s) | llama.cpp tg repetitive (tok/s) | Gain repetitive |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 2356.56 | 1006.11 | +134.2% | 82.25 | 37.11 | +121.6% | 244.28 | 71.88 | +239.8% |
| 4,096 | 2029.22 | 899.93 | +125.5% | 75.85 | 42.28 | +79.4% | 246.50 | 68.98 | +257.3% |
| 8,192 | 2007.55 | 858.40 | +133.9% | 74.92 | 44.11 | +69.8% | 249.35 | 70.19 | +255.3% |
| 12,288 | 1941.67 | 827.85 | +134.5% | 74.74 | 42.08 | +77.6% | 245.02 | 68.22 | +259.2% |
| 16,384 | 1901.00 | 792.94 | +139.7% | 75.04 | 44.36 | +69.2% | 247.25 | 66.12 | +273.9% |
| 32,768 | 1888.73 | 749.16 | +152.1% | 62.20 | 38.00 | +63.7% | 233.15 | 67.00 | +248.0% |
| 65,536 | 1683.46 | 706.48 | +138.3% | 72.12 | 42.41 | +70.1% | 234.68 | 63.85 | +267.5% |
| 131,072 | 1386.40 | 642.47 | +115.8% | 72.34 | 38.17 | +89.5% | 219.12 | 59.42 | +268.8% |
<!-- /bench -->


### SC117 abliterated-UD UD-IQ4_XS

<!-- bench:single-drafter-ud-iq4-xs -->
| Qwen4-35B-A3B flavors SC117 UD-IQ4_XS MTP<br>Depth (tokens) | Gufo pp (tok/s) | llama.cpp pp (tok/s) | Gain pp | Gufo tg mixed (tok/s) | llama.cpp tg mixed (tok/s) | Gain mixed | Gufo tg repetitive (tok/s) | llama.cpp tg repetitive (tok/s) | Gain repetitive |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1910.93 | 916.68 | +108.5% | 64.05 | 42.17 | +51.9% | 192.34 | 72.66 | +164.7% |
| 4,096 | 1736.41 | 839.28 | +106.9% | 51.51 | 41.01 | +25.6% | 113.27 | 55.17 | +105.3% |
| 8,192 | 1709.42 | 802.09 | +113.1% | 69.51 | 42.20 | +64.7% | 204.50 | 70.67 | +189.4% |
| 12,288 | 1653.07 | 780.03 | +111.9% | 71.92 | 40.87 | +76.0% | 200.47 | 67.74 | +195.9% |
| 16,384 | 1629.71 | 779.58 | +109.0% | 67.44 | 43.04 | +56.7% | 192.72 | 67.78 | +184.3% |
| 32,768 | 1612.36 | 759.43 | +112.3% | 66.90 | 42.04 | +59.1% | 199.55 | 69.24 | +188.2% |
| 65,536 | 1492.11 | 721.91 | +106.7% | 69.90 | 43.64 | +60.2% | 196.19 | 66.17 | +196.5% |
| 131,072 | 1349.13 | 650.98 | +107.2% | 69.11 | 37.31 | +85.2% | 193.72 | 60.99 | +217.6% |
<!-- /bench -->


### ISTA-DASLab GSQ-RCO IQ3_S

<!-- bench:single-drafter-iq3-s -->
| Qwen4-35B-A3B flavors ISTA IQ3_S MTP<br>Depth (tokens) | Gufo pp (tok/s) | llama.cpp pp (tok/s) | Gain pp | Gufo tg mixed (tok/s) | llama.cpp tg mixed (tok/s) | Gain mixed | Gufo tg repetitive (tok/s) | llama.cpp tg repetitive (tok/s) | Gain repetitive |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1691.85 | 854.18 | +98.1% | 45.64 | 46.16 | -1.1% | 127.11 | 59.42 | +113.9% |
| 4,096 | 1560.54 | 784.73 | +98.9% | 49.42 | 41.74 | +18.4% | 177.12 | 69.19 | +156.0% |
| 8,192 | 1536.00 | 753.65 | +103.8% | 63.44 | 44.16 | +43.7% | 171.99 | 68.63 | +150.6% |
| 12,288 | 1523.83 | 735.91 | +107.1% | 57.89 | 39.26 | +47.5% | 176.56 | 66.07 | +167.2% |
| 16,384 | 1457.60 | 729.61 | +99.8% | 65.41 | 40.51 | +61.5% | 171.95 | 65.58 | +162.2% |
| 32,768 | 1420.87 | 719.87 | +97.4% | 60.55 | 33.20 | +82.4% | 166.55 | 66.59 | +150.1% |
| 65,536 | 1377.16 | 679.98 | +102.5% | 59.65 | 40.69 | +46.6% | 166.85 | 64.09 | +160.3% |
| 131,072 | 1216.78 | 616.46 | +97.4% | 65.89 | 36.07 | +82.7% | 171.11 | 59.17 | +189.2% |
<!-- /bench -->


### ISTA-DASLab GSQ-RCO IQ3_XXS

<!-- bench:single-drafter-iq3-xxs -->
| Qwen4-35B-A3B flavors ISTA IQ3_XXS MTP<br>Depth (tokens) | Gufo pp (tok/s) | llama.cpp pp (tok/s) | Gain pp | Gufo tg mixed (tok/s) | llama.cpp tg mixed (tok/s) | Gain mixed | Gufo tg repetitive (tok/s) | llama.cpp tg repetitive (tok/s) | Gain repetitive |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1617.78 | 843.72 | +91.7% | 59.61 | 37.48 | +59.0% | 167.26 | 70.73 | +136.5% |
| 4,096 | 1466.37 | 780.57 | +87.9% | 51.97 | 40.47 | +28.4% | 62.39 | 40.08 | +55.7% |
| 8,192 | 1471.58 | 747.18 | +97.0% | 64.96 | 36.83 | +76.4% | 62.96 | 67.17 | -6.3% |
| 12,288 | 1424.35 | 730.47 | +95.0% | 67.74 | 44.33 | +52.8% | 57.91 | 44.13 | +31.2% |
| 16,384 | 1410.61 | 732.81 | +92.5% | 57.57 | 50.88 | +13.1% | 167.62 | 42.56 | +293.8% |
| 32,768 | 1411.60 | 716.84 | +96.9% | 64.93 | 43.58 | +49.0% | 170.66 | 68.11 | +150.6% |
| 65,536 | 1300.56 | 674.93 | +92.7% | 57.21 | 49.82 | +14.8% | 169.28 | 64.88 | +160.9% |
| 131,072 | 1225.13 | 609.58 | +101.0% | 61.14 | 37.45 | +63.3% | 61.37 | 41.73 | +47.1% |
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
| AD-IQ4_XS | 6.42 | 8.41 | +31.0% |
| SC117 UD-IQ4_XS | 7.03 | 7.76 | +10.4% |
| ISTA IQ3_S | 5.71 | 17.14 | +200.2% |
| ISTA IQ3_XXS | 5.50 | 12.84 | +133.5% |
<!-- /bench -->


## Memory occupation

Peak device HIP memory per workload.


### AtomicChat Uncensored AD-IQ4_XS

<!-- bench:memory-ad-iq4-xs -->
| Qwen4-35B-A3B flavors AD-IQ4_XS AR<br>Workload | Gufo GiB | llama.cpp GiB | Gain |
| --- | ---: | ---: | ---: |
| pp2048 + tg128 | 27.94 | 35.45 | +26.9% |
| 16K prefix, pp4096 + tg128 | 32.25 | 35.62 | +10.4% |
<!-- /bench -->


### SC117 abliterated-UD UD-IQ4_XS

<!-- bench:memory-ud-iq4-xs -->
| Qwen4-35B-A3B flavors SC117 UD-IQ4_XS AR<br>Workload | Gufo GiB | llama.cpp GiB | Gain |
| --- | ---: | ---: | ---: |
| pp2048 + tg128 | 27.24 | 22.05 | -19.1% |
| 16K prefix, pp4096 + tg128 | 31.55 | 22.08 | -30.0% |
<!-- /bench -->


### ISTA-DASLab GSQ-RCO IQ3_S

<!-- bench:memory-iq3-s -->
| Qwen4-35B-A3B flavors ISTA IQ3_S AR<br>Workload | Gufo GiB | llama.cpp GiB | Gain |
| --- | ---: | ---: | ---: |
| pp2048 + tg128 | 23.55 | 56.54 | +140.1% |
| 16K prefix, pp4096 + tg128 | 27.86 | 56.72 | +103.6% |
<!-- /bench -->


### ISTA-DASLab GSQ-RCO IQ3_XXS

<!-- bench:memory-iq3-xxs -->
| Qwen4-35B-A3B flavors ISTA IQ3_XXS AR<br>Workload | Gufo GiB | llama.cpp GiB | Gain |
| --- | ---: | ---: | ---: |
| pp2048 + tg128 | 22.51 | 55.50 | +146.6% |
| 16K prefix, pp4096 + tg128 | 26.82 | 55.67 | +107.6% |
<!-- /bench -->
