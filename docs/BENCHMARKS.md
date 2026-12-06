# Benchmarks

## Prefill curve — AD-IQ4_XS via qwen4moe_flavors (2026-12-05)

Artifact: `AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF` **AD-IQ4_XS**
(35,430,220,064 B), served through llama-swap slot `qwen4moe_test`
(`--context 135168 --sessions 1 --cache-ram-bytes off`, no speculative,
gufo@c88477e binary + qwen4moe_flavors 0.1.0 module). Harness:
`scripts/prefill-bench.py` (one process, strictly sequential passes,
per-pass eviction retry, `cache_reuse=none` validation, self-heal at
end). Raw records: `docs/prefill-bench-20261205.jsonl`.

| target | prompt_tokens | prefill t/s | decode t/s | wall s |
|-------:|--------------:|------------:|-----------:|-------:|
|  8,192 |         7,936 |     2,008.7 |       40.1 |    4.1 |
| 16,384 |        16,335 |     2,037.9 |       40.1 |    8.1 |
| 32,768 |        32,715 |     2,000.1 |       40.5 |   16.5 |
| 65,536 |        65,475 |     1,949.5 |       40.3 |   33.7 |
| 131,072 |       131,022 |     1,855.6 |       39.6 |   70.7 |

Notes:

- Prefill is flat at ~2,000 t/s through 64k and only gives up 7.6% at
  128k (1,855.6 t/s) — attention's quadratic term is not yet a visible
  cost at this depth on this box.
- Decode holds ~40 t/s independent of depth (KV cost negligible here).
- Prompt sizing: chars-per-token calibrated per run (4.95 → 5.11 as the
  corpus grew); every depth landed within 3.1% of target.
- These are cold full prefills (RAM cache off, no prefix reuse across
  passes — each pass carries a unique header and the validator rejects
  any `cache_reuse` other than `none`).
- Quality context: the same cell produced coherent 512-token reasoning
  (correct Rayleigh-scattering physics incl. cross-section formulas) in
  the first runtime smoke test — see CHANGELOG 0.1.0.

First-run incident (kept for honesty): the initial harness seeded
chars-per-token at 4.0 while the base text actually tokenizes at ~5.1,
so all five passes measured 78.1% of target and were rejected by the
size validator (the measurements themselves were valid full prefills).
Fixed by calibrating from every measurement plus an explicit pre-curve
calibration request.

## MTP curve — AD-IQ4_XS via qwen4moe_flavors, embedded nextn (2026-12-06)

Same slot/harness with `--speculative mtp` and NO `--mtp-model`: the
draft block binds from the artifact's own `blk.40.nextn.*` tensors
(Q8_0, host-standard formats — `MtpPath` returns the model path for
artifacts declaring `nextn_predict_layers >= 1`, the runner marks it
`own_draft`, exactly the mode the intermediate3 slot uses). Slot
`qwen4moe_test`, context 135168, RAM cache off, no disk cache.
Raw records: `docs/qwen4moe-prefill-bench-mtp-20261206.jsonl`.

| target | prompt_tokens | prefill t/s | decode t/s | wall s | draft acc/tok |
|-------:|--------------:|------------:|-----------:|-------:|--------------:|
|  8,192 |         7,936 |     1,942.7 |       59.5 |    4.2 |           2/3 |
| 16,384 |        16,335 |     1,925.4 |       57.4 |    8.6 |           2/3 |
| 32,768 |        32,715 |     1,915.5 |       61.1 |   17.2 |           2/3 |
| 65,536 |        65,475 |     1,850.8 |       63.0 |   35.5 |           2/2 |
| 131,072 |       131,022 |     1,748.5 |       61.8 |   75.0 |           2/2 |

Against the no-MTP curve (same artifact, same harness, previous day):

- **Decode +43–57%** (40 → 57–63 t/s) — speculative drafting engages.
  Tiny 4-token passes make the per-pass draft counts (2/3, 2/2) a weak
  sample; a 32-token smoke measured 9/19 accepted (~47%).
- **Prefill −0.2% to −5.8%** (speculative session mode changes the
  wide-copy verification layout); 128k still prefills in 75 s.
- The first run's 8k pass carried a 291.5 s wall from router queueing
  (agent status traffic ping-ponging the swap mid-pass); prefill/decode
  numbers were unaffected. The 8k row above is a clean quiet-window
  re-run; the other four rows were uncontended.

Identity note: the project was renamed q435b_flavors →
qwen4moe_flavors (repo `codibre/qwen4moe_flavors_gufo_extension`)
before this release; the no-MTP table above predates the rename and
was measured with the same tree modulo identity tokens.