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