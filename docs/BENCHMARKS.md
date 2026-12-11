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

## 128k cell — SC117 UD-IQ4_XS via qwen4moe_flavors, embedded nextn (2026-12-10)

Artifact: `SC117/Qwen4-35B-A3B-abliterated-UD-GGUF` **UD-IQ4_XS**
(shard-1 20,516,282,464 B + shard-2 11,520,258,240 B; sha256 verified
against the HF LFS oids AND the repo's published SHA256SUMS.txt),
served through llama-swap slot `sc117_iq4xs` (`--speculative mtp`, NO
`--mtp-model`, `--context 135168 --sessions 1`, gufo dec08 binary +
qwen4moe_flavors built from `feat/sc117-ista-compat` — carries the
token_embd Q5_K admission; digest `1f2353b7…`, isolated
`GUFO_EXTENSIONS_DIR=ext-store-sc117`). Harness: the one-command 128k
runner pattern (`~/abtest/sc117-iq4xs-128k/run_128k.py`): single
blocking request, cold load inside the window (journal
`load_completed` receipt, 6.5 s, `speculative=mtp`), `cache_reuse=none`
validated, self-heal at end. Raw records:
`docs/sc117-ud-iq4xs-128k-20261210.jsonl`,
`docs/sc117-ud-iq4xs-witness-20261210.json`.

| target | prompt_tokens | prefill t/s | decode t/s | wall s | draft acc/tok |
|-------:|--------------:|------------:|-----------:|-------:|--------------:|
| 131,072 | 131,048 | 1,721.7 | 54.4 | 192.2 | 2/2 |

Notes:

- **First gufo serve of a SC117 artifact — and the runtime proof of the
  token_embd Q5_K admission** (the binder commit on this branch):
  UD-IQ4_XS stores its embedding in Q5_K, which the module refuses at
  bind without that admission. The device copy rides the runtime's
  *existing* `CopyAsQ8_0` upload (Q5_K arm) — no module-side conversion
  anywhere in the path.
- blk.40 is the resident-class Q5_K MTP block; it bound from the
  artifact's own nextn tensors and drafted 2/2 in the bench pass.
- Versus the 2026-12-08 AD-IQ4_XS cell (1,637.3 t/s, same harness
  family): nominally +5.2% — a single cold cell, not a paired A/B, so
  read it as "on par to slightly above baseline". Wall times are not
  comparable across cells (the earlier cell carried a cold first disk
  read of the 35 GB artifact); prefill t/s is the server-reported
  metric in both.
- Content witness (preflight #4): a cold unique-nonce prompt echoed the
  string exactly and ended `finish_reason=stop` (169 tokens total;
  `content` + `reasoning_content` captured in
  `content-witness-v2.json`). The first witness run burned its
  64-token budget entirely on reasoning — the slots run gufo's default
  `thinking=on`; harness artifact, fixed with a 512-token budget.
- ISTA GSQ-RCO tiers (IQ3_S / IQ3_XXS downloaded and sha256-verified,
  same day) are **not** servable: bind-blocked on IQ1_*/IQ2_XS/IQ2_XXS
  experts and IQ4_XS/Q4_K dense attention (TODO §7/§8). The numbers
  above are SC117 only; no ISTA file has been run.

## SC117 UD-IQ4_XS + ISTA IQ3_S / IQ3_XXS — stock gufo, sidecar MTP (2026-12-11)

Configuration: gufo `main@09ab80f1` stock (clean worktree build, no base
changes) + qwen4moe_flavors 0.3.0 module (`feat/ista-kernel-port`,
identity `e448bad5…`), through llama-swap only, one test per command. MTP:
official unsloth sidecar `mtp-Qwen4-35B-A3B-Q8_0.gguf` via `--mtp-model`
(see README MTP usage for why ISTA needs the sidecar).

Correctness witnesses (2026-12-10 evening): all three nonces echoed
exact, `finish=stop`, `load_completed speculative=mtp draft_limit=7`,
MTP drafting confirmed server-side. (Decode/accept are short-witness-prompt
figures — the long-context benchmark is the 131k cells below.)

| Model | Witness nonce | Load | Decode (witness) | Draft acc/prop | Accept |
|---|---|---|---:|---|---:|
| SC117 UD-IQ4_XS | CONTENT-WITNESS-V2-1796952461 | 7.0 s | 97.2 t/s | 128/161 | 79.5% |
| ISTA IQ3_S | CONTENT-WITNESS-ISTA-IQ3S-1796951968 | 6.1 s | 86.4 t/s | 120/157 | 76.4% |
| ISTA IQ3_XXS | CONTENT-WITNESS-ISTA-IQ3XXS-1796952328 | 5.6 s | 86.8 t/s | 134/179 | 74.9% |

The 131k cold-prefill metric cells for this configuration (harness
`run_128k.py`, MAX_TOKENS=4, `cache_reuse=none` enforced) — run 2026-12-11
on `09ab80f1` + the module F16-conversion-buffer fix:

| Model | prompt_tokens | prefill t/s | decode t/s | wall s | draft acc |
|---|---|---|---:|---:|---|
| SC117 UD-IQ4_XS | 131,048 | 1,713.6 | 60.9 | 102.5 | 2/2 |
| ISTA IQ3_S | 131,048 | 1,555.5 | 54.5 | 109.2 | 2/2 |
| ISTA IQ3_XXS | 131,048 | 1,503.4 | 53.6 | 451.0 \* | 2/2 |

\* ISTA IQ3_XXS wall includes GPU spawn contention; the request itself ran
87.3 s (`status=200`). All three: `finish=length` at MAX_TOKENS=4, draft
2/2, `cache_reuse=none`, cold-load receipt. Content witnesses were
re-verified on this same build (2026-12-11): all three nonces echoed
exact, `finish=stop`.
