# Changelog

## 0.3.1 — 2026-12-19: registry benchmarks (issue #7)

- **`docs/bench/` — `benchmarks.json` + model-bench config for the
  extension registry.** The gufo extension registry now requires a
  `gufo-benchmarks/2` benchmarks file with every release, validated by
  gufo's `tools/gufo/benchmarks/core.py` and the registry's
  `tools/registry.py benchmarks` check (at least one measured result
  from a run of this extension). Adds `docs/bench/artifacts/bench.json`
  (model-bench config: the AD-IQ4_XS rung + the unsloth MTP sidecar
  drafter, the six required llm tables), the `docs/bench/benchmarks.json`
  scaffold (canonical-grid TODO results) and the card skeleton
  `docs/bench/BENCHMARKS.md`. Measured cells land with the measurement
  campaign on this branch before the release is tagged.

## 0.3.0 — 2026-12-10: ISTA/SC117 support, extension-contained dense route, sidecar MTP

- **ISTA GSQ-RCO expert kernel port (§8)** — codebook grids for
  IQ2_XXS/IQ2_XS/IQ1_S/IQ1_M, their geometry, routed-WMMA kernel arms and
  the binder/claim wiring: the ISTA trunk experts route as-stored through
  the module's routed path (no re-encoding anywhere).
- **Extension-contained dense flavor route** — the binder's dense list
  gains IQ4_XS/Q4_K as-stored; the module attaches flavor states to the
  scattered dense attention fields and the host's existing format_state
  hooks (Dense()/DenseBatch()/StageLinear) delegate to the module's
  RoutedProjection through identity routes on the routed WMMA kernels.
  Covers ISTA's scattered IQ4_XS/Q4_K dense attention with **zero gufo
  base changes**.
- **Q4_K MTP mixers admitted** — binder mixer_types += Q4_K, so ISTA's
  as-stored Q4_K blk.40 mixers bind; the TODO §1 dense/MTP gap closes
  module-side.
- **Module-owned F16 conversion buffer — 131k prefill crash fix** — the
  Linear route's F32→F16 activation conversion wrote into the host's
  shared `x_half` (carved per scratch as `T * max_half_cols`). ISTA's
  `ssm_out` projection is 4096 wide; on the final 131k pass (2792 rows)
  the conversion needed 22.9 MB but that scratch's `x_half` was only
  ~18 MB — a deterministic HSA write fault (`device_lost`, HTTP 503) at
  `hx+18.0MB`. The module now converts Linear activations into its own
  F16 scratch sized for the widest pass (`max_batch * max_bound_cols`,
  ~117 MB) via a new `ConvertF32ToF16` kernel; host `HalfRows` stays as
  the fallback for out-of-buffer shapes. Extension-side only — zero gufo
  base changes. SC117 is unaffected (`ssm_out` Q8_0 → host-native). All
  three 131k cells are GREEN with this (verification below).
- **Issue #3 log hygiene** —
  removed the ungated `[MOD-DECODE]`/`[PADW-MOD]` device printfs from
  `DecodeRoutesKernel` (they flooded journald with ~15 lines per decode
  step; the fields are a strict subset of the throttled, capture-safe
  `QWEN4MOE_ROUTE_DBG` witness); gated `probe.cpp`'s diagnostic witness
  behind `GUFO_QWEN4MOE_DIAG=1`, completing 0.2.0's gating. No behavior
  change beyond logging — routing kernels, binding, claim surface and
  scratch layout untouched; debug paths preserved (`QWEN4MOE_ROUTE_DBG`,
  `QWEN4MOE_NAN`, `GUFO_QWEN4MOE_DIAG`).
- **Stock-gufo verification + official sidecar MTP** — SC117 UD-IQ4_XS,
  ISTA IQ3_S and ISTA IQ3_XXS verified end-to-end on stock gufo
  `main@09ab80f1` (clean build, no base changes) through llama-swap with
  the official unsloth MTP sidecar (`mtp-Qwen4-35B-A3B-Q8_0.gguf` via
  `--mtp-model`). All three pass the full 131k cold-prefill cell
  (`cache_reuse=none`, draft 2/2, cold-load receipt): ISTA IQ3_S
  **1555.5/54.5**, SC117 **1713.6/60.9**, ISTA IQ3_XXS **1503.4/53.6**
  t/s (prefill/decode). Nonce-echo content witnesses exact
  (`finish=stop`, MTP draft acceptance 74.9–79.5%). Embedded blk.40 Q4_K
  MTP hits a known stock-gufo `DenseBatch` limitation (no wide Q4_K arm
  at prompt width); README "MTP usage" documents the sidecar as the
  recommended mode for every model and why the extension will not invest
  in embedded Q4_K MTP.

- **SC117/Qwen4-35B-A3B-abliterated-UD-GGUF + ISTA-DASLab/Qwen4-35B-A3B-
  GSQ-RCO-GGUF compatibility analysis** — 13 artifacts range-probed
  (`scripts/gguf_range_probe.py`, vendored), gates re-read at gufo
  `main@4b577b51`, ISTA wire censuses cross-checked 911/911 against the
  repo's own published allocation files. Verdicts (header/gate analysis —
  later the same day SC117 UD-IQ4_XS and ISTA IQ3_S/IQ3_XXS earned run
  cells; see above):
  SC117 UD-Q4_K_XL is container-identical to the resident-proven unsloth
  build (in-tree native; values differ, not byte-identical); UD-Q6_K_XL /
  UD-Q8_K_XL in-tree native; UD-Q5_K_XL upstream-blocked (PLE Q5_1 — TODO
  §5); UD-IQ4_XS / UD-Q4_K_M module-bindable incl. MTP with the admission
  below; UD-Q2_K_XL / UD-Q3_K_XL trunk-bindable today (MTP blocked on
  blk.40 Q4_K); UD-IQ2_XS claimed; bind blocked †.  All four ISTA tiers
  claimed; the gap inventory (docs/FLAVORS.md + TODO §7) is largely closed
  by the items above — IQ3_S/IQ3_XXS bind and serve, the IQ2-family expert
  kernels now exist (those rungs unverified), and Q4_0-embd rungs stay
  refused by the as-stored rule.
- **token_embd Q5_K admitted** (binder.cpp — separate commit, pending
  owner review against the as-stored rule, easy to drop): UD-IQ4_XS /
  UD-Q4_K_M store the embedding in Q5_K. Bind-side only — the device copy
  rides the runtime's *existing* `CopyAsQ8_0` upload (its guard and
  `EncodeRowsAsQ8` already carry Q5_K; the same path re-encodes every
  IQ4_NL/Q6_K embedding in-tree today, the resident UD-Q4_K_XL included).
  No module-side conversion is added. Q4_0 remains refused (TODO §1).
- **TODO §1 correction**: the planned "MTP dense list += Q4_K" is not
  execution-safe as a binder-only change — the host's MTP upload re-encodes
  Q5_K only and the dense kernels decode neither Q4_K nor Q5_K/Q6_K, so a
  Q4_K draft block would bind and then meet an undecodable device type.
  Tracked as an upstream re-encode / module dense-route item instead.
- **First SC117 runtime cell — UD-IQ4_XS PROVEN** (2026-12-10): 128k cold
  prefill through llama-swap (`sc117_iq4xs`, dec08 binary + this branch's
  module in an isolated extension store): **1,721.7 t/s @ 131,048 prompt
  tokens**, MTP draft 2/2, cold-load receipt, `cache_reuse=none`, and a
  nonce-echo content witness ending `finish_reason=stop`. This is also
  the runtime proof of the token_embd Q5_K admission above — UD-IQ4_XS
  stores its embedding in Q5_K and cannot bind without it. Harness,
  numbers and caveats: docs/BENCHMARKS.md; README/FLAVORS matrix rows
  moved from "not run" to measured for that rung only. ISTA GSQ-RCO:
  IQ3_S/IQ3_XXS unblocked and served the same evening (items above);
  Q2_K_XL/IQ2_S remain unverified (TODO §7/§8).
- **Vendored `scripts/gguf_range_probe.py`** — the evidence tooling behind
  the tables (the previous FLAVORS.md probe citations pointed at scratch
  paths that get pruned).
- **Kernel-source correction for the ISTA gap inventory** (owner pointer,
  2026-12-10): IQ1_S/IQ1_M/IQ2_XS/IQ2_XXS device-side vec-dot
  implementations already exist in the gufo host's vendored tree
  (`qwen4exp_mmq/vecdotq.hpp`); the real gap is dispatch/instantiation
  (the host instantiates `mul_mat_q_case` for five types only). Proven
  port source: the ds41 extension's mmq dispatch (github.com/
  franzmoca/ds41-gufo-extension), which the sibling
  qwen38_flash_next_flavors docs also name. TODO §7 + docs/FLAVORS.md
  corrected; **no verdict moves** — nothing is instantiated or served
  today, and the dense-attention + MTP Q4_K gaps are unaffected. Also
  notes the SC117 repo sha moving `57285de7` → `79a1c6ec` (README-only;
  weight sizes unchanged).

## 0.2.0 — shared-engine era re-port (gufo v0.41.0+; issue #1)

- **Re-port onto the post-refactor tree** (gufo #1628, released in
  v0.41.0): the model layer moved from `src/models/qwen4_35b_a3b/` to
  `src/families/qwen/qwen4exp_{engine,model,kernels,mmq}` and the
  namespaces renamed (`ext::qwen::qwen4` → `qwen4exp`,
  `models::qwen4_35b_a3b` → `models::qwen4exp`). Mechanical per the plan
  in README "Era pinning": include paths, namespace references, and the
  runner factory call gains `Traits(), rocm::Ops()` (the per-model
  adapters at `src/models/qwen4_35b_a3b/{traits.hpp,kernels/rocm/model_ops.hpp}`
  are unchanged and still exported by the host). No behavior change: same
  claim surface, same bind lists, same kernels; GGUF metadata literals
  untouched.
- **Configure-time era gate** (issue #1): `extension.cmake` refuses a
  pre-refactor `GUFO_CHECKOUT` immediately, with the refusal and a pointer
  to 0.1.0 — instead of the registry's several-minute compile-then-fail on
  v0.41.0+ hosts (the `api_version` schema cannot express an upper bound —
  tracked upstream: gufo-org/gufo-extension#56). The manifest floor stays
  `>= 0.3.67`.
- **Registration diagnostic witness gated** behind `GUFO_QWEN4MOE_DIAG=1`
  (was: append to /tmp on every load — the code's own "remove or gate
  before the release build" marker).

## Docs — 2026-12-06 (post-0.1.0; no code change, release pin unchanged)

- **Base-repo compatibility analysis**: probed all 28 published weight
  artifacts of `AtomicChat/Qwen4-35B-A3B-GGUF` (HTTP-Range headers, shard-2
  PLE tables included) against the module and in-tree gates (re-verified
  identical at `c88477e` and `ea6831f`). The four IQ-ladder rungs — plus
  AD-Q4_K_M, AD-Q5_K_M, AD-Q6_K and Q8_0 — are container-identical to the
  Uncensored repo (912/912 tensors on name+shape+type, same file sizes):
  container compatibility confirmed, **no new run cell** (the only proven
  cell remains Uncensored AD-IQ4_XS, 2026-12-05/06). Notables: AD-IQ4_XS-v2
  and AD-Q4_K_M-Compact-v2 are module-bindable (untested); every Quality
  build is blocked by PLE Q2_0 and/or IQ1_S/IQ2-family experts; the base
  repo's AD-Q6-Quality is upstream-blocked (shard-2 PLE Q5_1 — the HF
  README's recommended pick); BF16 is claimed by neither provider.
  Evidence: docs/FLAVORS.md; summary tables: README.
- **README corrections**: STATUS block updated to the proven 0.1.0 state
  (it still claimed "nothing here has been run yet"); the IQ2-pair matrix
  rows now state the 0.1.0 bind gaps (IQ2_XXS/IQ2_XS outside the binder
  expert list and the kernel enum; token_embd Q4_0 refused) instead of an
  unqualified "this module"; the token_embd bullet now describes the
  shipped as-stored refusal instead of the unshipped dequant-at-bind idea.

## 0.1.0 — first runtime cell PROVEN (2026-12-05)

- **AD-IQ4_XS served end-to-end through llama-swap** (qwen4moe_test control
  slot, gufo@c88477e binary + this module): probe claimed
  `blk.3.ffn_gate_exps.weight` (type_id 23 = IQ4_XS), `load_completed`
  5.0 s, 23.6 GB device at load, decode 45–47 tok/s, coherent 512-token
  reasoning (Rayleigh-scattering physics with correct cross-section
  formulas). Weights are bound **as-stored** — stored bytes + flavor
  `format_state` + in-kernel decode; no load-time conversion anywhere
  (owner hard rule).
- Fix `cb66512`: the era-pin retarget had corrupted the probe's arch
  literals (`qwen4exp` → `qwen4`), so every file failed the probe's
  first gate and the backend answered "No text provider found". Restored
  the metadata prefixes and added the module-load-diagnostics witness
  lines (registration entry/exit, `dladdr` of the probe pointer,
  per-branch probe verdicts) to an append-only `/tmp` log — the router
  relay can swallow child stderr entirely. Diagnostic-only; to be gated
  or removed before a release build.
- Slot pitfall found the same way: gufo's backend validates the request
  `model` field against `--served-model-name` (`chat.rs:73`); the slot
  key and the served name must match.

Previously native-support verdict for every published AtomicChat build
(HTTP-Range header probes + gufo@ea6831f gate reading): AD-Q6_K and Q8_0
are native; AD-Q4_K_M/AD-Q5_K_M are blocked upstream (in-tree probe
claims them, PLE binder rejects Q5_0/Q5_1, no module failover); the IQ
ladder (AD-IQ2_XXS/IQ2_XS/IQ3_S/IQ4_XS) is this module's claim surface.

Scaffold (same day): `qwen4moe/format.hpp` flavor geometry (IQ2_XXS 256/66,
IQ2_XS 256/74, IQ2_S 256/82, IQ3_XXS 256/98, IQ3_S 256/110, IQ4_XS
256/136, Q4_0 32/18, Q4_1 32/20, Q5_0 32/22, Q5_1 32/24) + FlavorState
seam; claim predicate mirroring the in-tree probe; manifest +
host-dependent cmake shape + guarded build script; TODO.md file-by-file
plan (binder, weight source, stages, routed IQ kernels, MTP extension,
upstream PLE patch); flavor seams ported from qwen38_flash_next_flavors
(efc659a) and era-pinned to the installed c88477e binary (4fb155e).

Remaining untested cells: the IQ2 pair (token_embd Q4_0 needs an
as-stored path — never convert), MTP tiers, AD-IQ3_S.
