# Changelog

## 0.2.1 — decode-step log-flood fix (issue #3)

- **Ungated `[MOD-DECODE]` device printf removed** from
  `DecodeRoutesKernel` (issue #3): it fired once per decode-step launch
  — ~15 lines per generated token, 11,280 lines for a 735-token probe —
  swamping the journald telemetry stream gufo deployments parse
  per-request fields from. Removed rather than gated (the issue offered
  both): the printed fields (tok/slot pointers, slots, k, E) are a strict
  subset of the host-side `QWEN4MOE_ROUTE_DBG` witness, which is
  throttled, capture-safe, and adds max_id/bad_ids/pad_total/max_at and
  the write counts. The kernel doc comment now records the
  no-device-printf rule.
- **`[PADW-MOD]` printf removed** from the same kernel: a one-off
  NaN-hunt remnant (row-123 trigger), ungated like its sibling.
- **Probe diagnostic witness gated** (`probe.cpp`'s `Diag()`) behind
  `GUFO_QWEN4MOE_DIAG=1`, completing 0.2.0's gating, which only covered
  `provider.cpp`'s registration witness — probe verdicts no longer
  append to `/tmp/qwen4moe-module.log` on release builds.

No behavior change beyond logging: routing kernels, binding, claim
surface and scratch layout untouched. Debug paths preserved
(`QWEN4MOE_ROUTE_DBG`, `QWEN4MOE_NAN`, `GUFO_QWEN4MOE_DIAG`).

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
