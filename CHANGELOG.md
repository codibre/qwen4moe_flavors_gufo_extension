# Changelog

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
