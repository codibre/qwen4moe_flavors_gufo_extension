# TODO — implementation plan (scaffold → working module)

> **STATUS 2026-12-08**: §1–§4 IMPLEMENTED — ported from the sibling
> seams, and re-targeted onto the shared-engine era (gufo v0.41.0+,
> refactor #1628) for 0.2.0 — the mechanical re-port planned in README
> "Era pinning" (issue #1). 0.1.0 remains the release for the pre-refactor
> `c88477e` era. The first 0.1.0 build attempt targeted `ea6831f` headers
> and failed at dlopen on the missing `rocm::Ops` export — the pre-refactor
> binary's export surface is the per-model one, which is what 0.1.0's
> sources target; 0.2.0's sources target the shared-engine export surface
> the v0.41.0 binary carries. §5 (upstream PLE patch) and §6 (build + run
> cells) remain; the 0.1.0 run cell (AD-IQ4_XS, 2026-12-05/06) predates
> the re-port.

Seams verified against gufo `main@ea6831f`. Template throughout: the store's
`qwen38_flash_next_flavors` 0.3.0 thin host-dependent module
(`~/.local/share/gufo/extensions/qwen38_flash_next_flavors/source/gsq/`),
adapted from flash_next (2560-wide, own engine dir) to the shared
`qwen4exp` engine + `qwen4_35b_a3b` model layer.

## 1. `qwen4moe/binder.{hpp,cpp}` — flavor trunk binding

Base: `ModelWeights::Bind` in `src/families/qwen/qwen4exp_model/weights.cpp`
(the sibling's binder is "the runtime's own binder with exactly two
extensions" — same philosophy). Extensions:

- experts: accept `{IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS}` in
  addition to the runtime list; attach a per-tensor `FlavorState`
  (`TensorRef::format_state`) to all three projections of every expert FFN
  (gate/up/down — one route at every batch width), interned by a
  `FlavorStates` owner alive as long as the descriptors.
- PLE (`per_layer_token_embd.weight`): accept `Q4_0`/`Q4_1` — but the table
  itself is opened by the weight source via `NgramTable::OpenEncoded`
  (`src/families/qwen/qwen4exp_model/ngram.hpp:102`) with row decoders
  `gufo::quant::DequantizeQ4_0`/`DequantizeQ4_1` (runtime-exported). The
  engine header warns "another source cannot provide its own PLE table yet"
  — verify at build time whether `Ngram()` may return an `OpenEncoded` table
  or whether the bind must materialize rows; resolve against
  `qwen38_flash_next/ngram.hpp`'s proven Q5_1 path.
- token_embd `Q4_0` (AD-IQ2_XXS/IQ2_XS): **owner review needed** — plan is
  bind-time dequantize to Q8_0 (host shard), following the runtime's own
  `CopyAsQ8_0` precedent (`device_model.cpp`), because the embedding lookup
  is not a stage-run projection (`RejectFormat` refuses format_state
  outside them). This is load-time conversion of a 248320×2048 table
  (~500 MB) and must be called out explicitly against the native-as-stored
  rule before implementation.
  Update 2026-12-10: `Q5_K` (not Q4_0) was admitted to the binder list for
  the SC117 UD-IQ4_XS/UD-Q4_K_M rungs — bind-side only; the device copy
  rides the runtime's *existing* `CopyAsQ8_0` (guard + `EncodeRowsAsQ8`
  already carry Q5_K; the same path re-encodes every IQ4_NL/Q6_K embedding
  in-tree today), so no module-side conversion is added. Flagged for owner
  review against the as-stored rule anyway (PR body). Q4_0 stays refused;
  the as-stored embedding route question is still open.
- MTP: IQ3_S/IQ4_XS nextn is `Q8_0` → host `MtpWeights::Bind` works
  unchanged. ~~IQ2_XXS/IQ2_XS nextn eh_proj/hc_head is `Q4_K` → extend the
  MTP dense list in the module's `BindMtp`~~ **Correction 2026-12-10: a
  binder-list-only Q4_K extension is NOT execution-safe.** The runtime's
  MTP upload re-encodes Q5_K only (`SplitMtpProjection`, `Stack`,
  `CopyF32`→`UploadWidened`); a Q4_K draft tensor would upload as-is and
  meet dense kernels that decode neither Q4_K nor Q5_K/Q6_K (the re-encode
  arms exist precisely because of that). A Q4_K blk.40 (AtomicChat IQ2
  pair, SC117 UD-Q2_K_XL/UD-Q3_K_XL/UD-IQ2_XS, all four ISTA GSQ-RCO
  tiers) would bind and then fail — or worse — at draft time. Proper fix:
  upstream Q4_K→Q8_0 re-encode for MTP rows, or a module-side dense flavor
  route. Until then these artifacts serve trunk-only (no `--mtp-model`);
  a requested MTP block fails cleanly at bind.
- Shard layout/locations: keep the runtime's ( GGUF reader handles shards).

## 2. `qwen4moe/weight_source.{hpp,cpp}` — WeightSource implementation

Implements `ext::qwen::qwen4exp::WeightSource`
(`src/families/qwen/qwen4exp_engine/weight_source.hpp`): `Probe`
(`IsQwen4moeFlavorArtifact`), `Open` (trunk via shards, `allow_unsized_tensors`
as the serving backend does), `BindTrunk` (§1), `BindMtp`, `Tokenizer`
(`QwenTokenizer` from the runtime), `Ngram` (`OpenEncoded` + Q4_0/Q4_1
decoders), `Regions` (GGUF mapped regions), `Upload` (IQ expert tensors:
copy stored bytes, keep `FlavorState` alive beside the device copy —
sibling `weight_source.cpp` pattern; `device.type` becomes `kI32` via
`CopyFormat`, so type-gated kernels decline them and only the module's
stages run them), `Identity`/`DraftIdentity` (gguf-sha256 scheme),
`NativeContextLength`, `MtpPath` (artifact carries its own draft block →
return `model_path`), `ModelName`.

## 3. `qwen4moe/stages.{hpp,cpp}` + `qwen4moe/kernels/routed_iq.hip.cpp` — IQ execution

The only genuinely new GPU work. `ext::qwen::qwen4exp::Stages` override for
the MoE path: when `format_state != nullptr`, the executor routes through
`StageLinear`/`StageGroup`
(`qwen4exp_engine/rocm/executor_layers.cpp` `Experts`/`GatedExperts`) —
the module's stages launch:

- decode: routed IQ GEMV reading stored superblocks (per-type instantiations
  for the six IQ encodings; `expert_ff=512` = 2×256 superblocks divides
  cleanly — no flash-next-style 640 special-casing),
- prefill: routed WMMA GEMMs (port the sibling's proven
  `gsq/kernels/routed_wmma.hip.cpp` shape; its IQ2_S/IQ3_S/IQ3_XXS/IQ4_XS
  coverage matches four of our six types; IQ2_XXS/IQ2_XS need the additional
  instantiations),
- the sibling's `nan_probe.hip.cpp` pattern for finite-logit witnessing
  (owner's 2026-12-01 poison matrix: stub `AcquireWidePasses` → clean;
  checkpoint machinery + wide pass required for the poison).

Note: the runtime's own MMQ adapter refuses IQ at BOTH tiers
(`moe_vector_projection` hard-rejects outside {Q4_K,Q5_K,Q5_1,Q8_0};
`Executor::Experts` tiled switch whitelists the same four) even though the
vendored llama.cpp MMQ has IQ tile layouts — hence module-owned kernels
rather than host entry points.

## 4. `qwen4moe/provider.cpp` + `extension.cpp` — registration

Mirror the sibling: `qwen4moe_flavors_register` (entry), provider register with
key `gguf:qwen4exp-qwen4moe`, `create()` →
`CreateQwen4expTextRunner(Traits(), rocm::Ops(), options, stages, weights,
error)` via the injection overload
(`src/families/qwen/qwen4exp_engine/runner.hpp:65`). `speculative: []` in
the manifest until §1's MTP extension lands, then `["mtp"]` +
`draft_options` like the in-tree provider.

## 5. Upstream patch (separate PR to gufo-org/gufo) — unlocks the K_M builds

Small, benefits everyone, NOT this module (in-tree claims those files
first): PLE binder list += `Q5_0`/`Q5_1` with n-gram row decoding
(`DequantizeQ5_0`/`DequantizeQ5_1` already exported), `FormatOf` +=
`Q5_0 {32,22}`, `NgramTable::Open` decoder table += the two types. Then
AD-Q4_K_M/AD-Q5_K_M are native. The same patch would unblock SC117
UD-Q5_K_XL (shard-2 PLE Q5_1 — probed 2026-12-10, docs/FLAVORS.md).

## 6. Build + run cells (owner-gated)

1. Explicit build authorization + quiet window (no resident slot —
   `gufo extension install` compiles HIP; OOM history 2026-11-25).
2. `GUFO=~/projects/personal/gufo/build/release/gufo
   GUFO_SDK_DIR=~/projects/personal/gufo/build/release/sdk
   ./scripts/build.sh` (guard loop inside).
3. `gufo diagnose --section extensions` → provider available.
4. llama-swap control slot → AD-IQ4_XS first, then AD-IQ3_S, then the IQ2
   pair (no speculative). Cold unique-nonce run cell each; finite logits;
   only then mark matrix cells measured.
5. Heretic slot swap (owner decides quant + download).
6. Sibling-repo candidates (probed 2026-12-10, docs/FLAVORS.md — owner
   decides downloads): SC117 UD-IQ4_XS / UD-Q4_K_M (trunk + MTP; require
   the token_embd Q5_K binder commit to survive owner review), then UD-Q2_K_XL
   / UD-Q3_K_XL **trunk-only** (no `--mtp-model` — blk.40 Q4_K, §1
   correction). ISTA GSQ-RCO tiers are not candidates until §7 lands.

## 7. Sibling-repo gap inventory (SC117 abliterated-UD + ISTA GSQ-RCO, 2026-12-10)

Evidence and per-tier verdicts: docs/FLAVORS.md. No run cells — nothing
from either repo has been served.

- **SC117 UD-IQ2_XS**: IQ2_XS×48 experts — the † gap (binder expert list +
  kernel `WeightType` + codebook arms). Same work as §3's IQ2 pair.
- **SC117 UD-Q2_K_XL / UD-Q3_K_XL**: trunk-bindable today (zero code);
  MTP blocked on blk.40 Q4_K — §1 correction (needs an upstream re-encode
  arm or a module-side dense route, not a binder-list edit).
- **SC117 UD-Q5_K_XL**: upstream-blocked on PLE Q5_1 — §5's patch fixes
  it; afterwards the in-tree provider serves it and the module never sees
  the file.
- **ISTA GSQ-RCO (all four tiers)**: claimed, bind-blocked on, in
  increasing order of work: (a) IQ2_XS/IQ2_XXS † gap; (b) IQ1_S/IQ1_M
  experts; (c) IQ4_XS/Q4_K *dense* attention tensors (attn_qkv_gate,
  ssm_out, attn_q, attn_output; 22–55/tier) — outside every binder dense
  list and no dense decode path exists (the host's dense WMQ path
  instantiates Q8_0 only; the module's flavor route is expert-only);
  (d) output.weight Q5_K (IQ2_S tier) — one-line list addition once
  (a)–(c) close (the host upload already accepts Q5_K); (e) blk.40 Q4_K
  MTP (§1 correction). What already works: claim gate, token_embd BF16,
  the n-gram PLE file convention (BF16/Q8_0 both bind; link the ngram
  file as `-00002-of-00002.gguf` per the repo README), output_hc BF16
  mixers, F32 norms.

  **Kernel sources for (a)+(b) — correction 2026-12-10 (owner pointer).**
  An earlier revision of this section said IQ1_S/IQ1_M had "no kernel
  anywhere"; that was wrong about the device-side implementations. The
  gufo host's vendored tree already carries the vec-dot kernels:
  `src/families/qwen/qwen4exp_mmq/vecdotq.hpp` defines
  `vec_dot_iq2_xxs/iq2_xs/iq2_s/iq3_xxs/iq3_s/iq1_s/iq1_m/iq4_nl/iq4_xs_q8_1`
  (:952–1261), and `mmq.hpp`'s x-side layout switch covers
  IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS/IQ3_S/IQ1_S/IQ4_XS/IQ4_NL (:92–101, with an
  IQ2_XXS routed-MoE width-tuning comment). What is missing is
  dispatch/instantiation: the host instantiates `mul_mat_q_case` for
  {Q8_0, Q4_K, Q5_1, Q5_K, Q6_K} only (`qwen4exp_mmq.hip.cpp:877–885`)
  and the MMVQ vec-dot dispatch routes {Q5_1, Q8_0, Q4_K, Q5_K, Q6_K}
  only (`mmvq.hip.cpp:294–310`). The proven port source is the **ds41
  extension** (github.com/franzmoca/ds41-gufo-extension, v0.7.0): its
  `kernels/rocm/mmq/mmvq.hip.cpp` dispatches vec-dot for every gap type
  including IQ1_M, and `kernels/rocm/mmq/ds41_mmq.hip.cpp` instantiates
  `mul_mat_q_case` for IQ1_S/IQ1_M/IQ2_XXS/IQ2_XS (+IQ3_S …) with widths
  tuned on "IQ1_S/IQ1_M/IQ2_XXS experts, 2048-token batches" (:167). The
  sibling `qwen38_flash_next_flavors` repo names the same source for its
  own ISTA pre-flight (docs/FLAVORS.md: "All six exist in the ds41
  extension's `mmq` dispatch, which is where a port would start" — their
  six: IQ2_XXS, IQ2_XS, IQ1_M, Q3_K, Q4_0, Q5_0) and serves an ISTA
  GSQ-RCO Coder build end-to-end on flash-next (recipe-family precedent
  on a different model layer). Two port paths: (a) upstream — add the
  instantiations and widen the whitelists; (b) module-side — extend the
  routed `WeightType` + codebooks + arms with ds41's tables (the
  sibling's routed_wmma pattern; expert_ff 512 divides cleanly). Neither
  path covers (c) dense attention or (e) MTP Q4_K — those remain open as
  stated. Verdicts do not move: nothing is instantiated or served today.
- **No action needed**: SC117 UD-Q4_K_XL (container-identical to the
  resident), UD-Q6_K_XL, UD-Q8_K_XL — in-tree native by gate analysis
  (header-verified, not run; UD-Q4_K_XL rests on the resident's proven
  service, values differ).
