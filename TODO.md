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
- MTP: IQ3_S/IQ4_XS nextn is `Q8_0` → host `MtpWeights::Bind` works
  unchanged. IQ2_XXS/IQ2_XS nextn eh_proj/hc_head is `Q4_K` → extend the
  MTP dense list in the module's `BindMtp` (`Q4_K ∈ FormatOf`, just not in
  the host's `{Q8_0,Q6_K,BF16,F16,F32}`).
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
AD-Q4_K_M/AD-Q5_K_M are native.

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
