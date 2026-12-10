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
  Expert-kernel port plan for gaps (a)+(b): §8.
- **No action needed**: SC117 UD-Q4_K_XL (container-identical to the
  resident), UD-Q6_K_XL, UD-Q8_K_XL — in-tree native by gate analysis
  (header-verified, not run; UD-Q4_K_XL rests on the resident's proven
  service, values differ).

## 8. ISTA expert-kernel port (ds41 → qwen4moe routed kernels) — plan only

Status 2026-12-10: branch `feat/ista-kernel-port`, stacked on
`feat/sc117-ista-compat` (§7 lives there). **Owner direction
(2026-12-10): code items 1–6 (geometry, codebooks, claim, binder,
kernels, differential gate) are GO — declared, no objection; builds and
run cells stay behind the owner gates (item 7). Dense decision recorded
below: route (b) — real upstream kernels, no re-encoding.** Goal: close
the expert-level gaps that
block SC117 UD-IQ2_XS and every ISTA GSQ-RCO tier: routed experts stored
as IQ2_XXS, IQ2_XS (†: geometry + claim exist; binder/kernel missing)
and IQ1_S, IQ1_M (geometry/claim/binder/kernel all new).

### What the port unlocks — and what it does not

- **SC117 UD-IQ2_XS (trunk-only)** — first validation target: everything
  else already binds (token_embd IQ4_NL, output Q6_K, PLE IQ4_NL, trunk
  dense all in lists). MTP stays blocked (blk.40 Q4_K, §1) — serve
  without `--mtp-model`. Download is an owner decision (shard-1
  12,954,108,000 B + shard-2 11,520,258,240 B).
- **AtomicChat AD-IQ2_XS/AD-IQ2_XXS** — still blocked: their token_embd
  Q4_0 refusal is the as-stored rule question (§1), not a kernel one.
- **ISTA GSQ-RCO (all four tiers)** — needs BOTH this expert port AND
  the §7(c) dense-attention kernels. §7(c) is decided (owner,
  2026-12-10): **route (b) — real upstream kernels for dense IQ4_XS/Q4_K,
  no upload-time re-encoding** ("Quants are all about using less
  memory"); audit + work items 8–10 below. MTP stays trunk-only-skipped
  (blk.40 Q4_K, §7(e)/§1) for these tiers. The dense type union across
  the two downloaded tiers is {IQ4_XS, Q4_K, Q6_K}: IQ3_XXS blk.0
  `ssm_out` is Q6_K (earlier census undercount; `alloc-IQ3_XXS.txt`) —
  Q6_K dense already rides the EXISTING binder list + CopyAsQ8_0 device
  mechanism (output-head Q6_K has HeadQ6K in-tree), so it adds no new
  kernel work; its Q8_0-device inflation (~80 MB total across layers)
  is noted for owner transparency, not re-litigated.

### Design: module-side (path A) for experts; upstream (route b) for dense

The same seam (`format_state` + StageLinear/StageGroup) and the same
pattern (the sibling's routed_wmma port, which already runs
IQ3_XXS/IQ3_S/IQ2_S/IQ4_XS) — no upstream dependency; expert_ff 512
divides the 256-element superblock cleanly. Path B for the EXPERT types
(upstream gufo — instantiate `mul_mat_q_case` for the gap types and
widen the three whitelists (`qwen4exp_mmq.hip.cpp:877–885`,
`mmvq.hip.cpp:294–310`, the `moe_vector_projection` accept set) plus the
host binder expert list; the host's vendored `vecdotq.hpp:952–1261`
already carries the device-side implementations, the missing piece is
dispatch/instantiation (§7)) remains recorded, not pursued — the owner
selected upstream for the DENSE path only (route b, below); expert path
A stands unless the owner says otherwise. (If the owner ever wants ONE
upstream PR, the expert instantiations can piggyback the dense PR —
recorded, not planned.)

### Dense-path audit (gufo main@4b577b51) + owner decision — 2026-12-10

**Decision: route (b).** Real kernels for dense IQ4_XS/Q4_K, executed
as-stored; NO upload-time re-encoding. Route (a) (extend
`CopyAsQ8_0`/`EncodeRowsAsQ8` to IQ4_XS/Q4_K dense) was proposed and
REJECTED by the owner: "Quants are all about using less memory" — a Q8_0
device copy would inflate those tensors ~2x and defeat the quant.

Audit findings (file:line on main@4b577b51):

- **Prefill wall:** `batch.cpp` `DenseBatch` (:794–802) routes
  wide-batch (>kDecodeRows=8) non-Q8_0 dense through
  `SmallGemm(EmbeddingType(type), …)`; `EmbeddingType` (:49–64) THROWS
  (`unsupported qwen4exp embedding format`) on anything but
  BF16/F16/Q8_0/F32 → IQ4_XS/Q4_K dense attention cannot prefill on any
  existing path.
- **Decode:** `executor_layers.cpp` `Dense()` has a real Q4_K branch
  (:153–176: `qwen4exp_mmq_q4_K_dense_vec_preq`, kernel guard N≤8,
  executor gate `cols % 256 == 0`, `kVecBatch=8`); its wide-batch
  fallback is draft-head-only (`draft_head_ids`).
  `qwen4exp_mmq_q6_K_dense_vec_preq` exists but is wired ONLY into
  `HeadQ6K` (:134, "Q6_K output head projection failed"). IQ4_XS has no
  dense branch anywhere. The `Dense()` tail covers F32/BF16/F16
  (hipBLAS/cublasLt) + decode-width `SmallGemm`.
- **MMQ vehicle:** the `moe_vector_projection` accept set
  (`qwen4exp_mmq.hip.cpp:355–370`) = {Q4_K, Q5_K, Q5_1, Q8_0, Q6_K
  (non-gated, no W_b)} — IQ4_XS rejected; a 1-expert fast path exists
  (`by_expert`, `n_expert_used==1`), and the draft-head fallback already
  calls `moe_vec(kQ4_K, …, n_experts=1, n_expert_used=1,
  ids=draft_head_ids)` (:167–173) — a 1-group quantized-GEMM precedent,
  but its `ids` semantics are a sparse vocab subset, NOT full-row dense
  usage (unverified — item 8). `mul_mat_q_case` is instantiated for
  {Q8_0, Q4_K, Q5_1, Q5_K, Q6_K} (:877–885); `vecdotq.hpp` carries the
  IQ4_XS device implementation (:1261) and `mmq.hpp` the x-side layouts
  → instantiation + guards are the upstream delta for dense IQ4_XS.
- **Shapes (cached census; no new GGUF parses):** hidden 2048;
  `attn_qkv_gate` [2048→12288], `ssm_out` [4096→2048]; every dense K is
  %256==0, so the decode-side gates are satisfiable as-stored.
  `output.weight` Q6_K → HeadQ6K ✓ in-tree; `token_embd` BF16 ✓.
- **Module seam:** `Dense()` checks `w.format_state != nullptr` FIRST →
  `StageLinear`, but format_state is expert-only today (binder
  `RejectFormat`); routing dense through module stages = stage redesign
  (route (c), not pursued).

**Item 8 resolved same day** (see work item 8): the dense vehicle is the
existing GENERIC `dense_impl` MMQ entry (ids_dst=null → full-row
identity), not moe_vec/MMVQ — and the host MMQ already declares cases
for every gap type except IQ1_M.

### Provenance (verified 2026-12-10)

- **ds41** (`franzmoca/ds41-gufo-extension` v0.7.0 @ `1475651`, cloned at
  `~/projects/personal/ds41-gufo-extension`):
  - `kernels/rocm/mmq/mmvq.hip.cpp:13–60` — vec-dot dispatch covering
    every gap type (IQ2_XXS/IQ2_XS/IQ1_S/IQ1_M, plus Q3_K/Q4_0/Q5_0/Q2_K).
  - `kernels/rocm/mmq/ds41_mmq.hip.cpp:1669–1675, 1736–1739, 1838` —
    `mul_mat_q_case` instantiations for IQ1_S/IQ1_M/IQ2_XXS/IQ2_XS;
    `:167` width tuning for "IQ1_S/IQ1_M/IQ2_XXS experts, 2048-token
    batches"; `:1874–1875` grid-word geometry (IQ2_XXS 256, IQ2_XS 512,
    IQ2_S 1024 two-words, IQ3_XXS 256, IQ3_S 512, IQ1 2048).
  - `kernels/rocm/mmq/vecdotq.hip.hpp` — codebook tables (byte-for-byte
    mirrors of llama.cpp).
  - `runtime/v41_dspark.cpp:319–331` — `expert_block_bytes`: Q2_K 84,
    Q4_K 144, IQ2_XXS 66, IQ2_XS 74, **IQ1_S 50**, IQ2_S 82,
    **IQ1_M 56** (bytes per 256-element superblock).
  - `kernels/rocm/ds41_expert_gemv.hip.cpp` — FP32-activation fused
    gate/up/SwiGLU + down GEMV for IQ1/IQ2/K-quant experts (alternative
    decode-structure reference).
  - `tests/mmq_typed_test.cpp`, `tools/probe/mmq_bench.cpp` — test refs.
- **gufo host** (`main@4b577b51`): `vecdotq.hpp`
  `vec_dot_iq2_xxs/iq2_xs/iq2_s/iq3_xxs/iq3_s/iq1_s/iq1_m/iq4_nl/
  iq4_xs_q8_1` (:952–1261); `mmq.hpp:92–101` x-side layouts;
  `ggml-common.h` block structs — their static_asserts are the geometry
  authority; every byte count gets cross-checked against them, never
  trusted from a table alone.
- **sibling** `qwen38_flash_next_flavors`: the routed_wmma port pattern;
  `tools/tests/q20_diff.hip.cpp` — byte-identical differential gate with
  a negative control (theirs moved 52.14% of payload bytes).

### Work items (in order; code lands only in guarded windows)

1. **Geometry** (`qwen4moe/format.hpp`): `FlavorFormatOf` += IQ1_S
   {256,50}, IQ1_M {256,56} (ds41 table; verify against the
   `block_iq1_s`/`block_iq1_m` static_asserts). IQ2_XXS {256,66} /
   IQ2_XS {256,74} already exist.
2. **Codebooks** (`qwen4moe/kernels/iq_codebooks.hpp`): exactly the
   tables the new arms need, copied byte-for-byte from ds41's
   `vecdotq.hip.hpp` / the llama.cpp reference (IQ2_XXS reuses
   `kSignsIq2xs`, already vendored; IQ2_XS/IQ1_S/IQ1_M tables —
   kgrid1024/kvalues_iq1s/kvalues_iq1m family — exact list fixed at port
   time). Never retype by hand; extend the FLAVORS.md Cross-checks
   section with size/value checks in the existing static_assert style.
3. **Claim predicate** (`qwen4moe/probe.cpp`): IQ2_XXS/IQ2_XS are already
   claimed († behavior — claim precedes bind, documented). IQ1_S/IQ1_M
   join `IsFlavorExpertEncoding` in the same change as items 4–5:
   claim + binder + kernel land per type together, no half-states.
4. **Binder** (`qwen4moe/binder.cpp`): expert list += the landed types.
5. **Kernels** (`qwen4moe/kernels/routed_wmma.{hpp,hip.cpp}`):
   `WeightType` += kIQ2_XXS/kIQ2_XS/kIQ1_S/kIQ1_M; fetch/compute arms
   following the existing IQ2_S/IQ3_S arm structure — dequant mapping
   checked against the host's `vec_dot_iq*_q8_1` implementations (same
   superblock→value mapping; activations differ — the module decodes F16
   tiles, the host vec-dots q8_1 — so the reference is the mapping, not
   the kernel text); launch switch += cases; `RoutedPairF16Kernel`
   entry dispatch where trio members need it.
6. **Differential gate** (host-side; table checks need no GPU): port the
   sibling's `q20_diff` pattern — dequantize known superblocks to
   expected values byte-for-byte, plus a negative control that flips one
   table byte. ds41's `mmq_typed_test.cpp` as the behavioral reference.
7. **Owner gates**: guarded build (`scripts/build.sh`, quiet window,
   MemAvailable guard loop) → `gufo diagnose --section extensions` →
   llama-swap control slot → run cells: SC117 UD-IQ2_XS trunk-only first
   (no dense/MTP gaps; cold unique-nonce prompt + finite logits, MTP off
   declared), then ISTA IQ3_S (fewest gap experts: 8 of 120 tensors),
   then IQ3_XXS — ISTA cells require items 8–10 landed AND built.
8. **Dense kernel-semantics audit — DONE 2026-12-10** (host source only,
   no build). Verdict: **no new kernel math needed for dense.** The host's
   vendored MMQ already carries a GENERIC dense entry:
   `qwen4exp_mmq_dense_impl<type>` (`qwen4exp_mmq.hip.cpp` :~100–199)
   builds `mmq_args` with `ids_dst=nullptr, expert_bounds=nullptr` →
   identity write-back (`dst_j = ids_dst ? ids_dst[j] : j`,
   `mmq.hpp:3116/3195`) = full-row dense GEMM, with type-generic
   sanitize (Q8_0 inline, else `qwen4exp_mmq_sanitize_f32`) and the
   type-aware `quantize_mmq_q8_1_hip` x-side. Today only
   `dense_impl<GGML_TYPE_Q8_0>` is instantiated
   (`qwen4exp_mmq_q8_0_dense`, :196–199). Kernel-side coverage for the
   needed types EXISTS: `mmq_type_traits` for Q4_K (`mmq.hpp:3308`),
   Q6_K (:3324), IQ4_XS (:3388, `VDR_IQ4_XS_Q8_1_MMQ`); `DECL_MMQ_CASE`
   extern declarations (:4294–4313) include IQ2_XXS/IQ2_XS/IQ2_S/
   IQ3_XXS/IQ3_S/IQ1_S/IQ4_NL/IQ4_XS — **IQ1_M is the one gap type
   absent from DECL_MMQ_CASE** (it has `common.hpp` type_traits :856 but
   no MMQ case/layout/tile entries) → module path A is the ONLY route
   for IQ1_M, and the case declarations make expert path B cheaper than
   the original Path-B note implied (recorded, still not pursued). The
   moe_vec/MMVQ 1-group idea is NOT the dense vehicle: MMVQ
   (`mul_mat_vec_moe_dispatch`, `mmvq.hip.cpp:1302+`) has sparse-slot
   `ids` semantics (`id_raw = ids[channel_dst + token_idx*ids_stride]`,
   :354) and a 5-type vec-dot dispatch (:293–303). **Upstream PR shape
   (item 9):** add `extern "C"` dense entries for {IQ4_XS, Q4_K, Q6_K}
   as one-liners on the existing `dense_impl` (Q8_0 pattern), export
   `mul_mat_q_case<IQ4_XS>` if the extern-template declarations need
   definitions at link (:877–885 exports 5 types), wire `DenseBatch`
   wide-batch non-Q8_0 quantized types to the new entries (replacing the
   `EmbeddingType` throw) and add the `Dense()` decode branch for
   IQ4_XS. Build-time risks to verify in the guarded window:
   `dense_impl<IQ4_XS>` links; x-side quantize covers IQ4_XS;
   DenseBatch chunk/stride wiring.
9. **Upstream gufo PR (owner-gated; as-stored only — no re-encoding)**:
   dense decode branch for IQ4_XS; wide-batch/prefill path for
   {IQ4_XS, Q4_K, Q6_K}; `mul_mat_q_case<IQ4_XS>` instantiation +
   `moe_vector_projection`/dispatch guard widening as item 8 decides;
   `DenseBatch` mapping beyond the `EmbeddingType` throw wall.
10. **Module binder dense list += {IQ4_XS, Q4_K}** (Q6_K already in) —
    lands with item 9's host build; device types as-stored; claim-gate +
    FLAVORS/README rows updated with run-cell evidence.

### Explicitly out of scope

- The dense IQ4_XS/Q4_K attention path (§7(c)) — DECIDED (route b,
  owner 2026-12-10); in scope now as work items 8–10.
- MTP Q4_K blk.40 (§7(e)/§1) — upstream re-encode arm or module dense route.
- token_embd Q4_0 as-stored route (§1) — owner review.
- Path B for the EXPERT types (upstream gufo PR) — not chosen; path A
  stands (the owner selected upstream for dense only).
- Any upload-time re-encoding of dense IQ4_XS/Q4_K — REJECTED by the
  owner (route b). The pre-existing Q5_K/Q6_K→Q8_0 CopyAsQ8_0 dense
  mechanism is untouched (out of scope, resident-proven).
- Version bump / tag / registry — owner-owned surfaces, untouched.

