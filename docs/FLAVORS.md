# Per-file probe evidence — AtomicChat Qwen4-35B-A3B-Uncensored-GGUF

Probed 2026-12-05 with the range-limited GGUF header probe
(`~/.hermes/cache/scratch/gguf_header_probe.py`; HTTP Range, ≤96 MB/file,
no gufo binary involved). Raw JSON per file in
`~/.hermes/cache/scratch/probe-qwen4moe/`. Field order per gguf spec:
name, n_dims(u32), dims(u64×n), TYPE(u32), OFFSET(u64); type enum = gguf
file-level table. The probe was validated this session against the resident
unsloth UD-Q4_K_XL shard (histogram matches the documented quant).

Shared metadata (all files, from shard 1 where sharded):
`general.architecture=qwen4exp`, `qwen4exp.embedding_length=2048`,
`block_count=41`, `nextn_predict_layers=1` (trunk = 40 layers),
`expert_count=256`, `expert_used_count=8`, `context_length=1048576`,
`tokenizer.ggml.pre=qwen4`, `tokenizer.ggml.model=gpt2`,
912 tensors per artifact.

## gufo gates applied (main@ea6831f)

- **probe** (`src/models/qwen4_35b_a3b/probe.cpp`): arch `qwen4exp` +
  embd 2048 + block_count + nextn<blocks, then EVERY trunk
  `blk.N.ffn_{gate,up,down}_exps.weight` ∈
  `{Q4_K, Q5_K, Q6_K, Q5_1, Q8_0}` else reject.
- **FormatOf** (`src/families/qwen/qwen4exp_model/weights.cpp`):
  `{F32(1,4), F16/BF16(1,2), Q8_0(32,34), Q5_1(32,24), IQ4_NL(32,18),
  Q4_K(256,144), Q5_K(256,176), Q6_K(256,210)}` — anything else sizes to
  `{0,0}` → bind fails.
- **binder lists** (same file): experts `{Q4_K,Q5_K,Q6_K,Q5_1,Q8_0}`,
  token_embd `{Q8_0,IQ4_NL,Q6_K,BF16,F16,F32}`, PLE
  `{IQ4_NL,Q8_0,BF16}`, dense `{Q8_0,Q5_K,Q6_K,BF16,F16,F32}` (layer) /
  `{Q8_0,Q6_K,BF16,F16,F32}` (output).
- **expert execution** (`qwen4exp_engine/rocm/executor_layers.cpp`):
  tiled prefill switch = `{Q4_K,Q5_K,Q5_1,Q8_0}` only; decode
  `moe_vector_projection` hard-rejects outside
  `{Q4_K,Q5_K,Q5_1,Q8_0}` (`qwen4exp_mmq.hip.cpp:355`). IQ experts fail
  BOTH tiers even though the vendored MMQ carries IQ tile layouts.

## Per-build results

### AD-IQ2_XXS (23,139,428,640 B, file_type 19) — MODULE
experts gate/up `IQ2_XXS×30 + IQ2_XS×10`, down `IQ2_XS×30 + IQ2_S×10`;
token_embd **Q4_0**; PLE **Q4_0**; output Q6_K; nextn `Q4_K×17+F32×11+BF16×2`;
dense `Q6_K×250+F32×300+Q5_K×160`.
probe: REJECT (IQ experts) → module claims. bind: FormatOf misses
IQ2_XXS/IQ2_XS/IQ2_S/Q4_0; token_embd+PLE lists miss Q4_0; MTP dense list
misses Q4_K.

### AD-IQ2_XS (24,229,947,680 B, file_type 20) — MODULE
gate/up `IQ2_S×10 + IQ2_XS×30`, down `IQ2_S×30 + IQ3_XXS×10`; token_embd
**Q4_0**; PLE **Q4_0**; output Q6_K; nextn as above. Same failure set
(+IQ3_XXS).

### AD-IQ3_S (31,088,349,472 B, file_type 26) — MODULE
gate/up `IQ3_S×30 + IQ4_XS×10`, down `IQ4_XS×30 + Q4_K×10`; token_embd
Q8_0 ✓; PLE **Q4_0**; output Q8_0; nextn **Q8_0**×17+F32×11+BF16×2 → MTP
binds through the host unchanged. dense `Q8_0×410+F32×300`.

### AD-IQ4_XS (35,430,220,064 B, file_type 30) — MODULE
gate/up `IQ4_XS×30 + Q5_K×10`, down `Q4_K×30 + Q5_K×10`; token_embd Q8_0
✓; PLE **Q4_1**; output Q8_0; nextn Q8_0 → MTP host-bindable. Recommended
first run cell (best IQ quality + simplest MTP path).

### AD-Q4_K_M (38,576,714,016 B, file_type 15) — BLOCKED UPSTREAM
gate/up `Q4_K×30 + Q5_K×10`, down `Q5_K×30 + Q6_K×10` — all whitelisted →
**in-tree probe ACCEPTS**; bind then fails: PLE **Q5_0** ∉
`{IQ4_NL,Q8_0,BF16}` and Q5_0 ∉ FormatOf (not even sizeable). No module
failover exists after a claim → upstream patch only (TODO §5).

### AD-Q5_K_M (43,652,587,808 B, file_type 17) — BLOCKED UPSTREAM
gate/up `Q5_K×30 + Q6_K×10`, down `Q6_K×40` → probe ACCEPTS; PLE **Q5_1**
∈ FormatOf but ∉ PLE binder list → bind fails. Upstream patch (TODO §5).

### AD-Q6_K (44,791,266,816 + 9,350,910,976 B, 2 shards) — NATIVE
experts `Q6_K×27+Q8_0×3` per shard-set (shard 2 carries no metadata —
split convention; shard 1 meta complete); token_embd Q8_0; PLE Q8_0;
output Q8_0; nextn `Q6_K×9+Q8_0×140+F32×91+BF16×8` (Q6_K nextn rows: the
runtime re-encodes Q6_K/dense-Q5_K via `CopyAsQ8_0`). Every type ∈
FormatOf ∩ all binder lists ∩ execution whitelist → **in-tree serves it
today**.

### Q8_0 (44,911,526,656 + 15,081,705,184 B, 2 shards) — NATIVE
experts/token_embd/PLE/output/nextn all `Q8_0` (+F32/BF16 norms) →
**in-tree serves it today**.

## Base repo — AtomicChat/Qwen4-35B-A3B-GGUF (probed 2026-12-06)

Same probe, same gates — the in-tree gate reading above was re-verified
identical at the module's pinned era `c88477e` (the shared-engine refactor
moved files, not values). Raw JSON: `~/.hermes/cache/scratch/probe-base/`
(per-file summary + `tensors-*.json`). 28 artifacts / 40 files; mmproj
excluded (host-handled). Every artifact carries the same metadata block
(arch `qwen4exp` / embd 2048 / 41 blocks / nextn 1 / vocab 248320 / ctx
1048576) — the architecture gate passes everywhere; only storage formats
differ.

### Container identity vs the Uncensored repo

Merged-across-shards tensor tables match 912/912 on name+shape+type, and
file sizes match, for: AD-IQ2_XXS, AD-IQ2_XS, AD-IQ3_S, AD-IQ4_XS,
AD-Q4_K_M, AD-Q5_K_M, AD-Q6_K (base single file vs Uncensored 2 shards)
and Q8_0 (different split points). Weight VALUES differ (the Uncensored
model is the abliterated ladder); the module binds as-stored, so the
claim/bind surface is value-independent. The files are not byte-identical.

### Shard-2 PLE tables (split-ple dirs; shard 1 carries the 911-tensor trunk)

| Build | shard-2 PLE | token_embd |
|---|---|---|
| AD-IQ2_XS-PLE | Q4_0 | Q4_0 |
| AD-IQ1-PLE4-Mixed-v1 | IQ4_NL | IQ4_NL |
| AD-IQ2-PLE4-Mixed-v1 | IQ4_NL | IQ4_NL |
| AD-IQ1-Quality-v3 / -v4 | Q2_0 (id 42) | Q4_0 |
| AD-IQ2-Quality-v3 | Q2_0 | IQ4_NL |
| AD-Q4-Quality | IQ4_NL | Q8_0 |
| AD-Q5-Quality | IQ4_NL | Q8_0 |
| AD-Q6-Quality | **Q5_1** | Q8_0 |

Q2_0 = ggml type 42 (llama.cpp `GGMLQuantizationType`): no geometry in
`FormatOf`/`FlavorFormatOf` and no n-gram row decoder → hard bind fail in
host and module alike. (The probe script's stale name table printed it
`?42`; classification was re-keyed on the raw type id.)

### Per-artifact gate facts (trunk = blk.0–39; blk.40 = MTP block)

| Artifact | Trunk experts | token_embd | PLE | blk.40 (MTP) | Verdict (0.1.0) |
|---|---|---|---|---|---|
| AD-IQ4_XS | IQ4_XS/Q4_K/Q5_K | Q8_0 | Q4_1 | nextn Q8_0+F32 | module-bindable — PROVEN via the Uncensored twin |
| AD-IQ4_XS-v2 | IQ4_XS/Q4_K/Q5_K | Q8_0 | IQ4_NL | nextn Q8_0+F32 | module-bindable — not run |
| AD-IQ3_S | IQ3_S/IQ4_XS/Q4_K | Q8_0 | Q4_0 | nextn Q8_0+F32 | module-bindable — not run |
| AD-IQ2_XS | IQ2_S/IQ2_XS/IQ3_XXS | Q4_0 | Q4_0 | nextn Q4_K+F32 | claimed; bind blocked (IQ2_XS ∉ binder+kernel; Q4_0 embd) |
| AD-IQ2_XXS | IQ2_S/IQ2_XS/IQ2_XXS | Q4_0 | Q4_0 | nextn Q4_K+F32 | claimed; bind blocked (IQ2_XXS/IQ2_XS ∉ binder+kernel; Q4_0 embd) |
| AD-IQ2_XXS-Text | IQ2_S/IQ2_XS/IQ2_XXS (some gates IQ2_XS) | Q4_0 | Q4_0 | nextn Q4_K+F32 | claimed; bind blocked (same as AD-IQ2_XXS) |
| AD-IQ2-Quality | IQ2_S/IQ3_S/IQ3_XXS/IQ4_XS/Q4_K | IQ4_NL | Q2_0 | nextn Q4_K+F32 | claimed; blocked by PLE Q2_0 only |
| AD-IQ2-Quality-v2 | + IQ2_XXS×2 @ L0 | IQ4_NL | Q2_0 | nextn Q4_K+F32 | claimed; blocked (L0 expert + PLE) |
| AD-IQ2-Quality-v3 (split) | same as v2 | IQ4_NL | Q2_0 (s2) | nextn Q4_K+F32 | claimed; blocked (L0 expert + PLE) |
| AD-IQ1-Quality | IQ1_S×13/IQ2_S/IQ3_S/IQ3_XXS/IQ4_XS/Q4_K | Q4_0 | Q2_0 | nextn Q4_K+F32 | claimed; blocked (IQ1_S + embd + PLE) |
| AD-IQ1-Quality-v2 | IQ1_S×13/IQ2_XS×17/IQ2_XXS×2 @ L0/IQ2_S/IQ3_S/IQ3_XXS/IQ4_XS/Q4_K | Q4_0 | Q2_0 | nextn Q4_K+F32 | claimed; blocked (IQ1_S/IQ2_XS/IQ2_XXS + embd + PLE) |
| AD-IQ1-Quality-v3/-v4 (splits) | same as v2 | Q4_0 | Q2_0 (s2) | nextn Q4_K+F32 | claimed; blocked (same as v2) |
| AD-IQ1-PLE4-Mixed-v1 (split) | IQ1_M/IQ1_S/IQ2_XS/IQ2_XXS | IQ4_NL | IQ4_NL (s2) | nextn Q4_K+F32; blk.40 experts Q3_K×3 | claimed; blocked (IQ1_M/IQ1_S/IQ2_XS/IQ2_XXS) |
| AD-IQ2-PLE4-Mixed-v1 (split) | IQ2_S/IQ2_XS/IQ2_XXS/IQ3_XXS | IQ4_NL | IQ4_NL (s2) | nextn Q4_K+F32; blk.40 experts Q3_K×3 | claimed; blocked (IQ2_XS/IQ2_XXS) |
| AD-IQ2_XS-PLE (split) | IQ2_S/IQ2_XS/IQ3_XXS | Q4_0 | Q4_0 (s2) | nextn Q4_K+F32 | claimed; blocked (IQ2_XS + embd) |
| AD-Q4-Quality (single+split) | Q4_K/Q5_K | Q8_0 | IQ4_NL (s2) | nextn Q5_K+F32; blk.40 experts Q5_K | in-tree native |
| AD-Q5-Quality (split) | Q5_K/Q6_K | Q8_0 | IQ4_NL (s2) | nextn Q5_K+F32; blk.40 experts Q5_K | in-tree native |
| AD-Q6-Quality (split) | Q6_K/Q8_0 | Q8_0 | **Q5_1** (s2) | nextn Q5_K+F32; blk.40 experts Q5_K | upstream-blocked (PLE Q5_1) — the HF README's recommended 52 GB pick |
| AD-Q4_K_M | Q4_K/Q5_K/Q6_K | Q8_0 | Q5_0 | nextn Q8_0+F32 | upstream-blocked (PLE Q5_0) |
| AD-Q4_K_M-v2 | Q4_K/Q5_K/Q6_K | Q8_0 | IQ4_NL | nextn Q8_0+F32 | in-tree native (PLE refit removes v1's block) |
| AD-Q4_K_M-Compact | Q4_K/Q5_K/Q6_K | Q8_0 | IQ4_NL | nextn Q8_0+F32 | in-tree native |
| AD-Q4_K_M-Compact-v2 | **IQ4_XS**×12 (gate/up @ L0/14/17/18/20/22/23/26/39)/Q4_K/Q5_K | Q8_0 | IQ4_NL | nextn Q8_0+F32 | module-bindable — not run ("Q4_K_M" branding; the in-tree probe rejects it on IQ4_XS) |
| AD-Q5_K_M | Q5_K/Q6_K | Q8_0 | Q5_1 | nextn Q8_0+F32 | upstream-blocked (PLE Q5_1) |
| AD-Q6_K (single) | Q6_K/Q8_0 | Q8_0 | Q8_0 | nextn Q8_0+F32 | in-tree native |
| Q8_0 (2 shards) | Q8_0 | Q8_0 | Q8_0 (s2) | nextn Q8_0+F32 | in-tree native |
| BF16 (3 shards) | BF16 | BF16 | BF16 (s1, 41 GB) | nextn BF16+F32 | not claimed by either (BF16 ∉ in-tree whitelist; not a flavor) |

Notes:

- The Q3_K×3 in the PLE4-Mixed builds is blk.40 only — it does not change
  any trunk verdict (those builds are blocked by IQ2-family experts anyway).
- IQ2_XXS/IQ2_XS have sizing + claim geometry in `format.hpp` but sit
  outside the binder's expert list and the kernel `WeightType` enum →
  bind blocked (README caveat †).
- In-tree verdicts assume the established split convention (the resident
  unsloth 2-shard model is served this way): shard-2 tensors resolve
  through the host reader.
- Testing scope: no base-repo file has been run. The only proven cell of
  this extension remains Uncensored AD-IQ4_XS (2026-12-05/06).

## Cross-checks

- IQ block sizes used by `qwen4moe/format.hpp` match the vendored
  `ggml-common.h` static_asserts: IQ2_XXS 2+256/8·2=66, IQ2_XS 2+64+8=74,
  IQ2_S 2+64+16=82, IQ3_XXS 2+3·32=98, IQ3_S 2+13·8+4=110, IQ4_XS
  2+2+4+128=136 (QK_K=256); Q4_0 18/32, Q4_1 20/32, Q5_0 22/32, Q5_1
  24/32 per llama.cpp and the runtime's FormatOf.
- The sibling module's `gsq/format.hpp` independently lists
  IQ3_XXS{256,98}, IQ3_S{256,110}, IQ2_S{256,82}, IQ4_XS{256,136} — agrees.
- GgmlType enum ids (`src/formats/gguf/cpp/gguf_reader.hpp:23`):
  kIQ2_XXS=16, kIQ2_XS=17, kIQ3_XXS=18, kIQ4_NL=20, kIQ3_S=21, kIQ2_S=22,
  kIQ4_XS=23 — matches the probe's type_ids on the wire.
