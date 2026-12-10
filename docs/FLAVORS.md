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

**Re-read 2026-12-10 at gufo `main@4b577b51`** (the module's 0.2.0 era) —
current state, for the sibling-repo sections below: the expert binder list
also carries `BF16` (host comment: UD-Q8_K_XL ships BF16 routed experts in
its MTP block, re-encoded as Q8_0 at upload); the tiled expert switch
gained `Q6_K` (`qwen4exp_mmq_q6_K_moe_raw`); `moe_vector_projection`
accepts `Q6_K` when non-gated (the gated fused path stays
`{Q4_K,Q5_K,Q8_0}`); `CopyAsQ8_0`'s guard and `EncodeRowsAsQ8` carry an
explicit `Q5_K` arm. The probe whitelist, `FormatOf` and the PLE binder
list are unchanged. The tables above remain as dated (`ea6831f`).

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

## SC117/Qwen4-35B-A3B-abliterated-UD-GGUF (probed 2026-12-10)

Direct tensor-transplant abliteration of the unsloth UD ladder (repo card:
834/912 tensors byte-identical to official unsloth; the 78 residual-stream
write projections in L8–L33 are requantized after abliteration back to the
exact original per-layer GGML types; all nine shard-1 files carry the
2026-12-07 official MTP `blk.40` sync). Nine tiers × 2 shards (shard-2 =
the PLE table alone), plus `mmproj-BF16.gguf` (host-handled vision
projector, out of module scope) and a rank-2 LoRA (not a gufo serving
path). Probed with the vendored range probe (`scripts/gguf_range_probe.py`,
24 MiB windows, non-206 Range refused; no gufo binary involved). Gates re-read at gufo
`main@4b577b51` (deltas vs `ea6831f`: see the note above). Repo sha
`57285de7` (2026-12-09; the repo has since moved to `79a1c6ec`,
2026-12-10 — a README-only note about a Windows file-lock case and an
MTP-patch digest mismatch; weight file sizes re-verified unchanged
against the HF listing).

Shared metadata (all nine shard-1 headers): the full claim-gate block —
arch `qwen4exp` / embd 2048 / block_count 41 / nextn 1 / expert_count 256
(8 used) / expert_ff 512 / ctx 1048576 — passes everywhere; 911 tensors per
shard-1, `split.tensors.count` 912 (shard-2 carries
`per_layer_token_embd.weight` [128, 160003584] alone).

### Container identity with the resident model (UD-Q4_K_XL)

UD-Q4_K_XL shard-1 is 911/911 identical (name+shape+type) to the resident
unsloth UD-Q4_K_XL shard this box serves in-tree today — 24,719,106,144 B
both — and shard-2 matches likewise (11,520,258,240 B, PLE IQ4_NL [128,
160003584]). The files are **not** byte-identical: 78 tensors differ in
value (the abliteration). The in-tree verdict for UD-Q4_K_XL rests on the
resident's proven service path, not on a run of the SC117 file; the module
binds as-stored and never interprets values beyond quantization decoding,
so the claim/bind surface is unaffected either way.

### Per-tier results

Trunk experts = 120 tensors (40 layers × 3). blk.40 = the 30-tensor MTP
block (17 quant + 11 F32 + 2 BF16 indexer), uniform across all tiers
except UD-Q8_K_XL (BF16). PLE = shard-2 type.

| Tier | shard-1 (B) | Trunk experts | token_embd | output | PLE (s2) | blk.40 | Verdict |
|---|---|---|---|---|---|---|---|
| UD-Q4_K_XL | 24,719,106,144 | Q4_K×48 Q5_K×48 Q6_K×24 | IQ4_NL | Q6_K | IQ4_NL | Q5_K | **in-tree native** — container-identical to the resident; SC117 file itself not run |
| UD-Q6_K_XL | 30,450,999,392 | Q6_K×120 | Q8_0 | Q8_0 | Q8_0 | Q8_0 | **in-tree native** — gate analysis; not run |
| UD-Q8_K_XL | 40,530,169,952 | Q8_0×120 | Q8_0 | Q8_0 | Q8_0 | BF16 | **in-tree native** — the host's upload code names this container (BF16 MTP experts → CopyAsQ8_0; BF16×322 trunk dense → HalfProjection); not run |
| UD-Q5_K_XL | 27,838,636,640 | Q5_K×64 Q6_K×56 | Q6_K | Q8_0 | **Q5_1** | Q6_K | **blocked upstream** — in-tree probe claims it (experts whitelisted); PLE Q5_1 fails the host PLE binder `{IQ4_NL,Q8_0,BF16}`; the module never sees the file (TODO §5 patch would fix) |
| UD-IQ4_XS | 20,516,282,464 | IQ4_XS×80 Q4_K×40 | **Q5_K** | Q6_K | IQ4_NL | Q5_K | **module — PROVEN 2026-12-10** (128k cell: 1,721.7 t/s @ 131,048, MTP 2/2, nonce witness `stop`; docs/BENCHMARKS.md) |
| UD-Q4_K_M | 23,664,328,800 | IQ4_XS×16 Q4_K×48 Q5_K×48 Q6_K×8 | **Q5_K** | Q8_0 | IQ4_NL | Q5_K | **module — bindable incl. MTP** with the same admission; not run |
| UD-Q2_K_XL | 16,161,538,144 | IQ3_XXS×80 IQ3_S×24 IQ4_XS×16 | IQ4_NL | Q6_K | IQ4_NL | **Q4_K** | **module — trunk-bindable today; MTP blocked**; not run |
| UD-Q3_K_XL | 19,360,743,520 | IQ3_S×48 IQ4_XS×32 Q4_K×40 | IQ4_NL | Q6_K | IQ4_NL | **Q4_K** | **module — trunk-bindable today; MTP blocked**; not run |
| UD-IQ2_XS | 12,954,108,000 | IQ2_S×56 **IQ2_XS×48** IQ3_XXS×16 | IQ4_NL | Q6_K | IQ4_NL | **Q4_K** | **module — claimed; bind blocked** † (IQ2_XS outside binder expert list + kernel enum; blk.40 Q4_K too) |

Notes:

- "Q4_K_M" branding is misleading: UD-Q4_K_M carries IQ4_XS on 16 expert
  tensors → the in-tree probe rejects it → module artifact (the
  AD-Q4_K_M-Compact-v2 pattern). UD-Q4_K_XL is all-whitelisted → in-tree.
- UD-IQ4_XS / UD-Q4_K_M blk.40 is identical to the resident's MTP block
  (Q5_K experts×3 + Q5_K×14 + F32×11 + BF16×2), resident-proven with MTP
  (the #1454 arms ran UD-Q4_K_XL+MTP natively). Their only bind gap was
  token_embd Q5_K — admitted bind-side; the device copy rides the
  runtime's existing `CopyAsQ8_0` upload (guard + `EncodeRowsAsQ8`
  already carry Q5_K; the same path re-encodes every IQ4_NL/Q6_K embedding
  in-tree today, the resident included). Flagged for owner review against
  the as-stored rule (PR body); Q4_0 remains refused (TODO §1).
- UD-Q2_K_XL / UD-Q3_K_XL / UD-IQ2_XS blk.40 is Q4_K: the host's MTP
  upload re-encodes Q5_K only (`SplitMtpProjection`, `Stack`,
  `CopyF32`→`UploadWidened`) and the dense kernels decode neither Q4_K nor
  Q5_K/Q6_K — a binder-list-only Q4_K extension would bind and then meet
  an undecodable device type (TODO §1 correction). Trunk-only serving
  (no `--mtp-model`) is unaffected — MTP is opt-in at serve time, and a
  requested MTP block fails cleanly at bind.
- Expert-trio routing: UD-IQ4_XS is IQ4_XS/Q4_K on every trunk layer →
  every trio routes through the module's kernels (kIQ4_XS/kQ4_K arms,
  AD-IQ4_XS-proven). UD-Q4_K_M mixes: 8 IQ4_XS/Q5_K trios route
  module-side, 32 Q4_K/Q5_K/Q6_K trios stay on the host MMQ path (Q6_K:
  tiled `q6_K_moe_raw` + non-gated `moe_vec` at `4b577b51`; the resident's
  own Q6_K×24 experts are served in-tree today).
- UD-Q5_K_XL is the one tier whose *experts* would bind in-tree (Q5_K/Q6_K
  whitelisted) — it dies on the PLE table only. Same class as AtomicChat
  AD-Q5_K_M/AD-Q6-Quality; TODO §5 is the fix, not this module.
- The repo's `mtp_patch/` directory (`apply_mtp_patch.py` + per-tier
  `.bin`) ships the 2026-12-07 official MTP sync artifacts; the published
  shard-1 files already carry the synced `blk.40` (card: 30/30 MTP
  matched, ±0 B — confirmed present in all nine shard-1 headers here), and
  gufo reads the embedded block natively (nextn rule) — no patch step
  applies.
- Shard-2 PLE types: IQ4_NL for six tiers, Q5_1 for UD-Q5_K_XL (the
  upstream block; 15,360,344,256 B), Q8_0 for UD-Q6_K_XL/UD-Q8_K_XL
  (21,760,487,616 B).

## ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF (probed 2026-12-10)

Non-uniform GSQ/RCO allocations of Qwen4-35B-A3B (per-tensor quant types
chosen by gradient search under a size budget; arXiv 2604.18556 /
2605.00649, IST-DASLab). Four tiers × 2 shards, where shard-2 is the
shared n-gram PLE table shipped separately — `ngram/Qwen4-35B-A3B-ngram-BF16.gguf`
(40,960,917,696 B) or `-ngram-Q8_0.gguf` (21,760,487,616 B); the repo
README instructs linking it as `-00002-of-00002.gguf`, the same split
convention as the AtomicChat split-ple artifacts (`split.tensors.count`
912 ✓, shard-2 = `per_layer_token_embd.weight` [128, 160003584]).
token_embd is BF16 in every build. Probed with the vendored range probe;
every shard-1 wire census cross-checks **911/911 against the repo's own
per-tensor allocation files** (`tensor-allocation/*.rco-allocation.txt`) —
name+type, zero diffs on all four tiers (the allocation files are
published, so this evidence is durable). Repo sha `5ad37d06` (2026-12-08).

Shared metadata: the same claim-gate block as every other artifact
(`qwen4exp`/2048/41/nextn 1/256 experts (8 used)/512 expert_ff/ctx 1M).
The module's probe claims all four tiers (IQ2_S/IQ3_S/IQ3_XXS trunk
experts ∈ flavor encodings); the in-tree probe rejects all four.

### Per-tier results

| Tier | shard-1 (B) | Trunk experts (bindable ✓ / blocked) | token_embd | output | PLE | blk.40 | Verdict |
|---|---|---|---|---|---|---|---|
| IQ3_S (3.50 bpw) | 16,613,949,728 | ✓ IQ3_S×91 IQ3_XXS×16 IQ2_S×5 · IQ2_XS×2 IQ2_XXS×4 † IQ1_M×2 ✗ | BF16 | Q6_K | ngram ✓ | Q4_K | **claimed; bind blocked** |
| IQ3_XXS (3.25) | 15,537,914,144 | ✓ IQ3_S×66 IQ3_XXS×10 IQ2_S×22 · IQ2_XS×9 IQ2_XXS×11 † IQ1_M×2 ✗ | BF16 | Q6_K | ngram ✓ | Q4_K | **claimed; bind blocked** |
| Q2_K_XL (3.00) | 14,462,927,136 | ✓ IQ3_S×44 IQ3_XXS×5 IQ2_S×28 · IQ2_XS×19 IQ2_XXS×21 † IQ1_S×3 ✗ | BF16 | Q6_K | ngram ✓ | Q4_K | **claimed; bind blocked** |
| IQ2_S (2.75) | 13,386,391,840 | ✓ IQ3_S×30 IQ3_XXS×2 IQ2_S×15 · IQ2_XS×28 IQ2_XXS×33 † IQ1_M×6 IQ1_S×6 ✗ | BF16 | **Q5_K** | ngram ✓ | Q4_K | **claimed; bind blocked** |

Trunk dense in every tier: Q8_0×280–286, Q5_K×23–39, Q6_K×2–13, BF16×73,
F32×323 — all bindable — plus **IQ4_XS×10–36 and Q4_K×12–19 on dense
attention tensors** (`attn_qkv_gate`, `ssm_out`, `attn_q`, `attn_output`),
which no binder list admits and no decode path exists for. blk.40 is the
uniform 30-tensor Q4_K MTP block in all four tiers.

### Bind gap inventory (what "support" would require, in work order)

1. **IQ2_XS / IQ2_XXS experts** — the known † gap: `format.hpp` geometry +
   claim predicate exist; the binder expert list, kernel `WeightType` and
   the codebook arms do not. TODO §3 work (2–33 tensors/tier). Kernel
   source for this and gap 2: see the correction note in TODO §7 — the
   host's vendored `vecdotq.hpp` already carries the device-side
   implementations; ds41's mmq dispatch is the proven port source.
2. **IQ1_S / IQ1_M experts** — no geometry, no claim entry, no binder
   entry in this module or the host's qwen4exp lists; 2–6 tensors per
   tier, but each blocks its tier alone. Correction 2026-12-10: the
   device-side vec-dot implementations *do* exist in the host's vendored
   tree (`qwen4exp_mmq/vecdotq.hpp` `vec_dot_iq1_s_q8_1` :1157 /
   `vec_dot_iq1_m_q8_1` :1190, plus IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS/IQ3_S/
   IQ4_NL/IQ4_XS) — the gap is dispatch/instantiation (the host
   instantiates `mul_mat_q_case` for {Q8_0,Q4_K,Q5_1,Q5_K,Q6_K} only,
   `qwen4exp_mmq.hip.cpp:877–885`; the MMVQ dispatch routes five types
   only, `mmvq.hip.cpp:294–310`). Proven port source: the ds41 extension
   (github.com/franzmoca/ds41-gufo-extension — `mmvq.hip.cpp` dispatches
   every gap type incl. IQ1_M; `ds41_mmq.hip.cpp` instantiates
   `mul_mat_q_case` for IQ1_S/IQ1_M/IQ2_XXS/IQ2_XS, widths tuned on
   routed-MoE batches). The sibling qwen38_flash_next_flavors docs name
   the same source. Full note: TODO §7.
3. **IQ4_XS / Q4_K dense attention tensors** (22–55 per tier) — outside
   every binder dense list (host and module), and no dense decode path
   exists for them anywhere: the host's dense kernels decode
   Q8_0/F16/BF16/F32 (+ Q5_K/Q6_K via upload re-encode), and the module's
   flavor route is expert-only (`RouteFlavorExperts`; `RejectFormat`
   refuses format_state outside stage-run projections). Needs a dense
   flavor route or upstream dense IQ4_XS/Q4_K decode.
4. **output.weight Q5_K** (IQ2_S tier only) — outside the output dense
   list; a one-line list addition once 1–3 close (the host upload already
   accepts Q5_K via `CopyAsQ8_0`).
5. **blk.40 Q4_K MTP** (all tiers) — the §1 correction blocker: no host
   re-encode for Q4_K draft tensors.

What already works for these artifacts: the claim gate, token_embd BF16,
the n-gram PLE file convention (BF16 and Q8_0 are both in the PLE lists and
the host `NgramTable::Open` reads them natively), the `output_hc` BF16
mixers and the F32 norms. **No tier of this repo is servable today, and
nothing here has been run** — the verdicts are bind-surface analysis. The
repo's `mtp-patch/patch_mtp.py` (SHA-256-checked) targets pre-2026-12-07
downloads; the published files already carry the synced `blk.40` (present
in all four shard-1 headers, confirmed here).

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
