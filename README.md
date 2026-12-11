# qwen4moe_flavors — AtomicChat Qwen4-35B-A3B-Uncensored imatrix ladder for gufo

A gufo extension **module** that serves the [AtomicChat
Qwen4-35B-A3B-Uncensored-GGUF](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF)
codebook ("IQ") builds of Qwen4-35B-A3B on the in-tree `qwen4_35b_a3b`
runtime, which refuses them by design.

> **STATUS: 0.1.0 released and tagged (`v0.1.0`); first runtime cell
> PROVEN.** The full module is written: claim probe, flavor binder, weight
> source (OpenEncoded PLE decoders), MoE stage override and the routed IQ
> WMMA kernels — ported from the proven `qwen38_flash_next_flavors` 0.3.0
> seams and adapted to the host model layer. **Era (see below): 0.1.0
> targets `c88477e` (pre-refactor gufo, v0.40.0 and earlier); 0.2.0
> re-targets the shared-engine era (gufo v0.41.0+, issue #1) — built,
> linked and dlopen-verified against a v0.41.0-era host (Extension API
> 0.3.76, provider `available`); no run cell yet on the new era.**
> AD-IQ4_XS (**Uncensored** repo) was served end-to-end through llama-swap
> on 2026-12-05 and re-run with embedded-nextn MTP on 2026-12-06 — curves
> in [docs/BENCHMARKS.md](docs/BENCHMARKS.md), on the 0.1.0 era. Every
> other cell is header/gate analysis only: "not tested" means exactly
> that. Base-repo compatibility (probed 2026-12-06) is documented below
> the matrix.

## Supported models (0.3.0)

Verified end-to-end on stock gufo `main@09ab80f1` (Extension API 0.3.88),
served through llama-swap with MTP on (2026-12-11):

| Model | Artifact (shards) | MTP | 131k cell (prefill / decode) |
|---|---|---|---|
| SC117 abliterated-UD | `UD-IQ4_XS` (2) | sidecar (recommended); embedded fallback | 1,713.6 / 60.9 t/s · draft 2/2 |
| ISTA-DASLab GSQ-RCO | `IQ3_S` (2 + ngram PLE) | **sidecar required** | 1,555.5 / 54.5 t/s · draft 2/2 |
| ISTA-DASLab GSQ-RCO | `IQ3_XXS` (2 + ngram PLE) | **sidecar required** | 1,503.4 / 53.6 t/s · draft 2/2 |

AtomicChat AD-IQ4_XS (0.1.0/0.2.0) remains served by this module; its
embedded MTP works as before. Benchmark record (witness table + the
historical 131k cells): [docs/BENCHMARKS.md](docs/BENCHMARKS.md). The table
above cites short-form witness probes (nonce echo + live MTP counters),
not 131k cells.

## MTP usage — read this before filing an issue

The provider declares `speculative_defaults = mtp`, so artifacts served by
this module get MTP **by default**. Per family:

**Recommended mode for every model here: the sidecar.** One 2.0 GB file
serves every Qwen4-35B-A3B trunk in this extension, whatever its
quantization:

```bash
# one-time download
hf download unsloth/Qwen4-35B-A3B-GGUF \
    MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf --local-dir .

gufo serve llm --model <model-shard-1.gguf> --speculative mtp \
    --mtp-model mtp-Qwen4-35B-A3B-Q8_0.gguf --context 135168
```

**Why we don't use default (embedded) MTP — and why we won't invest in
it:**

1. *It doesn't work where it matters.* Every ISTA GSQ-RCO tier (and
   SC117 UD-Q2_K_XL / UD-Q3_K_XL, the AtomicChat IQ2 pair) embeds their
   MTP block (`blk.40`) as **Q4_K**. Stock gufo's batched dense path
   (`DenseBatch`) has no Q4_K arm above decode width, and the MTP draft
   catch-up runs it at prompt width — so embedded MTP fails on the first
   request with `unsupported qwen4exp embedding format`. The extension
   cannot fix this from module side: those draft tensors are produced
   host-side and reject flavor binding. A base-side fix would mean new
   wide-row quantized kernels inside gufo — against this project's
   extension-only architecture. Not an investment we will make.
2. *The sidecar is the mode that works for those tiers — not a speed
   claim.* The official Q8_0 sidecar runs entirely on stock-supported
   paths, and the MTP head is trunk-quantization agnostic: one sidecar
   file serves every Qwen4-35B-A3B trunk regardless of the trunk's
   quant. We do **not** claim a decode-speed advantage over embedded MTP;
   the sidecar is the recommended mode because embedded MTP is
   unavailable on the Q4_K tiers (point 1) and it keeps one uniform path.
   Where embedded MTP does work (SC117 UD-IQ4_XS, whose `blk.40` is Q5_K
   and rides the runtime's re-encode), it stays a supported fallback.

Without `--mtp-model` (and without `--speculative mtp`), every model here
also serves trunk-only — that always works today.

Rule of thumb: `blk.40` in Q8_0/Q5_K/Q6_K → embedded MTP works as a
fallback. `blk.40` in Q4_K → sidecar required. An issue saying "default
MTP doesn't work for ISTA" is the known stock-gufo limitation above, not
a module defect — the sidecar command is the fix.

## Verdict matrix (verified 2026-12-05)

Method: HTTP-Range GGUF header probes of every published weight file
(`~/.hermes/cache/scratch/probe-qwen4moe/`, per-file histograms in
[docs/FLAVORS.md](docs/FLAVORS.md)) against the exact gates read from
gufo `main@ea6831f`:

- probe whitelist `kExpertFormats = {Q4_K, Q5_K, Q6_K, Q5_1, Q8_0}`
  (`src/models/qwen4_35b_a3b/probe.cpp`)
- `FormatOf = {F32, F16, BF16, Q8_0, Q5_1, IQ4_NL, Q4_K, Q5_K, Q6_K}`
  (`src/families/qwen/qwen4exp_model/weights.cpp`)
- binder lists: experts `{Q4_K,Q5_K,Q6_K,Q5_1,Q8_0}`, token_embd
  `{Q8_0,IQ4_NL,Q6_K,BF16,F16,F32}`, PLE `{IQ4_NL,Q8_0,BF16}` (same file)

| Build | Size | Trunk experts (gate/up · down) | PLE | token_embd | nextn | Verdict |
|---|---|---|---|---|---|---|
| AD-Q6_K (2 shards) | 54.1 GB | Q6_K+Q8_0 | Q8_0 | Q8_0 | Q6_K/Q8_0/F32/BF16 | **NATIVE** — in-tree serves it today |
| Q8_0 (2 shards) | 60.0 GB | Q8_0 | Q8_0 | Q8_0 | Q8_0/F32/BF16 | **NATIVE** — in-tree serves it today |
| AD-Q5_K_M | 43.7 GB | Q5_K+Q6_K | **Q5_1** | Q8_0 | Q8_0 | **blocked upstream** — in-tree probe claims it, bind then fails on the PLE list; a module never sees the file (no failover after claim) |
| AD-Q4_K_M | 38.6 GB | Q4_K+Q5_K+Q6_K | **Q5_0** | Q8_0 | Q8_0 | **blocked upstream** — same; Q5_0 is not even in `FormatOf` |
| AD-IQ4_XS | 35.4 GB | IQ4_XS+Q5_K · Q4_K+Q5_K | **Q4_1** | Q8_0 | Q8_0 → MTP host-bindable | **this module** |
| AD-IQ3_S | 31.1 GB | IQ3_S+IQ4_XS · IQ4_XS+Q4_K | **Q4_0** | Q8_0 | Q8_0 → MTP host-bindable | **this module** |
| AD-IQ2_XS | 24.2 GB | IQ2_XS+IQ2_S · IQ3_XXS+… | **Q4_0** | **Q4_0** | Q4_K → MTP needs binder extension | **this module — claimed; bind blocked in 0.1.0** † |
| AD-IQ2_XXS | 23.1 GB | IQ2_XXS+IQ2_XS · IQ2_S+IQ2_XS | **Q4_0** | **Q4_0** | Q4_K → MTP needs binder extension | **this module — claimed; bind blocked in 0.1.0** † |

Every artifact is `qwen4exp` / embd 2048 / 41 blocks / nextn 1 / 256 experts
(8 used) / ctx 1048576 — the architecture gate passes; only the storage
formats differ from the in-tree whitelist. The imatrix ladders mix types
*within* one build (e.g. AD-IQ2_XXS: gate/up `IQ2_XXS×30+IQ2_XS×10`, down
`IQ2_XS×30+IQ2_S×10`), so the binder attaches a per-tensor `FlavorState`.

† **IQ2-pair caveat (0.1.0; updated 0.3.0).** The probe *claims*
AD-IQ2_XXS/AD-IQ2_XS, but the binder cannot *bind* them: their
`token_embd`/PLE **Q4_0** is refused by the as-stored rule (see
Architecture below; TODO.md §1), so those files fail at bind after a
successful claim. *0.3.0 update:* the §8 port added the binder entries and
routed-kernel arms for IQ2_XXS/IQ2_XS/IQ1_S/IQ1_M — the expert half of the
caveat is closed; the Q4_0 embedding/PLE refusal is the remaining blocker.
AD-IQ3_S/AD-IQ4_XS have no such gap — every type they store is in the
binder lists and the kernel enum.

### Why the K_M builds are not this module's job

Provider dispatch is first-claim-wins with no failover after a claim
(`src/runtime/.../inference_backend.cpp` probes each registered provider in
order and calls `create()` once). The in-tree `qwen4_35b_a3b` probe accepts
AD-Q4_K_M/AD-Q5_K_M (their experts are all whitelisted), so those files are
claimed by the built-in provider *before* any module is consulted — and its
binder then fails on the PLE table. A module cannot rescue them. The fix
belongs upstream and is small: add `Q5_0`/`Q5_1` to the PLE binder list with
n-gram row decoding (`DequantizeQ5_0`/`DequantizeQ5_1` are already exported
by the runtime) and `Q5_0` to `FormatOf`. See TODO.md §5.

## Base-repo compatibility — AtomicChat/Qwen4-35B-A3B-GGUF (probed 2026-12-06)

The base (non-abliterated) repo publishes the same four IQ-ladder rungs
plus refits, Quality builds and PLE splits. Method: the same HTTP-Range GGUF
header probes over **all 28 published weight artifacts** (40 files; shard-2
PLE tables included), tensor-table diffs against the Uncensored probes, and
the same gate reading (the in-tree gates were re-verified identical at the
module's pinned era `c88477e` and at `ea6831f`). Per-file evidence:
[docs/FLAVORS.md](docs/FLAVORS.md).

**Testing scope (read first):** the only runtime-proven cell of this
extension is **Uncensored AD-IQ4_XS** (llama-swap, 2026-12-05/06). No
base-repo file has been run. Everything below is container-level
compatibility from header analysis — not a run cell.

### The ladder rungs are container-identical across repos

| Rung | Size (both repos) | Base vs Uncensored | Module verdict (0.1.0) | Runtime cell |
|---|---|---|---|---|
| AD-IQ4_XS | 35,430,220,064 B | 912/912 tensors identical (name+shape+type) | bindable incl. MTP | **PROVEN** via the Uncensored twin |
| AD-IQ3_S | 31,088,349,472 B | 912/912 identical | bindable incl. MTP | not run |
| AD-IQ2_XS | 24,229,947,680 B | 912/912 identical | claimed; bind blocked † | not run |
| AD-IQ2_XXS | 23,139,428,640 B | 912/912 identical | claimed; bind blocked † | not run |

"Identical" = the same 912 tensors by name, shape and storage type, at the
same file size. The files are **not** byte-identical — the Uncensored model
is the abliterated ladder, so weight *values* differ. The module binds
as-stored and never interprets values beyond quantization decoding, so the
claim/bind surface is unaffected; that is why the proven cell transfers as
*container* compatibility. (AD-Q4_K_M, AD-Q5_K_M, AD-Q6_K and Q8_0 merge
identically across repos too, modulo shard packaging.)

### Every base-repo artifact

Verdicts are 0.1.0 gate outcomes from header analysis; none is
runtime-tested. † = the IQ2-pair caveat above.

| Artifact | Size (B) | Verdict | Why |
|---|---|---|---|
| AD-IQ4_XS-v2 | 35,428,143,392 | module-bindable | experts IQ4_XS/Q4_K/Q5_K; token_embd Q8_0; PLE IQ4_NL (v1's Q4_1 refit); nextn Q8_0 |
| AD-Q4_K_M-Compact-v2 | 36,015,345,952 | module-bindable | a "Q4_K_M" build that is really a module artifact: IQ4_XS on 9 gate/up layers (0/14/17/18/20/22/23/26/39); rest bindable; PLE IQ4_NL |
| AD-IQ2_XXS-Text | 23,135,234,336 | claimed; bind blocked † | ladder variant of AD-IQ2_XXS (some gates IQ2_XS; HF README: experimental MTP-off build) — same gaps |
| AD-IQ2-Quality | 23,395,432,736 | claimed; bind blocked | PLE **Q2_0** only — experts and token_embd IQ4_NL are bindable |
| AD-IQ2-Quality-v2 | 23,393,335,584 | claimed; bind blocked | IQ2_XXS×2 @ layer 0 + PLE Q2_0 |
| AD-IQ2-Quality-v3 (split) | 17,633,206,560 + 5,760,129,216 | claimed; bind blocked | IQ2_XXS×2 @ layer 0 + shard-2 PLE Q2_0 |
| AD-IQ1-Quality | 21,271,187,744 | claimed; bind blocked | IQ1_S×13 experts + token_embd Q4_0 + PLE Q2_0 |
| AD-IQ1-Quality-v2 | 21,271,187,744 | claimed; bind blocked | IQ1_S×13 + IQ2_XS×17 + IQ2_XXS×2 @ L0 experts + token_embd Q4_0 + PLE Q2_0 |
| AD-IQ1-Quality-v3 (split) | 15,511,058,720 + 5,760,129,216 | claimed; bind blocked | same as v2; shard-2 PLE Q2_0 |
| AD-IQ1-Quality-v4 (split) | 15,511,058,720 + 5,760,129,216 | claimed; bind blocked | same as v3 |
| AD-IQ1-PLE4-Mixed-v1 (split) | 9,750,634,592 + 11,520,258,240 | claimed; bind blocked | IQ1_M/IQ1_S/IQ2_XS/IQ2_XXS experts (+Q3_K in blk.40); token_embd IQ4_NL and shard-2 PLE IQ4_NL fine |
| AD-IQ2-PLE4-Mixed-v1 (split) | 11,870,666,848 + 11,520,258,240 | claimed; bind blocked | IQ2_XXS trunk experts (+Q3_K in blk.40); PLE IQ4_NL fine |
| AD-IQ2_XS-PLE (split) | 12,709,689,632 + 11,520,258,240 | claimed; bind blocked † | IQ2_XS experts + token_embd Q4_0; shard-2 PLE Q4_0 is bindable |
| AD-Q4-Quality (single) | 36,230,934,816 | in-tree native | experts Q4_K/Q5_K; PLE IQ4_NL |
| AD-Q4-Quality (split) | 24,710,676,768 + 11,520,258,240 | in-tree native | same; shard-2 PLE IQ4_NL |
| AD-Q4_K_M-v2 | 38,575,968,544 | in-tree native | PLE refit Q5_0→IQ4_NL — v1's upstream block is gone |
| AD-Q4_K_M-Compact | 36,016,656,672 | in-tree native | experts Q4_K/Q5_K/Q6_K; PLE IQ4_NL |
| AD-Q5-Quality (split) | 31,664,685,344 + 11,520,258,240 | in-tree native | experts Q5_K/Q6_K; shard-2 PLE IQ4_NL |
| AD-Q6_K (single file) | 54,142,177,568 | in-tree native | experts Q6_K/Q8_0; PLE Q8_0 (Uncensored repo ships 2 shards — merged table identical) |
| Q8_0 (2 shards) | 38,232,744,032 + 21,760,487,648 | in-tree native | experts Q8_0; shard-2 PLE Q8_0 |
| AD-Q4_K_M | 38,576,714,016 | blocked upstream | PLE **Q5_0** ∉ host PLE binder (TODO §5 patch) |
| AD-Q5_K_M | 43,652,587,808 | blocked upstream | PLE **Q5_1** ∉ host PLE binder |
| AD-Q6-Quality (split) | 36,820,926,752 + 15,360,344,256 | blocked upstream | shard-2 PLE **Q5_1** — note: the HF README's recommended 52 GB pick |
| BF16 (3 shards) | 44,729,995,392 + 44,568,844,736 + 23,512,147,776 | not claimed by either | BF16 experts ∉ in-tree whitelist; not a codebook flavor — the reference build is unservable by gufo today |

Q2_0 (ggml type 42) has no geometry in `FormatOf`/`FlavorFormatOf` and no
n-gram row decoder — a hard bind fail, not a slowdown. The TODO §5 upstream
patch (PLE binder += Q5_0/Q5_1 with row decoding) would unblock all three
upstream-blocked rows. The mmproj files (BF16/F16) are host-handled vision projectors, out of module scope; both repos publish them.

## Sibling-repo compatibility — SC117 abliterated-UD + ISTA GSQ-RCO (probed 2026-12-10)

Two more Qwen4-35B-A3B GGUF families, probed with the same method (HTTP
Range headers via the vendored `scripts/gguf_range_probe.py`; gates re-read
at gufo `main@4b577b51`; the ISTA censuses cross-check 911/911 against the
repo's own published per-tensor allocation files). Per-file evidence:
[docs/FLAVORS.md](docs/FLAVORS.md).

**Testing scope (updated 2026-12-10): SC117 UD-IQ4_XS and ISTA IQ3_S /
IQ3_XXS HAVE been run.** SC117 UD-IQ4_XS first earned a 128k prefill
cell on the dec08 binary with embedded MTP (PROVEN, same-day morning —
numbers in [docs/BENCHMARKS.md](docs/BENCHMARKS.md)); all three were
then re-verified end-to-end on stock gufo `09ab80f1` + this module with
the official MTP sidecar (nonces echoed exact; see Supported models
above). Every other tier remains header/gate analysis: "not run" means
exactly that.

### SC117/Qwen4-35B-A3B-abliterated-UD-GGUF — nine tiers

The unsloth UD ladder, tensor-transplant abliterated (834/912 tensors
byte-identical to official unsloth; the 78 abliterated tensors are L8–L33
residual-stream writes requantized back to their original types).

| Tier(s) | Verdict | Why |
|---|---|---|
| UD-Q4_K_XL | **in-tree native** | container-identical (911/911 name+shape+type, same sizes both shards) to this box's resident unsloth UD-Q4_K_XL — values differ, files not byte-identical; the SC117 file itself not run |
| UD-Q6_K_XL · UD-Q8_K_XL | **in-tree native** | every type inside the in-tree bind lists and the execution whitelist at `4b577b51` (Q6_K experts: tiled `q6_K_moe_raw` + non-gated `moe_vec`; UD-Q8_K_XL's BF16 MTP experts and BF16 dense are named in the host's own upload code); not run |
| UD-Q5_K_XL | **blocked upstream** | in-tree probe claims it (experts whitelisted); PLE **Q5_1** fails the host PLE binder — the TODO §5 patch would fix; the module never sees the file |
| UD-IQ4_XS | **this module — PROVEN (2026-12-10)** | 128k cold prefill cell through llama-swap (`sc117_iq4xs`): **1,721.7 t/s** @ 131,048 prompt tokens, MTP draft 2/2, `cache_reuse=none`, nonce-echo content witness `finish_reason=stop` — the runtime proof of the token_embd **Q5_K** admission (bind-side; the device copy rides the host's existing `CopyAsQ8_0`, no module-side conversion — pending owner review against the as-stored rule). Re-verified on stock gufo `09ab80f1` with the official sidecar MTP (2026-12-11): 1,713.6/60.9 t/s, draft 2/2. Harness + numbers: [docs/BENCHMARKS.md](docs/BENCHMARKS.md) |
| UD-Q4_K_M | **this module — bindable incl. MTP** | same token_embd Q5_K admission path as UD-IQ4_XS (proven on its sibling rung); not run |
| UD-Q2_K_XL · UD-Q3_K_XL | **this module — trunk-bindable today** | every trunk type in the binder lists + kernel enum; blk.40 is Q4_K → embedded MTP unsupported on stock gufo; **use the official sidecar** (`--mtp-model`, see MTP usage) or serve trunk-only; not run |
| UD-IQ2_XS | **this module — claimed; bind blocked** † | IQ2_XS expert arms + binder entries now exist (§8 port, 0.3.0); the rung was not re-verified — Q4_0 token_embd/PLE may still trip the as-stored refusal (docs/FLAVORS.md); blk.40 Q4_K → sidecar per MTP usage; not run |

### ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF — four tiers

Non-uniform GSQ/RCO allocations (arXiv 2604.18556 / 2605.00649); the n-gram
PLE ships as a separate file that the repo README links as shard 2 (the
established split convention — its BF16/Q8_0 table binds fine). token_embd
BF16 in every build.

| Tier | Verdict | Why |
|---|---|---|
| IQ3_S · IQ3_XXS | **this module — verified in 0.3.0** | served end-to-end on stock gufo `09ab80f1` 2026-12-11: scattered IQ4_XS/Q4_K dense attention rides the module's dense flavor route; MTP via the official unsloth sidecar (embedded blk.40 Q4_K is a stock-gufo `DenseBatch` limitation — see MTP usage above) |
| Q2_K_XL · IQ2_S | this module — claimed; unverified in 0.3.0 | expert arms for IQ2_XXS/IQ2_XS/IQ1_S/IQ1_M + the dense route + sidecar MTP are in place; these rungs were not bind-verified or served in 0.3.0 (the FLAVORS inventory still lists Q5_K output at the IQ2_S tier); blk.40 Q4_K → sidecar per MTP usage. Gap inventory: docs/FLAVORS.md + TODO §7 |

† — the IQ2-pair caveat above. "Claimed; bind blocked" follows the matrix
convention: these files fail *after* a successful claim and there is no
failover, so they stay unserved until the gaps close. The `mtp_patch/`
directories in both repos target llama.cpp-side MTP patching of pre-2026-12-07
downloads; the published shard-1 files already carry the synced `blk.40`
(verified present in every header probed here), and gufo reads the embedded
block natively — no patch step applies. The mmproj files are host-handled
vision projectors, out of module scope, as in both AtomicChat repos.

## Architecture

Thin **host-dependent module** (the shape the store's
`qwen38_flash_next_flavors` 0.3.0 converged on), not a vendored fork:

- `depends: ["qwen4_35b_a3b"]` — the unified gufo binary builds that model
  into the host (`build/release/sdk/host-extensions.cmake` records both
  exports), so the module imports the runtime: container, config, tokenizer,
  attention, shared experts, sampler, speculative engine, disk cache.
- The module adds only what the runtime refuses: the flavor **probe**
  (claim), **binder** (IQ experts + Q4_0/Q4_1 PLE + Q4_0 token_embd),
  **weight source** (`ext::qwen::qwen4exp::WeightSource`, injecting through
  `CreateQwen4expTextRunner(traits, ops, options, stages, weights, error)`),
  **MoE stage override** and **routed IQ kernels** that read the stored
  encodings as-is (`TensorRef::format_state` + `FlavorState`, the documented
  seam in `src/families/qwen/qwen4exp_engine/weight_source.hpp`).
- PLE: `NgramTable::OpenEncoded` with `DequantizeQ4_0`/`DequantizeQ4_1` row
  decoders (both exported by the runtime; `OpenEncoded` exists at
  `src/families/qwen/qwen4exp_model/ngram.hpp:102`).
- token_embd `Q4_0` (AD-IQ2_XXS/IQ2_XS): **refused** by the shipped binder
  (accepted set `{Q8_0, IQ4_NL, Q6_K, BF16, F16, F32}`). The earlier
  dequant-to-Q8_0-at-bind idea was deliberately NOT shipped — converting
  weights at load time is against the owner's as-stored hard rule. An
  as-stored embedding route (the host's own `CopyAsQ8_0` for Q6_K/dense-Q5_K
  is the precedent, plus a `format_state` path `RejectFormat` would admit)
  is flagged in TODO.md §1 for owner review.
- Expert geometry is friendly here: `expert_ff = 512` divides the 256-element
  IQ superblock exactly (Flash-Next's 640 does not — which is why the sibling
  module needed special-casing; this port does not).

### Build context

The SDK stand-in for `gufo::qwen4_35b_a3b` records **no include
directories** (only `cxx_std_20`; the `_hip` export adds ROCm paths), and
`qwen4_35b_a3b` publishes no `include/gufo/ext/.../models/` surface the way
flash_next does. The module therefore builds **against the gufo checkout**
(like the sibling's `build-gufo/`), where the in-tree export carries
`${PROJECT_SOURCE_DIR}` for dependents (acknowledged TODO in
`src/models/qwen4_35b_a3b/extension.cmake`). `scripts/build.sh` takes
`GUFO=` (binary) and `GUFO_SDK_DIR=`.

The module is stamped with the host build identity (`0.1.0:3d78aa40…` for
the installed binary) and refuses to load into a different gufo build —
rebuild after every gufo update (`gufo extension update`).

### Era pinning

A module is loaded by the binary that serves it, and its identity stamp
pins it to that build: **0.2.0 targets the shared-engine era** — gufo
v0.41.0 and later (refactor #1628, which moved the model layer into
`src/families/qwen/qwen4exp_{engine,model,kernels,mmq}`). The sources use
`gufo::ext::qwen::qwen4exp::{Stages, WeightSource, …}`,
`gufo::models::qwen4exp::{Config, ModelWeights, NgramTable, …}` and
`CreateQwen4expTextRunner(Traits(), rocm::Ops(), options, stages, weights,
error)`; the per-model adapters stay at `gufo::models::qwen4_35b_a3b`
(`traits.hpp`, `kernels/rocm/model_ops.hpp` — still exported by the host).

**Pre-refactor gufo (v0.40.0 and earlier, Extension API 0.3.67) needs
0.1.0** — its sources are pinned to the `c88477e` era (per-model exports,
`CreateQwen4TextRunner`). The registry `api_version` floor (`>= 0.3.67`)
admits both eras — the schema cannot express an upper bound (tracked
upstream: gufo-org/gufo-extension#56) — so `extension.cmake` carries a
configure-time era probe: a checkout without
`src/families/qwen/qwen4exp_engine/stages.hpp` fails configure immediately
with the refusal and the 0.1.0 pointer, instead of compiling for minutes
into missing-header failures (issue #1).

The re-port was mechanical, and is recorded here for the next era bump:
namespaces `ext::qwen::qwen4` → `qwen4exp`, `models::qwen4_35b_a3b` →
`models::qwen4exp`, include paths `src/models/qwen4_35b_a3b/*` →
`src/families/qwen/qwen4exp_{engine,model}/*`, and the runner factory gains
`Traits(), rocm::Ops()` parameters. The seams were verified near-identical
across #1628 (the old and new binder `weights.cpp` differ by 0 semantic
lines after namespace normalization); the new `Stages` hooks
(`kNoDecodeGraphs`, `kNoDecodeOverlap`, `kReduceOutputs`) are additive —
this module does not use them.

## Serving plan (heretic)

- **Today, zero new code**: point the heretic slot at **AD-Q6_K** (54.1 GB)
  or **Q8_0** (60.0 GB) — native.
- **With this module**: AD-IQ4_XS (35.4 GB) is the recommended first run
  cell — best IQ quality whose MTP block (`Q8_0` nextn) binds through the
  host — and it is the one PROVEN cell (Uncensored repo, 2026-12-05/06).
  AD-IQ3_S second (header-bindable, not yet run). The IQ2 pair is claimed
  but **not servable in 0.1.0** (bind blocked — matrix caveat †); it needs
  the binder/kernel/token_embd gaps (TODO §1) closed before any run cell,
  MTP included.
- Slot hygiene per owner rules: all traffic through llama-swap
  (`127.0.0.1:8642`), `--cache-ram-bytes off` (the checkpoint-capture path
  is where the sibling's host NaN was born; RAM-off keeps it dormant),
  never `--cache-disk`, module build only in a guarded quiet window.

## Preflight before any "works" claim

1. Guarded build (`scripts/build.sh`, `MemAvailable` guard loop,
   `CMAKE_BUILD_PARALLEL_LEVEL` ≤ 4, `nice -n 19`) — needs explicit owner
   authorization and no resident slot (`gufo extension install` compiles).
2. `gufo diagnose --section extensions` shows provider `available`.
3. Control slot in llama-swap pointing at the artifact; **never** serve
   directly, never touch the slot under test from another session.
4. Run cell: cold unique-nonce prompt + generation through llama-swap;
   finite logits (the sibling's `nan_probe` pattern); MTP acceptance where
   declared. Only then does a matrix cell move from "not tested" to measured.

## Layout

```
extension.json          manifest (depends qwen4_35b_a3b; provider qwen4moe-flavors)
extension.cmake         host-dependent targets (full intended source list)
scripts/build.sh        guarded module build + install
scripts/gguf_range_probe.py  range-limited GGUF header probe (evidence tooling; docs/FLAVORS.md)
qwen4moe/format.hpp        flavor geometry (verified block sizes) + FlavorState
qwen4moe/probe.{hpp,cpp}   claim predicate (complete)
docs/FLAVORS.md         per-file probe evidence + gate citations
TODO.md                 implementation plan, file by file
```

## Provenance

Weights: AtomicChat's abliterated (scale 1.8) imatrix ladder of
Qwen4-35B-A3B (Apache-2.0 base), converted at their pinned llama.cpp
`72a780e6`. Engine seams: gufo (MIT). See NOTICE.md.
