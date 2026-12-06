# qwen4moe_flavors — AtomicChat Qwen4-35B-A3B-Uncensored imatrix ladder for gufo

A gufo extension **module** that serves the [AtomicChat
Qwen4-35B-A3B-Uncensored-GGUF](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF)
codebook ("IQ") builds of Qwen4-35B-A3B on the in-tree `qwen4_35b_a3b`
runtime, which refuses them by design.

> **STATUS: implementation ported (0.1.0), era-pinned to the running
> binary.** The full module is written: claim probe, flavor binder, weight
> source (OpenEncoded PLE decoders), MoE stage override and the routed IQ
> WMMA kernels — ported from the proven `qwen38_flash_next_flavors` 0.3.0
> seams and adapted to the host model layer. All six TUs syntax-gate clean
> against the pinned era. **Era pinning (see below): the sources target
> `c88477e`, the era the installed gufo binary was built from.** Nothing
> here has been run yet — no cell below is "tested" until a run through
> llama-swap proves it.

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
| AD-IQ2_XS | 24.2 GB | IQ2_XS+IQ2_S · IQ3_XXS+… | **Q4_0** | **Q4_0** | Q4_K → MTP needs binder extension | **this module** |
| AD-IQ2_XXS | 23.1 GB | IQ2_XXS+IQ2_XS · IQ2_S+IQ2_XS | **Q4_0** | **Q4_0** | Q4_K → MTP needs binder extension | **this module** |

Every artifact is `qwen4exp` / embd 2048 / 41 blocks / nextn 1 / 256 experts
(8 used) / ctx 1048576 — the architecture gate passes; only the storage
formats differ from the in-tree whitelist. The imatrix ladders mix types
*within* one build (e.g. AD-IQ2_XXS: gate/up `IQ2_XXS×30+IQ2_XS×10`, down
`IQ2_XS×30+IQ2_S×10`), so the binder attaches a per-tensor `FlavorState`.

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
- token_embd `Q4_0` (AD-IQ2_XXS/IQ2_XS): dequantized to Q8_0 **at bind
  time** — the embedding lookup is not a stage-run projection and
  `RejectFormat` refuses `format_state` outside them
  (`device_model.cpp`); the host's own `CopyAsQ8_0` for Q6_K/dense-Q5_K is
  the precedent. Flagged in TODO.md §1 for owner review against the
  native-as-stored rule.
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

The installed binary (`build/release/gufo`, built 2026-12-04) predates the
shared-engine refactor (#1628, in `main` after `c88477e`): its exported
surface is the per-model era — `gufo::models::qwen4_35b_a3b::{Config,
ModelWeights, NgramTable, …}`, `gufo::ext::qwen::qwen4::{Stages,
WeightSource, DefaultStages}` and
`CreateQwen4TextRunner(options, stages, weights, error)`. A module is
loaded by the binary that serves it, so the sources are pinned to a
`c88477e` worktree (`GUFO_CHECKOUT`). When gufo is rebuilt from `main`,
re-port mechanically — the seams were verified near-identical across the
refactor (the old and new binder `weights.cpp` differ by 0 semantic lines
after namespace normalization): namespaces `ext::qwen::qwen4` →
`qwen4exp`, `models::qwen4_35b_a3b` → `models::qwen4exp`, include paths,
and the factory gains `Traits(), rocm::Ops()` parameters.

## Serving plan (heretic)

- **Today, zero new code**: point the heretic slot at **AD-Q6_K** (54.1 GB)
  or **Q8_0** (60.0 GB) — native.
- **With this module**: AD-IQ4_XS (35.4 GB) is the recommended first run
  cell — best IQ quality whose MTP block (`Q8_0` nextn) binds through the
  host. AD-IQ3_S second. The IQ2 pair runs without `--speculative` until the
  MTP binder extension (TODO §1) lands.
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
qwen4moe/format.hpp        flavor geometry (verified block sizes) + FlavorState
qwen4moe/probe.{hpp,cpp}   claim predicate (complete)
docs/FLAVORS.md         per-file probe evidence + gate citations
TODO.md                 implementation plan, file by file
```

## Provenance

Weights: AtomicChat's abliterated (scale 1.8) imatrix ladder of
Qwen4-35B-A3B (Apache-2.0 base), converted at their pinned llama.cpp
`72a780e6`. Engine seams: gufo (MIT). See NOTICE.md.
