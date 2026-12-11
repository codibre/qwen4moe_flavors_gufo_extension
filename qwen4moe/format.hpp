#ifndef GUFO_EXT_QWEN4MOE_FORMAT_HPP_
#define GUFO_EXT_QWEN4MOE_FORMAT_HPP_

// Storage geometry of the AtomicChat imatrix ladder for Qwen4-35B-A3B
// ("qwen4moe flavors"): the codebook expert quantizations (IQ2_XXS..IQ4_XS)
// the in-tree qwen4_35b_a3b probe rejects, and the Q4_0/Q4_1 PLE tables
// its NgramTable cannot open. Sizes match ggml's block_iq*/block_q4*
// layouts byte for byte (cross-checked against the vendored
// qwen4_mmq/ggml-common.h static_asserts and the sibling module's
// qwen4moe/format.hpp).
//
// The runtime (gufo::models::qwen4_35b_a3b) sizes and binds the formats of its
// own checkpoints (src/families/qwen/qwen4_model/weights.cpp); these
// are the additional encodings only this module's binding, upload and
// routed kernels read.

#include <cstddef>
#include <cstdint>

#include <gufo/ext/gguf_reader.hpp>

namespace gufo::ext::qwen4moe {

struct FlavorFormat {
  std::uint32_t block;  ///< Elements per block.
  std::uint32_t bytes;  ///< Encoded bytes per block.
};

/// Geometry of every flavor encoding; zero block for types not read here.
[[nodiscard]] constexpr FlavorFormat FlavorFormatOf(
    core::GgmlType type) noexcept {
  switch (type) {
    case core::GgmlType::kIQ2_XXS:
      return {256, 66};
    case core::GgmlType::kIQ2_XS:
      return {256, 74};
    case core::GgmlType::kIQ2_S:
      return {256, 82};
    case core::GgmlType::kIQ3_XXS:
      return {256, 98};
    case core::GgmlType::kIQ3_S:
      return {256, 110};
    // Byte counts cross-checked against the host geometry authority
    // (qwen4exp_ggml_stubs.h: IQ1_S -> 50, IQ1_M -> 56; ggml_blck_size
    // -> 256 for both) and ds41's expert_block_bytes table. Inert until
    // claim+binder+kernel land per type (§8 items 3–5, no half-states).
    case core::GgmlType::kIQ1_S:
      return {256, 50};
    case core::GgmlType::kIQ1_M:
      return {256, 56};
    case core::GgmlType::kIQ4_XS:
      return {256, 136};
    case core::GgmlType::kQ4_0:
      return {32, 18};
    case core::GgmlType::kQ4_1:
      return {32, 20};
    case core::GgmlType::kQ5_0:
      return {32, 22};
    case core::GgmlType::kQ5_1:
      return {32, 24};
    default:
      return {0, 0};
  }
}

/// A routed expert projection encoded in a codebook quantization: the
/// module's claim signal. The in-tree probe whitelist is
/// {Q4_K, Q5_K, Q6_K, Q5_1, Q8_0} (src/models/qwen4_35b_a3b/probe.cpp);
/// qwen4:2048 trunk experts outside it land here. Note the runtime's
/// expert kernels refuse these types at BOTH tiers (tiled prefill switch
/// and moe_vector_projection), which is why the module owns the routed
/// IQ kernels rather than the host's MMQ adapter.
[[nodiscard]] constexpr bool IsFlavorExpertEncoding(
    core::GgmlType t) noexcept {
  switch (t) {
    case core::GgmlType::kIQ2_XXS:
    case core::GgmlType::kIQ2_XS:
    case core::GgmlType::kIQ2_S:
    case core::GgmlType::kIQ3_XXS:
    case core::GgmlType::kIQ3_S:
    case core::GgmlType::kIQ4_XS:
    case core::GgmlType::kIQ1_S:
    case core::GgmlType::kIQ1_M:
      return true;
    default:
      return false;
  }
}

/// Dense (non-expert) projections the runtime's dense kernels cannot serve:
/// IQ4_XS is absent from the runtime's FormatOf, so a device tensor of that
/// type sizes to zero bytes; Q4_K dense errors above the draft-head width
/// (its runtime arms are the decode GEMV and the draft-head moe_vec). The
/// ISTA GSQ-RCO rungs scatter attention projections (attn_qkv_gate, ssm_out,
/// attn_q, attn_output) in both. RouteFlavorDense attaches a FlavorState to
/// them so the runtime uploads the stored bytes through this module's weight
/// source and executes them through the routed WMMA kernels, which already
/// decode IQ4_XS and Q4_K — as-stored, at every width, with no quant support
/// added to the gufo base. Only stage-run projections may carry a
/// FlavorState: the runtime's Copy/CopyF32/SplitMtpProjection reject it
/// (rocm/device_model.cpp), so mixers, eh_proj and the PLE table keep their
/// as-stored route.
[[nodiscard]] constexpr bool IsFlavorDenseEncoding(core::GgmlType t) noexcept {
  return t == core::GgmlType::kIQ4_XS || t == core::GgmlType::kQ4_K;
}

/// PLE table encodings the host NgramTable::Open refuses (it reads IQ4_NL,
/// Q8_0, BF16) but OpenEncoded with a row decoder serves. Q5_0/Q5_1 are
/// listed for completeness: they belong to the upstream patch for
/// AD-Q4_K_M/AD-Q5_K_M (those files are claimed by the in-tree probe
/// first and never reach a module).
[[nodiscard]] constexpr bool IsFlavorPleEncoding(core::GgmlType t) noexcept {
  return t == core::GgmlType::kQ4_0 || t == core::GgmlType::kQ4_1 ||
         t == core::GgmlType::kQ5_0 || t == core::GgmlType::kQ5_1;
}

/// token_embd encoding outside the host binder list {Q8_0, IQ4_NL, Q6_K,
/// BF16, F16, F32}: dequantized to Q8_0 at bind time — the embedding
/// lookup is not a stage-run projection and RejectFormat refuses
/// format_state outside them (rocm/device_model.cpp); the host's own
/// CopyAsQ8_0 for Q6_K / dense Q5_K is the precedent. Owner review
/// flagged in TODO.md §1.
[[nodiscard]] constexpr bool IsFlavorTokenEmbedding(
    core::GgmlType t) noexcept {
  return t == core::GgmlType::kQ4_0;
}

/// Encoded bytes of a `cols`-element row in a flavor format; 0 when
/// `cols` is not a whole number of blocks or the type is not a flavor
/// format.
[[nodiscard]] constexpr std::size_t FlavorRowBytes(core::GgmlType type,
                                                   std::uint64_t cols) noexcept {
  const FlavorFormat f = FlavorFormatOf(type);
  if (f.block == 0 || cols % f.block != 0) {
    return 0;
  }
  return static_cast<std::size_t>(cols / f.block) * f.bytes;
}

/// The `format_state` the binding attaches to every routed expert
/// projection of a flavor checkpoint (all three of gate/up/down, so the
/// MoE stage sees one route for the expert FFN at every batch width),
/// kept alive beside the device copy. The MoE stage reads the stored
/// GgmlType and launches the matching routed kernel.
struct FlavorState {
  core::GgmlType type;
};

/// The stored type of an uploaded flavor tensor; kF32 when absent.
[[nodiscard]] inline core::GgmlType FlavorType(
    const void* format_state) noexcept {
  return format_state == nullptr
             ? core::GgmlType::kF32
             : static_cast<const FlavorState*>(format_state)->type;
}

}  // namespace gufo::ext::qwen4moe

#endif  // GUFO_EXT_QWEN4MOE_FORMAT_HPP_
