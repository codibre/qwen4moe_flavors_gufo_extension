#ifndef GUFO_EXT_QWEN4MOE_KERNELS_ROWS_HPP_
#define GUFO_EXT_QWEN4MOE_KERNELS_ROWS_HPP_

// Route compaction for the flavor MoE path.

#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstddef>

namespace gufo::ext::qwen4moe::wmma {

/// Decode/verify batches (n_tokens <= 16) never fill expert_counts: the
/// host keeps those passes on its vector route and skips the histogram.
/// The flavor WMMA kernels need the bucketed maps anyway, so build them
/// here — same 16-row padded-bucket contract as the host's own
/// RoutedPadBounds + RoutedScatter, fed straight from `ids`.
void DecodeRoutes(const std::int32_t* ids, std::uint32_t* counts,
                  std::int32_t* pad_bounds, std::int32_t* cursors,
                  std::int32_t* rows_token, std::int32_t* rows_slot,
                  std::uint32_t slots, std::uint32_t k,
                  std::uint32_t n_experts, hipStream_t stream);

/// F32 -> F16 conversion of the Linear path's activation rows, written into
/// the module's own scratch. The host's shared x_half is carved per executor
/// scratch (T * max_half_cols); a wide flavor conversion (the 4096-wide
/// ssm_out input on Qwen4-35B-A3B) can exceed the x_half of the scratch a
/// pass actually runs on, so the module converts into a buffer sized for the
/// widest pass instead of relying on the host's.
void ConvertF32ToF16(const float* x, void* out, std::size_t count,
                     hipStream_t stream);

}  // namespace gufo::ext::qwen4moe::wmma

#endif  // GUFO_EXT_QWEN4MOE_KERNELS_ROWS_HPP_
