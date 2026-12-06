#ifndef GUFO_EXT_QWEN4MOE_PROBE_HPP_
#define GUFO_EXT_QWEN4MOE_PROBE_HPP_

#include <string>

#include <gufo/ext/gguf_reader.hpp>

namespace gufo::ext::qwen4moe {

/// Whether an opened reader describes an AtomicChat imatrix-ladder artifact
/// of Qwen4-35B-A3B: the qwen4 architecture at the 2048-wide stream
/// with at least one trunk routed-expert projection in a codebook encoding
/// the in-tree provider's probe rejects (IQ2_XXS..IQ4_XS). Mirrors the
/// gate structure of src/models/qwen4_35b_a3b/probe.cpp, including its
/// leading-zero and trunk-layer parsing rules.
///
/// Deliberately narrow: AD-Q4_K_M/AD-Q5_K_M pass the in-tree probe (their
/// experts are whitelisted) and are claimed by the built-in provider first
/// — no module failover exists after a claim — so they are NOT claimed
/// here; their PLE gap is an upstream fix (TODO.md §5).
[[nodiscard]] bool IsQwen4moeFlavorGguf(const core::GgufReader& reader);

/// Path convenience: opens `path` (unsized tensors allowed, as the serving
/// backend does) and applies IsQwen4moeFlavorGguf. Clears `error` on a clean
/// "not a flavor artifact".
[[nodiscard]] bool IsQwen4moeFlavorArtifact(const std::string& path,
                                         std::string* error);

}  // namespace gufo::ext::qwen4moe

#endif  // GUFO_EXT_QWEN4MOE_PROBE_HPP_
