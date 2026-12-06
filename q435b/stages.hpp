#ifndef GUFO_EXT_Q435B_STAGES_HPP_
#define GUFO_EXT_Q435B_STAGES_HPP_

// The flavor stages: the host's qwen4exp pipeline with the overrides
// that keep layers whose routed experts carry a q435b::FlavorState on the
// codebook path. The MoE FFN routes through the WMMA GEMMs in
// q435b/kernels, and so do the bare Linear/LinearGroup calls — the MTP
// verify and cache catch-up passes reach the experts as single
// projections, where the runtime's own stages reject a custom format.
// Everything else — dense and attention projections, the shared expert,
// routing, the epilogue, the draft head — is the runtime's own.

#include <memory>
#include <string>

#include <src/families/qwen/qwen4exp_engine/stages.hpp>

namespace gufo::ext::q435b {

/// Stages for a pruned ("flavor") artifact: defaults everywhere, the WMMA
/// flavor MoE on the layers that need it.
[[nodiscard]] std::unique_ptr<::gufo::ext::qwen::qwen4exp::Stages>
CreateQ435bStages(std::string* error);

}  // namespace gufo::ext::q435b

#endif  // GUFO_EXT_Q435B_STAGES_HPP_
