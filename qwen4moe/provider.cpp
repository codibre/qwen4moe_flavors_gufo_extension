// The flavor provider: serves AtomicChat imatrix-ladder Qwen4-35B-A3B
// checkpoints through the host qwen4_35b_a3b runner with the flavor weight
// source and stages. The GGUF probe recognizes trunk expert tensors in the
// codebook quantizations the in-tree provider rejects (IQ2_XXS..IQ4_XS);
// storage core cannot size every one of them, so the provider declares
// accepts_unsized_tensors and opens those files itself.
#include <algorithm>
#include <dlfcn.h>
#include <exception>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <unistd.h>
#include <utility>
#include <vector>

#include <gufo/ext/generated/qwen4moe_flavors_constants.hpp>
#include <gufo/ext/registry.hpp>
#include <gufo/ext/text.hpp>

#include "src/families/qwen/qwen4exp_engine/runner.hpp"
#include "src/models/qwen4_35b_a3b/kernels/rocm/model_ops.hpp"
#include "src/models/qwen4_35b_a3b/traits.hpp"

#include "qwen4moe/probe.hpp"
#include "qwen4moe/stages.hpp"
#include "qwen4moe/weight_source.hpp"

namespace {

namespace qwen4moe = gufo::ext::qwen4moe;
namespace generated = gufo::ext::generated::extension_qwen4moe_flavors;

bool ProbeReader(const gufo::core::GgufReader& reader) {
  return qwen4moe::IsQwen4moeFlavorGguf(reader);
}

/// A Qwen4-35B-A3B flavor directory (or shard): any `*.gguf` it contains
/// that opens as an imatrix-ladder artifact carries flavor storage.
bool Probe(std::string_view model_root) {
  try {
    const std::filesystem::path root(model_root);
    if (std::filesystem::is_regular_file(root)) {
      std::string error;
      return qwen4moe::IsQwen4moeFlavorArtifact(root.string(), &error);
    }
    std::vector<std::filesystem::path> shards;
    for (const auto& entry : std::filesystem::directory_iterator(root)) {
      if (entry.is_regular_file() && entry.path().extension() == ".gguf") {
        shards.push_back(entry.path());
      }
    }
    std::sort(shards.begin(), shards.end());
    for (const auto& shard : shards) {
      std::string error;
      if (qwen4moe::IsQwen4moeFlavorArtifact(shard.string(), &error)) {
        return true;
      }
    }
    return false;
  } catch (const std::exception&) {
    return false;
  }
}

std::shared_ptr<gufo::ext::TextModelRunner> Create(
    const gufo::ext::TextRunnerOptions& options, std::string* error) {
  std::string stages_error;
  auto stages = qwen4moe::CreateQwen4moeStages(&stages_error);
  if (stages == nullptr) {
    if (error != nullptr) {
      *error = stages_error;
    }
    return nullptr;
  }
  return ::gufo::models::qwen4exp::CreateQwen4expTextRunner(
      ::gufo::models::qwen4_35b_a3b::Traits(),
      ::gufo::models::qwen4_35b_a3b::rocm::Ops(),
      options, std::move(stages), qwen4moe::CreateQwen4moeWeightSource(), error);
}

}  // namespace

void qwen4moe_flavors_provider_register(gufo::ext::Registry& registry) {
  // Diagnostic witness (module-load diagnostics reference): registration
  // failures surface only as a swallowed stderr warning through the router
  // relay, so the entry/exit and the probe pointer's dladdr resolution land
  // in an append-only file. Gated behind GUFO_QWEN4MOE_DIAG so release
  // loads stay silent; set it to capture the witness.
  auto diag = [](const std::string& line) {
    if (::getenv("GUFO_QWEN4MOE_DIAG") == nullptr) {
      return;
    }
    if (std::FILE* f = std::fopen("/tmp/qwen4moe-module.log", "a")) {
      std::fprintf(f, "[register %d] %s\n", static_cast<int>(::getpid()),
                   line.c_str());
      std::fclose(f);
    }
  };
  diag("provider_register entered");
  Dl_info info {};
  if (dladdr(reinterpret_cast<const void*>(&ProbeReader), &info) != 0 &&
      info.dli_fname != nullptr) {
    diag(std::string("probe_gguf ptr resolves in: ") + info.dli_fname);
  }
  gufo::ext::TextProvider text;
  text.id = generated::kProvider_qwen4moe_flavors.id;
  text.probe = &Probe;
  text.probe_gguf = &ProbeReader;
  text.create = &Create;
  // The IQ ladder's codebook tensors may be types storage core cannot
  // size; this provider reads them itself.
  text.accepts_unsized_tensors = true;
  // MTP: mirror the in-tree provider's draft defaults (max 7 / min 1).
  // With no --mtp-model configured the draft block binds from the
  // artifact's own nextn tensors (WeightSource::MtpPath returns the model
  // path for artifacts declaring nextn_predict_layers >= 1).
  text.speculative_defaults = {{.backend = "mtp",
                                .max_draft_tokens = 7,
                                .min_draft_tokens = 1}};
  try {
    registry.AddProvider(generated::kProvider_qwen4moe_flavors);
    registry.AddTextProvider(std::move(text));
    diag("registered ok");
  } catch (const std::exception& error) {
    diag(std::string("register threw: ") + error.what());
    throw;
  }
}
