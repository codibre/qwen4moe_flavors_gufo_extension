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

#include <gufo/ext/generated/q435b_flavors_constants.hpp>
#include <gufo/ext/registry.hpp>
#include <gufo/ext/text.hpp>

#include "src/models/qwen4_35b_a3b/runner.hpp"

#include "q435b/probe.hpp"
#include "q435b/stages.hpp"
#include "q435b/weight_source.hpp"

namespace {

namespace q435b = gufo::ext::q435b;
namespace generated = gufo::ext::generated::extension_q435b_flavors;

bool ProbeReader(const gufo::core::GgufReader& reader) {
  return q435b::IsQ435bFlavorGguf(reader);
}

/// A Qwen4-35B-A3B flavor directory (or shard): any `*.gguf` it contains
/// that opens as an imatrix-ladder artifact carries flavor storage.
bool Probe(std::string_view model_root) {
  try {
    const std::filesystem::path root(model_root);
    if (std::filesystem::is_regular_file(root)) {
      std::string error;
      return q435b::IsQ435bFlavorArtifact(root.string(), &error);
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
      if (q435b::IsQ435bFlavorArtifact(shard.string(), &error)) {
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
  auto stages = q435b::CreateQ435bStages(&stages_error);
  if (stages == nullptr) {
    if (error != nullptr) {
      *error = stages_error;
    }
    return nullptr;
  }
  return ::gufo::models::qwen4_35b_a3b::CreateQwen4TextRunner(
      options, std::move(stages), q435b::CreateQ435bWeightSource(), error);
}

}  // namespace

void q435b_flavors_provider_register(gufo::ext::Registry& registry) {
  // Diagnostic witness (module-load diagnostics reference): registration
  // failures surface only as a swallowed stderr warning through the router
  // relay, so the entry/exit and the probe pointer's dladdr resolution land
  // in an append-only file. Remove or gate before the release build.
  auto diag = [](const std::string& line) {
    if (std::FILE* f = std::fopen("/tmp/q435b-module.log", "a")) {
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
  text.id = generated::kProvider_q435b_flavors.id;
  text.probe = &Probe;
  text.probe_gguf = &ProbeReader;
  text.create = &Create;
  // The IQ ladder's codebook tensors may be types storage core cannot
  // size; this provider reads them itself.
  text.accepts_unsized_tensors = true;
  // v1 declares no speculative defaults (the manifest carries speculative
  // []). MTP for the artifacts whose draft block binds (IQ3_S/IQ4_XS ship
  // Q8_0 nextn) lands with the binder extension — see TODO.md.
  try {
    registry.AddProvider(generated::kProvider_q435b_flavors);
    registry.AddTextProvider(std::move(text));
    diag("registered ok");
  } catch (const std::exception& error) {
    diag(std::string("register threw: ") + error.what());
    throw;
  }
}
