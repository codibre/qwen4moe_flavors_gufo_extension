#include "qwen4moe/probe.hpp"

#include <charconv>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <optional>
#include <string>
#include <unistd.h>

#include "qwen4moe/format.hpp"

namespace gufo::ext::qwen4moe {

namespace {

// Diagnostic witness (module-load diagnostics reference): the router's
// stderr relay can swallow child output entirely, so every probe verdict
// lands in an append-only file that survives the journal. Gated behind
// GUFO_QWEN4MOE_DIAG like the registration witness (provider.cpp), so
// release probes stay silent; set it to capture the witness.
void Diag(const std::string& line) {
  if (::getenv("GUFO_QWEN4MOE_DIAG") == nullptr) {
    return;
  }
  if (std::FILE* f = std::fopen("/tmp/qwen4moe-module.log", "a")) {
    std::fprintf(f, "[probe %d] %s\n", static_cast<int>(::getpid()),
                 line.c_str());
    std::fclose(f);
  }
}

}  // namespace

bool IsQwen4moeFlavorGguf(const core::GgufReader& reader) {
  const auto architecture =
      reader.GetMetadataString("general.architecture").value_or("");
  // Qwen3.8 Flash-Next shares the `qwen4exp` architecture at a 2560-wide
  // stream; this module runs only Qwen4-35B-A3B's 2048-wide one (the
  // in-tree provider's own gate, mirrored so the two never overlap).
  if (architecture != "qwen4exp") {
    Diag("reject: architecture '" + std::string(architecture) + "'");
    return false;
  }
  const auto embedding = reader.GetMetadataUint32("qwen4exp.embedding_length");
  if (embedding != std::optional<std::uint32_t>{2048}) {
    Diag("reject: embedding_length " +
         (embedding ? std::to_string(*embedding) : std::string("<missing>")));
    return false;
  }
  const auto block_count = reader.GetMetadataUint32("qwen4exp.block_count");
  const auto nextn_layers =
      reader.GetMetadataUint32("qwen4exp.nextn_predict_layers").value_or(0);
  if (!block_count || nextn_layers >= *block_count) {
    Diag("reject: block_count/nextn gate");
    return false;
  }
  const auto trunk_layers = *block_count - nextn_layers;
  // Claim on the routed experts only, exactly where the in-tree probe
  // rejects: a trunk ffn_{gate,up,down}_exps.weight in a codebook
  // encoding. PLE/token_embd flavor types co-occur on every published
  // artifact but are not needed as the claim signal, and claiming on them
  // alone could steal files the runtime serves.
  std::size_t scanned = 0;
  std::size_t expert_tensors = 0;
  for (const auto& tensor : reader.GetTensors()) {
    ++scanned;
    auto name = tensor.name;
    if (!name.starts_with("blk.")) {
      continue;
    }
    name.remove_prefix(4);
    std::uint32_t layer = 0;
    const auto [end, error] =
        std::from_chars(name.data(), name.data() + name.size(), layer);
    if (error != std::errc{} || layer >= trunk_layers ||
        (name.starts_with('0') && end != name.data() + 1)) {
      continue;
    }
    name.remove_prefix(end - name.data());
    if (name != ".ffn_gate_exps.weight" && name != ".ffn_up_exps.weight" &&
        name != ".ffn_down_exps.weight") {
      continue;
    }
    ++expert_tensors;
    if (IsFlavorExpertEncoding(tensor.type)) {
      Diag("CLAIMED: blk." + std::to_string(layer) + std::string(name) +
           " type_id=" + std::to_string(static_cast<int>(tensor.type)));
      return true;
    }
  }
  Diag("reject: no flavor expert encodings (scanned=" +
       std::to_string(scanned) + ", trunk expert tensors=" +
       std::to_string(expert_tensors) + ")");
  return false;
}

bool IsQwen4moeFlavorArtifact(const std::string& path, std::string* error) {
  core::GgufOpenOptions options;
  options.allow_unsized_tensors = true;
  auto reader = core::GgufReader::OpenFile(path, error, options);
  if (reader == nullptr) {
    return false;
  }
  const bool flavor = IsQwen4moeFlavorGguf(*reader);
  if (!flavor && error != nullptr) {
    error->clear();
  }
  return flavor;
}

}  // namespace gufo::ext::qwen4moe