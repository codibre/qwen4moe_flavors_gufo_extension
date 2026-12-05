#include "q435b/probe.hpp"

#include <charconv>
#include <optional>

#include "q435b/format.hpp"

namespace gufo::ext::q435b {

bool IsQ435bFlavorGguf(const core::GgufReader& reader) {
  const auto architecture =
      reader.GetMetadataString("general.architecture").value_or("");
  // Qwen3.8 Flash-Next shares the `qwen4exp` architecture at a 2560-wide
  // stream; this module runs only Qwen4-35B-A3B's 2048-wide one (the
  // in-tree provider's own gate, mirrored so the two never overlap).
  if (architecture != "qwen4exp" ||
      reader.GetMetadataUint32("qwen4exp.embedding_length") !=
          std::optional<std::uint32_t>{2048}) {
    return false;
  }
  const auto block_count = reader.GetMetadataUint32("qwen4exp.block_count");
  const auto nextn_layers =
      reader.GetMetadataUint32("qwen4exp.nextn_predict_layers").value_or(0);
  if (!block_count || nextn_layers >= *block_count) {
    return false;
  }
  const auto trunk_layers = *block_count - nextn_layers;
  // Claim on the routed experts only, exactly where the in-tree probe
  // rejects: a trunk ffn_{gate,up,down}_exps.weight in a codebook
  // encoding. PLE/token_embd flavor types co-occur on every published
  // artifact but are not needed as the claim signal, and claiming on them
  // alone could steal files the runtime serves.
  for (const auto& tensor : reader.GetTensors()) {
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
    if (IsFlavorExpertEncoding(tensor.type)) {
      return true;
    }
  }
  return false;
}

bool IsQ435bFlavorArtifact(const std::string& path, std::string* error) {
  core::GgufOpenOptions options;
  options.allow_unsized_tensors = true;
  auto reader = core::GgufReader::OpenFile(path, error, options);
  if (reader == nullptr) {
    return false;
  }
  const bool flavor = IsQ435bFlavorGguf(*reader);
  if (!flavor && error != nullptr) {
    error->clear();
  }
  return flavor;
}

}  // namespace gufo::ext::q435b
