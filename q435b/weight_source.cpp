#include "q435b/weight_source.hpp"

#include <cstring>
#include <vector>

#include <gufo/ext/experimental/ggml_dequant.hpp>

#include <src/families/qwen/qwen4exp_model/config.hpp>
#include <src/families/qwen/qwen4exp_model/ngram.hpp>
#include <src/families/qwen/qwen4exp_model/weights.hpp>
#include <gufo/ext/families/qwen/text/tokenizer.hpp>

#include "q435b/format.hpp"
#include "q435b/identity.hpp"
#include "q435b/kernels/nan_probe.hpp"
#include "q435b/probe.hpp"

namespace gufo::ext::q435b {
namespace {

using core::GgmlType;
using models::qwen4exp::Config;

/// Read past the end of every device tensor by the vectorized loads.
constexpr std::size_t kTailMargin = 4096;

/// The row bytes of a bound tensor: the flavor geometry, else the runtime's
/// own sizing (TensorRef sizes the formats it knows, IQ4_NL included).
[[nodiscard]] std::size_t BoundRowBytes(const TensorRef& t) {
  const std::size_t flavor = FlavorRowBytes(t.type, t.cols);
  return flavor != 0 ? flavor : static_cast<std::size_t>(t.RowBytes());
}

}  // namespace

std::unique_ptr<core::GgufReader> OpenFlavorGguf(const std::string& path,
                                                 std::string* error) {
  core::GgufOpenOptions options;
  options.allow_unsized_tensors = true;
  return core::GgufReader::OpenFile(path, error, options);
}

bool IsFlavorArtifact(const std::string& path, std::string* error) {
  // The claim predicate lives with the rest of the probe: qwen4exp:2048
  // metadata plus at least one trunk expert in a codebook encoding.
  return IsQ435bFlavorArtifact(path, error);
}

bool Q435bWeightSource::Probe(const std::string& model_path) const {
  std::string error;
  return IsFlavorArtifact(model_path, &error);
}

bool Q435bWeightSource::Open(const std::string& model_path,
                           const std::string& mtp_path, std::string* error) {
  reader_ = OpenFlavorGguf(model_path, error);
  if (reader_ == nullptr) {
    return false;
  }
  if (!mtp_path.empty()) {
    mtp_reader_ = OpenFlavorGguf(mtp_path, error);
    if (mtp_reader_ == nullptr) {
      return false;
    }
  }
  return true;
}

bool Q435bWeightSource::BindTrunk(ModelWeights* weights, std::string* error) {
  return BindQ435bTrunk(*reader_, weights, &states_, error);
}

bool Q435bWeightSource::BindMtp(const Config& trunk, MtpWeights* mtp,
                              std::string* error) {
  if (mtp_reader_ == nullptr) {
    if (error != nullptr) {
      *error = "this flavor checkpoint has no MTP sidecar";
    }
    return false;
  }
  return BindQ435bMtp(*mtp_reader_, trunk, mtp, &mtp_states_, error);
}

std::unique_ptr<::gufo::tokenization::QwenTokenizer>
Q435bWeightSource::Tokenizer(const Config& config, std::string* error) {
  (void)config;
  return ::gufo::tokenization::QwenTokenizer::CreateFromGguf(*reader_, error);
}

std::unique_ptr<NgramTable> Q435bWeightSource::Ngram(const ModelWeights& weights,
                                                   std::string* error) {
  const auto& t = weights.ple_table;
  if (IsFlavorPleEncoding(t.type)) {
    // The runtime decodes its own PLE formats from the mapping; the
    // ladder's Q4_0/Q4_1 table streams through this row decoder instead —
    // stored rows decoded at read time, never restaged (owner rule: model
    // load never converts weights).
    const std::size_t row_bytes = FlavorRowBytes(t.type, t.cols);
    const std::size_t head_dim = weights.config.ple_head_dim;
    const auto type = t.type;
    auto decode = [head_dim, type](const std::uint8_t* src, std::uint32_t row,
                                   float* dst) {
      switch (type) {
        case GgmlType::kQ4_0:
          ::gufo::quant::DequantizeQ4_0(src, dst, head_dim);
          break;
        case GgmlType::kQ4_1:
          ::gufo::quant::DequantizeQ4_1(src, dst, head_dim);
          break;
        default:
          std::memset(dst, 0, head_dim * sizeof(float));
          break;
      }
      NanScanHostReport("ple_rows", -1, row, dst, head_dim);
    };
    return NgramTable::OpenEncoded(
        reader_->GetMappedRegions()[t.shard].file_descriptor, t.file_offset,
        t.rows, head_dim, row_bytes, std::move(decode), error);
  }
  return NgramTable::Open(
      reader_->GetMappedRegions()[t.shard].file_descriptor, t.file_offset,
      t.rows, weights.config.ple_head_dim, t.type, error);
}

std::span<const core::GgufMappedRegion> Q435bWeightSource::Regions(
    bool mtp) const {
  if (mtp) {
    return mtp_reader_ ? mtp_reader_->GetMappedRegions()
                       : std::span<const core::GgufMappedRegion>{};
  }
  return reader_->GetMappedRegions();
}

fn::Tensor Q435bWeightSource::Upload(const TensorRef& t, const UploadHint& hint,
                                   UploadContext& upload) {
  (void)hint;
  const auto* state = static_cast<const FlavorState*>(t.format_state);
  if (state == nullptr) {
    upload.Fail("tensor " + std::string(t.name) + " carries no flavor state");
    return {};
  }
  const std::size_t bytes =
      BoundRowBytes(t) * static_cast<std::size_t>(t.rows) * t.experts;
  void* blocks = nullptr;
  if (!upload.Allocate(&blocks, bytes + kTailMargin)) {
    upload.Fail("device allocation failed for " + std::string(t.name));
    return {};
  }
  if (upload.Measuring()) {
    return {};
  }
  // The encoded blocks land verbatim; the routed WMMA kernels read them
  // through the FlavorState the binding attached.
  if (!upload.CopyFromRegion(t.shard, t.file_offset, bytes, blocks) ||
      !upload.Finish()) {
    upload.Fail("upload failed for " + std::string(t.name));
    return {};
  }
  return fn::Tensor(blocks, GgmlType::kI32, static_cast<std::uint32_t>(t.cols),
                    static_cast<std::uint32_t>(t.rows),
                    static_cast<std::uint32_t>(t.experts), state);
}

std::string Q435bWeightSource::Identity() const { return Q435bIdentityHex(*reader_); }

std::string Q435bWeightSource::DraftIdentity() const {
  return mtp_reader_ ? Q435bIdentityHex(*mtp_reader_) : std::string{};
}

std::uint32_t Q435bWeightSource::NativeContextLength(
    const std::string& model_path) const {
  auto reader = OpenFlavorGguf(model_path, nullptr);
  if (reader == nullptr) {
    return 0;
  }
  auto config = Config::FromGguf(*reader, false, nullptr);
  return config.has_value() ? config->context_length : 0;
}

std::string Q435bWeightSource::ModelName() const {
  return std::string(
      reader_->GetMetadataString("general.name").value_or("Qwen4-35B-A3B-Uncensored"));
}

std::unique_ptr<fn::WeightSource> CreateQ435bWeightSource() {
  return std::make_unique<Q435bWeightSource>();
}

}  // namespace gufo::ext::q435b
