// The flavor binding: Qwen4-35B-A3B's trunk/draft descriptors bound from
// an AtomicChat imatrix-ladder GGUF. It is the runtime's own binder
// (gufo::models::qwen4_35b_a3b's ModelWeights::Bind, main@ea6831f) with exactly
// two extensions: routed expert projections may also arrive in the
// codebook quantizations this extension reads — in which case all three
// projections of the expert FFN carry a qwen4moe::FlavorState as
// TensorRef::format_state — and the PLE table may be Q4_0/Q4_1. Everything
// else, including validation and the shard location of each payload, is
// the runtime's.
//
// Owner rule: model load never converts weights. The only bind-time
// restaging here is the runtime's own lossless F16->F32 widening of the
// PLE depthwise conv (the PR #939 UpcastF32 precedent), never a quant
// conversion.

#include "qwen4moe/binder.hpp"

#include <gufo/ext/experimental/ggml_dequant.hpp>

#include <cstring>
#include <deque>
#include <initializer_list>
#include <utility>
#include <vector>

namespace gufo::ext::qwen4moe {
namespace {

using core::GgmlType;
using models::qwen4exp::HcMixer;
using models::qwen4exp::LayerWeights;
using models::qwen4exp::TensorRef;

/// The runtime's own format table (the private FormatOf of
/// src/families/qwen/qwen4_model/weights.cpp), mirrored here, plus this
/// module's flavor geometry for the types the runtime does not size.
struct Size {
  std::uint32_t block;      ///< Elements per block.
  std::uint64_t row_bytes;  ///< Encoded bytes per row.
};

constexpr Size HostFormatOf(GgmlType type) {
  switch (type) {
    case GgmlType::kF32:
      return {1, 4};
    case GgmlType::kF16:
    case GgmlType::kBF16:
      return {1, 2};
    case GgmlType::kQ8_0:
      return {32, 34};
    case GgmlType::kQ5_1:
      return {32, 24};
    case GgmlType::kIQ4_NL:
      return {32, 18};
    case GgmlType::kQ4_K:
      return {256, 144};
    case GgmlType::kQ5_K:
      return {256, 176};
    case GgmlType::kQ6_K:
      return {256, 210};
    default:
      return {0, 0};
  }
}

/// Sizing of a `cols`-element row: the flavor geometry first (IQ codebooks
/// and the Q4_0/Q4_1 PLE rows the runtime cannot size), else the runtime's
/// own table. {0, 0} when the type is unsupported or `cols` is not a whole
/// number of blocks.
Size SizeOf(GgmlType type, std::uint64_t cols) {
  const FlavorFormat flavor = FlavorFormatOf(type);
  if (flavor.block != 0) {
    if (cols % flavor.block != 0) {
      return {0, 0};
    }
    return {flavor.block, FlavorRowBytes(type, cols)};
  }
  const Size host = HostFormatOf(type);
  if (host.block == 0 || cols % host.block != 0) {
    return {0, 0};
  }
  return {host.block, (cols / host.block) * host.row_bytes};
}

struct Binder {
  const core::GgufReader& reader;
  std::string* error;
  FlavorStates* states;
  bool ok{true};
  /// Set when any routed expert projection needed a FlavorState.
  bool flavor_experts{false};

  void Fail(const std::string& message) {
    if (ok && error != nullptr) {
      *error = message;
    }
    ok = false;
  }

  /// Binds `name` with the exact shape and one of the accepted formats, in
  /// the runtime's binder semantics; the payload of a flavor-format tensor
  /// is located the same way, but sized from the flavor geometry.
  TensorRef Get(const std::string& name, std::uint64_t cols, std::uint64_t rows,
                std::uint64_t experts, std::initializer_list<GgmlType> types,
                bool required = true) {
    TensorRef t;
    const auto* info = reader.FindTensor(name);
    if (info == nullptr) {
      if (required) {
        Fail("missing tensor " + name);
      }
      return t;
    }
    const auto& d = info->dimensions;
    const std::uint64_t got_cols = d.size() > 0 ? d[0] : 1;
    const std::uint64_t got_rows = d.size() > 1 ? d[1] : 1;
    const std::uint64_t got_experts = d.size() > 2 ? d[2] : 1;
    if (got_cols != cols || got_rows != rows || got_experts != experts ||
        d.size() > 3) {
      Fail("tensor " + name + " has shape [" + std::to_string(got_cols) + ", " +
           std::to_string(got_rows) + ", " + std::to_string(got_experts) +
           "], expected [" + std::to_string(cols) + ", " +
           std::to_string(rows) + ", " + std::to_string(experts) + "]");
      return t;
    }
    bool type_ok = false;
    for (auto type : types) {
      type_ok = type_ok || info->type == type;
    }
    const Size size = SizeOf(info->type, cols);
    if (!type_ok || size.row_bytes == 0) {
      Fail("tensor " + name + " has unsupported format " +
           std::string(core::ToString(info->type)));
      return t;
    }
    t.data = info->data;
    t.type = info->type;
    t.cols = cols;
    t.rows = rows;
    t.experts = experts;
    t.name = info->name;
    // Locate the shard so disk readers can address the payload directly, and
    // so a payload running past its shard is caught here rather than as a
    // fault later.
    const auto regions = reader.GetMappedRegions();
    const auto address = reinterpret_cast<std::uintptr_t>(info->data);
    bool inside = false;
    for (std::uint32_t i = 0; i < regions.size(); ++i) {
      const auto base = reinterpret_cast<std::uintptr_t>(regions[i].data);
      if (address >= base && address < base + regions[i].size) {
        t.shard = i;
        t.file_offset = address - base;
        inside = size.row_bytes * rows * experts <=
                 regions[i].size - t.file_offset;
        break;
      }
    }
    if (!inside) {
      Fail("tensor " + name + " is truncated");
      return TensorRef{};
    }
    return t;
  }

  /// Rows [row0, row0 + n) of a bound two-dimensional tensor. The fused
  /// attn_qkv_gate / mixer weights are sliced; the stride comes from the
  /// same flavor-first sizing Get() used — a runtime RowBytes() is 0 for
  /// the IQ4_XS fused tensor the runtime cannot size.
  static TensorRef Slice(const TensorRef& whole, std::uint64_t row0,
                         std::uint64_t n) {
    TensorRef t = whole;
    if (whole.empty()) {
      return t;
    }
    const Size size = SizeOf(whole.type, whole.cols);
    const std::uint64_t row_bytes =
        size.row_bytes != 0 ? size.row_bytes : whole.RowBytes();
    const std::uint64_t offset = row_bytes * row0;
    t.data = static_cast<const std::uint8_t*>(whole.data) + offset;
    t.file_offset = whole.file_offset + offset;
    t.rows = n;
    return t;
  }

  HcMixer Mixer(const std::string& prefix, const Config& c, bool with_inject) {
    HcMixer m;
    const std::uint64_t hc_dim = c.HcDim();
    // Q5_K / Q6_K (the model file's own MTP block) are re-encoded as Q8_0
    // at upload — the runtime's own policy, not this module's.
    const auto mixer_types = {GgmlType::kQ8_0, GgmlType::kQ5_K, GgmlType::kQ6_K,
                              GgmlType::kBF16, GgmlType::kF16,  GgmlType::kF32,
                              // As-stored Q4_K MTP mixer (ISTA GSQ-RCO blk.40,
                              // route b): binds here and runs through the host's
                              // Dense() Q4_K kernel, never the Q8_0 fast paths.
                              GgmlType::kQ4_K};
    m.norm = Get(prefix + "_norm.weight", hc_dim, 1, 1, {GgmlType::kF32});
    // Newer converters write [down | inject] as one weight, since both read
    // the same normalized streams.
    if (with_inject &&
        reader.FindTensor(prefix + "_down_inject.weight") != nullptr) {
      const TensorRef fused =
          Get(prefix + "_down_inject.weight", hc_dim,
              std::uint64_t{c.hc_low_rank} + c.hc_count, 1, mixer_types);
      m.down = Slice(fused, 0, c.hc_low_rank);
      m.inject = Slice(fused, c.hc_low_rank, c.hc_count);
    } else {
      m.down =
          Get(prefix + "_down.weight", hc_dim, c.hc_low_rank, 1, mixer_types);
      if (with_inject) {
        m.inject = Get(prefix + "_inject.weight", hc_dim, c.hc_count, 1,
                       {GgmlType::kF32, GgmlType::kQ8_0, GgmlType::kQ5_K,
                        GgmlType::kBF16});
      }
    }
    m.up = Get(prefix + "_up.weight", c.hc_low_rank, hc_dim, 1, mixer_types);
    return m;
  }

  /// Routed expert projections: the runtime's formats, or this module's
  /// codebook quantizations. When any of the three needs the flavor route,
  /// all three carry a FlavorState so the MoE stage runs one route for the
  /// expert FFN at every batch width.
  void Experts(const Config& c, std::uint32_t il, LayerWeights& l) {
    const std::string p = "blk." + std::to_string(il) + ".";
    const std::uint64_t hidden = c.hidden_size;
    const auto experts = {GgmlType::kQ4_K,  GgmlType::kQ5_K,
                          GgmlType::kQ6_K,  GgmlType::kQ5_1,
                          GgmlType::kQ8_0,  GgmlType::kIQ2_XXS,
                          GgmlType::kIQ2_XS, GgmlType::kIQ1_S,
                          GgmlType::kIQ3_XXS, GgmlType::kIQ3_S,
                          GgmlType::kIQ2_S,  GgmlType::kIQ4_XS,
                          GgmlType::kIQ1_M};
    l.ffn_gate_exps = Get(p + "ffn_gate_exps.weight", hidden, c.expert_ff,
                          c.num_experts, experts);
    l.ffn_up_exps = Get(p + "ffn_up_exps.weight", hidden, c.expert_ff,
                        c.num_experts, experts);
    l.ffn_down_exps = Get(p + "ffn_down_exps.weight", c.expert_ff, hidden,
                          c.num_experts, experts);
    if (ok) {
      RouteFlavorExperts(l);
    }
  }

  bool RouteFlavorExperts(LayerWeights& l) {
    const TensorRef* trio[3] = {&l.ffn_gate_exps, &l.ffn_up_exps,
                                &l.ffn_down_exps};
    bool flavor = false;
    for (const TensorRef* t : trio) {
      if (t->empty()) {
        continue;
      }
      if (IsFlavorExpertEncoding(t->type)) {
        flavor = true;
      }
    }
    if (!flavor) {
      return true;
    }
    for (TensorRef* t : {&l.ffn_gate_exps, &l.ffn_up_exps, &l.ffn_down_exps}) {
      if (t->empty()) {
        Fail("flavor expert FFN is incomplete");
        return false;
      }
      t->format_state = states->Add(t->type);
    }
    flavor_experts = true;
    return true;
  }

  /// Dense attention projections in a flavor encoding (the ISTA GSQ-RCO
  /// rungs' scattered IQ4_XS/Q4_K attn_qkv_gate, ssm_out, attn_q and
  /// attn_output): attach the FlavorState so the runtime uploads them
  /// through this module's weight source and executes them through the
  /// stages, whose routed kernels already decode both types at every
  /// width. The runtime's own dense arms cannot: IQ4_XS sizes 0 (absent
  /// from its FormatOf) and Q4_K errors above the draft-head width.
  /// Mixers, the MTP split projection (eh_proj), the PLE table and the
  /// embeddings are not stage-run projections — the runtime rejects a
  /// format_state there — and keep their as-stored route. Applies to the
  /// draft block's layer too: its Q4_K attention then runs through the
  /// stages at draft width like any other dense flavor.
  void RouteFlavorDense(LayerWeights& l) {
    for (TensorRef* t : {&l.ssm_qkv, &l.ssm_gate, &l.ssm_out, &l.attn_q,
                         &l.attn_k, &l.attn_v, &l.attn_out}) {
      if (t->empty() || !IsFlavorDenseEncoding(t->type)) {
        continue;
      }
      t->format_state = states->Add(t->type);
    }
  }

  LayerWeights Layer(const Config& c, std::uint32_t il, bool linear, bool ple,
                     bool nextn) {
    LayerWeights l;
    l.linear = linear;
    const std::string p = "blk." + std::to_string(il) + ".";
    const std::uint64_t hidden = c.hidden_size;
    const std::uint64_t hc_dim = c.HcDim();
    // IQ4_XS/Q4_K join the dense list AS-STORED (owner 2026-12-10: "quants
    // are all about using less memory" — no CopyAsQ8_0 re-encode). The
    // binding carries the stored bytes verbatim; RouteFlavorDense attaches
    // the FlavorState so the runtime uploads them through this module's
    // weight source and executes them through the routed WMMA kernels,
    // which decode both types at every width — no quant support is added
    // to the gufo base. Q5_K/Q6_K keep the existing device-Q8_0 mechanism.
    const auto dense = {GgmlType::kQ8_0, GgmlType::kQ5_K, GgmlType::kQ6_K,
                        GgmlType::kBF16, GgmlType::kF16,  GgmlType::kF32,
                        GgmlType::kIQ4_XS, GgmlType::kQ4_K};

    l.hc_attn = Mixer(p + "hc_attn", c, true);
    l.hc_ffn = Mixer(p + "hc_ffn", c, true);

    if (linear) {
      // Newer converters write [qkv | gate] and [beta | alpha] as one
      // weight each, since both halves read the same hidden state.
      if (reader.FindTensor(p + "attn_qkv_gate.weight") != nullptr) {
        const TensorRef fused =
            Get(p + "attn_qkv_gate.weight", hidden,
                std::uint64_t{c.SsmConvChannels()} + c.SsmValueDim(), 1, dense);
        l.ssm_qkv = Slice(fused, 0, c.SsmConvChannels());
        l.ssm_gate = Slice(fused, c.SsmConvChannels(), c.SsmValueDim());
      } else {
        l.ssm_qkv =
            Get(p + "attn_qkv.weight", hidden, c.SsmConvChannels(), 1, dense);
        l.ssm_gate =
            Get(p + "attn_gate.weight", hidden, c.SsmValueDim(), 1, dense);
      }
      l.ssm_conv1d = Get(p + "ssm_conv1d.weight", c.ssm_conv_kernel,
                         c.SsmConvChannels(), 1, {GgmlType::kF32});
      const auto gate_types = {GgmlType::kF32, GgmlType::kBF16,
                               GgmlType::kQ8_0};
      if (reader.FindTensor(p + "ssm_beta_alpha.weight") != nullptr) {
        const TensorRef fused =
            Get(p + "ssm_beta_alpha.weight", hidden,
                2 * std::uint64_t{c.ssm_num_v_heads}, 1, gate_types);
        l.ssm_beta = Slice(fused, 0, c.ssm_num_v_heads);
        l.ssm_alpha = Slice(fused, c.ssm_num_v_heads, c.ssm_num_v_heads);
      } else {
        l.ssm_alpha = Get(p + "ssm_alpha.weight", hidden, c.ssm_num_v_heads, 1,
                          gate_types);
        l.ssm_beta = Get(p + "ssm_beta.weight", hidden, c.ssm_num_v_heads, 1,
                         gate_types);
      }
      l.ssm_dt =
          Get(p + "ssm_dt.bias", c.ssm_num_v_heads, 1, 1, {GgmlType::kF32});
      l.ssm_a = Get(p + "ssm_a", c.ssm_num_v_heads, 1, 1, {GgmlType::kF32});
      l.ssm_norm =
          Get(p + "ssm_norm.weight", c.ssm_head_dim, 1, 1, {GgmlType::kF32});
      l.ssm_out = Get(p + "ssm_out.weight", c.SsmValueDim(), hidden, 1, dense);
    } else {
      l.attn_q =
          Get(p + "attn_q.weight", hidden, 2 * c.AttentionQDim(), 1, dense);
      l.attn_k = Get(p + "attn_k.weight", hidden, c.AttentionKvDim(), 1, dense);
      l.attn_v = Get(p + "attn_v.weight", hidden, c.AttentionKvDim(), 1, dense);
      l.attn_out =
          Get(p + "attn_output.weight", c.AttentionQDim(), hidden, 1, dense);
      l.attn_q_norm =
          Get(p + "attn_q_norm.weight", c.head_dim, 1, 1, {GgmlType::kF32});
      l.attn_k_norm =
          Get(p + "attn_k_norm.weight", c.head_dim, 1, 1, {GgmlType::kF32});
      l.indexer_q = Get(p + "indexer.q_proj.weight", hidden,
                        c.indexer_heads * c.indexer_head_dim, 1, dense);
      l.indexer_k = Get(p + "indexer.k_proj.weight", hidden,
                        c.indexer_head_dim, 1, dense);
      l.indexer_q_norm = Get(p + "indexer.q_norm.weight",
                             c.indexer_head_dim, 1, 1, {GgmlType::kF32});
      l.indexer_k_norm = Get(p + "indexer.k_norm.weight",
                             c.indexer_head_dim, 1, 1, {GgmlType::kF32});
    }

    if (ple) {
      const std::uint64_t ple_dim = c.PleEmbeddingDim();
      l.ple_key = Get(p + "ple_key.weight", ple_dim, hc_dim, 1, dense);
      l.ple_value = Get(p + "ple_value.weight", ple_dim, hidden, 1, dense);
      l.ple_norm_key =
          Get(p + "ple_norm_key.weight", hc_dim, 1, 1, {GgmlType::kF32});
      l.ple_norm_query =
          Get(p + "ple_norm_query.weight", hc_dim, 1, 1, {GgmlType::kF32});
      l.ple_norm_conv =
          Get(p + "ple_norm_conv.weight", hc_dim, 1, 1, {GgmlType::kF32});
      // Some releases store this small depthwise conv in F16; the runtime
      // consumes it as F32 (executor PleConv), so widen it once at bind
      // time and hand the host-memory copy to the upload (kHostShard).
      // Lossless F16 -> F32 restaging — not a quantization conversion.
      l.ple_conv1d = Get(p + "ple_conv1d.weight", c.ple_conv_kernel, hc_dim, 1,
                         {GgmlType::kF32, GgmlType::kF16, GgmlType::kBF16});
      if (ok && l.ple_conv1d.type == GgmlType::kF16) {
        std::vector<float> widened(
            static_cast<std::size_t>(l.ple_conv1d.cols) * l.ple_conv1d.rows);
        const auto* bits = static_cast<const std::uint16_t*>(l.ple_conv1d.data);
        for (std::size_t i = 0; i < widened.size(); ++i) {
          widened[i] = ::gufo::quant::Fp16ToFloat(bits[i]);
        }
        l.ple_conv1d.data = states->KeepHost(std::move(widened));
        l.ple_conv1d.type = GgmlType::kF32;
        l.ple_conv1d.shard = models::qwen4exp::kHostShard;
        l.ple_conv1d.file_offset = 0;
      }
    }

    l.router = Get(p + "ffn_gate_inp.weight", hidden, c.num_experts, 1,
                   {GgmlType::kF32});
    Experts(c, il, l);
    l.shexp_gate_inp =
        Get(p + "ffn_gate_inp_shexp.weight", hidden, 1, 1, {GgmlType::kF32});
    l.shexp_gate =
        Get(p + "ffn_gate_shexp.weight", hidden, c.shared_expert_ff, 1, dense);
    l.shexp_up =
        Get(p + "ffn_up_shexp.weight", hidden, c.shared_expert_ff, 1, dense);
    l.shexp_down =
        Get(p + "ffn_down_shexp.weight", c.shared_expert_ff, hidden, 1, dense);

    if (nextn) {
      l.nextn_enorm =
          Get(p + "nextn.enorm.weight", hidden, 1, 1, {GgmlType::kF32});
      l.nextn_hnorm =
          Get(p + "nextn.hnorm.weight", hc_dim, 1, 1, {GgmlType::kF32});
      l.nextn_eh_proj =
          Get(p + "nextn.eh_proj.weight", 2 * hidden, hidden, 1, dense);
      l.nextn_head = Mixer(p + "nextn.hc_head", c, false);
    }
    RouteFlavorDense(l);
    return l;
  }
};

}  // namespace

struct FlavorStates::Impl {
  std::deque<FlavorState> states;
  std::deque<std::vector<float>> host_buffers;
};

FlavorStates::FlavorStates() = default;
FlavorStates::~FlavorStates() = default;
FlavorStates::FlavorStates(FlavorStates&&) noexcept = default;

const FlavorState* FlavorStates::Add(core::GgmlType type) {
  if (impl_ == nullptr) {
    impl_ = std::make_unique<Impl>();
  }
  impl_->states.push_back(FlavorState{type});
  return &impl_->states.back();
}

std::uint8_t* FlavorStates::KeepHost(std::vector<float> values) {
  impl_->host_buffers.push_back(std::move(values));
  return reinterpret_cast<std::uint8_t*>(impl_->host_buffers.back().data());
}

void FlavorStates::Clear() { impl_.reset(); }

bool BindQwen4moeTrunk(const core::GgufReader& reader, ModelWeights* weights,
                    FlavorStates* states, std::string* error) {
  auto config = Config::FromGguf(reader, true, error);
  if (!config.has_value()) {
    return false;
  }
  Binder b{reader, error, states};
  ModelWeights w;
  w.config = *config;
  const Config& c = w.config;
  const auto dense = {GgmlType::kQ8_0, GgmlType::kQ6_K, GgmlType::kBF16,
                      GgmlType::kF16,  GgmlType::kF32};

  {
    // The vocabulary is the embedding row count; no metadata key carries it.
    const auto* info = reader.FindTensor("token_embd.weight");
    if (info == nullptr || info->dimensions.size() != 2) {
      b.Fail("missing token_embd.weight");
      return false;
    }
    w.config.vocab_size = static_cast<std::uint32_t>(info->dimensions[1]);
  }
  // The runtime's token_embd list, plus Q5_K: the SC117 abliterated-UD
  // rungs UD-IQ4_XS / UD-Q4_K_M store the embedding in Q5_K. The addition
  // is bind-side only — the device copy rides the runtime's *existing*
  // CopyAsQ8_0 upload, whose guard and EncodeRowsAsQ8 already carry Q5_K
  // (the same path re-encodes every IQ4_NL/Q6_K embedding in-tree today,
  // the resident UD-Q4_K_XL included). No module-side conversion is added.
  // Q4_0 (the AtomicChat IQ2 ladder rungs) is deliberately NOT admitted:
  // the owner forbids load-time conversion, and this module has no
  // as-stored embedding route yet — those artifacts stay unserved until one
  // exists (TODO.md §1).
  w.token_embd =
      b.Get("token_embd.weight", c.hidden_size, c.vocab_size, 1,
            {GgmlType::kQ8_0, GgmlType::kIQ4_NL, GgmlType::kQ5_K,
             GgmlType::kQ6_K, GgmlType::kBF16, GgmlType::kF16,
             GgmlType::kF32});
  w.output =
      b.Get("output.weight", c.hidden_size, c.vocab_size, 1, dense, false);
  if (w.output.empty()) {
    w.output = w.token_embd;
  }
  w.hc_head = b.Mixer("output_hc", c, false);
  if (c.ple_layer >= 0) {
    // The table may be Q4_0/Q4_1 (the AtomicChat ladder) as well as the
    // runtime's own formats; its rows reach the reader only through
    // NgramTable::OpenEncoded with a row decoder (weight_source.cpp),
    // decoded at read time from the stored encoding — never restaged.
    const auto* info = reader.FindTensor("per_layer_token_embd.weight");
    const std::uint64_t rows = info != nullptr && info->dimensions.size() == 2
                                   ? info->dimensions[1]
                                   : 0;
    if (rows < c.ple_rows) {
      b.Fail("per_layer_token_embd.weight is missing or too short");
    } else {
      w.ple_table =
          b.Get("per_layer_token_embd.weight", c.ple_head_dim, rows, 1,
                {GgmlType::kIQ4_NL, GgmlType::kQ8_0, GgmlType::kBF16,
                 GgmlType::kQ4_0, GgmlType::kQ4_1});
    }
  }
  w.layers.reserve(c.num_layers);
  for (std::uint32_t il = 0; il < c.num_layers; ++il) {
    w.layers.push_back(
        b.Layer(c, il, c.IsLinearLayer(il), c.IsPleLayer(il), false));
  }
  if (!b.ok) {
    return false;
  }
  *weights = std::move(w);
  return true;
}

bool BindQwen4moeMtp(const core::GgufReader& reader, const Config& trunk,
                  MtpWeights* mtp, FlavorStates* states, std::string* error) {
  auto config = Config::FromGguf(reader, false, error);
  if (!config.has_value()) {
    return false;
  }
  Binder b{reader, error, states};
  if (!config->MtpMatches(trunk)) {
    b.Fail("MTP sidecar architecture or inference constants differ from the "
           "trunk");
    return false;
  }
  MtpWeights m;
  m.config = *config;
  m.config.vocab_size = trunk.vocab_size;
  // The draft block is a full-attention layer at index num_layers.
  m.block = b.Layer(m.config, m.config.num_layers, false, false, true);
  if (!b.ok) {
    return false;
  }
  *mtp = std::move(m);
  return true;
}

}  // namespace gufo::ext::qwen4moe
