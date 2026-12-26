#include "executor/model.h"

#include <cstring>
#include <random>
#include <stdexcept>
#include <string>

#include "executor/attention.h"
#include "executor/gemm.h"
#include "executor/paged_attention.h"
#include "executor/rmsnorm.h"
#include "executor/rope.h"
#include "executor/swiglu.h"
#include "loader/dtype.h"
#include "loader/safetensors.h"

namespace kiln {

namespace {

// Deterministic small random fill, so tests repeat.
void FillRandom(std::vector<float>& buf, std::mt19937& rng) {
  std::uniform_real_distribution<float> dist(-0.05f, 0.05f);
  for (float& v : buf) v = dist(rng);
}

}  // namespace

Model Model::LoadRandom(const ModelConfig& config, uint32_t seed) {
  Model model;
  model.config_ = config;
  std::mt19937 rng(seed);

  int64_t d = config.hidden_size;
  int64_t q_dim = config.n_heads * config.head_dim;
  int64_t kv_dim = config.n_kv_heads * config.head_dim;

  model.tok_embeddings.assign(config.vocab_size * d, 0.0f);
  FillRandom(model.tok_embeddings, rng);

  model.layers.resize(config.n_layers);
  for (auto& layer : model.layers) {
    layer.attn_norm.assign(d, 1.0f);  // start norm weights at 1 (no-op scale)
    layer.wq.assign(q_dim * d, 0.0f);
    layer.wk.assign(kv_dim * d, 0.0f);
    layer.wv.assign(kv_dim * d, 0.0f);
    layer.wo.assign(d * q_dim, 0.0f);
    layer.ffn_norm.assign(d, 1.0f);
    layer.w_gate.assign(config.ffn_hidden * d, 0.0f);
    layer.w_up.assign(config.ffn_hidden * d, 0.0f);
    layer.w_down.assign(d * config.ffn_hidden, 0.0f);

    FillRandom(layer.wq, rng);
    FillRandom(layer.wk, rng);
    FillRandom(layer.wv, rng);
    FillRandom(layer.wo, rng);
    FillRandom(layer.w_gate, rng);
    FillRandom(layer.w_up, rng);
    FillRandom(layer.w_down, rng);
  }

  model.final_norm.assign(d, 1.0f);
  model.lm_head.assign(config.vocab_size * d, 0.0f);
  FillRandom(model.lm_head, rng);

  return model;
}

Model Model::LoadFromSafetensors(const ModelConfig& config,
                                 const std::string& path) {
  // HF Llama tensor names (e.g. model.layers.3.self_attn.q_proj.weight).
  // Checked against SmolLM2 by tools/hf_parity.py.
  SafetensorsFile file = SafetensorsFile::Load(path);
  Model model;
  model.config_ = config;

  auto load_tensor = [&](const std::string& name, std::vector<float>& out) {
    const TensorView& view = file.Tensor(name);
    size_t count = 1;
    for (int64_t dim : view.shape) count *= static_cast<size_t>(dim);
    out.resize(count);
    ConvertToF32(view, count, out.data());
  };

  load_tensor("model.embed_tokens.weight", model.tok_embeddings);

  model.layers.resize(config.n_layers);
  for (int64_t i = 0; i < config.n_layers; ++i) {
    std::string prefix = "model.layers." + std::to_string(i) + ".";
    auto& layer = model.layers[i];
    load_tensor(prefix + "input_layernorm.weight", layer.attn_norm);
    load_tensor(prefix + "self_attn.q_proj.weight", layer.wq);
    load_tensor(prefix + "self_attn.k_proj.weight", layer.wk);
    load_tensor(prefix + "self_attn.v_proj.weight", layer.wv);
    load_tensor(prefix + "self_attn.o_proj.weight", layer.wo);
    load_tensor(prefix + "post_attention_layernorm.weight", layer.ffn_norm);
    load_tensor(prefix + "mlp.gate_proj.weight", layer.w_gate);
    load_tensor(prefix + "mlp.up_proj.weight", layer.w_up);
    load_tensor(prefix + "mlp.down_proj.weight", layer.w_down);
  }

  load_tensor("model.norm.weight", model.final_norm);
  if (file.HasTensor("lm_head.weight")) {
    load_tensor("lm_head.weight", model.lm_head);
  } else {
    // Tied embeddings: the checkpoint may store only model.embed_tokens.weight;
    // reuse it as lm_head.
    model.lm_head = model.tok_embeddings;
  }

  return model;
}

void Model::Forward(const int32_t* tokens, int64_t seq_len, int64_t start_pos,
                    KVCache* cache, float* out_logits,
                    std::vector<std::vector<float>>* layer_outputs) const {
  ForwardImpl(tokens, seq_len, start_pos, cache, nullptr, out_logits,
              layer_outputs);
}

void Model::ForwardPagedToken(int32_t token, PagedSequence& sequence,
                              float* out_logits) const {
  if (token < 0 || token >= config_.vocab_size)
    throw std::out_of_range("token outside vocabulary");
  if (sequence.length() >= config_.max_seq_len)
    throw std::out_of_range("paged sequence exceeds context length");
  if (!sequence.cache().MatchesShape(config_.n_layers, config_.n_kv_heads,
                                     config_.head_dim))
    throw std::invalid_argument("paged cache shape does not match model");
  ForwardImpl(&token, 1, sequence.length(), nullptr, &sequence, out_logits,
              nullptr);
}

void Model::ForwardImpl(const int32_t* tokens, int64_t seq_len,
                        int64_t start_pos, KVCache* cache, PagedSequence* paged,
                        float* out_logits,
                        std::vector<std::vector<float>>* layer_outputs) const {
  int64_t d = config_.hidden_size;
  int64_t q_dim = config_.n_heads * config_.head_dim;
  int64_t kv_dim = config_.n_kv_heads * config_.head_dim;

  std::vector<float> x(seq_len * d);
  for (int64_t r = 0; r < seq_len; ++r) {
    std::memcpy(x.data() + r * d, tok_embeddings.data() + tokens[r] * d,
                d * sizeof(float));
  }

  std::vector<int64_t> positions(seq_len);
  for (int64_t i = 0; i < seq_len; ++i) positions[i] = start_pos + i;

  // Scratch reused by every layer.
  std::vector<float> normed(seq_len * d);
  std::vector<float> q(seq_len * q_dim);
  std::vector<float> k(seq_len * kv_dim);
  std::vector<float> v(seq_len * kv_dim);
  std::vector<float> attn_out(seq_len * q_dim);
  std::vector<float> proj(seq_len * d);
  std::vector<float> mlp_out(seq_len * d);

  // One logical slot spans every layer. Forks copy a shared tail only once.
  std::pair<int64_t, int64_t> slot;
  if (paged) slot = paged->PrepareWriteSlot();

  for (int64_t layer_idx = 0; layer_idx < config_.n_layers; ++layer_idx) {
    const LayerWeights& layer = layers[layer_idx];

    // Attention
    RmsNorm(x.data(), layer.attn_norm.data(), normed.data(), seq_len, d,
            config_.rms_eps);
    GemmBT(normed.data(), layer.wq.data(), q.data(), seq_len, d, q_dim);
    GemmBT(normed.data(), layer.wk.data(), k.data(), seq_len, d, kv_dim);
    GemmBT(normed.data(), layer.wv.data(), v.data(), seq_len, d, kv_dim);

    // RoPE on q and k
    ApplyRope(q.data(), positions.data(), seq_len, config_.n_heads,
              config_.head_dim, config_.rope_theta);
    ApplyRope(k.data(), positions.data(), seq_len, config_.n_kv_heads,
              config_.head_dim, config_.rope_theta);

    if (paged) {
      auto& pool = paged->cache();
      const int64_t offset = slot.second * kv_dim;
      std::memcpy(pool.K(layer_idx, slot.first) + offset, k.data(),
                  kv_dim * sizeof(float));
      std::memcpy(pool.V(layer_idx, slot.first) + offset, v.data(),
                  kv_dim * sizeof(float));
      PagedAttention(q.data(), pool, layer_idx, paged->block_table(),
                     attn_out.data(), 1, start_pos + 1, config_.n_heads,
                     config_.n_kv_heads, config_.head_dim, start_pos);
    } else {
      const float* k_for_attn = k.data();
      const float* v_for_attn = v.data();
      int64_t kv_len = seq_len;
      if (cache != nullptr) {
        cache->Append(layer_idx, k.data(), v.data(), seq_len);
        k_for_attn = cache->K(layer_idx);
        v_for_attn = cache->V(layer_idx);
        kv_len = cache->length() + seq_len;
      }
      Attention(q.data(), k_for_attn, v_for_attn, attn_out.data(), seq_len,
                kv_len, config_.n_heads, config_.n_kv_heads, config_.head_dim,
                start_pos);
    }

    GemmBT(attn_out.data(), layer.wo.data(), proj.data(), seq_len, q_dim, d);
    for (int64_t i = 0; i < seq_len * d; ++i) x[i] += proj[i];  // residual add

    // Feed-forward
    RmsNorm(x.data(), layer.ffn_norm.data(), normed.data(), seq_len, d,
            config_.rms_eps);
    SwiGlu(normed.data(), layer.w_gate.data(), layer.w_up.data(),
           layer.w_down.data(), mlp_out.data(), seq_len, d, config_.ffn_hidden);
    for (int64_t i = 0; i < seq_len * d; ++i) x[i] += mlp_out[i];  // residual
    if (layer_outputs != nullptr) layer_outputs->push_back(x);
  }

  if (cache != nullptr) cache->Advance(seq_len);
  if (paged) paged->CommitToken();

  RmsNorm(x.data(), final_norm.data(), normed.data(), seq_len, d,
          config_.rms_eps);
  GemmBT(normed.data(), lm_head.data(), out_logits, seq_len, d,
         config_.vocab_size);
}

}  // namespace kiln
