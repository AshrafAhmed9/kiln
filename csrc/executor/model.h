#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "executor/config.h"
#include "kv/kv_cache.h"

namespace kiln {

class CudaModel;
class PagedSequence;

// One decoder layer. Every matrix is HF layout [out, in], so GemmBT uses it
// without a transpose.
struct LayerWeights {
  std::vector<float> attn_norm;  // [dim]
  std::vector<float> wq;         // [n_heads*head_dim, dim]
  std::vector<float> wk;         // [n_kv_heads*head_dim, dim]
  std::vector<float> wv;         // [n_kv_heads*head_dim, dim]
  std::vector<float> wo;         // [dim, n_heads*head_dim]
  std::vector<float> ffn_norm;   // [dim]
  std::vector<float> w_gate;     // [ffn_hidden, dim]
  std::vector<float> w_up;       // [ffn_hidden, dim]
  std::vector<float> w_down;     // [dim, ffn_hidden]
};

// Llama-style model: embeddings, N decoder layers, final norm, lm_head.
class Model {
 public:
  static Model LoadRandom(const ModelConfig& config, uint32_t seed);

  // Loads a .safetensors checkpoint (HF Llama names). Checked against SmolLM2
  // by tools/hf_parity.py.
  static Model LoadFromSafetensors(const ModelConfig& config,
                                   const std::string& path);

  // Writes logits [seq_len, vocab_size] to out_logits.
  // start_pos is the absolute position of the first token (0 for a fresh
  // prompt, the cached length when decoding). cache is optional: if given, K/V
  // are saved for later calls; if null, everything is recomputed. layer_outputs
  // is optional, for tests.
  void Forward(const int32_t* tokens, int64_t seq_len, int64_t start_pos,
               KVCache* cache, float* out_logits,
               std::vector<std::vector<float>>* layer_outputs = nullptr) const;

  // Append a token to a sequence from this model's paged pool and write
  // vocab_size logits. Fork the sequence to reuse its prefix across requests.
  void ForwardPagedToken(int32_t token, PagedSequence& sequence,
                         float* out_logits) const;

  const ModelConfig& config() const { return config_; }

 private:
  friend class CudaModel;

  void ForwardImpl(const int32_t* tokens, int64_t seq_len, int64_t start_pos,
                   KVCache* cache, PagedSequence* paged, float* out_logits,
                   std::vector<std::vector<float>>* layer_outputs) const;

  ModelConfig config_;
  std::vector<float> tok_embeddings;  // [vocab_size, dim]
  std::vector<LayerWeights> layers;
  std::vector<float> final_norm;  // [dim]
  std::vector<float> lm_head;     // [vocab_size, dim]
};

}  // namespace kiln
