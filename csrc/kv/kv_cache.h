#pragma once
#include <cstdint>
#include <vector>

namespace kiln {

// KV cache for one text: one buffer per layer, sized for max_seq_len so nothing
// reallocates. length() is shared by all layers.
// See PagedKVCache for the block-based version.
class KVCache {
 public:
  KVCache(int64_t n_layers, int64_t max_seq_len, int64_t n_kv_heads,
          int64_t head_dim);

  // Stores K/V for n_new tokens in one layer. Doesn't change length(); call
  // Advance() once after every layer has been appended.
  void Append(int64_t layer, const float* new_k, const float* new_v,
              int64_t n_new);
  void Advance(int64_t n_new) { length_ += n_new; }

  const float* K(int64_t layer) const { return k_[layer].data(); }
  const float* V(int64_t layer) const { return v_[layer].data(); }
  int64_t length() const { return length_; }

 private:
  int64_t n_kv_heads_;
  int64_t head_dim_;
  int64_t length_ = 0;
  // k_[layer] is [max_seq_len, n_kv_heads * head_dim]
  std::vector<std::vector<float>> k_;
  std::vector<std::vector<float>> v_;
};

}  // namespace kiln
