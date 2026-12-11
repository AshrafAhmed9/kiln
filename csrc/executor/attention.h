#pragma once
#include <cstdint>

namespace kiln {

// Causal grouped-query attention. Head h uses KV head h / group_size.
//
//   q   [seq_len, n_heads * head_dim]
//   k,v [kv_len, n_kv_heads * head_dim]  (kv_len = cached + new tokens)
//
// query_start_pos is the absolute position of the first query (0 for a fresh
// prompt, the cached length when decoding). Query i sees keys up to
// query_start_pos + i.
void Attention(const float* q, const float* k, const float* v, float* out,
               int64_t seq_len, int64_t kv_len, int64_t n_heads,
               int64_t n_kv_heads, int64_t head_dim, int64_t query_start_pos);

}  // namespace kiln
