#pragma once
#include <cstdint>
#include <vector>

#include "kv/paged_kv_cache.h"

namespace kiln {

// Attention() reading K/V from a paged cache. Output must be identical;
// paged_attention_test.cpp checks.
void PagedAttention(const float* q, const PagedKVCache& cache, int64_t layer,
                    const std::vector<int64_t>& block_table, float* out,
                    int64_t seq_len, int64_t kv_len, int64_t n_heads,
                    int64_t n_kv_heads, int64_t head_dim,
                    int64_t query_start_pos);

}  // namespace kiln
