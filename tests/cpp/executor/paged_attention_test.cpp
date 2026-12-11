#include "executor/paged_attention.h"

#include <gtest/gtest.h>

#include <cstring>
#include <stdexcept>

#include "executor/attention.h"

namespace kiln {
namespace {

// Paging only changes where K/V live. Same K/V contiguous and spread over small
// blocks; PagedAttention and Attention() must agree.
TEST(PagedAttention, MatchesContiguousAttentionExactly) {
  int64_t n_heads = 2, n_kv_heads = 1, head_dim = 2;
  int64_t seq_len = 4;
  int64_t block_size = 2;

  float q[16] = {1,    0,    0,    1,    1, 1,  0.5f, 0.5f,
                 0.2f, 0.8f, 0.9f, 0.1f, 1, -1, -1,   1};
  float k[8] = {1, 0, 0.5f, 0.5f, 0.3f, 0.7f, -1, 1};
  float v[8] = {2, 2, 4, 4, 6, 6, 8, 8};

  std::vector<float> contiguous_out(seq_len * n_heads * head_dim);
  Attention(q, k, v, contiguous_out.data(), seq_len, seq_len, n_heads,
            n_kv_heads, head_dim, /*query_start_pos=*/0);

  PagedKVCache cache(/*n_layers=*/1, /*num_blocks=*/4, block_size, n_kv_heads,
                     head_dim);
  std::vector<int64_t> block_table;
  for (int64_t pos = 0; pos < seq_len; pos += block_size) {
    int64_t block = cache.AllocateBlock();
    block_table.push_back(block);
    for (int64_t slot = 0; slot < block_size; ++slot) {
      int64_t src_row = pos + slot;
      std::memcpy(cache.K(0, block) + slot * n_kv_heads * head_dim,
                  k + src_row * n_kv_heads * head_dim,
                  n_kv_heads * head_dim * sizeof(float));
      std::memcpy(cache.V(0, block) + slot * n_kv_heads * head_dim,
                  v + src_row * n_kv_heads * head_dim,
                  n_kv_heads * head_dim * sizeof(float));
    }
  }

  std::vector<float> paged_out(seq_len * n_heads * head_dim);
  PagedAttention(q, cache, /*layer=*/0, block_table, paged_out.data(), seq_len,
                 seq_len, n_heads, n_kv_heads, head_dim,
                 /*query_start_pos=*/0);

  for (size_t i = 0; i < contiguous_out.size(); ++i) {
    EXPECT_NEAR(contiguous_out[i], paged_out[i], 1e-5f);
  }
}

// Too few blocks for kv_len must throw, not read past the block table.
TEST(PagedAttention, TooFewBlocksForKvLenThrows) {
  int64_t n_heads = 1, n_kv_heads = 1, head_dim = 2;
  PagedKVCache cache(1, 4, /*block_size=*/2, n_kv_heads, head_dim);
  std::vector<int64_t> block_table = {
      cache.AllocateBlock()};  // only 1 block: room for 2 kv positions

  float q[2] = {1, 0};
  std::vector<float> out(2);

  EXPECT_THROW(
      PagedAttention(q, cache, 0, block_table, out.data(), /*seq_len=*/1,
                     /*kv_len=*/4, n_heads, n_kv_heads, head_dim, 0),
      std::invalid_argument);
}

}  // namespace
}  // namespace kiln
