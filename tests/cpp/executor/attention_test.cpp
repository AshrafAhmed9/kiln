#include "executor/attention.h"

#include <gtest/gtest.h>

namespace kiln {
namespace {

// One token, one head: nothing to choose between, so output equals the value
// vector.
TEST(Attention, SingleTokenReturnsItsOwnValue) {
  float q[2] = {1.0f, 0.0f};
  float k[2] = {1.0f, 0.0f};
  float v[2] = {7.0f, 9.0f};
  float out[2];

  Attention(q, k, v, out, /*seq_len=*/1, /*kv_len=*/1, /*n_heads=*/1,
            /*n_kv_heads=*/1, /*head_dim=*/2, /*query_start_pos=*/0);

  EXPECT_NEAR(out[0], 7.0f, 1e-4f);
  EXPECT_NEAR(out[1], 9.0f, 1e-4f);
}

// Causal: changing token 1's value must not change token 0's output.
TEST(Attention, EarlierTokenIsUnaffectedByLaterToken) {
  float q[4] = {1.0f, 0.0f, 1.0f, 0.0f};  // 2 tokens, head_dim=2
  float k[4] = {1.0f, 0.0f, 1.0f, 0.0f};
  float v_first[4] = {7.0f, 9.0f, 100.0f, 100.0f};
  float v_second[4] = {7.0f, 9.0f, -5.0f,
                       -5.0f};  // only token 1's value differs
  float out_first[4];
  float out_second[4];

  Attention(q, k, v_first, out_first, /*seq_len=*/2, /*kv_len=*/2, 1, 1, 2, 0);
  Attention(q, k, v_second, out_second, 2, 2, 1, 1, 2, 0);

  // Row 0 (token 0's output) must be identical in both runs.
  EXPECT_NEAR(out_first[0], out_second[0], 1e-4f);
  EXPECT_NEAR(out_first[1], out_second[1], 1e-4f);
}

}  // namespace
}  // namespace kiln
