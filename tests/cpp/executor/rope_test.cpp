#include "executor/rope.h"

#include <gtest/gtest.h>

#include <cmath>

namespace kiln {
namespace {

// Position 0 is a zero-angle rotation, so x must come out unchanged.
TEST(Rope, PositionZeroIsUnchanged) {
  float x[4] = {1.0f, 2.0f, 3.0f, 4.0f};  // one token, one head, head_dim=4
  int64_t positions[1] = {0};

  ApplyRope(x, positions, /*n_tokens=*/1, /*n_heads=*/1, /*head_dim=*/4,
            /*theta=*/10000.0f);

  EXPECT_NEAR(x[0], 1.0f, 1e-5f);
  EXPECT_NEAR(x[1], 2.0f, 1e-5f);
  EXPECT_NEAR(x[2], 3.0f, 1e-5f);
  EXPECT_NEAR(x[3], 4.0f, 1e-5f);
}

// Rotation keeps each pair's length. Checked at position 5 without knowing the
// angle.
TEST(Rope, RotationPreservesPairLength) {
  float x[4] = {1.0f, 2.0f, 3.0f, 4.0f};
  float original_len_pair0 = std::sqrt(x[0] * x[0] + x[2] * x[2]);

  int64_t positions[1] = {5};
  ApplyRope(x, positions, 1, 1, 4, 10000.0f);

  float rotated_len_pair0 = std::sqrt(x[0] * x[0] + x[2] * x[2]);
  EXPECT_NEAR(original_len_pair0, rotated_len_pair0, 1e-4f);
}

}  // namespace
}  // namespace kiln
