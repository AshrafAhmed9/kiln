#include "executor/rmsnorm.h"

#include <gtest/gtest.h>

#include <cmath>

namespace kiln {
namespace {

// [3, 4] with weight [1, 1]: rms = sqrt(12.5) = 3.5355, so out =
// [0.8485, 1.1314].
TEST(RmsNorm, MatchesHandComputedResult) {
  float x[2] = {3.0f, 4.0f};
  float weight[2] = {1.0f, 1.0f};
  float out[2];

  RmsNorm(x, weight, out, /*n_rows=*/1, /*dim=*/2, /*eps=*/1e-5f);

  EXPECT_NEAR(out[0], 0.8485f, 1e-3f);
  EXPECT_NEAR(out[1], 1.1314f, 1e-3f);
}

// Non-unit weights scale each normalized value.
TEST(RmsNorm, AppliesWeightAfterNormalizing) {
  float x[2] = {3.0f, 4.0f};
  float weight[2] = {2.0f, 0.5f};
  float out[2];

  RmsNorm(x, weight, out, 1, 2, 1e-5f);

  EXPECT_NEAR(out[0], 0.8485f * 2.0f, 1e-3f);
  EXPECT_NEAR(out[1], 1.1314f * 0.5f, 1e-3f);
}

}  // namespace
}  // namespace kiln
