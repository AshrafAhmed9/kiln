#include <gtest/gtest.h>

#include <cmath>
#include <vector>

#include "executor/rmsnorm.h"

namespace kiln {
namespace {

// RMSNorm with a planted bug: no divide by dim before the sqrt.
void BuggyRmsNormMissingMeanDivision(const float* x, const float* weight,
                                     float* out, int64_t dim, float eps) {
  float sum_sq = 0.0f;
  for (int64_t i = 0; i < dim; ++i) sum_sq += x[i] * x[i];
  float wrong_rms = std::sqrt(sum_sq + eps);  // missing "/ dim" before the sqrt
  for (int64_t i = 0; i < dim; ++i) out[i] = (x[i] / wrong_rms) * weight[i];
}

// The tolerance check must flag the buggy result.
TEST(ParityHarness, ToleranceCheckCatchesADeliberatelyInjectedBug) {
  int64_t dim = 8;
  std::vector<float> x = {1, 2, 3, 4, 5, 6, 7, 8};
  std::vector<float> weight(dim, 1.0f);
  float eps = 1e-5f;

  std::vector<float> correct(dim);
  RmsNorm(x.data(), weight.data(), correct.data(), 1, dim, eps);

  std::vector<float> buggy(dim);
  BuggyRmsNormMissingMeanDivision(x.data(), weight.data(), buggy.data(), dim,
                                  eps);

  // Real FP32 tolerance is about 1e-3 to 1e-5, much tighter than this bug's
  // error.
  const float real_tolerance = 1e-3f;
  float max_abs_diff = 0.0f;
  for (int64_t i = 0; i < dim; ++i) {
    max_abs_diff = std::max(max_abs_diff, std::abs(correct[i] - buggy[i]));
  }

  EXPECT_GT(max_abs_diff, real_tolerance)
      << "the deliberately broken implementation should disagree with the "
         "correct one by more than the real tolerance -- if this ever "
         "fails, it means the injected bug accidentally produced the same "
         "numbers anyway, which would need a different bug to test with";
}

}  // namespace
}  // namespace kiln
