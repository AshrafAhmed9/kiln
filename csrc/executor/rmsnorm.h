#pragma once
#include <cstdint>

namespace kiln {

// Per row of length dim: out = x / rms(x) * weight, rms = sqrt(mean(x^2) +
// eps).
void RmsNorm(const float* x, const float* weight, float* out, int64_t n_rows,
             int64_t dim, float eps);

}  // namespace kiln
