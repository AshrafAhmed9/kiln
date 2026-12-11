#include "quant/quantize.h"

#include <algorithm>
#include <cmath>

namespace kiln {

void QuantizeInt8PerChannel(const float* weights, int64_t rows, int64_t cols,
                            int8_t* out_quantized, float* out_scales) {
  for (int64_t r = 0; r < rows; ++r) {
    const float* row = weights + r * cols;
    float max_abs = 0.0f;
    for (int64_t c = 0; c < cols; ++c)
      max_abs = std::max(max_abs, std::abs(row[c]));

    // A row of all zeros gets scale 1 so the division below is safe.
    float scale = (max_abs > 0.0f) ? (max_abs / 127.0f) : 1.0f;
    out_scales[r] = scale;

    int8_t* out_row = out_quantized + r * cols;
    for (int64_t c = 0; c < cols; ++c) {
      float steps = std::round(row[c] / scale);
      steps = std::clamp(steps, -127.0f, 127.0f);
      out_row[c] = static_cast<int8_t>(steps);
    }
  }
}

void DequantizeInt8PerChannel(const int8_t* quantized, const float* scales,
                              int64_t rows, int64_t cols, float* out_weights) {
  for (int64_t r = 0; r < rows; ++r) {
    float scale = scales[r];
    const int8_t* row = quantized + r * cols;
    float* out_row = out_weights + r * cols;
    for (int64_t c = 0; c < cols; ++c) out_row[c] = row[c] * scale;
  }
}

void Int8GemmBT(const int8_t* a_quantized, const float* a_scales,
                const int8_t* b_quantized_transposed, const float* b_scales,
                float* c, int64_t M, int64_t K, int64_t N) {
  for (int64_t m = 0; m < M; ++m) {
    const int8_t* a_row = a_quantized + m * K;
    float a_scale = a_scales[m];

    for (int64_t n = 0; n < N; ++n) {
      const int8_t* b_row = b_quantized_transposed + n * K;

      // Add up the products as whole numbers. Each product is at most
      // 127 * 127, so a 32-bit total cannot overflow for any real model.
      int32_t acc = 0;
      for (int64_t k = 0; k < K; ++k) {
        acc += static_cast<int32_t>(a_row[k]) * static_cast<int32_t>(b_row[k]);
      }

      // Convert to a decimal once per output, after the loop, so the inner
      // loop never touches a float.
      c[m * N + n] = static_cast<float>(acc) * a_scale * b_scales[n];
    }
  }
}

}  // namespace kiln
