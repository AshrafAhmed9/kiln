#include "quant/quantize.h"

#include <gtest/gtest.h>

#include <cmath>
#include <random>

#include "executor/gemm.h"

namespace kiln {
namespace {

TEST(QuantizeInt8, RoundTripStaysCloseToOriginal) {
  int64_t rows = 3, cols = 8;
  std::vector<float> weights = {
      0.1f,  -0.2f, 0.3f,  -0.4f, 0.05f, -0.05f, 0.01f, -0.01f,
      1.0f,  -2.0f, 3.0f,  -4.0f, 0.5f,  -0.5f,  0.1f,  -0.1f,
      -1.5f, 1.5f,  -1.5f, 1.5f,  -1.5f, 1.5f,   -1.5f, 1.5f,
  };
  std::vector<int8_t> quantized(rows * cols);
  std::vector<float> scales(rows);
  QuantizeInt8PerChannel(weights.data(), rows, cols, quantized.data(),
                         scales.data());

  std::vector<float> dequantized(rows * cols);
  DequantizeInt8PerChannel(quantized.data(), scales.data(), rows, cols,
                           dequantized.data());

  // Each row's max weight sets its scale, so it round-trips almost exactly.
  // Others can be off by up to half a step (round-to-nearest).
  for (int64_t r = 0; r < rows; ++r) {
    for (int64_t c = 0; c < cols; ++c) {
      float original = weights[r * cols + c];
      float reconstructed = dequantized[r * cols + c];
      EXPECT_NEAR(original, reconstructed, scales[r] * 0.5f + 1e-6f);
    }
  }
}

TEST(QuantizeInt8, AllZeroRowDoesNotDivideByZero) {
  int64_t rows = 1, cols = 4;
  std::vector<float> weights = {0, 0, 0, 0};
  std::vector<int8_t> quantized(cols);
  std::vector<float> scales(rows);

  QuantizeInt8PerChannel(weights.data(), rows, cols, quantized.data(),
                         scales.data());

  for (int8_t q : quantized) EXPECT_EQ(q, 0);
  EXPECT_TRUE(std::isfinite(scales[0]));
}

// Quantized matmul should be close to full precision (random data).
TEST(QuantizeInt8, QuantizedMatmulStaysCloseToFullPrecisionMatmul) {
  int64_t rows = 16, cols = 16, batch = 4;
  std::mt19937 rng(7);
  std::normal_distribution<float> dist(0.0f, 1.0f);

  std::vector<float> weights(rows * cols);
  for (float& w : weights) w = dist(rng);
  std::vector<float> input(batch * cols);
  for (float& x : input) x = dist(rng);

  std::vector<float> full_precision_out(batch * rows);
  GemmBT(input.data(), weights.data(), full_precision_out.data(), batch, cols,
         rows);

  std::vector<int8_t> quantized(rows * cols);
  std::vector<float> scales(rows);
  QuantizeInt8PerChannel(weights.data(), rows, cols, quantized.data(),
                         scales.data());
  std::vector<float> dequantized_weights(rows * cols);
  DequantizeInt8PerChannel(quantized.data(), scales.data(), rows, cols,
                           dequantized_weights.data());

  std::vector<float> quantized_out(batch * rows);
  GemmBT(input.data(), dequantized_weights.data(), quantized_out.data(), batch,
         cols, rows);

  float mean_squared_error = 0.0f;
  for (size_t i = 0; i < full_precision_out.size(); ++i) {
    float diff = full_precision_out[i] - quantized_out[i];
    mean_squared_error += diff * diff;
  }
  mean_squared_error /= static_cast<float>(full_precision_out.size());

  // Loose bound; this only catches a broken quantizer.
  EXPECT_LT(mean_squared_error, 1.0f);
}

// INT8 matmul vs dequantize-then-FP32 from the same quantized weights. Tighter
// than comparing to full precision.
TEST(QuantizeInt8, RealInt8GemmMatchesDequantizeThenFp32MatmulPath) {
  int64_t rows = 16, cols = 16, batch = 4;
  std::mt19937 rng(9);
  std::normal_distribution<float> dist(0.0f, 1.0f);

  std::vector<float> weights(rows * cols);
  for (float& w : weights) w = dist(rng);
  std::vector<float> input(batch * cols);
  for (float& x : input) x = dist(rng);

  std::vector<int8_t> quantized_weights(rows * cols);
  std::vector<float> weight_scales(rows);
  QuantizeInt8PerChannel(weights.data(), rows, cols, quantized_weights.data(),
                         weight_scales.data());

  std::vector<int8_t> quantized_input(batch * cols);
  std::vector<float> input_scales(batch);
  QuantizeInt8PerChannel(input.data(), batch, cols, quantized_input.data(),
                         input_scales.data());

  // Dequantize weights, FP32 matmul (input stays unquantized).
  std::vector<float> dequantized_weights(rows * cols);
  DequantizeInt8PerChannel(quantized_weights.data(), weight_scales.data(), rows,
                           cols, dequantized_weights.data());
  std::vector<float> dequant_then_fp32_out(batch * rows);
  GemmBT(input.data(), dequantized_weights.data(), dequant_then_fp32_out.data(),
         batch, cols, rows);

  // Both sides INT8, INT32 accumulation, one scale at the end.
  std::vector<float> real_int8_out(batch * rows);
  Int8GemmBT(quantized_input.data(), input_scales.data(),
             quantized_weights.data(), weight_scales.data(),
             real_int8_out.data(), batch, cols, rows);

  float mean_squared_error = 0.0f;
  for (size_t i = 0; i < dequant_then_fp32_out.size(); ++i) {
    float diff = dequant_then_fp32_out[i] - real_int8_out[i];
    mean_squared_error += diff * diff;
  }
  mean_squared_error /= static_cast<float>(dequant_then_fp32_out.size());

  // Loose: this also quantizes the input, which the comparison path doesn't.
  EXPECT_LT(mean_squared_error, 2.0f);
}

}  // namespace
}  // namespace kiln
