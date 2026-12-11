#pragma once
#include <cstdint>
#include <vector>

namespace kiln {

// Symmetric INT8: values in [-127, 127] with one scale per row. weights is
// [rows, cols]; out_quantized has the same shape; out_scales has one per row.
void QuantizeInt8PerChannel(const float* weights, int64_t rows, int64_t cols,
                            int8_t* out_quantized, float* out_scales);

void DequantizeInt8PerChannel(const int8_t* quantized, const float* scales,
                              int64_t rows, int64_t cols, float* out_weights);

// C[M,N] = A[M,K] * B^T, B is [N,K]. Accumulates in INT32 and applies both
// scales once at the end; dequantizing first would save memory but not time.
//
// a is quantized on every call (a_scales has M entries); b is quantized once at
// load (b_scales has N).
void Int8GemmBT(const int8_t* a_quantized, const float* a_scales,
                const int8_t* b_quantized_transposed, const float* b_scales,
                float* c, int64_t M, int64_t K, int64_t N);

}  // namespace kiln
