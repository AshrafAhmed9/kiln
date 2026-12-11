#pragma once

#include <cstdint>

namespace kiln {

// Each kernel matches a CPU function in csrc/executor or csrc/quant;
// tests/cpp/cuda_kernels_test.cu compares them.
//
// GemmBT via cuBLAS.
void GemmBTCuda(const float* a, const float* b_transposed, float* c, int64_t m,
                int64_t k, int64_t n);
void AddCuda(float* in_out, const float* addend, int64_t count);
void SwiGluActivateCuda(const float* gate, const float* up, float* out,
                        int64_t count);
void RmsNormCuda(const float* x, const float* weight, float* out,
                 int64_t n_rows, int64_t dim, float eps);
void ApplyRopeCuda(float* x, const int64_t* positions, int64_t n_tokens,
                   int64_t n_heads, int64_t head_dim, float theta);
void AttentionCuda(const float* q, const float* k, const float* v, float* out,
                   int64_t seq_len, int64_t kv_len, int64_t n_heads,
                   int64_t n_kv_heads, int64_t head_dim,
                   int64_t query_start_pos);

// Int8GemmBT: INT8 cuBLAS with INT32 sums, then a scaling kernel.
void Int8GemmBTCuda(const int8_t* a_quantized, const float* a_scales,
                    const int8_t* b_quantized_transposed, const float* b_scales,
                    float* c, int64_t m, int64_t k, int64_t n);

}  // namespace kiln
