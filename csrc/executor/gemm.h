#pragma once
#include <cstddef>
#include <cstdint>

namespace kiln {

// C[M,N] = A[M,K] * B^T, with B stored [N,K]. Weights are [out, in], so none
// needs a transpose. CPU version; the GPU uses cuBLAS.
void GemmBT(const float* A, const float* B_transposed, float* C, int64_t M,
            int64_t K, int64_t N);

}  // namespace kiln
