#pragma once
#include <cstdint>

namespace kiln {

// out = (silu(x @ Wg) * (x @ Wu)) @ Wd. Wg, Wu are [ffn_hidden, dim]; Wd is
// [dim, ffn_hidden].
void SwiGlu(const float* x, const float* w_gate, const float* w_up,
            const float* w_down, float* out, int64_t n_rows, int64_t dim,
            int64_t ffn_hidden);

}  // namespace kiln
