#pragma once
#include <cstdint>

namespace kiln {

// Rotary position embedding, in place. x is [n_tokens, n_heads * head_dim].
// positions[i] is absolute, not relative to this call.
void ApplyRope(float* x, const int64_t* positions, int64_t n_tokens,
               int64_t n_heads, int64_t head_dim, float theta);

}  // namespace kiln
