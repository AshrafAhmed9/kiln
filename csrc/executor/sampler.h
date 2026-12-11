#pragma once
#include <cstdint>
#include <random>

namespace kiln {

// Sampling settings. Temperature 0 is greedy and deterministic; the HF parity
// check relies on that.
struct SamplerConfig {
  float temperature = 1.0f;  // 0 = greedy
  int32_t top_k = 0;         // > 0: keep only the top_k best scores
  float top_p = 1.0f;        // < 1: nucleus sampling
};

int32_t GreedyArgmax(const float* logits, int64_t vocab_size);

// The same rng state gives the same token.
int32_t Sample(const float* logits, int64_t vocab_size,
               const SamplerConfig& config, std::mt19937& rng);

}  // namespace kiln
