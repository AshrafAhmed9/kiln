#include "executor/sampler.h"

#include <gtest/gtest.h>

namespace kiln {
namespace {

TEST(Sampler, GreedyPicksHighestScore) {
  float logits[4] = {1.0f, 5.0f, 3.0f, -2.0f};
  EXPECT_EQ(GreedyArgmax(logits, 4), 1);
}

// Temperature 0 must equal GreedyArgmax.
TEST(Sampler, ZeroTemperatureIsGreedy) {
  float logits[4] = {1.0f, 5.0f, 3.0f, -2.0f};
  SamplerConfig config;
  config.temperature = 0.0f;
  std::mt19937 rng(42);

  int32_t result = Sample(logits, 4, config, rng);
  EXPECT_EQ(result, 1);
}

// top_k = 1 always returns the best token, whatever the temperature.
TEST(Sampler, TopKOneAlwaysPicksBestWord) {
  float logits[4] = {1.0f, 5.0f, 3.0f, -2.0f};
  SamplerConfig config;
  config.temperature = 1.0f;
  config.top_k = 1;
  std::mt19937 rng(7);

  for (int i = 0; i < 10; ++i) {
    int32_t result = Sample(logits, 4, config, rng);
    EXPECT_EQ(result, 1);
  }
}

// Same rng state gives the same choice.
TEST(Sampler, SameSeedGivesSameResult) {
  float logits[4] = {1.0f, 1.0f, 1.0f, 1.0f};  // all equally likely
  SamplerConfig config;
  config.temperature = 1.0f;

  std::mt19937 rng_a(123);
  std::mt19937 rng_b(123);
  int32_t result_a = Sample(logits, 4, config, rng_a);
  int32_t result_b = Sample(logits, 4, config, rng_b);

  EXPECT_EQ(result_a, result_b);
}

}  // namespace
}  // namespace kiln
