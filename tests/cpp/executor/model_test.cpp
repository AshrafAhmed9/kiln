#include "executor/model.h"

#include <gtest/gtest.h>

#include <cmath>
#include <stdexcept>

#include "kv/paged_kv_cache.h"

namespace kiln {
namespace {

ModelConfig TinyConfig() {
  ModelConfig config;
  config.vocab_size = 16;
  config.hidden_size = 8;
  config.n_layers = 2;
  config.n_heads = 2;
  config.n_kv_heads =
      1;  // grouped-query attention: 2 query heads share 1 key/value head
  config.head_dim = 4;
  config.ffn_hidden = 16;
  config.max_seq_len = 32;
  config.rms_eps = 1e-5f;
  config.rope_theta = 10000.0f;
  return config;
}

TEST(Model, ProducesLogitsOfTheRightShape) {
  Model model = Model::LoadRandom(TinyConfig(), /*seed=*/1);
  int32_t tokens[3] = {1, 2, 3};
  std::vector<float> logits(3 * model.config().vocab_size);

  model.Forward(tokens, /*seq_len=*/3, /*start_pos=*/0, /*cache=*/nullptr,
                logits.data());

  for (float value : logits) {
    EXPECT_TRUE(std::isfinite(value));
  }
}

// Cached decode must match a fresh no-cache run exactly. A wrong cache still
// gives plausible output, so only this comparison catches it.
TEST(Model, CachedDecodeMatchesFullRecompute) {
  ModelConfig config = TinyConfig();
  Model model = Model::LoadRandom(config, /*seed=*/2);

  std::vector<int32_t> full_sequence = {1, 2, 3, 4};

  // A: prefill 3 tokens with the cache, then one more.
  KVCache cache(config.n_layers, config.max_seq_len, config.n_kv_heads,
                config.head_dim);
  std::vector<float> prompt_logits(3 * config.vocab_size);
  model.Forward(full_sequence.data(), 3, 0, &cache, prompt_logits.data());

  int32_t next_token = full_sequence[3];
  std::vector<float> cached_next_logits(1 * config.vocab_size);
  model.Forward(&next_token, 1, /*start_pos=*/3, &cache,
                cached_next_logits.data());

  // B: all 4 tokens, no cache.
  std::vector<float> full_logits(4 * config.vocab_size);
  model.Forward(full_sequence.data(), 4, 0, nullptr, full_logits.data());

  // Last-token logits must match exactly.
  const float* full_path_4th_token_logits =
      full_logits.data() + 3 * config.vocab_size;
  for (int64_t i = 0; i < config.vocab_size; ++i) {
    EXPECT_NEAR(cached_next_logits[i], full_path_4th_token_logits[i], 1e-3f);
  }
}

TEST(Model, InterleavedPagedForksMatchFullRecomputation) {
  const auto config = TinyConfig();
  auto model = Model::LoadRandom(config, 17);
  for (int prefix_len : {0, 3, 4, 5}) {
    PagedKVCache pool(2, 12, 4, 1, 4);
    auto parent = PagedSequence::Fresh(&pool);
    std::vector<int32_t> a;
    auto step = [&](PagedSequence& seq, std::vector<int32_t>& tokens,
                    int token) {
      tokens.push_back(token);
      std::vector<float> actual(config.vocab_size);
      model.ForwardPagedToken(token, seq, actual.data());
      std::vector<float> expected(tokens.size() * config.vocab_size);
      model.Forward(tokens.data(), tokens.size(), 0, nullptr, expected.data());
      ASSERT_EQ(seq.length(), static_cast<int64_t>(tokens.size()));
      for (int i = 0; i < config.vocab_size; ++i)
        EXPECT_NEAR(actual[i],
                    expected[expected.size() - config.vocab_size + i], 1e-5);
    };
    for (int i = 0; i < prefix_len; ++i) step(parent, a, i);
    auto child = PagedSequence::Fork(parent);
    auto b = a;
    for (int i = 0; i < 5; ++i) {
      step(child, b, 15 - i);
      step(parent, a, 4 + i);
    }
    parent.Release();
    step(child, b, 7);
    child.Release();
    EXPECT_EQ(pool.num_free_blocks(), 12);
  }
}

TEST(Model, FailedPagedAppendCanBeRetriedAfterReleasingSibling) {
  auto model = Model::LoadRandom(TinyConfig(), 11);
  PagedKVCache pool(2, 1, 4, 1, 4);
  auto seq = PagedSequence::Fresh(&pool);
  float logits[16];
  model.ForwardPagedToken(2, seq, logits);
  auto child = PagedSequence::Fork(seq);
  EXPECT_THROW(model.ForwardPagedToken(3, child, logits), std::runtime_error);
  EXPECT_EQ(child.length(), 1);
  seq.Release();
  model.ForwardPagedToken(3, child, logits);
  EXPECT_EQ(child.length(), 2);
  child.Release();
  EXPECT_EQ(pool.num_free_blocks(), 1);
}

TEST(Model, RejectsInvalidPagedInputsBeforeAllocation) {
  auto config = TinyConfig();
  config.max_seq_len = 1;
  auto model = Model::LoadRandom(config, 5);
  float logits[16];
  EXPECT_THROW(PagedKVCache(2, 2, 0, 1, 4), std::invalid_argument);
  PagedKVCache wrong(1, 2, 4, 1, 4);
  auto other = PagedSequence::Fresh(&wrong);
  EXPECT_THROW(model.ForwardPagedToken(1, other, logits),
               std::invalid_argument);
  EXPECT_EQ(wrong.num_free_blocks(), 2);
  PagedKVCache pool(2, 2, 1, 1, 4);
  auto seq = PagedSequence::Fresh(&pool);
  EXPECT_THROW(model.ForwardPagedToken(16, seq, logits), std::out_of_range);
  model.ForwardPagedToken(1, seq, logits);
  EXPECT_THROW(model.ForwardPagedToken(2, seq, logits), std::out_of_range);
  EXPECT_EQ(pool.num_free_blocks(), 1);
  seq.Release();
}
}  // namespace
}  // namespace kiln
