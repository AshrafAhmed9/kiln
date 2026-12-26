// Compare identical CPU requests with and without prefix reuse.
#include <algorithm>
#include <chrono>
#include <iostream>
#include <stdexcept>
#include <vector>

#include "executor/model.h"
#include "kv/paged_kv_cache.h"

namespace {
constexpr int kRequests = 8;
constexpr int kTokens = 128;
constexpr int kBlock = 16;
constexpr int kBlocks = kRequests * kTokens / kBlock;

struct Result {
  double ms;
  int64_t blocks;
  std::vector<float> logits;
};

Result Run(const kiln::Model& model, kiln::PagedKVCache& pool, int prefix,
           bool reuse) {
  const int vocab = model.config().vocab_size;
  std::vector<float> logits(kRequests * vocab);
  std::vector<kiln::PagedSequence> requests;
  requests.reserve(kRequests);
  const auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < kRequests; ++i) {
    if (reuse && i > 0) {
      requests.push_back(kiln::PagedSequence::Fork(requests.front()));
      continue;
    }
    requests.emplace_back(&pool);
    for (int t = 0; t < prefix; ++t)
      model.ForwardPagedToken(t % vocab, requests.back(), &logits[i * vocab]);
  }

  // Advance all active sequences one token at a time after they diverge.
  for (int t = prefix; t < kTokens; ++t)
    for (int i = 0; i < kRequests; ++i)
      model.ForwardPagedToken((t + i) % vocab, requests[i], &logits[i * vocab]);

  const auto end = std::chrono::steady_clock::now();
  const auto blocks = kBlocks - pool.num_free_blocks();
  for (auto& seq : requests) seq.Release();
  if (pool.num_free_blocks() != kBlocks) throw std::runtime_error("block leak");
  return {std::chrono::duration<double, std::milli>(end - start).count(),
          blocks, std::move(logits)};
}
}  // namespace

int main() {
  kiln::ModelConfig cfg;
  cfg.vocab_size = 128;
  cfg.hidden_size = 32;
  cfg.n_layers = 2;
  cfg.n_heads = 4;
  cfg.n_kv_heads = 2;
  cfg.head_dim = 8;
  cfg.ffn_hidden = 64;
  cfg.max_seq_len = kTokens;
  auto model = kiln::Model::LoadRandom(cfg, 42);
  kiln::PagedKVCache pool(cfg.n_layers, kBlocks, kBlock, cfg.n_kv_heads,
                          cfg.head_dim);
  std::cout
      << "prefix,independent_blocks,shared_blocks,independent_ms,shared_ms\n";
  for (int prefix : {0, 64, 95, 96}) {
    std::vector<double> times[2];
    int64_t blocks[2] = {};
    for (int trial = 0; trial < 10; ++trial) {
      // Alternate order and discard the first pair as a warmup.
      const int first = trial % 2;
      auto a = Run(model, pool, prefix, first);
      auto b = Run(model, pool, prefix, !first);
      if (a.logits != b.logits) throw std::runtime_error("logits differ");
      if (trial == 0) continue;
      times[first].push_back(a.ms);
      times[!first].push_back(b.ms);
      blocks[first] = a.blocks;
      blocks[!first] = b.blocks;
    }
    for (auto& samples : times) std::sort(samples.begin(), samples.end());
    std::cout << prefix << ',' << blocks[0] << ',' << blocks[1] << ','
              << times[0][4] << ',' << times[1][4] << '\n';
  }
}
