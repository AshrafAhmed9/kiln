#pragma once

#include <cstdint>
#include <memory>

#include "executor/model.h"

namespace kiln {

// GPU model, one text at a time. Keeps its own contiguous KV cache in GPU
// memory (the paged cache is CPU-only).
class CudaModel {
 public:
  explicit CudaModel(const Model& model);
  ~CudaModel();

  CudaModel(const CudaModel&) = delete;
  CudaModel& operator=(const CudaModel&) = delete;
  CudaModel(CudaModel&&) noexcept;
  CudaModel& operator=(CudaModel&&) noexcept;

  // No cache. Copies logits [seq_len, vocab_size] to the CPU. start_pos as in
  // Model::Forward.
  void Forward(const int32_t* tokens, int64_t seq_len, int64_t start_pos,
               float* out_logits) const;

  // Uses the GPU KV cache. start_pos must equal the cached length (catches
  // mixed-up texts).
  void ForwardCached(const int32_t* tokens, int64_t seq_len, int64_t start_pos,
                     float* out_logits) const;
  void ResetCache() const;
  const ModelConfig& config() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
  void ForwardImpl(const int32_t* tokens, int64_t seq_len, int64_t start_pos,
                   float* out_logits, bool use_cache) const;
};

}  // namespace kiln
