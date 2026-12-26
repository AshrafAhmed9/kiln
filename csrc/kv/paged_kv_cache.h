#pragma once
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace kiln {

// KV cache of fixed-size blocks from a shared pool, taken as a text grows.
// Texts with the same prompt share blocks, copy-on-write. A block id means the
// same block in every layer, so one block table covers all layers.
class PagedKVCache {
 public:
  PagedKVCache(int64_t n_layers, int64_t num_blocks, int64_t block_size,
               int64_t n_kv_heads, int64_t head_dim);

  bool MatchesShape(int64_t layers, int64_t heads, int64_t dim) const {
    return n_layers_ == layers && n_kv_heads_ == heads && head_dim_ == dim;
  }

  int64_t block_size() const { return block_size_; }
  int64_t num_free_blocks() const { return free_blocks_.size(); }

  // Takes a block from the pool; returns -1 if empty.
  int64_t AllocateBlock();

  void IncRef(int64_t block_id);

  // Drops one reference; at zero the block returns to the pool.
  void DecRef(int64_t block_id);

  int64_t RefCount(int64_t block_id) const { return ref_counts_[block_id]; }

  float* K(int64_t layer, int64_t block_id);
  float* V(int64_t layer, int64_t block_id);
  const float* K(int64_t layer, int64_t block_id) const;
  const float* V(int64_t layer, int64_t block_id) const;

  // Copies all layers' K/V from one block to another (the copy in
  // copy-on-write).
  void CopyBlockContents(int64_t from_block, int64_t to_block);

 private:
  int64_t n_layers_;
  int64_t block_size_;
  int64_t n_kv_heads_;
  int64_t head_dim_;
  std::vector<int64_t> ref_counts_;
  std::vector<int64_t> free_blocks_;
  // k_[layer]: every block's keys for that layer, back to back. v_ likewise.

  size_t FloatsPerBlock() const {
    return static_cast<size_t>(block_size_ * n_kv_heads_ * head_dim_);
  }

  std::vector<std::vector<float>> k_;
  std::vector<std::vector<float>> v_;
};

// One text's block table and length.
class PagedSequence {
 public:
  PagedSequence(PagedKVCache* cache);

  static PagedSequence Fresh(PagedKVCache* cache);

  // Shares all of parent's blocks; nothing is copied until a write hits a
  // shared one.
  static PagedSequence Fork(const PagedSequence& parent);

  PagedKVCache& cache() { return *cache_; }
  int64_t length() const { return length_; }

  // Returns (block_id, slot) to write the next token into, for every layer.
  // Copies the last block first if it is shared.
  std::pair<int64_t, int64_t> PrepareWriteSlot();

  // Call after writing the token into every layer at the returned slot.
  void CommitToken() { ++length_; }

  void Release();

  const std::vector<int64_t>& block_table() const { return block_table_; }

 private:
  PagedKVCache* cache_;
  std::vector<int64_t> block_table_;
  int64_t length_ = 0;
};

}  // namespace kiln
