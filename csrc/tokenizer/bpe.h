#pragma once
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace kiln {

// Byte-level BPE tokenizer loaded from a HF tokenizer.json (vocab plus ranked
// merges). Starts from single bytes, so any text round-trips.
class BpeTokenizer {
 public:
  static BpeTokenizer Load(const std::string& tokenizer_json_path);

  std::vector<int32_t> Encode(const std::string& text) const;
  std::string Decode(const std::vector<int32_t>& ids) const;

 private:
  BpeTokenizer() = default;

  std::vector<int32_t> BpeMergeWord(
      const std::vector<std::string>& symbols) const;

  std::unordered_map<std::string, int32_t> vocab_;
  std::unordered_map<int32_t, std::string> id_to_token_;
  // A lower rank merges first.
  std::unordered_map<std::string, int32_t> merge_rank_;  // key: "a\x00b"

  // GPT-2 byte -> visible character table.
  std::unordered_map<uint8_t, std::string> byte_to_unicode_;
  std::unordered_map<std::string, uint8_t> unicode_to_byte_;
};

}  // namespace kiln
