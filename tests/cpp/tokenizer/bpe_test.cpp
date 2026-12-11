#include "tokenizer/bpe.h"

#include <gtest/gtest.h>

#include <cstdio>
#include <fstream>

namespace kiln {
namespace {

// Hand-built tokenizer.json (byte symbols for 'a','b','c',' ' plus two merges).
// Checks encode/decode round-trips and a known merge sequence.
std::string WriteTestTokenizer() {
  std::string path = "/tmp/kiln_test_tokenizer.json";
  // Merges: "a"+"b" -> "ab" (rank 0), "ab"+"c" -> "abc" (rank 1).
  std::string json = R"({
    "model": {
      "vocab": {"a": 0, "b": 1, "c": 2, "ab": 3, "abc": 4,
                "Ġ": 5, "Ġa": 6},
      "merges": ["a b", "ab c", "Ġ a"]
    }
  })";
  std::ofstream out(path);
  out << json;
  return path;
}

TEST(BpeTokenizer, MergesInRankOrder) {
  std::string path = WriteTestTokenizer();
  BpeTokenizer tok = BpeTokenizer::Load(path);

  std::vector<int32_t> ids = tok.Encode("abc");
  // a, b, c merge down to "abc" (id 4) in rank order.
  ASSERT_EQ(ids.size(), 1u);
  EXPECT_EQ(ids[0], 4);

  std::remove(path.c_str());
}

TEST(BpeTokenizer, EncodeDecodeRoundTrips) {
  std::string path = WriteTestTokenizer();
  BpeTokenizer tok = BpeTokenizer::Load(path);

  std::string original = "abc";
  std::vector<int32_t> ids = tok.Encode(original);
  std::string decoded = tok.Decode(ids);
  EXPECT_EQ(decoded, original);

  std::remove(path.c_str());
}

TEST(BpeTokenizer, NoMergeAvailableLeavesSymbolsSeparate) {
  std::string path = WriteTestTokenizer();
  BpeTokenizer tok = BpeTokenizer::Load(path);

  // "c" has no merge partner, stays id 2.
  std::vector<int32_t> ids = tok.Encode("c");
  ASSERT_EQ(ids.size(), 1u);
  EXPECT_EQ(ids[0], 2);

  std::remove(path.c_str());
}

TEST(BpeTokenizer, LeadingSpaceStaysWithTheFollowingWord) {
  std::string path = WriteTestTokenizer();
  BpeTokenizer tok = BpeTokenizer::Load(path);

  // GPT-2 maps a space to "Ġ". The leading space must stay in the pre-token so
  // the "Ġ" + "a" merge can apply.
  std::vector<int32_t> ids = tok.Encode(" a");
  ASSERT_EQ(ids.size(), 1u);
  EXPECT_EQ(ids[0], 6);

  std::remove(path.c_str());
}

}  // namespace
}  // namespace kiln
