// Tokenizer pieces that need no model: the Qwen2/3 pre-tokenizer regex, and refusing corrupt tokenizer.json files.
// The regex goes one alternative at a time; its expected splits were checked against
// HF: tokenizers.pre_tokenizers.Split(Regex(<pattern>), "isolated").pre_tokenize_str(s).
#include <gtest/gtest.h>
#include <unistd.h>

#include <cstdlib>
#include <format>
#include <fstream>

#include "runtime/tokenizer.h"

namespace pllm {
namespace {

std::vector<std::string> split(std::string_view s) {
  std::vector<std::string> out;
  for (auto v : pretokenize(s)) out.emplace_back(v);
  return out;
}
using V = std::vector<std::string>;

TEST(Pretokenize, WordsTakeOneLeadingSpace) {
  EXPECT_EQ(split("Hello world"), (V{"Hello", " world"}));
  EXPECT_EQ(split("(foo) bar"), (V{"(foo", ")", " bar"}));
}

TEST(Pretokenize, Contractions) {
  EXPECT_EQ(split("don't"), (V{"don", "'t"}));
  EXPECT_EQ(split("WE'LL"), (V{"WE", "'LL"}));
  EXPECT_EQ(split("'sup"), (V{"'s", "up"}));  // alternative 1 wins over 2 (leftmost-first)
}

TEST(Pretokenize, DigitsAreSingle) {
  EXPECT_EQ(split("2024"), (V{"2", "0", "2", "4"}));
  EXPECT_EQ(split("a 1"), (V{"a", " ", "1"}));  // a lone space before a digit is its own token
}

TEST(Pretokenize, PunctuationRunsAndNewlines) {
  EXPECT_EQ(split("hi!!!\n\nyo"), (V{"hi", "!!!\n\n", "yo"}));
  EXPECT_EQ(split("a ..."), (V{"a", " ..."}));
}

TEST(Pretokenize, WhitespaceBacktracking) {
  // \s+(?!\S): the last space of a run is left for the following word.
  EXPECT_EQ(split("a   b"), (V{"a", "  ", " b"}));
  // \s*[\r\n]+: whitespace up to and including the last newline.
  EXPECT_EQ(split("a \n  b"), (V{"a", " \n", " ", " b"}));
  // Trailing whitespace at end of text is one token.
  EXPECT_EQ(split("end   "), (V{"end", "   "}));
  // A tab can be the optional leading character of a word.
  EXPECT_EQ(split("x\ty"), (V{"x", "\ty"}));
}

TEST(Pretokenize, Unicode) {
  EXPECT_EQ(split("caf\xC3\xA9 ok"), (V{"caf\xC3\xA9", " ok"}));      // é is a letter
  EXPECT_EQ(split("\xE2\x91\xA0\xC2\xBD"), (V{"\xE2\x91\xA0", "\xC2\xBD"}));  // ① ½ are \p{N} (No)
}

// tokenizer.json with all 256 single-byte entries (in GPT-2's printable alphabet) plus `extra` vocab entries.
Result<Tokenizer> load_with(const std::string& extra, const std::string& added = "", int first_byte = 0) {
  std::string vocab;
  for (int b = first_byte, n = 0; b < 256; ++b) {
    const bool printable = (b >= '!' && b <= '~') || (b >= 0xA1 && b <= 0xAC) || b >= 0xAE;
    vocab += std::format("{}\"\\u{:04x}\": {}", vocab.empty() ? "" : ",", printable ? b : 256 + n++, b);
  }
  char path[] = "/tmp/pllm_tokenizer_XXXXXX";
  close(mkstemp(path));
  std::ofstream(path) << R"({"model": {"vocab": {)" << vocab << extra << R"(}, "merges": []}, "added_tokens": [)" << added
                      << "]}";
  auto t = Tokenizer::load(path);
  unlink(path);
  return t;
}

TEST(TokenizerLoad, CorruptFilesAreRefused) {
  auto good = load_with(R"(, "ab": 256)", R"({"content": "<x>", "id": 257})");
  ASSERT_TRUE(good) << good.error();
  EXPECT_EQ(good->encode("a <x>"), (std::vector<int>{'a', ' ', 257}));
  for (const char* id : {"-1", "1e18", "\"7\""}) {
    EXPECT_FALSE(load_with(std::format(", \"ab\": {}", id))) << id;
    EXPECT_FALSE(load_with("", std::format("{{\"content\": \"<x>\", \"id\": {}}}", id))) << id;
  }
  EXPECT_FALSE(load_with("", "", 1));  // a missing single byte: BPE could not start
}

}  // namespace
}  // namespace pllm
