// Tokenizer vs Hugging Face `tokenizers` on tests/golden/tokenizer_cases.json (scripts/tokenizer_cases.py).
// pllm doesn't NFC-normalize its input and Hugging Face does, so non-NFC inputs are expected to differ.
#include <chrono>
#include <print>

#include "core/config.h"
#include "core/json.h"
#include "runtime/tokenizer.h"
#include "test_util.h"

namespace pllm {
namespace {

const Tokenizer* tokenizer() {
  static Result<Tokenizer> t = [] {
    auto start = std::chrono::steady_clock::now();
    auto r = Tokenizer::load(test::model_dir() + "/tokenizer.json");
    std::println("  tokenizer load: {:.0f} ms",
                 std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
    EXPECT_TRUE(r) << r.error();
    return r;
  }();
  return t ? &*t : nullptr;
}

TEST(TokenizerGolden, MatchesHuggingFace) {
  if (!test::exists(test::model_dir() + "/tokenizer.json")) GTEST_SKIP() << "model not downloaded";
  auto j = read_file(test::src_path("tests/golden/tokenizer_cases.json")).and_then(Json::parse);
  ASSERT_TRUE(j) << j.error();
  const Tokenizer* tok = tokenizer();
  ASSERT_TRUE(tok);

  int exact = 0, nfc_expected_mismatch = 0;
  const auto& cases = j->find("cases")->array();
  for (const Json& c : cases) {
    const std::string& s = c.find("text")->str();
    std::vector<int> ref;
    for (const Json& id : c.find("ids")->array()) ref.push_back(int(id.number()));
    bool nfc_sensitive = c.find("nfc_sensitive")->boolean();
    std::vector<int> got = tok->encode(s);
    if (nfc_sensitive) {
      // Known limitation: the ids must differ.
      EXPECT_NE(got, ref) << "NFC case now matches. Was NFC implemented? " << s;
      ++nfc_expected_mismatch;
    } else {
      EXPECT_EQ(got, ref) << "text: \"" << s << "\"";
      exact += got == ref;
    }
    EXPECT_EQ(tok->decode(got), s) << "round trip";
  }
  std::printf("  %d/%zu cases exact, %d NFC-sensitive case(s) differ as documented\n", exact,
              cases.size() - size_t(nfc_expected_mismatch), nfc_expected_mismatch);
}

TEST(TokenizerGolden, DecodeSpecialTokens) {
  if (!test::exists(test::model_dir() + "/tokenizer.json")) GTEST_SKIP() << "model not downloaded";
  const Tokenizer* tok = tokenizer();
  ASSERT_TRUE(tok);
  EXPECT_EQ(tok->token_id("<|im_end|>"), 151645);
  EXPECT_EQ(tok->decode(151645), "<|im_end|>");
  EXPECT_EQ(tok->decode(tok->encode(" hello world")), " hello world");
}

}  // namespace
}  // namespace pllm
