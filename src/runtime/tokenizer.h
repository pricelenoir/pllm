// Byte-level BPE tokenizer for Qwen2/Qwen3, loaded from Hugging Face tokenizer.json.
// Input is not NFC-normalized (Hugging Face does normalize), so ids differ on text that isn't already NFC.
//
// Text -> ids in three stages:
//   1. split out added/special tokens such as "<|im_start|>" (matched literally);
//   2. pre-tokenize each remaining segment with Qwen's regex into "words" (" hello", "123"→"1","2","3"...);
//   3. BPE each word: start from its UTF-8 bytes, repeatedly merge the highest-priority adjacent pair.
#pragma once
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "core/result.h"

namespace pllm {

// Stage 2 on its own (exposed for unit tests): splits `text` exactly like the HF Split pre-tokenizer
//   (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
std::vector<std::string_view> pretokenize(std::string_view text);

class Tokenizer {
 public:
  static Result<Tokenizer> load(const std::string& tokenizer_json_path);

  std::vector<int> encode(std::string_view text) const;
  std::string decode(int id) const;  // raw bytes; may be part of a multi-byte UTF-8 character
  std::string decode(const std::vector<int>& ids) const;
  int token_id(std::string_view s) const;  // exact vocab or added-token lookup; -1 if absent

 private:
  void bpe(std::string_view word, std::vector<int>& out) const;

  struct Merge { int rank; int merged; };
  std::vector<std::string> id_to_bytes_;                 // id -> raw bytes
  std::unordered_map<std::string, int> bytes_to_id_;     // raw bytes -> id (BPE vocab only)
  std::unordered_map<uint64_t, Merge> merges_;           // (left id << 32 | right id) -> merge
  std::vector<std::pair<std::string, int>> added_;       // added tokens (content, id)
  bool added_first_byte_[256] = {};                      // fast reject when scanning for added tokens
};

}  // namespace pllm
