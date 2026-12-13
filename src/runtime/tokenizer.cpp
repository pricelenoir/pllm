#include "runtime/tokenizer.h"

#include <algorithm>
#include <climits>

#include "core/config.h"
#include "core/json.h"

namespace pllm {
namespace {

#include "runtime/unicode_tables.inc"

template <size_t N>
bool in_ranges(const uint32_t (&r)[N][2], uint32_t cp) {
  // Binary search for the last range whose start is <= cp.
  size_t lo = 0, hi = N;
  while (lo < hi) {
    size_t mid = (lo + hi) / 2;
    if (r[mid][0] <= cp) lo = mid + 1; else hi = mid;
  }
  return lo > 0 && cp <= r[lo - 1][1];
}

bool is_letter(uint32_t cp) { return cp < 0x80 ? ((cp | 0x20) >= 'a' && (cp | 0x20) <= 'z') : in_ranges(kLetterRanges, cp); }
bool is_number(uint32_t cp) { return cp < 0x80 ? (cp >= '0' && cp <= '9') : in_ranges(kNumberRanges, cp); }
bool is_crlf(uint32_t cp) { return cp == '\r' || cp == '\n'; }
// Regex \s with Unicode semantics = the Unicode White_Space property (PropList.txt).
bool is_space(uint32_t cp) {
  return (cp >= 0x09 && cp <= 0x0D) || cp == 0x20 || cp == 0x85 || cp == 0xA0 || cp == 0x1680 ||
         (cp >= 0x2000 && cp <= 0x200A) || cp == 0x2028 || cp == 0x2029 || cp == 0x202F ||
         cp == 0x205F || cp == 0x3000;
}

// Decodes UTF-8 into code points plus the byte offset where each starts (offs has one extra entry
// = text.size()). An invalid byte becomes its own "code point" 0xFFFD, which belongs to no class.
void decode_utf8(std::string_view s, std::vector<uint32_t>& cps, std::vector<size_t>& offs) {
  for (size_t i = 0; i < s.size();) {
    auto c = static_cast<unsigned char>(s[i]);
    int len = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 0;
    uint32_t cp = len == 1 ? c : len == 2 ? (c & 0x1F) : len == 3 ? (c & 0x0F) : (c & 0x07);
    bool ok = len > 0 && i + size_t(len) <= s.size();
    for (int k = 1; ok && k < len; ++k) {
      auto cc = static_cast<unsigned char>(s[i + size_t(k)]);
      ok = (cc >> 6) == 2;
      cp = (cp << 6) | (cc & 0x3F);
    }
    if (!ok) { len = 1; cp = 0xFFFD; }
    cps.push_back(cp);
    offs.push_back(i);
    i += size_t(len);
  }
  offs.push_back(s.size());
}

// GPT-2's bytes_to_unicode: byte b -> printable code point. vocab/merges in tokenizer.json are
// written in this alphabet so that every byte string is printable (space 0x20 -> 'Ġ' U+0120).
// https://github.com/openai/gpt-2/blob/master/src/encoder.py (bytes_to_unicode)
void byte_level_tables(uint32_t byte_to_cp[256]) {
  int n = 0;
  for (uint32_t b = 0; b < 256; ++b) {
    bool printable = (b >= '!' && b <= '~') || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE && b <= 0xFF);
    byte_to_cp[b] = printable ? b : 256u + uint32_t(n++);
  }
}

}  // namespace

// ---- Stage 2: the pre-tokenizer regex, one alternative at a time (leftmost-first, like Oniguruma).
std::vector<std::string_view> pretokenize(std::string_view text) {
  std::vector<uint32_t> c;
  std::vector<size_t> off;
  decode_utf8(text, c, off);
  const size_t m = c.size();
  auto other = [&](size_t j) { return !is_space(c[j]) && !is_letter(c[j]) && !is_number(c[j]); };
  auto lower = [&](size_t j) { return j < m && c[j] < 0x80 ? (c[j] | 0x20) : 0u; };

  std::vector<std::string_view> out;
  for (size_t i = 0; i < m;) {
    size_t end = i;  // exclusive end (code point index) of this match
    // 1. (?i:'s|'t|'re|'ve|'m|'ll|'d): English contractions, ASCII case-insensitive
    if (c[i] == '\'') {
      uint32_t a = lower(i + 1), b = lower(i + 2);
      if (a == 's' || a == 't' || a == 'm' || a == 'd') end = i + 2;
      else if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l')) end = i + 3;
    }
    // 2. [^\r\n\p{L}\p{N}]?\p{L}+: a word, optionally with one leading non-letter (" hello", "(foo")
    if (end == i) {
      size_t j = i;
      if (!is_crlf(c[j]) && !is_letter(c[j]) && !is_number(c[j]) && j + 1 < m && is_letter(c[j + 1])) ++j;
      if (is_letter(c[j])) {
        while (j < m && is_letter(c[j])) ++j;
        end = j;
      }
    }
    // 3. \p{N}: a single digit/number character (so "2024" becomes "2","0","2","4")
    if (end == i && is_number(c[i])) end = i + 1;
    // 4. ` ?[^\s\p{L}\p{N}]+[\r\n]*`: punctuation run, optional leading space, trailing newlines
    if (end == i) {
      size_t j = i + (c[i] == ' ' && i + 1 < m && other(i + 1) ? 1 : 0);
      if (other(j)) {
        while (j < m && other(j)) ++j;
        while (j < m && is_crlf(c[j])) ++j;
        end = j;
      }
    }
    if (end == i && is_space(c[i])) {
      size_t j = i;
      while (j < m && is_space(c[j])) ++j;  // [i, j) is the whitespace run
      // 5. \s*[\r\n]+: backtracking makes this the run up to and including its last CR/LF.
      for (size_t k = j; k > i; --k)
        if (is_crlf(c[k - 1])) { end = k; break; }
      // 6. \s+(?!\S): whole run at end of text; otherwise leave the last space for the next word.
      if (end == i) end = (j == m) ? j : (j - i >= 2 ? j - 1 : i);
      // 7. \s+: a single space before a non-space that nothing above took (e.g. " 1").
      if (end == i) end = j;
    }
    if (end == i) end = i + 1;  // unreachable: every code point matches some alternative
    out.push_back(text.substr(off[i], off[end] - off[i]));
    i = end;
  }
  return out;
}

// ---- Loading ----------------------------------------------------------------------------------
Result<Tokenizer> Tokenizer::load(const std::string& path) {
  auto j = read_file(path).and_then(Json::parse);
  if (!j) return fail(path + ": " + j.error());
  const Json* model = j->find("model");
  const Json* vocab = model ? model->find("vocab") : nullptr;
  const Json* merges = model ? model->find("merges") : nullptr;
  if (!vocab || !merges || !vocab->is_object() || !merges->is_array())
    return fail("tokenizer.json: missing model.vocab / model.merges");

  // Undo the byte-level alphabet once, so everything below works on raw bytes.
  uint32_t byte_to_cp[256];
  byte_level_tables(byte_to_cp);
  std::unordered_map<uint32_t, char> cp_to_byte;
  for (int b = 0; b < 256; ++b) cp_to_byte[byte_to_cp[b]] = char(b);
  bool ok = true;
  auto to_bytes = [&](const std::string& s) {
    std::vector<uint32_t> cps;
    std::vector<size_t> offs;
    decode_utf8(s, cps, offs);
    std::string r;
    for (uint32_t cp : cps) {
      auto it = cp_to_byte.find(cp);
      if (it == cp_to_byte.end()) ok = false; else r += it->second;
    }
    return r;
  };

  auto valid_id = [&](const Json& v) {  // ids size a table, so a corrupt one must not get through
    const bool valid = v.is_number() && v.number() >= 0 && v.number() < (1 << 20);
    ok &= valid;
    return valid;
  };

  Tokenizer t;
  t.id_to_bytes_.resize(vocab->object().size());
  for (const auto& [s, idv] : vocab->object()) {
    if (!valid_id(idv)) continue;
    auto id = size_t(idv.number());
    if (id >= t.id_to_bytes_.size()) t.id_to_bytes_.resize(id + 1);
    t.id_to_bytes_[id] = to_bytes(s);
    t.bytes_to_id_[t.id_to_bytes_[id]] = int(id);
  }
  for (int b = 0; b < 256; ++b) ok &= t.bytes_to_id_.contains(std::string(1, char(b)));  // bpe() starts from these
  // Merges are listed in priority order: index = rank. Newer files store ["a", "b"], older "a b".
  int rank = 0;
  for (const Json& mj : merges->array()) {
    std::string a, b;
    if (mj.is_array() && mj.array().size() == 2) {
      a = mj.array()[0].str();
      b = mj.array()[1].str();
    } else if (mj.is_string() && mj.str().find(' ') != std::string::npos) {
      a = mj.str().substr(0, mj.str().find(' '));
      b = mj.str().substr(mj.str().find(' ') + 1);
    }
    std::string ab = to_bytes(a), bb = to_bytes(b);
    auto ia = t.bytes_to_id_.find(ab), ib = t.bytes_to_id_.find(bb), im = t.bytes_to_id_.find(ab + bb);
    if (ia == t.bytes_to_id_.end() || ib == t.bytes_to_id_.end() || im == t.bytes_to_id_.end()) {
      ok = false;
      break;
    }
    uint64_t key = (uint64_t(uint32_t(ia->second)) << 32) | uint32_t(ib->second);
    t.merges_.emplace(key, Merge{rank++, im->second});
  }
  if (const Json* added = j->find("added_tokens"); added && added->is_array()) {
    for (const Json& a : added->array()) {
      const Json *c = a.find("content"), *id = a.find("id");
      if (!c || !id || !valid_id(*id)) continue;
      auto i = size_t(id->number());
      if (i >= t.id_to_bytes_.size()) t.id_to_bytes_.resize(i + 1);
      t.id_to_bytes_[i] = c->str();
      t.added_.emplace_back(c->str(), int(i));
      if (!c->str().empty()) t.added_first_byte_[static_cast<unsigned char>(c->str()[0])] = true;
    }
  }
  if (!ok) return fail("tokenizer.json: vocab/merges not in byte-level BPE format");
  return t;
}

// ---- Stage 3: BPE on one pre-token ------------------------------------------------------------
void Tokenizer::bpe(std::string_view word, std::vector<int>& out) const {
  // Start with one symbol per byte. Byte-level BPE guarantees all 256 single bytes are in the vocab.
  std::vector<int> sym;
  sym.reserve(word.size());
  for (char ch : word) sym.push_back(bytes_to_id_.at(std::string(1, ch)));
  // Repeatedly merge the adjacent pair with the lowest rank (leftmost on ties) until none applies.
  // O(len^2) per word, which is fine: words are short and encode isn't on the per-token hot path.
  for (;;) {
    int best_rank = INT_MAX, best_i = -1, best_id = -1;
    for (size_t i = 0; i + 1 < sym.size(); ++i) {
      auto it = merges_.find((uint64_t(uint32_t(sym[i])) << 32) | uint32_t(sym[i + 1]));
      if (it != merges_.end() && it->second.rank < best_rank) {
        best_rank = it->second.rank;
        best_i = int(i);
        best_id = it->second.merged;
      }
    }
    if (best_i < 0) break;
    sym[size_t(best_i)] = best_id;
    sym.erase(sym.begin() + best_i + 1);
  }
  out.insert(out.end(), sym.begin(), sym.end());
}

std::vector<int> Tokenizer::encode(std::string_view text) const {
  std::vector<int> ids;
  auto encode_segment = [&](std::string_view seg) {
    for (std::string_view w : pretokenize(seg)) bpe(w, ids);
  };
  // Stage 1: added tokens are matched literally (leftmost, longest) before any splitting.
  size_t seg_start = 0;
  for (size_t i = 0; i < text.size();) {
    size_t best_len = 0;
    int best_id = -1;
    if (added_first_byte_[static_cast<unsigned char>(text[i])]) {
      for (const auto& [content, id] : added_) {
        if (content.size() > best_len && text.substr(i, content.size()) == content) {
          best_len = content.size();
          best_id = id;
        }
      }
    }
    if (best_len == 0) { ++i; continue; }
    encode_segment(text.substr(seg_start, i - seg_start));
    ids.push_back(best_id);
    i += best_len;
    seg_start = i;
  }
  encode_segment(text.substr(seg_start));
  return ids;
}

std::string Tokenizer::decode(int id) const {
  return id >= 0 && size_t(id) < id_to_bytes_.size() ? id_to_bytes_[size_t(id)] : std::string();
}

std::string Tokenizer::decode(const std::vector<int>& ids) const {
  std::string s;
  for (int id : ids) s += decode(id);
  return s;
}

int Tokenizer::token_id(std::string_view s) const {
  for (const auto& [content, id] : added_)
    if (content == s) return id;
  auto it = bytes_to_id_.find(std::string(s));
  return it == bytes_to_id_.end() ? -1 : it->second;
}

}  // namespace pllm
