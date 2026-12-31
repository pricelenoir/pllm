#include "core/json.h"

#include <cstdint>
#include <cstdio>

#include <cstdlib>
#include <cstring>
#include <format>

namespace pllm {

const Json* Json::find(std::string_view key) const {
  if (type_ != Type::kObject) return nullptr;
  for (const auto& [k, v] : obj_)
    if (k == key) return &v;
  return nullptr;
}

// Recursive-descent parser over a string_view. `p` is the cursor; on error, `err` is set and
// every function unwinds by returning false.
class JsonParser {
 public:
  explicit JsonParser(std::string_view s) : s_(s) {}

  bool parse_value(Json& out, int depth) {
    if (depth > 128) return fail("nesting too deep");
    skip_ws();
    if (p_ >= s_.size()) return fail("unexpected end");
    char c = s_[p_];
    if (c == '{') return parse_object(out, depth);
    if (c == '[') return parse_array(out, depth);
    if (c == '"') { out.type_ = Json::Type::kString; return parse_string(out.str_); }
    if (literal("true")) { out.type_ = Json::Type::kBool; out.bool_ = true; return true; }
    if (literal("false")) { out.type_ = Json::Type::kBool; return true; }
    if (literal("null")) { out.type_ = Json::Type::kNull; return true; }
    return parse_number(out);
  }

  bool at_end() { skip_ws(); return p_ == s_.size(); }
  std::string error() const { return err_ + " at byte " + std::to_string(p_); }

 private:
  bool fail(const char* msg) { if (err_.empty()) err_ = msg; return false; }
  void skip_ws() {
    while (p_ < s_.size() && (s_[p_] == ' ' || s_[p_] == '\n' || s_[p_] == '\r' || s_[p_] == '\t')) ++p_;
  }
  bool literal(std::string_view lit) {
    if (s_.substr(p_, lit.size()) != lit) return false;
    p_ += lit.size();
    return true;
  }
  bool expect(char c) {
    skip_ws();
    if (p_ < s_.size() && s_[p_] == c) { ++p_; return true; }
    return false;
  }

  bool parse_object(Json& out, int depth) {
    out.type_ = Json::Type::kObject;
    ++p_;  // '{'
    if (expect('}')) return true;
    do {
      skip_ws();
      std::string key;
      if (p_ >= s_.size() || s_[p_] != '"' || !parse_string(key)) return fail("expected key");
      if (!expect(':')) return fail("expected ':'");
      out.obj_.emplace_back(std::move(key), Json{});
      if (!parse_value(out.obj_.back().second, depth + 1)) return false;
    } while (expect(','));
    return expect('}') || fail("expected '}'");
  }

  bool parse_array(Json& out, int depth) {
    out.type_ = Json::Type::kArray;
    ++p_;  // '['
    if (expect(']')) return true;
    do {
      out.arr_.emplace_back();
      if (!parse_value(out.arr_.back(), depth + 1)) return false;
    } while (expect(','));
    return expect(']') || fail("expected ']'");
  }

  bool parse_number(Json& out) {
    size_t start = p_;
    while (p_ < s_.size() && std::strchr("+-0123456789.eE", s_[p_]) && s_[p_] != '\0') ++p_;
    if (p_ == start) return fail("unexpected character");
    char buf[64];
    size_t n = p_ - start;
    if (n >= sizeof(buf)) return fail("number too long");
    std::memcpy(buf, s_.data() + start, n);
    buf[n] = '\0';
    char* end = nullptr;
    out.type_ = Json::Type::kNumber;
    out.num_ = std::strtod(buf, &end);
    return end == buf + n || fail("bad number");
  }

  bool hex4(uint32_t& v) {
    if (p_ + 4 > s_.size()) return fail("short \\u escape");
    v = 0;
    for (int i = 0; i < 4; ++i) {
      char c = s_[p_++];
      v <<= 4;
      if (c >= '0' && c <= '9') v |= uint32_t(c - '0');
      else if (c >= 'a' && c <= 'f') v |= uint32_t(c - 'a' + 10);
      else if (c >= 'A' && c <= 'F') v |= uint32_t(c - 'A' + 10);
      else return fail("bad hex digit");
    }
    return true;
  }

  static void append_utf8(std::string& s, uint32_t cp) {
    if (cp < 0x80) {
      s += char(cp);
    } else if (cp < 0x800) {
      s += char(0xC0 | (cp >> 6));
      s += char(0x80 | (cp & 0x3F));
    } else if (cp < 0x10000) {
      s += char(0xE0 | (cp >> 12));
      s += char(0x80 | ((cp >> 6) & 0x3F));
      s += char(0x80 | (cp & 0x3F));
    } else {
      s += char(0xF0 | (cp >> 18));
      s += char(0x80 | ((cp >> 12) & 0x3F));
      s += char(0x80 | ((cp >> 6) & 0x3F));
      s += char(0x80 | (cp & 0x3F));
    }
  }

  bool parse_string(std::string& out) {
    ++p_;  // opening quote
    while (p_ < s_.size()) {
      // Fast path: copy a run of plain bytes at once (tokenizer.json is mostly this).
      size_t run = p_;
      while (run < s_.size() && s_[run] != '"' && s_[run] != '\\') ++run;
      out.append(s_.data() + p_, run - p_);
      p_ = run;
      if (p_ >= s_.size()) break;
      if (s_[p_] == '"') { ++p_; return true; }
      ++p_;  // backslash
      if (p_ >= s_.size()) break;
      char e = s_[p_++];
      switch (e) {
        case '"': out += '"'; break;
        case '\\': out += '\\'; break;
        case '/': out += '/'; break;
        case 'b': out += '\b'; break;
        case 'f': out += '\f'; break;
        case 'n': out += '\n'; break;
        case 'r': out += '\r'; break;
        case 't': out += '\t'; break;
        case 'u': {
          uint32_t cp;
          if (!hex4(cp)) return false;
          // UTF-16 surrogate pair: 😀 -> U+1F600
          if (cp >= 0xD800 && cp < 0xDC00) {
            uint32_t lo;
            if (!literal("\\u") || !hex4(lo) || lo < 0xDC00 || lo >= 0xE000)
              return fail("bad surrogate pair");
            cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
          }
          append_utf8(out, cp);
          break;
        }
        default: return fail("bad escape");
      }
    }
    return fail("unterminated string");
  }

  std::string_view s_;
  size_t p_ = 0;
  std::string err_;
};

Result<Json> Json::parse(std::string_view text) {
  JsonParser parser(text);
  Json root;
  if (!parser.parse_value(root, 0)) return pllm::fail(parser.error());
  if (!parser.at_end()) return pllm::fail("trailing data after JSON value");
  return root;
}

std::string json_quote(std::string_view text) {
  std::string out = "\"";
  for (const char c : text) {
    if (c == '"' || c == '\\') out += '\\', out += c;
    else if (c == '\n') out += "\\n";
    else if (uint8_t(c) < 0x20) out += std::format("\\u{:04x}", uint8_t(c));
    else out += c;
  }
  return out += '"';
}

Result<std::string> read_file(const std::string& path) {
  FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) return fail("cannot read " + path);
  std::string out;
  char buf[1 << 16];  // in chunks: a pipe has no size to ask for
  while (const size_t n = std::fread(buf, 1, sizeof(buf), f)) out.append(buf, n);
  const bool failed = std::ferror(f);
  std::fclose(f);
  if (failed) return fail("cannot read " + path);
  return out;
}

}  // namespace pllm
