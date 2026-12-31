// Minimal JSON DOM parser, enough for config.json, safetensors headers, tokenizer.json, API requests and receipts.
#pragma once
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "core/result.h"

namespace pllm {

class Json {
 public:
  enum class Type { kNull, kBool, kNumber, kString, kArray, kObject };
  using Object = std::vector<std::pair<std::string, Json>>;  // insertion order preserved

  // The parsed document, or an error message for malformed input.
  static Result<Json> parse(std::string_view text);

  Type type() const { return type_; }
  bool is_null() const { return type_ == Type::kNull; }
  bool is_number() const { return type_ == Type::kNumber; }
  bool is_string() const { return type_ == Type::kString; }
  bool is_array() const { return type_ == Type::kArray; }
  bool is_object() const { return type_ == Type::kObject; }

  bool boolean() const { return bool_; }
  double number() const { return num_; }
  const std::string& str() const { return str_; }
  const std::vector<Json>& array() const { return arr_; }
  const Object& object() const { return obj_; }

  // Linear search by key; nullptr if this isn't an object or the key is absent.
  const Json* find(std::string_view key) const;

 private:
  friend class JsonParser;
  Type type_ = Type::kNull;
  bool bool_ = false;
  double num_ = 0;
  std::string str_;
  std::vector<Json> arr_;
  Object obj_;
};

// `text` (UTF-8) as a JSON string, with its quotes.
std::string json_quote(std::string_view text);

// Reads a whole file into a string (used for JSON files).
Result<std::string> read_file(const std::string& path);

}  // namespace pllm
