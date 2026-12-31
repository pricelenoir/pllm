#include "runtime/receipt.h"

#include <charconv>
#include <cmath>
#include <format>

#include "core/json.h"

namespace pllm {

std::string Receipt::to_json() const {
  auto ids = [](const std::vector<int>& v) {
    std::string out;
    for (int t : v) out += std::format("{}{}", out.empty() ? "" : ",", t);
    return out;
  };
  std::string hex;
  for (uint64_t d : digests) hex += std::format("{:016x}", d);
  return std::format(R"({{"pllm_receipt":1,"model":{},"weights":"{}","lm_head":"{}","awq":{},"kv":"{}","backend":{},)"
                     R"("temperature":{},"top_p":{},"seed":{},"prompt":[{}],"tokens":[{}],"logits":"{}"}})",
                     json_quote(model), format_name(weights), format_name(lm_head), json_quote(awq), kv_format_name(kv),
                     json_quote(backend), sampling.temperature, sampling.top_p, sampling.seed, ids(prompt), ids(tokens), hex);
}

Result<Receipt> Receipt::parse(std::string_view text) {
  // A streamed answer is a series of lines "data: {...}"; one of them holds the receipt.
  if (text.starts_with("data:")) {
    const size_t key = text.find("\"receipt\":{\"pllm_receipt\"");
    if (key == text.npos) return fail("the answer has no receipt");
    const size_t begin = text.rfind("data:", key) + 5;
    text = text.substr(begin, text.find('\n', key) - begin);
  }
  const auto doc = Json::parse(text);
  if (!doc) return fail("not JSON: " + doc.error());
  const Json* inside = doc->find("receipt");
  const Json& j = inside ? *inside : *doc;
  const Json* version = j.find("pllm_receipt");
  if (!version || !version->is_number()) return fail("not a pllm receipt");
  if (version->number() != 1) return fail("made by a newer pllm");

  std::string bad;  // the first field that is missing or wrong
  auto text_of = [&](const char* key) -> std::string {
    const Json* v = j.find(key);
    if (v && v->is_string()) return v->str();
    if (bad.empty()) bad = key;
    return "";
  };
  auto number_of = [&](const char* key, double lo, double hi) {
    const Json* v = j.find(key);
    if (v && v->is_number() && v->number() >= lo && v->number() <= hi) return v->number();
    if (bad.empty()) bad = key;
    return lo;
  };
  auto format_of = [&](const char* key, auto parse) {
    const auto f = parse(text_of(key));
    if (!f && bad.empty()) bad = key;
    return f.value_or(typename decltype(f)::value_type{});
  };
  auto ids_of = [&](const char* key) {
    std::vector<int> out;
    const Json* v = j.find(key);
    if (v && v->is_array())
      for (const Json& id : v->array()) {
        if (!id.is_number() || !(id.number() >= 0 && id.number() < 1e9) || id.number() != std::floor(id.number())) {
          out.clear();
          break;
        }
        out.push_back(int(id.number()));
      }
    if (out.empty() && bad.empty()) bad = key;
    return out;
  };

  Receipt r;
  r.model = text_of("model"), r.backend = text_of("backend"), r.awq = text_of("awq");
  r.weights = format_of("weights", parse_weight_format), r.lm_head = format_of("lm_head", parse_weight_format);
  r.kv = format_of("kv", parse_kv_format);
  if (r.kv == KvFormat::kFp8 && bad.empty()) bad = "kv";
  r.sampling = {float(number_of("temperature", 0, 1e6)), float(number_of("top_p", 0, 1)), uint64_t(number_of("seed", 0, 0x1p53))};
  r.prompt = ids_of("prompt"), r.tokens = ids_of("tokens");
  const std::string hex = text_of("logits");
  if (hex.size() == 16 * r.tokens.size())
    for (size_t i = 0; i < hex.size(); i += 16) {
      uint64_t d = 0;
      const auto [end, error] = std::from_chars(&hex[i], &hex[i] + 16, d, 16);
      if (error == std::errc{} && end == &hex[i] + 16) r.digests.push_back(d);
    }
  if (r.digests.size() != r.tokens.size() && bad.empty()) bad = "logits";
  if (!bad.empty()) return fail("the receipt's \"" + bad + "\" is missing or invalid");
  return r;
}

}  // namespace pllm
