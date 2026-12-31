#include "server/openai.h"

#include <chrono>
#include <cmath>
#include <ctime>
#include <format>
#include <optional>

namespace pllm {

void Inbox::put(std::shared_ptr<Job> job) {
  const std::lock_guard lock(mutex_);
  if (closed_) {
    const std::lock_guard job_lock(job->mutex);
    job->stats.truncated = job->done = true;
    return;
  }
  jobs_.push_back(std::move(job));
  arrived_.notify_one();
}

std::vector<std::shared_ptr<Job>> Inbox::take(bool wait) {
  std::unique_lock lock(mutex_);
  if (wait) arrived_.wait_for(lock, std::chrono::milliseconds(200), [&] { return !jobs_.empty(); });
  return std::exchange(jobs_, {});
}

void Inbox::close() {
  const std::lock_guard lock(mutex_);
  closed_ = true;
}

namespace {

// Qwen3's chat template without tools (chat_template in tokenizer_config.json). Earlier answers lose their thinking part.
Result<std::string> chat_prompt(const Json& messages, bool thinking) {
  if (!messages.is_array() || messages.array().empty()) return fail("\"messages\" must be a non-empty array");
  std::string out;
  for (const Json& m : messages.array()) {
    const Json *role = m.find("role"), *content = m.find("content");
    if (!role || !role->is_string()) return fail("every message needs a \"role\"");
    std::string text;
    if (content && content->is_string()) text = content->str();
    else if (content && content->is_array())
      for (const Json& part : content->array()) {
        const Json *type = part.find("type"), *t = part.find("text");
        if (!type || type->str() != "text" || !t || !t->is_string()) return fail("only text content is supported");
        text += t->str();
      }
    else return fail("every message needs a \"content\" of text");
    std::string name = role->str();
    if (name == "developer") name = "system";  // OpenAI's newer name for it
    if (name == "assistant") {
      if (const size_t end = text.rfind("</think>"); end != text.npos) text.erase(0, text.find_first_not_of('\n', end + 8));
    } else if (name != "user" && name != "system") {
      return fail(std::format("messages with the role {} are not supported", json_quote(name)));
    }
    out += "<|im_start|>" + name + "\n" + text + "<|im_end|>\n";
  }
  if (messages.array().back().find("role")->str() != "user") return fail("the last message must be the user's");
  out += "<|im_start|>assistant\n";
  if (!thinking) out += "<think>\n\n</think>\n\n";
  return out;
}

std::string error_body(std::string_view message) {
  return std::format(R"({{"error":{{"message":{},"type":"invalid_request_error","param":null,"code":null}}}})", json_quote(message));
}

}  // namespace

Result<ChatRequest> parse_chat_request(std::string_view body) {
  const auto doc = Json::parse(body);
  if (!doc) return fail("the body is not JSON: " + doc.error());
  if (!doc->is_object()) return fail("the body must be a JSON object");
  auto given = [&](const char* key) -> const Json* {  // null counts as not given
    const Json* v = doc->find(key);
    return v && !v->is_null() ? v : nullptr;
  };

  // Only the values that change nothing are accepted.
  for (const char* key : {"tools", "functions", "stop", "logit_bias"})
    if (const Json* v = given(key); v && !(v->is_array() && v->array().empty()) && !(v->is_object() && v->object().empty()))
      return fail(std::format("\"{}\" is not supported", key));
  for (const char* key : {"presence_penalty", "frequency_penalty", "min_p", "top_k", "repetition_penalty", "n"}) {
    const double neutral = std::string_view(key) == "n" || std::string_view(key) == "repetition_penalty" ? 1 : 0;
    if (const Json* v = given(key); v && !(v->is_number() && (v->number() == neutral || (std::string_view(key) == "top_k" && v->number() == -1))))
      return fail(std::format("\"{}\" is not supported", key));
  }
  if (const Json* v = given("logprobs"); v && v->boolean()) return fail("\"logprobs\" is not supported");
  if (const Json* v = given("response_format"))
    if (const Json* type = v->find("type"); !type || type->str() != "text") return fail("\"response_format\" is not supported");

  std::string bad;
  auto number = [&](const char* key, double otherwise, double lo, double hi, bool whole) {
    const Json* v = given(key);
    if (!v) return otherwise;
    if (v->is_number() && v->number() >= lo && v->number() <= hi && (!whole || v->number() == std::floor(v->number()))) return v->number();
    if (bad.empty()) bad = std::format("\"{}\" must be a{} number from {} to {}", key, whole ? " whole" : "", lo, hi);
    return otherwise;
  };
  auto flag = [&](const Json* parent, const char* key, bool otherwise) {
    const Json* v = parent ? parent->find(key) : nullptr;
    if (!v || v->is_null()) return otherwise;
    if (v->type() != Json::Type::kBool && bad.empty()) bad = std::format("\"{}\" must be true or false", key);
    return v->boolean();
  };
  ChatRequest r;
  r.max_tokens = int(number("max_tokens", 0, 1, 1e9, true));
  r.max_tokens = int(number("max_completion_tokens", r.max_tokens, 1, 1e9, true));
  r.sampling.temperature = float(number("temperature", 1, 0, 100, false));
  r.sampling.top_p = float(number("top_p", 1, 1e-6, 1, false));
  r.sampling.seed = uint64_t(number("seed", 0, 0, 0x1p53, true));
  r.stream = flag(&*doc, "stream", false);
  r.stream_usage = flag(given("stream_options"), "include_usage", false);
  const bool thinking = flag(given("chat_template_kwargs"), "enable_thinking", true);
  if (!bad.empty()) return fail(bad);

  if (const Json* v = given("model"); v && v->is_string()) r.model = v->str();
  const Json* messages = given("messages");
  auto text = messages ? chat_prompt(*messages, thinking) : fail("\"messages\" is missing");
  if (!text) return fail(text.error());
  r.text = std::move(*text);
  return r;
}

std::string take_utf8(std::string& bytes, bool end) {
  std::string out;
  size_t i = 0;
  while (i < bytes.size()) {
    const auto at = [&](size_t j) { return uint8_t(bytes[j]); };
    const uint8_t b = at(i);
    const size_t len = b < 0x80 ? 1 : b >= 0xC2 && b < 0xE0 ? 2 : b >= 0xE0 && b < 0xF0 ? 3 : b >= 0xF0 && b < 0xF5 ? 4 : 0;
    size_t good = len ? 1 : 0;  // bytes that fit the pattern so far
    while (good && good < len && i + good < bytes.size()) {
      const uint8_t c = at(i + good);
      // The second byte's range rules out overlong forms, surrogates and values above U+10FFFF.
      const uint8_t lo = good > 1 ? 0x80 : b == 0xE0 ? 0xA0 : b == 0xF0 ? 0x90 : 0x80;
      const uint8_t hi = good > 1 ? 0xBF : b == 0xED ? 0x9F : b == 0xF4 ? 0x8F : 0xBF;
      if (c < lo || c > hi) break;
      ++good;
    }
    if (len && good == len) out.append(bytes, i, len), i += len;
    else if (good && i + good == bytes.size() && !end) break;  // the rest may still come
    else out += "\xEF\xBF\xBD", i += std::max<size_t>(good, 1);
  }
  bytes.erase(0, i);
  return out;
}

ChatApi::ChatApi(const Tokenizer& tokenizer, Inbox& inbox, Receipt receipt, int capacity, int vocab)
    : tokenizer_(tokenizer), inbox_(inbox), receipt_(std::move(receipt)), capacity_(capacity), vocab_(vocab) {
  for (const char* s : {"<|im_end|>", "<|endoftext|>"})
    if (const int id = tokenizer.token_id(s); id >= 0) stop_ids_.push_back(id);
}

void ChatApi::handle(const HttpRequest& request, HttpConnection& connection) {
  const bool chat_path = request.path == "/v1/chat/completions", models = request.path == "/v1/models", health = request.path == "/health";
  if (!chat_path && !models && !health)
    connection.send(404, "application/json", error_body("no such path; pllm has /v1/chat/completions, /v1/models and /health"));
  else if (request.method != (chat_path ? "POST" : "GET"))
    connection.send(405, "application/json", error_body(chat_path ? "use POST" : "use GET"));
  else if (health)
    connection.send(200, "text/plain", "ok\n");
  else if (models)
    connection.send(200, "application/json",
                    std::format(R"({{"object":"list","data":[{{"id":{},"object":"model","created":0,"owned_by":"pllm"}}]}})", json_quote(receipt_.model)));
  else
    chat(request.body, connection);
}

void ChatApi::chat(const std::string& body, HttpConnection& connection) {
  auto refuse = [&](std::string_view why) { connection.send(400, "application/json", error_body(why)); };
  const auto request = parse_chat_request(body);
  if (!request) return refuse(request.error());
  if (!request->model.empty() && request->model != receipt_.model)
    return refuse(std::format("this server has the model {}, not {}", json_quote(receipt_.model), json_quote(request->model)));
  auto job = std::make_shared<Job>();
  job->prompt = tokenizer_.encode(request->text);
  const int prompt_tokens = int(job->prompt.size());
  if (prompt_tokens >= capacity_)
    return refuse(std::format("the prompt has {} tokens; prompt and answer can have {} together (pllm serve --ctx)", prompt_tokens, capacity_));
  if (std::ranges::any_of(job->prompt, [&](int t) { return t >= vocab_; })) return refuse("the prompt has a token that the model doesn't know");
  const int room = capacity_ - prompt_tokens;
  job->opt = {.max_tokens = request->max_tokens ? std::min(request->max_tokens, room) : room,
              .sampling = request->sampling, .stop_ids = stop_ids_, .digests = true};

  const std::string model = json_quote(receipt_.model), id = std::format("chatcmpl-{}", ++next_id_);
  auto chunk = [&](std::string_view choices, std::string_view more = "") {
    return std::format(R"({{"id":"{}","object":"chat.completion.chunk","created":{},"model":{},"choices":[{}]{}}})", id,
                       std::time(nullptr), model, choices, more);
  };
  auto delta = [&](std::string_view fields) { return chunk(std::format(R"({{"index":0,"delta":{{{}}},"finish_reason":null}})", fields)); };
  if (request->stream && !(connection.start_events() && connection.event(delta(R"("role":"assistant","content":"")")))) return;
  inbox_.put(job);

  // Send (or collect) the text as the tokens arrive.
  std::vector<int> tokens;
  std::string bytes, content;  // bytes: not yet a whole character
  bool done = false;
  while (!done) {
    {
      std::unique_lock lock(job->mutex);
      job->changed.wait_for(lock, std::chrono::seconds(1), [&] { return job->done || job->tokens.size() > tokens.size(); });
      for (size_t i = tokens.size(); i < job->tokens.size(); ++i) {
        tokens.push_back(job->tokens[i]);
        if (!std::ranges::contains(stop_ids_, tokens.back())) bytes += tokenizer_.decode(tokens.back());
      }
      done = job->done;
    }
    std::string text = take_utf8(bytes, done);
    bool gone = connection.closed();
    if (request->stream && !text.empty()) gone = !connection.event(delta(std::format(R"("content":{})", json_quote(text))));
    else content += text;
    if (gone) {
      job->cancelled = true;
      return;
    }
  }

  if (tokens.empty()) {  // the server is shutting down
    if (!request->stream) connection.send(503, "application/json", error_body("the server is shutting down"));
    return;
  }
  const char* why = std::ranges::contains(stop_ids_, tokens.back()) ? "stop" : "length";
  const std::string usage = std::format(R"("usage":{{"prompt_tokens":{},"completion_tokens":{},"total_tokens":{}}})", prompt_tokens,
                                        tokens.size(), prompt_tokens + int(tokens.size()));
  std::string proof;
  if (job->stats.digests.size() == tokens.size()) {  // not if the server stopped in the middle
    Receipt receipt = receipt_;
    receipt.sampling = request->sampling;
    receipt.prompt = std::move(job->prompt), receipt.tokens = std::move(tokens), receipt.digests = std::move(job->stats.digests);
    proof = ",\"receipt\":" + receipt.to_json();
  }
  if (!request->stream) {
    connection.send(200, "application/json",
                    std::format(R"({{"id":"{}","object":"chat.completion","created":{},"model":{},"choices":[{{"index":0,"message":)"
                                R"({{"role":"assistant","content":{}}},"logprobs":null,"finish_reason":"{}"}}],{}{}}})",
                                id, std::time(nullptr), model, json_quote(content), why, usage, proof));
    return;
  }
  connection.event(chunk(std::format(R"({{"index":0,"delta":{{}},"finish_reason":"{}"}})", why), proof)) &&
      (!request->stream_usage || connection.event(chunk("", "," + usage))) && connection.event("[DONE]");
}

}  // namespace pllm
