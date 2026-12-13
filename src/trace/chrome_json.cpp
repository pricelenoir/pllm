#include "trace/chrome_json.h"

#include <format>

namespace pllm::trace {

std::string to_json(const ChromeEvent& e) {
  // Chrome trace timestamps are microseconds; keep ns precision with 3 decimals.
  std::string s = std::format(R"({{"name":"{}","cat":"{}","ph":"{}","pid":1,"tid":{},"ts":{:.3f})", e.name, e.cat,
                              e.ph, e.tid, double(e.ts_ns) / 1000.0);
  if (e.ph == 'X') s += std::format(R"(,"dur":{:.3f})", double(e.dur_ns) / 1000.0);
  if (e.ph == 'b' || e.ph == 'e') s += std::format(R"(,"id":{})", e.id);
  if (e.ph == 'i') s += R"(,"s":"t")";  // instant scoped to its thread lane
  if (!e.args.empty()) s += std::format(R"(,"args":{{{}}})", e.args);
  s += '}';
  return s;
}

std::string thread_name_json(int tid, std::string_view name) {
  return std::format(R"({{"ph":"M","pid":1,"tid":{},"name":"thread_name","args":{{"name":"{}"}}}})", tid, name);
}

// fwrite, not std::print: print throws when the disk is full, which would abort the run being traced.
static void put(std::FILE* f, std::string_view s) { std::fwrite(s.data(), 1, s.size(), f); }

bool ChromeJsonWriter::open(const std::string& path) {
  f_ = std::fopen(path.c_str(), "w");
  if (!f_) return false;
  put(f_, "{\"displayTimeUnit\":\"ns\",\"traceEvents\":[\n");
  first_ = true;
  return true;
}

void ChromeJsonWriter::write(std::string_view event_json) {
  if (!f_) return;
  if (!first_) put(f_, ",\n");
  put(f_, event_json);
  first_ = false;
}

bool ChromeJsonWriter::close() {
  if (!f_) return true;
  put(f_, "\n]}\n");
  const bool failed = std::ferror(f_) != 0;  // set by any write that failed since open()
  const bool closed = std::fclose(f_) == 0;  // writes out what is still buffered
  f_ = nullptr;
  return closed && !failed;
}

}  // namespace pllm::trace
