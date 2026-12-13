// Chrome Trace Event JSON, which https://ui.perfetto.dev (and chrome://tracing) reads.
// Format reference: https://docs.google.com/document/d/1CvAClvFfyA5R-PhYUmn5OOQtYMH4h6I0nSsKchNAySU
// Generic: callers decide names, lanes, and args.
#pragma once
#include <cstdint>
#include <cstdio>
#include <string>
#include <string_view>

namespace pllm::trace {

struct ChromeEvent {
  std::string_view name;
  std::string_view cat = "pllm";
  char ph = 'i';            // B/E begin/end, X complete, i instant, C counter, b/e async begin/end
  uint64_t ts_ns = 0;
  uint64_t dur_ns = 0;      // for 'X'
  int tid = 0;              // lane
  uint64_t id = 0;          // for async 'b'/'e'
  std::string_view args;    // pre-rendered JSON object body, e.g. R"("layer":3)" (may be empty)
};

std::string to_json(const ChromeEvent& e);                        // one event object, no trailing separator
std::string thread_name_json(int tid, std::string_view name);     // metadata: a lane label in Perfetto

// Writes `{"traceEvents":[ ... ]}` to a file, one pre-rendered event object per write().
class ChromeJsonWriter {
 public:
  ChromeJsonWriter() = default;
  ~ChromeJsonWriter() { close(); }
  ChromeJsonWriter(const ChromeJsonWriter&) = delete;
  ChromeJsonWriter& operator=(const ChromeJsonWriter&) = delete;

  bool open(const std::string& path);
  void write(std::string_view event_json);
  bool close();  // writes the closing bracket; false if any write failed. Safe to call twice

 private:
  std::FILE* f_ = nullptr;
  bool first_ = true;
};

}  // namespace pllm::trace
