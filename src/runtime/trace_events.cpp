#include "runtime/trace_events.h"

#include <format>

#include "trace/chrome_json.h"

namespace pllm {

std::vector<std::string> trace_lanes() {
  return {trace::thread_name_json(kLaneRequests, "requests"), trace::thread_name_json(kLaneEngine, "engine steps"),
          trace::thread_name_json(kLaneOps, "ops (cpu)")};
}

std::string to_chrome_json(const trace::Event& e) {
  trace::ChromeEvent c;
  c.ts_ns = e.ts_ns;
  c.tid = kLaneEngine;
  std::string args;  // formatted before `c.args` points at it
  switch (e.kind) {
    case kRequestBegin:
    case kRequestEnd: {  // an async span per request: admission -> finish
      auto p = e.as<RequestPayload>();
      c.name = "request";
      c.ph = e.kind == kRequestBegin ? 'b' : 'e';
      c.tid = kLaneRequests;
      c.id = p.id;
      args = std::format(R"("{}":{})", e.kind == kRequestBegin ? "prompt_tokens" : "generated_tokens", p.n_tokens);
      break;
    }
    case kStepBegin:
    case kStepEnd: {
      auto p = e.as<StepPayload>();
      c.name = p.kind == kPrefill ? "prefill" : p.kind == kDecode ? "decode" : "mixed";
      c.ph = e.kind == kStepBegin ? 'B' : 'E';
      args = std::format(R"("step":{},"tokens":{},"seqs":{})", p.step, p.n_tokens, p.n_seqs);
      break;
    }
    case kOpTiming: {
      auto p = e.as<OpPayload>();
      c.name = op_name(Op(p.op));
      c.ph = 'X';
      c.tid = kLaneOps;
      c.dur_ns = p.dur_ns;
      args = std::format(R"("layer":{})", p.layer);
      break;
    }
    case kToken: {
      auto p = e.as<TokenPayload>();
      c.name = "token";
      args = std::format(R"("id":{},"step":{},"request":{})", p.token, p.step, p.request);
      break;
    }
    case kPreempt: {
      auto p = e.as<RequestPayload>();
      c.name = "preempt";
      c.tid = kLaneRequests;
      args = std::format(R"("request":{},"recompute_tokens":{})", p.id, p.n_tokens);
      break;
    }
    case kKvUsage: {
      auto p = e.as<KvPayload>();
      c.name = "kv_cache";
      c.ph = 'C';
      args = std::format(R"("used_tokens":{},"free_tokens":{},"cached_tokens":{})", p.used, p.capacity - p.used, p.cached);
      break;
    }
    default:
      return "";
  }
  c.args = args;
  return trace::to_json(c);
}

}  // namespace pllm
