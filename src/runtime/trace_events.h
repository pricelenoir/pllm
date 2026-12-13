// pllm's trace vocabulary: what an engine step looks like as generic trace::Events. src/trace never sees these types.
// The engine emits fixed-size payloads on the hot path; to_chrome_json() turns them into Chrome trace JSON on the
// tracer's drain thread. Perfetto (ui.perfetto.dev) then shows every op of every step on a timeline, plus requests and
// KV-cache usage.
#pragma once
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "model/observer.h"
#include "trace/tracer.h"

namespace pllm {

enum EventKind : uint32_t { kRequestBegin = 1, kRequestEnd, kStepBegin, kStepEnd, kOpTiming, kToken, kKvUsage, kPreempt };
enum StepKind : uint32_t { kPrefill = 0, kDecode = 1, kMixed = 2 };  // mixed: decodes + prompt chunks in one step

// n_tokens: prompt tokens (begin) / generated (end) / tokens to recompute (preempt)
struct RequestPayload { uint32_t id; uint32_t n_tokens; };
struct StepPayload { uint32_t step; uint32_t kind; uint32_t n_tokens; uint32_t n_seqs; };
struct OpPayload { uint16_t op; int16_t layer; uint32_t pad; uint64_t dur_ns; };  // ts = op start
struct TokenPayload { uint32_t step; int32_t token; uint32_t request; uint32_t pad; };
// Tokens: used = pages in use * page_size; cached = idle prefix-cache pages * page_size (allocatable, still matchable).
struct KvPayload { uint32_t used; uint32_t capacity; uint32_t cached; uint32_t pad; };

// Perfetto lanes (Chrome "tid"s).
enum Lane : int { kLaneRequests = 1, kLaneEngine = 2, kLaneOps = 3 };

std::vector<std::string> trace_lanes();             // lane-name metadata events, written first
std::string to_chrome_json(const trace::Event& e);  // one JSON object, or "" for an unknown kind

// Model observer that times every op and emits one kOpTiming event per op (traced builds only).
template <class Tracer>
struct TraceObserver {
  Tracer& tracer;
  template <class Fn>
  void op(Op op, int layer, Fn&& fn) {
    uint64_t t0 = tracer.now_ns();
    fn();
    tracer.emit_at(t0, kOpTiming, OpPayload{std::to_underlying(op), int16_t(layer), 0, tracer.now_ns() - t0});
  }
  template <class B>
  void probe(B&, Probe, int, const float*, int, int, int) {}
};

}  // namespace pllm
