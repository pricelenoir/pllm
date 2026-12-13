// Tracer policies.
//
// This layer is deliberately generic: it moves fixed-size `Event`s (timestamp, kind, payload bytes)
// from the hot thread to a sink on a background thread. It knows nothing about LLMs; the meaning of
// `kind` and the payload layout belong to whoever emits them (pllm: src/runtime/trace_events.h).
//
// Code that may trace is templated on the policy and guards emit points with
//   if constexpr (Tracer::kEnabled) { ... }
// With NullTracer that block is discarded at compile time: no clock reads, no stores, no code.
#pragma once
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <thread>
#include <type_traits>
#if defined(__APPLE__)
#include <pthread.h>
#endif

#include "trace/ring_buffer.h"

namespace pllm::trace {

struct Event {
  static constexpr size_t kPayloadBytes = 48;
  uint64_t ts_ns;   // nanoseconds since the tracer started
  uint32_t kind;    // domain-defined event type
  uint32_t size;    // payload bytes in use
  alignas(8) unsigned char payload[kPayloadBytes];

  template <class P>
  P as() const {  // reinterpret the payload as the struct it was emitted from
    static_assert(sizeof(P) <= kPayloadBytes && std::is_trivially_copyable_v<P>);
    P p;
    std::memcpy(&p, payload, sizeof(P));
    return p;
  }
};
static_assert(sizeof(Event) == 64, "one event per cache line");

struct NullTracer {
  static constexpr bool kEnabled = false;
  uint64_t now_ns() const { return 0; }
  template <class P> void emit(uint32_t, const P&) {}
  template <class P> void emit_at(uint64_t, uint32_t, const P&) {}
};

class RingTracer {
 public:
  static constexpr bool kEnabled = true;
  static constexpr size_t kCapacity = 1 << 16;  // 65,536 events = 4 MB
  using Sink = std::function<void(const Event&)>;

  // `sink` runs on the drain thread for every event, in order.
  explicit RingTracer(Sink sink)
      : ring_(std::make_unique<SpscRing<Event, kCapacity>>()), sink_(std::move(sink)),
        t0_(std::chrono::steady_clock::now()), drain_([this] { drain_loop(); }) {}
  ~RingTracer() { flush_and_stop(); }
  RingTracer(const RingTracer&) = delete;
  RingTracer& operator=(const RingTracer&) = delete;

  uint64_t now_ns() const {
    return uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::steady_clock::now() - t0_).count());
  }

  template <class P>
  void emit(uint32_t kind, const P& payload) { emit_at(now_ns(), kind, payload); }

  // Hot path: build the event on the stack, try to push, count a drop if the ring is full.
  template <class P>
  void emit_at(uint64_t ts, uint32_t kind, const P& payload) {
    static_assert(sizeof(P) <= Event::kPayloadBytes && std::is_trivially_copyable_v<P>);
    Event e;
    e.ts_ns = ts;
    e.kind = kind;
    e.size = uint32_t(sizeof(P));
    std::memcpy(e.payload, &payload, sizeof(P));
    if (!ring_->try_push(e)) dropped_.fetch_add(1, std::memory_order_relaxed);
  }

  uint64_t dropped() const { return dropped_.load(std::memory_order_relaxed); }

  // Stops the drain thread after it has delivered every event pushed so far. Idempotent.
  void flush_and_stop() {
    if (drain_.joinable()) {
      stop_.store(true, std::memory_order_release);
      drain_.join();
    }
  }

 private:
  void drain_loop() {
#if defined(__APPLE__)
    // Low QoS lets macOS run the drain thread on an efficiency core, so formatting/writing the trace
    // doesn't steal a performance core from the compute threads.
    pthread_set_qos_class_self_np(QOS_CLASS_UTILITY, 0);
#endif
    Event e;
    for (;;) {
      bool stopping = stop_.load(std::memory_order_acquire);  // read before draining
      while (ring_->try_pop(e)) sink_(e);
      if (stopping) return;  // everything pushed before stop_ was set has now been drained
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
  }

  std::unique_ptr<SpscRing<Event, kCapacity>> ring_;  // 4 MB: heap, not stack
  Sink sink_;
  std::chrono::steady_clock::time_point t0_;
  std::atomic<uint64_t> dropped_{0};
  std::atomic<bool> stop_{false};
  std::thread drain_;  // last member: starts after everything above is initialized
};

}  // namespace pllm::trace
