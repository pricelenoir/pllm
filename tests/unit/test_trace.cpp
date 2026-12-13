// Trace layer: SPSC ring correctness, drop counting, and Chrome JSON output that parses.
#include <gtest/gtest.h>
#include <sys/resource.h>
#include <unistd.h>

#include <csignal>
#include <thread>

#include "core/json.h"
#include "runtime/trace_events.h"
#include "trace/chrome_json.h"
#include "trace/ring_buffer.h"
#include "trace/tracer.h"

namespace pllm {
namespace {

TEST(SpscRing, TwoThreadsInOrderNoLoss) {
  auto ring = std::make_unique<trace::SpscRing<uint64_t, 1024>>();
  constexpr uint64_t kN = 1'000'000;
  std::thread consumer([&] {
    uint64_t expect = 0, v;
    while (expect < kN) {
      if (ring->try_pop(v)) { ASSERT_EQ(v, expect++); }
    }
  });
  for (uint64_t i = 0; i < kN;)
    if (ring->try_push(i)) ++i;  // the test producer retries; the tracer would count a drop instead
  consumer.join();
}

TEST(SpscRing, FullRingRejectsWithoutOverwriting) {
  trace::SpscRing<int, 4> ring;
  for (int i = 0; i < 4; ++i) EXPECT_TRUE(ring.try_push(i));
  EXPECT_FALSE(ring.try_push(99));
  int v;
  EXPECT_TRUE(ring.try_pop(v));
  EXPECT_EQ(v, 0);
  EXPECT_TRUE(ring.try_push(4));
  for (int i = 1; i <= 4; ++i) {
    ASSERT_TRUE(ring.try_pop(v));
    EXPECT_EQ(v, i);
  }
  EXPECT_FALSE(ring.try_pop(v));
}

TEST(RingTracer, DeliversAllEventsAndCountsDrops) {
  std::atomic<bool> block{true};
  std::atomic<uint64_t> got{0};
  {
    // The sink blocks until released, so the ring fills and further emits are dropped.
    trace::RingTracer t([&](const trace::Event& e) {
      while (block.load()) std::this_thread::yield();
      EXPECT_EQ(e.kind, 7u);
      got.fetch_add(1);
    });
    const uint64_t total = trace::RingTracer::kCapacity + 1000;
    for (uint64_t i = 0; i < total; ++i) t.emit(7, i);
    EXPECT_GE(t.dropped(), 999u);  // capacity + at most 1 in flight in the sink
    uint64_t dropped = t.dropped();
    block = false;
    t.flush_and_stop();
    EXPECT_EQ(got.load() + dropped, total);
  }
}

TEST(RingTracer, NullTracerIsEmpty) {
  static_assert(!trace::NullTracer::kEnabled);
  static_assert(std::is_empty_v<trace::NullTracer>);
}

// Every engine event encodes to JSON that parses; the file is a valid Chrome trace for Perfetto.
TEST(ChromeJson, EngineEventsProduceValidJson) {
  char path[] = "/tmp/pllm_trace_XXXXXX";
  close(mkstemp(path));
  {
    trace::ChromeJsonWriter w;
    ASSERT_TRUE(w.open(path));
    for (const auto& lane : trace_lanes()) w.write(lane);
    trace::RingTracer t([&](const trace::Event& e) {
      if (auto json = to_chrome_json(e); !json.empty()) w.write(json);
    });
    t.emit(kRequestBegin, RequestPayload{1, 12});
    t.emit(kStepBegin, StepPayload{0, kMixed, 12, 3});
    t.emit_at(t.now_ns(), kOpTiming, OpPayload{std::to_underlying(Op::kQkv), 3, 0, 1500});
    t.emit(kStepEnd, StepPayload{0, kMixed, 12, 3});
    t.emit(kKvUsage, KvPayload{12, 2048, 32, 0});
    t.emit(kToken, TokenPayload{0, 42, 1, 0});
    t.emit(kPreempt, RequestPayload{1, 13});
    t.emit(kRequestEnd, RequestPayload{1, 1});
    t.emit(999u, RequestPayload{0, 0});  // unknown kind: skipped
    t.flush_and_stop();
    EXPECT_TRUE(w.close());
  }
  auto file = read_file(path);
  ASSERT_TRUE(file) << file.error();
  auto j = Json::parse(*file);
  ASSERT_TRUE(j) << j.error() << "\n" << *file;
  const auto& evs = j->find("traceEvents")->array();
  ASSERT_EQ(evs.size(), 3u + 8u);  // 3 lane names + 8 events
  auto named = [&](std::string_view name) -> const Json& {
    for (const Json& e : evs)
      if (e.find("name") && e.find("name")->str() == name) return e;
    ADD_FAILURE() << "no event " << name;
    return evs[0];
  };
  EXPECT_EQ(named("request").find("args")->find("prompt_tokens")->number(), 12);
  EXPECT_EQ(named("mixed").find("args")->find("seqs")->number(), 3);
  const Json& op = named("qkv");
  EXPECT_EQ(op.find("ph")->str(), "X");
  EXPECT_DOUBLE_EQ(op.find("dur")->number(), 1.5);  // 1500 ns = 1.5 us
  EXPECT_EQ(op.find("args")->find("layer")->number(), 3);
  EXPECT_EQ(named("kv_cache").find("args")->find("free_tokens")->number(), 2036);
  EXPECT_EQ(named("kv_cache").find("args")->find("cached_tokens")->number(), 32);
  EXPECT_EQ(named("token").find("args")->find("id")->number(), 42);
  EXPECT_EQ(named("preempt").find("args")->find("recompute_tokens")->number(), 13);
  std::remove(path);
}

// A file size limit stands in for a full disk: the writer must report the failure, not throw or stay silent.
TEST(ChromeJson, FailedWritesAreReported) {
  char path[] = "/tmp/pllm_trace_XXXXXX";
  close(mkstemp(path));
  rlimit old{};
  getrlimit(RLIMIT_FSIZE, &old);
  auto* old_handler = std::signal(SIGXFSZ, SIG_IGN);
  trace::ChromeJsonWriter w;
  ASSERT_TRUE(w.open(path));
  const rlimit small{4096, old.rlim_max};
  setrlimit(RLIMIT_FSIZE, &small);
  for (int i = 0; i < 1000; ++i) w.write(trace::thread_name_json(i, "a lane name long enough to fill the file"));
  const bool closed = w.close();
  setrlimit(RLIMIT_FSIZE, &old);
  std::signal(SIGXFSZ, old_handler);
  EXPECT_FALSE(closed);
  std::remove(path);
}

}  // namespace
}  // namespace pllm
