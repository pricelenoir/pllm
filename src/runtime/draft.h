// Guesses for speculative decoding by prompt lookup (https://github.com/apoorvumang/prompt-lookup-decoding).
// Text repeats itself: an edited document, a summary or code quotes what came before. So the guess for what follows the last few
// tokens is whatever followed them the last time. It needs no second model, and a wrong guess only costs a little time.
#pragma once
#include <algorithm>
#include <span>

namespace pllm {

// Up to `max` tokens that followed the latest earlier occurrence of the last 3 (else 2) of `tokens`. Points into `tokens`.
inline std::span<const int> lookup_draft(std::span<const int> tokens, int max) {
  for (const size_t n : {3uz, 2uz}) {
    if (max <= 0 || tokens.size() <= n) continue;
    const auto last = tokens.last(n), before = tokens.first(tokens.size() - 1);  // at least one token follows a match
    const auto match = std::ranges::find_end(before, last);
    if (match.empty()) continue;
    const auto next = tokens.subspan(size_t(match.end() - before.begin()));
    return next.first(std::min(next.size(), size_t(max)));
  }
  return {};
}

}  // namespace pllm
