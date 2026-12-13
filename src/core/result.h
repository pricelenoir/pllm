// Errors as values (C++23 std::expected): a function that can fail returns Result<T>, which holds
// either a T or an error message. Callers test it like a pointer (`if (!r) ... r.error()`, `r->field`, `*r`).
// pllm never throws; the hot path can't fail at all.
#pragma once
#include <expected>
#include <string>

namespace pllm {

template <class T>
using Result = std::expected<T, std::string>;

inline std::unexpected<std::string> fail(std::string msg) { return std::unexpected(std::move(msg)); }

}  // namespace pllm
