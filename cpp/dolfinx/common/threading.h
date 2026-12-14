// Copyright (C) 2026 Garth N. Wells
//
// This file is part of DOLFINx (https://www.fenicsproject.org)
//
// SPDX-License-Identifier:    LGPL-3.0-or-later

#pragma once

#include "local_range.h"
#include <algorithm>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

namespace dolfinx::common
{
/// @brief Number of sub-ranges common::for_each_range splits `[0, n)`
/// into: `min(num_threads, n)`, and at least one.
/// @param[in] n Size of the range.
/// @param[in] num_threads Maximum number of threads. Must be >= 1.
/// @return Number of sub-ranges.
inline int num_sub_ranges(std::int64_t n, int num_threads)
{
  return std::max<std::int64_t>(1, std::min<std::int64_t>(num_threads, n));
}

/// @brief Apply a function to non-overlapping sub-ranges of `[0, n)`
/// using multiple threads.
///
/// `[0, n)` is split by common::local_range into `min(num_threads, n)`
/// (at least one) contiguous sub-ranges, and `f(i0, i1)` is called once
/// for each sub-range `[i0, i1)`. The first sub-range is processed by
/// the calling thread. Returns when all calls have completed.
///
/// If `f` is invocable as `f(t, i0, i1)`, it is also passed the
/// sub-range index `t`, which increases with `i0`. Use it to index
/// per-sub-range output buffers sized for `num_threads`.
///
/// If any call throws, the exception from the lowest-indexed sub-range
/// that threw is rethrown after all threads have been joined.
///
/// @param[in] n Size of the range.
/// @param[in] num_threads Maximum number of threads to use. Must be
/// >= 1.
/// @param[in] f Function to call. Must be safe to call concurrently on
/// non-overlapping sub-ranges.
template <typename F>
  requires std::invocable<const F&, std::int64_t, std::int64_t>
           or std::invocable<const F&, int, std::int64_t, std::int64_t>
void for_each_range(std::int64_t n, int num_threads, const F& f)
{
  auto call = [&f](int t, std::int64_t i0, std::int64_t i1)
  {
    if constexpr (std::invocable<const F&, int, std::int64_t, std::int64_t>)
      f(t, i0, i1);
    else
      f(i0, i1);
  };

  if (num_threads < 1)
    throw std::invalid_argument("num_threads must be >= 1.");
  if (n < 0)
    throw std::invalid_argument("Range size must be non-negative.");

  num_threads = num_sub_ranges(n, num_threads);
  if (num_threads == 1)
  {
    call(0, 0, n);
    return;
  }

  // Declared before the threads, so it outlives them if thread creation
  // throws
  std::vector<std::exception_ptr> errors(num_threads);
  auto f_t = [&call, &errors, n, num_threads](int t)
  {
    try
    {
      auto [i0, i1] = local_range(t, n, num_threads);
      call(t, i0, i1);
    }
    catch (...)
    {
      errors[t] = std::current_exception();
    }
  };

  {
    std::vector<std::jthread> threads;
    threads.reserve(num_threads - 1);
    for (int t = 1; t < num_threads; ++t)
      threads.emplace_back(f_t, t);
    f_t(0);
  } // Join threads

  if (auto it = std::ranges::find_if(errors, [](const std::exception_ptr& e)
                                     { return static_cast<bool>(e); });
      it != errors.end())
  {
    std::rethrow_exception(*it);
  }
}

/// @brief Concatenate per-sub-range buffers, in order.
///
/// @param[in] chunks Buffers to join, e.g. one per sub-range of
/// common::for_each_range. A single buffer is moved into the result;
/// otherwise each buffer is released once joined.
/// @return The buffers, joined end to end.
template <typename T>
std::vector<T> concatenate(std::vector<std::vector<T>>&& chunks)
{
  if (chunks.size() == 1)
    return std::move(chunks.front());

  std::size_t size = 0;
  for (const std::vector<T>& c : chunks)
    size += c.size();

  std::vector<T> joined;
  joined.reserve(size);
  for (std::vector<T>& c : chunks)
  {
    joined.insert(joined.end(), c.begin(), c.end());
    c = std::vector<T>();
  }
  return joined;
}
} // namespace dolfinx::common
