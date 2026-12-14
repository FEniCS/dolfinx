// Copyright (C) 2026 Garth N. Wells
//
// This file is part of DOLFINx (https://www.fenicsproject.org)
//
// SPDX-License-Identifier:    LGPL-3.0-or-later

#pragma once

#include "local_range.h"
#include <algorithm>
#include <concepts>
#include <cstdint>
#include <exception>
#include <stdexcept>
#include <thread>
#include <vector>

namespace dolfinx::common
{
/// @brief Apply a function to non-overlapping sub-ranges of `[0, n)`
/// using multiple threads.
///
/// `[0, n)` is split by common::local_range into `min(num_threads, n)`
/// (at least one) contiguous sub-ranges, and `f(i0, i1)` is called once
/// for each sub-range `[i0, i1)`. The first sub-range is processed by
/// the calling thread. Returns when all calls have completed.
///
/// If any call throws, the exception from the lowest-indexed sub-range
/// that threw is rethrown after all threads have been joined.
///
/// @param[in] n Size of the range.
/// @param[in] num_threads Maximum number of threads to use. Must be
/// >= 1.
/// @param[in] f Function to call. Must be safe to call concurrently on
/// non-overlapping sub-ranges.
template <std::invocable<std::int64_t, std::int64_t> F>
void for_each_range(std::int64_t n, int num_threads, const F& f)
{
  if (num_threads < 1)
    throw std::invalid_argument("num_threads must be >= 1.");
  if (n < 0)
    throw std::invalid_argument("Range size must be non-negative.");

  num_threads
      = std::max<std::int64_t>(1, std::min<std::int64_t>(num_threads, n));
  if (num_threads == 1)
  {
    f(0, n);
    return;
  }

  // Declared before the threads, so it outlives them if thread creation
  // throws
  std::vector<std::exception_ptr> errors(num_threads);
  auto f_t = [&f, &errors, n, num_threads](int t)
  {
    try
    {
      auto [i0, i1] = local_range(t, n, num_threads);
      f(i0, i1);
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
} // namespace dolfinx::common
