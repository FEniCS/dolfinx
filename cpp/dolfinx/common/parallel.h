// Copyright (C) 2025 Garth N. Wells
//
// This file is part of DOLFINx (https://www.fenicsproject.org)
//
// SPDX-License-Identifier:    LGPL-3.0-or-later

#pragma once

#include "local_range.h"
#include <algorithm>
#include <array>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <stdexcept>
#include <system_error>
#include <thread>
#include <vector>

namespace dolfinx::common
{
/// @brief Split `[0, N)` into contiguous chunks and apply `f` to each,
/// in parallel.
///
/// Chunk 0 runs on the calling thread and the call returns once every
/// chunk is complete. The number of chunks is capped at `N`, so a
/// chunk is never empty, except for the single chunk when `N == 0`.
/// If a worker cannot be launched, the calling thread executes the
/// remaining chunks. If `f` throws, the exception from the
/// lowest-numbered failing chunk is rethrown on the calling thread once
/// every chunk has finished.
///
/// @param[in] N Size of the range to split.
/// @param[in] num_threads Maximum number of threads to use. Must be
/// >= 1.
/// @param[in] f Invoked as `f(chunk, i0, i1)` for the chunk covering
/// `[i0, i1)`. `chunk` indexes any per-chunk output buffers, which
/// must therefore be sized for `num_threads` chunks.
/// @throws std::invalid_argument If `num_threads < 1`.
template <std::invocable<int, std::size_t, std::size_t> F>
void parallel_for(std::int64_t N, int num_threads, F f)
{
  if (num_threads < 1)
    throw std::invalid_argument("num_threads must be >= 1.");

  int nchunks = static_cast<int>(
      std::max<std::int64_t>(1, std::min<std::int64_t>(num_threads, N)));
  // Declared before `threads`, so outlives the workers writing to it
  std::vector<std::exception_ptr> errors(nchunks);
  std::vector<std::jthread> threads;
  threads.reserve(nchunks - 1);
  auto run_chunk = [&f, &errors, N, nchunks](int i)
  {
    // An exception escaping a std::jthread calls std::terminate
    try
    {
      std::array<std::int64_t, 2> r = local_range(i, N, nchunks);
      f(i, static_cast<std::size_t>(r[0]), static_cast<std::size_t>(r[1]));
    }
    catch (...)
    {
      errors[i] = std::current_exception();
    }
  };

  int i = 1;
  try
  {
    for (; i < nchunks; ++i)
      threads.emplace_back(run_chunk, i);
  }
  catch (const std::system_error&)
  {
    // The chunks already launched still run and are joined below.
  }

  run_chunk(0);
  for (; i < nchunks; ++i)
    run_chunk(i);

  threads.clear(); // Join
  for (const std::exception_ptr& e : errors)
  {
    if (e)
      std::rethrow_exception(e);
  }
}
} // namespace dolfinx::common
