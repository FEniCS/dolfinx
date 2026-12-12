// Copyright (C) 2026 Garth N. Wells
//
// This file is part of DOLFINx (https://www.fenicsproject.org)
//
// SPDX-License-Identifier:    LGPL-3.0-or-later

#include <algorithm>
#include <array>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <cstddef>
#include <cstdint>
#include <dolfinx/common/threading.h>
#include <mutex>
#include <stdexcept>
#include <utility>
#include <vector>

TEST_CASE("for_each_range covers the range once", "[threading]")
{
  const std::int64_t n = GENERATE(0, 1, 2, 7, 1000);
  const int num_threads = GENERATE(1, 2, 3, 8);

  std::vector<int> count(n, 0);
  dolfinx::common::for_each_range(n, num_threads,
                                  [&count](std::int64_t i0, std::int64_t i1)
                                  {
                                    for (std::int64_t i = i0; i < i1; ++i)
                                      ++count[i];
                                  });
  for (int c : count)
    CHECK(c == 1);
}

TEST_CASE("for_each_range rethrows", "[threading]")
{
  const int num_threads = GENERATE(1, 2, 4);

  // Throw from the last sub-range, which runs on a worker thread when
  // num_threads > 1
  auto f = [](std::int64_t, std::int64_t i1)
  {
    if (i1 == 100)
      throw std::runtime_error("from last range");
  };
  CHECK_THROWS_AS(dolfinx::common::for_each_range(100, num_threads, f),
                  std::runtime_error);

  CHECK_THROWS_AS(
      dolfinx::common::for_each_range(10, 0, [](std::int64_t, std::int64_t) {}),
      std::invalid_argument);
}

TEST_CASE("for_each_range passes increasing sub-range indices", "[threading]")
{
  const std::int64_t n = GENERATE(0, 1, 2, 17, 1000);
  const int num_threads = GENERATE(1, 2, 3, 8, 64);

  std::mutex mutex;
  std::vector<std::array<std::int64_t, 3>> ranges;
  dolfinx::common::for_each_range(
      n, num_threads,
      [&ranges, &mutex](int t, std::int64_t i0, std::int64_t i1)
      {
        std::scoped_lock lock(mutex);
        ranges.push_back({t, i0, i1});
      });

  // Indices are 0, 1, ..., and sub-ranges tile [0, n) in index order
  std::ranges::sort(ranges);
  std::int64_t end = 0;
  for (std::size_t t = 0; t < ranges.size(); ++t)
  {
    CHECK(ranges[t][0] == static_cast<std::int64_t>(t));
    CHECK(ranges[t][1] == end);
    end = ranges[t][2];
  }
  CHECK(end == n);
  CHECK(ranges.size()
        <= static_cast<std::size_t>(std::max<std::int64_t>(1, n)));
  CHECK(ranges.size() <= static_cast<std::size_t>(num_threads));
}

TEST_CASE("Concatenate sub-range buffers", "[threading]")
{
  SECTION("No buffers")
  {
    CHECK(
        dolfinx::common::concatenate(std::vector<std::vector<int>>{}).empty());
  }

  SECTION("A single buffer retains its storage")
  {
    std::vector<std::vector<int>> chunks{{1, 2, 3}};
    const int* storage = chunks.front().data();
    std::vector<int> joined = dolfinx::common::concatenate(std::move(chunks));
    CHECK(joined.data() == storage);
    CHECK(joined == std::vector<int>{1, 2, 3});
  }

  SECTION("Order is kept, including empty buffers")
  {
    std::vector<std::vector<int>> chunks{{}, {1, 2}, {}, {3}, {}};
    CHECK(dolfinx::common::concatenate(std::move(chunks))
          == std::vector<int>{1, 2, 3});
  }

  SECTION("Joined buffers are released")
  {
    // concatenate takes an rvalue reference, so `chunks` is not moved
    // from
    std::vector<std::vector<int>> chunks{{1, 2}, {3}};
    dolfinx::common::concatenate(std::move(chunks));
    for (const std::vector<int>& c : chunks)
      CHECK(c.capacity() == 0);
  }
}
