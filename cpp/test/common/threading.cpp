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
#include <limits>
#include <mutex>
#include <ranges>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

TEST_CASE("num_sub_ranges", "[threading]")
{
  using dolfinx::common::num_sub_ranges;
  constexpr std::int64_t m = dolfinx::common::min_sub_range_size;
  CHECK(num_sub_ranges(0, 4) == 1);
  CHECK(num_sub_ranges(2 * m - 1, 4) == 1);
  CHECK(num_sub_ranges(2 * m, 4) == 2);
  CHECK(num_sub_ranges(100 * m, 4) == 4);
  CHECK(num_sub_ranges(100 * m, 1) == 1);
  CHECK(num_sub_ranges(0, 4, 1) == 1);
  CHECK(num_sub_ranges(3, 4, 1) == 3);
  CHECK(num_sub_ranges(10, 4, 1) == 4);
}

TEST_CASE("for_each_range covers the range once", "[threading]")
{
  const std::int64_t n = GENERATE(0, 1, 2, 7, 1000,
                                  3 * dolfinx::common::min_sub_range_size + 17);
  const int num_threads = GENERATE(1, 2, 3, 8);
  const std::int64_t min_size
      = GENERATE(1, dolfinx::common::min_sub_range_size);

  std::vector<int> count(n, 0);
  dolfinx::common::for_each_range(
      n, num_threads,
      [&count](std::int64_t i0, std::int64_t i1)
      {
        for (std::int64_t i = i0; i < i1; ++i)
          ++count[i];
      },
      min_size);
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
  CHECK_THROWS_AS(dolfinx::common::for_each_range(100, num_threads, f, 1),
                  std::runtime_error);

  CHECK_THROWS_AS(
      dolfinx::common::for_each_range(10, 0, [](std::int64_t, std::int64_t) {}),
      std::invalid_argument);
  CHECK_THROWS_AS(dolfinx::common::for_each_range(
                      10, 2, [](std::int64_t, std::int64_t) {}, 0),
                  std::invalid_argument);
}

TEST_CASE("for_each_range passes increasing sub-range indices", "[threading]")
{
  const std::int64_t n = GENERATE(0, 1, 2, 17, 1000,
                                  5 * dolfinx::common::min_sub_range_size + 3);
  const int num_threads = GENERATE(1, 2, 3, 8, 64);
  const std::int64_t min_size
      = GENERATE(1, dolfinx::common::min_sub_range_size);

  std::mutex mutex;
  std::vector<std::array<std::int64_t, 3>> ranges;
  dolfinx::common::for_each_range(
      n, num_threads,
      [&ranges, &mutex](int t, std::int64_t i0, std::int64_t i1)
      {
        std::scoped_lock lock(mutex);
        ranges.push_back({t, i0, i1});
      },
      min_size);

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
        == static_cast<std::size_t>(
            dolfinx::common::num_sub_ranges(n, num_threads, min_size)));
  for (const std::array<std::int64_t, 3>& r : ranges)
    CHECK((ranges.size() == 1 or r[2] - r[1] >= min_size));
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

TEST_CASE("for_each_range_offsets", "[threading]")
{
  const std::int64_t n = GENERATE(0, 1, 2, 7, 1000,
                                  3 * dolfinx::common::min_sub_range_size + 17);
  const int num_threads = GENERATE(1, 2, 3, 8);

  // Count multiples of 3 in each sub-range
  std::vector<std::int32_t> offsets = dolfinx::common::for_each_range_offsets(
      n, num_threads,
      [](std::int64_t i0, std::int64_t i1)
      {
        return std::ranges::count_if(std::views::iota(i0, i1),
                                     [](std::int64_t i) { return i % 3 == 0; });
      });

  REQUIRE(offsets.size()
          == std::size_t(dolfinx::common::num_sub_ranges(n, num_threads)) + 1);
  CHECK(offsets.front() == 0);
  CHECK(offsets.back() == (n + 2) / 3);
  CHECK(std::ranges::is_sorted(offsets));
}

TEST_CASE("Threaded minmax", "[threading]")
{
  // parallel_minmax threads from 8 * min_sub_range_size values each
  const std::size_t n = GENERATE(
      0, 1, 2, 7, 1000, 3 * 8 * dolfinx::common::min_sub_range_size + 17);
  const int num_threads = GENERATE(1, 2, 3, 8);

  std::vector<std::int64_t> x(n);
  for (std::size_t i = 0; i < n; ++i)
    x[i] = static_cast<std::int64_t>((i * 7919) % 1009) - 500;

  auto [x_min, x_max] = dolfinx::common::parallel_minmax(x, num_threads);
  CHECK(dolfinx::common::parallel_minmax(std::span(x), num_threads)
        == std::pair(x_min, x_max));
  if (n == 0)
  {
    CHECK(x_min == std::numeric_limits<std::int64_t>::max());
    CHECK(x_max == std::numeric_limits<std::int64_t>::lowest());
  }
  else
  {
    auto [it0, it1] = std::ranges::minmax_element(x);
    CHECK(x_min == *it0);
    CHECK(x_max == *it1);
  }
}
