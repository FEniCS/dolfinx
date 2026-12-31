// Copyright (C) 2026 Garth N. Wells
//
// This file is part of DOLFINx (https://www.fenicsproject.org)
//
// SPDX-License-Identifier:    LGPL-3.0-or-later

#include <algorithm>
#include <array>
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <cstddef>
#include <cstdint>
#include <dolfinx/common/threading.h>
#include <dolfinx/common/uninit_vector.h>
#include <functional>
#include <limits>
#include <mutex>
#include <numeric>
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

TEST_CASE("fetch_add wraps signed counters", "[threading]")
{
  const bool atomic = GENERATE(false, true);
  constexpr auto max = std::numeric_limits<std::int32_t>::max();
  constexpr auto min = std::numeric_limits<std::int32_t>::min();
  std::int32_t x = max;
  CHECK(dolfinx::common::fetch_add(x, 1, atomic) == max);
  CHECK(x == min);
  CHECK(dolfinx::common::fetch_add(x, -1, atomic) == min);
  CHECK(x == max);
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

TEMPLATE_TEST_CASE("Concatenate sub-range buffers", "[threading]",
                   std::vector<int>, dolfinx::common::uninit_vector<int>)
{
  using V = TestType;

  SECTION("No buffers")
  {
    CHECK(dolfinx::common::concatenate(std::vector<V>{}, 1).empty());
  }

  SECTION("A single buffer retains its storage")
  {
    std::vector<V> chunks{{1, 2, 3}};
    const int* storage = chunks.front().data();
    V joined = dolfinx::common::concatenate(std::move(chunks), 1);
    CHECK(joined.data() == storage);
    CHECK(joined == V{1, 2, 3});
  }

  SECTION("Order is kept, including empty buffers")
  {
    std::vector<V> chunks{{}, {1, 2}, {}, {3}, {}};
    CHECK(dolfinx::common::concatenate(std::move(chunks), 1) == V{1, 2, 3});
  }

  SECTION("Joined using multiple threads")
  {
    // Large enough for several threads
    std::vector<V> chunks{V(20000, 1), {}, V(5000, 2), V(30000, 3)};
    const V joined = dolfinx::common::concatenate(std::vector(chunks), 1);
    CHECK(dolfinx::common::concatenate(std::move(chunks), 3) == joined);
    for (const V& c : chunks)
      CHECK(c.capacity() == 0);
  }

  SECTION("Joined buffers are released")
  {
    // concatenate takes an rvalue reference, so `chunks` is not moved
    // from
    std::vector<V> chunks{{1, 2}, {3}};
    dolfinx::common::concatenate(std::move(chunks), 1);
    for (const V& c : chunks)
      CHECK(c.capacity() == 0);
  }
}

TEST_CASE("View or concatenate sub-range buffers", "[threading]")
{
  std::vector<int> storage{9};

  SECTION("No buffers")
  {
    CHECK(dolfinx::common::view_or_concatenate(std::vector<std::vector<int>>{},
                                               storage)
              .empty());
  }

  SECTION("A single buffer is viewed, not copied")
  {
    const std::vector<std::vector<int>> chunks{{1, 2, 3}};
    std::span<const int> v
        = dolfinx::common::view_or_concatenate(chunks, storage);
    CHECK(v.data() == chunks.front().data());
    CHECK(v.size() == 3);
    CHECK(storage == std::vector<int>{9});
  }

  SECTION("Several buffers are joined in order into storage")
  {
    const std::vector<std::vector<int>> chunks{{}, {1, 2}, {}, {3}, {}};
    std::span<const int> v
        = dolfinx::common::view_or_concatenate(chunks, storage);
    CHECK(v.data() == storage.data());
    CHECK(std::ranges::equal(v, std::vector<int>{1, 2, 3}));
  }

  SECTION("Buffers with a different allocator from storage")
  {
    const std::vector<dolfinx::common::uninit_vector<int>> chunks{{1, 2}, {3}};
    std::span<const int> v
        = dolfinx::common::view_or_concatenate(chunks, storage);
    CHECK(v.data() == storage.data());
    CHECK(std::ranges::equal(v, std::vector<int>{1, 2, 3}));
  }
}

TEST_CASE("counting_scatter", "[threading]")
{
  const std::int64_t n
      = GENERATE(0, 1, 7, 1000, 3 * dolfinx::common::min_sub_range_size + 17);
  const int num_threads = GENERATE(1, 2, 3, 8);
  constexpr std::size_t num_keys = 5;

  // Uneven keys, with key 3 unused
  auto key = [](std::int64_t i) -> std::size_t
  {
    const std::size_t k = (i * 7) % 11 % 4;
    return k == 3 ? 4 : k;
  };

  std::vector<std::int64_t> out(n, -1);
  const std::vector<std::int32_t> key_count = dolfinx::common::counting_scatter(
      n, num_keys, num_threads,
      [&key](std::int64_t i0, std::int64_t i1, std::span<std::int32_t> c)
      {
        for (std::int64_t i = i0; i < i1; ++i)
          ++c[key(i)];
      },
      [&key, &out](std::int64_t i0, std::int64_t i1,
                   std::span<std::int32_t> pos)
      {
        for (std::int64_t i = i0; i < i1; ++i)
          out[pos[key(i)]++] = i;
      });

  // Items ordered by key, and by index within a key
  std::vector<std::int64_t> ref(n);
  std::iota(ref.begin(), ref.end(), 0);
  std::ranges::stable_sort(ref, std::less{}, key);
  CHECK(out == ref);

  REQUIRE(key_count.size() == num_keys);
  for (std::size_t k = 0; k < num_keys; ++k)
  {
    CHECK(key_count[k]
          == std::ranges::count_if(ref, [&key, k](std::int64_t i)
                                   { return key(i) == k; }));
  }
  CHECK(key_count[3] == 0);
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
