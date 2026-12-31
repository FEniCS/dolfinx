// Copyright (C) 2021-2025 Igor A. Baratta and Paul T. Kühner
//
// This file is part of DOLFINx (https://www.fenicsproject.org)
//
// SPDX-License-Identifier:    LGPL-3.0-or-later

#include <algorithm>
#include <array>
#include <bitset>
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <cstddef>
#include <cstdint>
#include <dolfinx/common/sort.h>
#include <dolfinx/common/uninit_vector.h>
#include <functional>
#include <iostream>
#include <iterator>
#include <limits>
#include <numeric>
#include <random>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

TEMPLATE_TEST_CASE("Test radix sort", "[vector][template]", std::int8_t,
                   std::int16_t, std::int32_t, std::int64_t, std::uint8_t,
                   std::uint16_t, std::uint32_t, std::uint64_t)
{
  auto vec_size = GENERATE(100, 1000, 10000, 70000);
  std::vector<TestType> vec;
  vec.reserve(vec_size);

  // Uniform values in [-10000, 10000], clipped to the type. 8-bit types
  // are not valid for std::uniform_int_distribution. Compare with
  // std::cmp_* as std::uint64_t's max does not fit in std::int64_t.
  constexpr TestType tmin = std::numeric_limits<TestType>::min();
  constexpr TestType tmax = std::numeric_limits<TestType>::max();
  constexpr std::int64_t lo = std::cmp_less(-10000, tmin) ? tmin : -10000;
  constexpr std::int64_t hi = std::cmp_greater(10000, tmax) ? tmax : 10000;
  std::uniform_int_distribution<std::int64_t> distribution(lo, hi);
  std::mt19937 engine;
  std::generate_n(std::back_inserter(vec), vec_size, [&distribution, &engine]()
                  { return static_cast<TestType>(distribution(engine)); });

  // Sort vector using radix sort
  dolfinx::radix_sort(vec);

  // Check if vector is sorted
  REQUIRE(std::ranges::is_sorted(vec));
}

TEMPLATE_TEST_CASE("Test radix sort (limits)", "[vector][template]",
                   std::int8_t, std::int16_t, std::int32_t, std::int64_t,
                   std::uint8_t, std::uint16_t, std::uint32_t, std::uint64_t)
{
  std::vector<TestType> vec{0, std::numeric_limits<TestType>::max(),
                            std::numeric_limits<TestType>::min()};
  dolfinx::radix_sort(vec);
  REQUIRE(std::ranges::is_sorted(vec));
  REQUIRE(std::ranges::equal(
      vec, std::vector<TestType>{std::numeric_limits<TestType>::min(), 0,
                                 std::numeric_limits<TestType>::max()}));
}

TEMPLATE_TEST_CASE("Test radix sort (projection)", "[radix]", std::int8_t,
                   std::int16_t, std::int32_t, std::int64_t, std::uint8_t,
                   std::uint16_t, std::uint32_t, std::uint64_t)
{
  // Check projection into same type array
  {
    std::vector<TestType> vec = {3, 6, 2, 1, 5, 4, 0};
    if constexpr (std::is_signed_v<TestType>)
    {
      vec[1] *= -1;
      vec[4] *= -1;
    }
    std::vector<TestType> indices(vec.size());
    std::iota(indices.begin(), indices.end(), 0);

    auto proj = [&vec](auto index) { return vec[index]; };
    dolfinx::radix_sort(indices, proj);
    CHECK(std::ranges::is_sorted(indices, std::less{}, proj));
  }

  // Check projection for non matching value and index type
  {
    std::vector<std::array<TestType, 1>> vec_array{{3}, {6}, {2}, {1},
                                                   {5}, {4}, {0}};
    if constexpr (std::is_signed_v<TestType>)
    {
      vec_array[1][0] *= -1;
      vec_array[4][0] *= -1;
    }
    std::vector<TestType> indices(vec_array.size());
    std::iota(indices.begin(), indices.end(), 0);

    auto proj = [&vec_array](auto index) { return vec_array[index][0]; };
    dolfinx::radix_sort(indices, proj);
    CHECK(std::ranges::is_sorted(indices, std::less{}, proj));
  }
}

TEMPLATE_TEST_CASE("Test radix sort (wide digits)", "[radix]", std::int8_t,
                   std::uint8_t, std::int16_t, std::uint16_t)
{
  // Digits as wide as the key are narrowed to half the key width. More
  // than 2^16 elements, so the per-bucket counts exceed the key range.
  std::mt19937 engine;
  std::uniform_int_distribution<std::int64_t> distribution(
      std::numeric_limits<TestType>::min(),
      std::numeric_limits<TestType>::max());
  std::vector<TestType> vec(70000);
  std::ranges::generate(
      vec, [&distribution, &engine]()
      { return static_cast<TestType>(distribution(engine)); });

  // Argsort, to check stability
  std::vector<std::int32_t> ref(vec.size());
  std::iota(ref.begin(), ref.end(), 0);
  auto proj = [&vec](std::int32_t i) { return vec[i]; };
  std::ranges::stable_sort(ref, std::less{}, proj);

  std::vector<std::int32_t> perm(vec.size());
  std::iota(perm.begin(), perm.end(), 0);
  dolfinx::radix_sort<8 * sizeof(TestType)>(perm, proj);
  CHECK(perm == ref);

  std::iota(perm.begin(), perm.end(), 0);
  dolfinx::radix_sort<16>(perm, proj);
  CHECK(perm == ref);
}

TEST_CASE("Test row-major argsort with 16-bit keys", "[sort]")
{
  // sort_by_perm defaults to 16-bit digits, wider than half the key
  constexpr std::size_t shape0 = 70000, shape1 = 2;
  std::mt19937 engine;
  std::uniform_int_distribution<std::int16_t> distribution(-300, 300);
  std::vector<std::int16_t> x(shape0 * shape1);
  std::ranges::generate(x, [&distribution, &engine]()
                        { return distribution(engine); });

  std::vector<std::int32_t> ref(shape0);
  std::iota(ref.begin(), ref.end(), 0);
  std::ranges::stable_sort(ref,
                           [&x](std::int32_t a, std::int32_t b)
                           {
                             return std::ranges::lexicographical_compare(
                                 std::span(x).subspan(a * shape1, shape1),
                                 std::span(x).subspan(b * shape1, shape1));
                           });

  CHECK(dolfinx::sort_by_perm<std::int16_t>(x, shape1) == ref);
}

TEST_CASE("Test argsort bitset")
{
  auto shape0 = GENERATE(100, 1000, 10000);
  constexpr int shape1 = 2;

  std::vector<std::int32_t> arr(shape0 * shape1);

  // Generate a vector of ints with a Uniform Int distribution
  std::uniform_int_distribution<std::int32_t> distribution(0, 10000);
  std::mt19937 engine;
  auto generator = std::bind(distribution, engine);
  std::generate(arr.begin(), arr.end(), generator);

  std::vector<std::int32_t> perm
      = dolfinx::sort_by_perm<std::int32_t>(arr, shape1);
  REQUIRE((int)perm.size() == shape0);

  // Sort by perm using to std::lexicographical_compare
  std::vector<int> index(shape0);
  std::iota(index.begin(), index.end(), 0);
  std::ranges::sort(index,
                    [&arr](int a, int b)
                    {
                      auto it0 = std::next(arr.begin(), shape1 * a);
                      auto it1 = std::next(arr.begin(), shape1 * b);
                      return std::lexicographical_compare(
                          it0, std::next(it0, shape1), it1,
                          std::next(it1, shape1));
                    });

  // Requiring equality of permutation vectors is not a good test, because
  // std::sort is not stable, so we compare the effect on the actual array.
  for (std::size_t i = 0; i < perm.size(); i++)
  {
    REQUIRE(std::equal(arr.data() + shape1 * perm[i],
                       arr.data() + shape1 * perm[i] + shape1,
                       arr.data() + shape1 * index[i]));
  }
}

TEMPLATE_TEST_CASE("Test column-major argsort", "[sort]", std::int16_t,
                   std::int32_t, std::int64_t)
{
  using T = TestType;

  // (first-column range, other-column range, number of rows). A
  // first-column range no larger than the number of rows uses the
  // counting sort; the others use the radix sort (serial) or a
  // comparison sort (threaded). A range of 2 gives buckets larger than
  // the insertion sort limit, and a range of 20000 gives the threaded
  // counting sort bands of several buckets.
  auto [range0, range1, shape0]
      = GENERATE(table<T, T, std::size_t>({{2, 5, 1000},
                                           {50, 4, 1000},
                                           {1000, 1000, 1000},
                                           {5000, 3, 1000},
                                           {20000, 3, 50000},
                                           {1, 1, 1},
                                           {7, 7, 0}}));
  const std::size_t shape1 = GENERATE(1, 2, 3);

  // Include negative values, e.g. -1 padding
  std::mt19937 engine;
  std::vector<std::vector<T>> cols(shape1, std::vector<T>(shape0));
  for (std::size_t c = 0; c < shape1; ++c)
  {
    T range = c == 0 ? range0 : range1;
    std::uniform_int_distribution<T> dist(-1, range - 2);
    std::ranges::generate(cols[c], [&dist, &engine]() { return dist(engine); });
  }
  std::vector<std::span<const T>> x(cols.begin(), cols.end());

  dolfinx::common::uninit_vector<std::int32_t> ref(shape0);
  std::iota(ref.begin(), ref.end(), 0);
  std::ranges::stable_sort(ref,
                           [&cols](std::int32_t a, std::int32_t b)
                           {
                             for (const std::vector<T>& c : cols)
                             {
                               if (c[a] != c[b])
                                 return c[a] < c[b];
                             }
                             return false;
                           });

  CHECK(dolfinx::sort_by_perm(cols) == ref);
  CHECK(dolfinx::sort_by_perm(x) == ref);

  std::vector<std::span<T>> xm(cols.begin(), cols.end());
  for (int num_threads : {1, 2, 3, 7, 64})
  {
    CHECK(dolfinx::sort_by_perm(xm, num_threads) == ref);
    CHECK(dolfinx::sort_by_perm(x, num_threads) == ref);
  }
}

TEMPLATE_TEST_CASE("Test column-major argsort (wide first column)", "[sort]",
                   std::int8_t, std::uint8_t, std::int16_t, std::int32_t,
                   std::int64_t)
{
  using T = TestType;

  // First-column range wider than the number of rows, so no serial
  // counting sort. 200000 rows give threaded groups of more than 2^16
  // rows, which radix sort with 16-bit digits on worker threads.
  const std::size_t shape0 = GENERATE(100, 1000, 200000);
  const std::size_t shape1 = GENERATE(1, 2, 3);

  std::mt19937 engine;
  std::uniform_int_distribution<std::int64_t> dist(
      std::numeric_limits<T>::lowest(),
      std::min<std::int64_t>(std::numeric_limits<T>::max(), 100'000'000));
  std::vector<std::vector<T>> cols(shape1, std::vector<T>(shape0));
  for (std::vector<T>& c : cols)
  {
    std::ranges::generate(c, [&dist, &engine]()
                          { return static_cast<T>(dist(engine)); });
  }

  dolfinx::common::uninit_vector<std::int32_t> ref(shape0);
  std::iota(ref.begin(), ref.end(), 0);
  std::ranges::stable_sort(ref,
                           [&cols](std::int32_t a, std::int32_t b)
                           {
                             for (const std::vector<T>& c : cols)
                             {
                               if (c[a] != c[b])
                                 return c[a] < c[b];
                             }
                             return false;
                           });

  for (int num_threads : {1, 2, 3, 7})
    CHECK(dolfinx::sort_by_perm(cols, num_threads) == ref);
}

TEST_CASE("Test rows_equal", "[sort]")
{
  // Rows 0 and 2 are equal; row 1 differs from both in column 1 only
  const std::vector<std::vector<std::int64_t>> cols{{4, 4, 4}, {-1, 7, -1}};
  const std::vector<std::span<const std::int64_t>> x(cols.begin(), cols.end());
  for (std::int32_t a : {0, 1, 2})
  {
    for (std::int32_t b : {0, 1, 2})
    {
      const bool equal = a == b or a + b == 2;
      CHECK(dolfinx::rows_equal(cols, a, b) == equal);
      CHECK(dolfinx::rows_equal(x, a, b) == equal);
      CHECK(dolfinx::rows_equal(std::span(x), a, b) == equal);
    }
  }
}

TEST_CASE("Test for_each_run", "[sort]")
{
  // Runs [0, 2), [2, 3), [3, 6), [6, 7)
  const std::vector<int> keys{1, 1, 2, 3, 3, 3, 4};
  std::vector<std::int32_t> perm(keys.size());
  std::iota(perm.begin(), perm.end(), 0);
  auto equal
      = [&keys](std::int32_t a, std::int32_t b) { return keys[a] == keys[b]; };

  // Runs visited, and the returned span, for positions [p0, p1)
  auto visit = [&perm, &equal](std::size_t p0, std::size_t p1)
  {
    std::vector<std::array<std::size_t, 2>> runs;
    std::array<std::size_t, 2> span = dolfinx::for_each_run(
        perm, p0, p1, equal, [&runs](std::size_t first, std::size_t last)
        { runs.push_back({first, last}); });
    return std::pair(runs, span);
  };
  using runs_t = std::vector<std::array<std::size_t, 2>>;
  const runs_t all{{0, 2}, {2, 3}, {3, 6}, {6, 7}};

  SECTION("All positions")
  {
    auto [runs, span] = visit(0, 7);
    CHECK(runs == all);
    CHECK(span == std::array<std::size_t, 2>{0, 7});
  }

  SECTION("A run that starts before p0 is skipped, the last is followed "
          "past p1")
  {
    auto [runs, span] = visit(1, 4);
    CHECK(runs == runs_t{{2, 3}, {3, 6}});
    CHECK(span == std::array<std::size_t, 2>{2, 6});
  }

  SECTION("No run starts in [p0, p1)")
  {
    auto [runs, span] = visit(4, 6);
    CHECK(runs.empty());
    CHECK(span == std::array<std::size_t, 2>{6, 6});
  }

  SECTION("Empty range")
  {
    auto [runs, span] = visit(3, 3);
    CHECK(runs.empty());
    CHECK(span == std::array<std::size_t, 2>{3, 3});
  }

  SECTION("Consecutive sub-ranges visit every run once, in order")
  {
    for (std::size_t step = 1; step <= keys.size(); ++step)
    {
      runs_t runs;
      for (std::size_t p0 = 0; p0 < keys.size(); p0 += step)
      {
        auto [r, span] = visit(p0, std::min(p0 + step, keys.size()));
        runs.insert(runs.end(), r.begin(), r.end());
      }
      CHECK(runs == all);
    }
  }
}

TEMPLATE_TEST_CASE("Test sorted_union", "[sort]", std::int32_t, std::int64_t)
{
  using T = TestType;

  // (value range, total number of values). A range no wider than the
  // number of values uses the marking path; the others sort. The largest
  // cases have enough values for each step to use several threads.
  auto [range, size] = GENERATE(table<T, std::size_t>({{1000, 1000},
                                                       {5000, 1000},
                                                       {1, 3},
                                                       {7, 0},
                                                       {100'000, 400'000},
                                                       {10'000'000, 400'000}}));

  // Values in [-range / 2, range / 2), split over three lists, one empty
  std::mt19937 engine;
  std::uniform_int_distribution<T> dist(-range / 2, range - range / 2 - 1);
  std::vector<std::vector<T>> lists(3);
  for (std::size_t i = 0; i < size; ++i)
    lists[i % 2 == 0 ? 0 : 2].push_back(dist(engine));
  std::vector<std::span<const T>> views(lists.begin(), lists.end());

  std::vector<T> ref;
  for (const std::vector<T>& l : lists)
    ref.insert(ref.end(), l.begin(), l.end());
  std::ranges::sort(ref);
  auto [unique_end, range_end] = std::ranges::unique(ref);
  ref.erase(unique_end, range_end);

  for (int num_threads : {1, 2, 3, 7, 64})
    CHECK(dolfinx::sorted_union(views, num_threads) == ref);
  CHECK_THROWS_AS(dolfinx::sorted_union(views, 0), std::invalid_argument);
}
