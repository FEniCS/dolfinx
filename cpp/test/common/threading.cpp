// Copyright (C) 2026 Garth N. Wells
//
// This file is part of DOLFINx (https://www.fenicsproject.org)
//
// SPDX-License-Identifier:    LGPL-3.0-or-later

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <cstdint>
#include <dolfinx/common/threading.h>
#include <stdexcept>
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
