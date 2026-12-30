// Copyright (C) 2026 Garth N. Wells
//
// This file is part of DOLFINx (https://www.fenicsproject.org)
//
// SPDX-License-Identifier:    LGPL-3.0-or-later
//
// Unit tests for block size dispatch

#include <array>
#include <catch2/catch_test_macros.hpp>
#include <concepts>
#include <dolfinx/common/dispatch.h>

using namespace dolfinx;

TEST_CASE("Block size dispatch", "[dispatch]")
{
  for (int bs : {0, 1, 2, 3, 4, 7})
  {
    CAPTURE(bs);
    int calls = 0;
    common::impl::dispatch_bs(bs,
                              [bs, &calls](auto b)
                              {
                                ++calls;
                                CHECK(b == bs);
                                CHECK(std::same_as<decltype(b), int>
                                      == (bs < 1 or bs > 3));
                              });
    CHECK(calls == 1);
  }
}

TEST_CASE("Block size pair dispatch", "[dispatch]")
{
  for (int bs0 : {1, 2, 3, 4})
  {
    for (int bs1 : {1, 2, 3, 4})
    {
      CAPTURE(bs0, bs1);
      const bool equal = bs0 == bs1 and bs0 <= 3;
      const bool mixed
          = bs0 != bs1 and (bs0 == 1 or bs1 == 1) and bs0 <= 3 and bs1 <= 3;

      // Check the values passed, and whether they are constants
      int calls = 0;
      auto check = [bs0, bs1, &calls](bool constant)
      {
        return [bs0, bs1, &calls, constant](auto b0, auto b1)
        {
          ++calls;
          CHECK(std::array<int, 2>{b0, b1} == std::array{bs0, bs1});
          CHECK(std::same_as<decltype(b0), int> == !constant);
          CHECK(std::same_as<decltype(b1), int> == !constant);
        };
      };

      common::impl::dispatch_bs(bs0, bs1, check(equal));
      common::impl::dispatch_bs_mixed(bs0, bs1, check(equal or mixed));
      CHECK(calls == 2);
    }
  }
}
