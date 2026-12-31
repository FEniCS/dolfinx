// Copyright (C) 2026 Garth N. Wells
//
// This file is part of DOLFINx (https://www.fenicsproject.org)
//
// SPDX-License-Identifier:    LGPL-3.0-or-later

#include <algorithm>
#include <catch2/catch_test_macros.hpp>
#include <concepts>
#include <dolfinx/common/uninit_vector.h>
#include <memory>

using dolfinx::common::default_init_allocator;
using dolfinx::common::uninit_vector;

// Containers use the allocator's own `construct` to size without a
// value, also after rebinding. If they did not, elements would be
// zero-filled and results would still be correct.
static_assert(requires(default_init_allocator<int> a, int* p) {
  a.construct(p);
});
static_assert(std::same_as<std::allocator_traits<default_init_allocator<int>>::
                               rebind_alloc<double>,
                           default_init_allocator<double>>);

TEST_CASE("Vector without initialisation", "[uninit_vector]")
{
  // Elements given a value are initialised
  uninit_vector<int> x(3, 5);
  CHECK(x == uninit_vector<int>{5, 5, 5});

  // Existing elements are kept when resizing
  x.resize(1000);
  CHECK(x.size() == 1000);
  CHECK(std::ranges::all_of(x.begin(), x.begin() + 3,
                            [](int v) { return v == 5; }));
}
