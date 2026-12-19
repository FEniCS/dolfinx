// Copyright (C) 2026 Garth N. Wells
//
// This file is part of DOLFINx (https://www.fenicsproject.org)
//
// SPDX-License-Identifier:    LGPL-3.0-or-later
//
// Unit tests for threaded mesh creation. Work is split across threads
// by range, with each range writing its own output and the ranges
// joined in order, so a threaded run must reproduce a serial one
// exactly.

#include <algorithm>
#include <array>
#include <catch2/catch_test_macros.hpp>
#include <cstdint>
#include <dolfinx/mesh/cell_types.h>
#include <dolfinx/mesh/graphbuild.h>
#include <optional>
#include <random>
#include <span>
#include <vector>

using namespace dolfinx;

TEST_CASE("Local dual graph preserves equal-facet order", "[mesh][threading]")
{
  // Each group of three tetrahedra shares a facet. Shuffle the cells
  // so that the two sorting paths must order interleaved equal keys.
  constexpr std::int64_t num_groups = 24000;
  std::vector<std::array<std::int64_t, 4>> tetrahedra;
  tetrahedra.reserve(3 * num_groups);
  for (std::int64_t i = 0; i < num_groups; ++i)
  {
    std::int64_t v = 6 * i;
    for (int j = 3; j < 6; ++j)
      tetrahedra.push_back({v, v + 1, v + 2, v + j});
  }
  std::mt19937 rng(5);
  std::ranges::shuffle(tetrahedra, rng);

  std::vector<std::int64_t> cells;
  cells.reserve(4 * tetrahedra.size());
  for (const auto& cell : tetrahedra)
    cells.insert(cells.end(), cell.begin(), cell.end());

  const std::array types{mesh::CellType::tetrahedron};
  const std::vector<std::span<const std::int64_t>> input{cells};
  const auto serial
      = mesh::build_local_dual_graph(types, input, std::nullopt, 1);
  const auto threaded
      = mesh::build_local_dual_graph(types, input, std::nullopt, 4);
  CHECK(threaded == serial);
}
