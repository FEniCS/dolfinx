// Copyright (C) 2025-2026 Garth N. Wells
//
// This file is part of DOLFINx (https://www.fenicsproject.org)
//
// SPDX-License-Identifier:    LGPL-3.0-or-later

#include <algorithm>
#include <catch2/catch_test_macros.hpp>
#include <cstdint>
#include <dolfinx/graph/AdjacencyList.h>
#include <dolfinx/graph/ordering.h>
#include <initializer_list>
#include <random>
#include <stdexcept>
#include <vector>

using namespace dolfinx;

TEST_CASE("Threaded RCM matches serial RCM", "[graph][reorder]")
{
  // 3D grid graph (many equal degrees), with every node also linked to a
  // random node, plus a disconnected path, an isolated node and a
  // repeated link
  const int n = 12;
  const int num_grid = n * n * n;
  std::vector<std::vector<std::int32_t>> links(num_grid + 4);
  auto add = [&links](int a, int b)
  {
    links[a].push_back(b);
    links[b].push_back(a);
  };
  for (int i = 0; i < n; ++i)
  {
    for (int j = 0; j < n; ++j)
    {
      for (int k = 0; k < n; ++k)
      {
        const int v = (i * n + j) * n + k;
        if (i + 1 < n)
          add(v, v + n * n);
        if (j + 1 < n)
          add(v, v + n);
        if (k + 1 < n)
          add(v, v + 1);
      }
    }
  }

  std::mt19937 rng(7);
  std::uniform_int_distribution<int> dist(0, num_grid - 1);
  for (int v = 0; v < num_grid; v += 5)
    if (int w = dist(rng); w != v)
      add(v, w);
  add(num_grid, num_grid + 1);
  add(num_grid + 1, num_grid + 2);
  links[num_grid].push_back(num_grid + 1);
  for (std::vector<std::int32_t>& l : links)
    std::ranges::shuffle(l, rng);

  const graph::AdjacencyList<std::int32_t> g(links);
  const std::vector<std::int32_t> r = graph::reorder_rcm(g);
  for (int num_threads : {1, 2, 3, 7, 64, 200})
    CHECK(graph::reorder_rcm_threaded(g, num_threads) == r);

  // More threads than nodes
  const graph::AdjacencyList<std::int32_t> g1(
      std::vector<std::vector<std::int32_t>>{{1}, {0}});
  CHECK(graph::reorder_rcm_threaded(g1, 8) == graph::reorder_rcm(g1));
  CHECK_THROWS_AS(graph::reorder_rcm_threaded(g1, 0), std::invalid_argument);
}
