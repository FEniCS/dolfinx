// Copyright (C) 2025-2026 Garth N. Wells
//
// This file is part of DOLFINx (https://www.fenicsproject.org)
//
// SPDX-License-Identifier:    LGPL-3.0-or-later

#include <algorithm>
#include <catch2/catch_test_macros.hpp>
#include <cstdint>
#include <dolfinx/common/IndexMap.h>
#include <dolfinx/common/MPI.h>
#include <dolfinx/graph/AdjacencyList.h>
#include <dolfinx/graph/partitioners.h>
#include <dolfinx/graph/utils.h>
#include <mpi.h>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

using namespace dolfinx;

namespace
{
common::IndexMap create_index_map(MPI_Comm comm, int size_local, int num_ghosts)
{
  const int mpi_size = dolfinx::MPI::size(comm);
  const int mpi_rank = dolfinx::MPI::rank(comm);

  // Create some ghost entries on next process
  std::vector<std::int64_t> ghosts(num_ghosts);
  for (int i = 0; i < num_ghosts; ++i)
    ghosts[i] = (mpi_rank + 1) % mpi_size * size_local + i;

  std::vector<int> global_ghost_owner(ghosts.size(), (mpi_rank + 1) % mpi_size);

  // Create an IndexMap
  return common::IndexMap(MPI_COMM_WORLD, size_local, ghosts,
                          global_ghost_owner);
}

void test_adjacency_list_create()
{
  std::vector<std::int32_t> edges{1, 2, 0, 0, 1};
  std::vector<std::int32_t> offsets{0, 2, 3, 5};
  graph::AdjacencyList g0(edges, offsets);

  CHECK(std::ranges::equal(g0.links(0), std::vector<std::int32_t>{1, 2}));
  CHECK(std::ranges::equal(g0.links(1), std::vector<std::int32_t>{0}));
  CHECK(std::ranges::equal(g0.links(2), std::vector<std::int32_t>{0, 1}));

  std::vector<std::int64_t> node_data{-1, 5, -20};
  graph::AdjacencyList g1(edges, offsets, node_data);
  CHECK(std::ranges::equal(g1.node_data().value(), node_data));
}

void test_comm_graphs()
{
  const int mpi_size = dolfinx::MPI::size(MPI_COMM_WORLD);
  constexpr int size_local = 100;
  const common::IndexMap idx_map
      = create_index_map(MPI_COMM_WORLD, size_local, (mpi_size - 1) * 3);

  auto g = graph::comm_graph(idx_map);
  if (dolfinx::MPI::rank(MPI_COMM_WORLD) == 0)
    graph::comm_to_json(g);
}
} // namespace

TEST_CASE("AdjacencyList create")
{
  CHECK_NOTHROW(test_adjacency_list_create());
}

TEST_CASE("IndexMap communication graph", "[index_map_graph]")
{
  CHECK_NOTHROW(test_comm_graphs());
}

TEST_CASE("Invalid adjacency list arrays", "[graph]")
{
  const std::vector<std::int32_t> data = {0, 1};
  const std::vector<std::int32_t> offsets = {0, 1};
  CHECK_THROWS_AS(graph::AdjacencyList<std::int32_t>(data, offsets),
                  std::invalid_argument);
  CHECK_THROWS_AS(graph::regular_adjacency_list(data, 0),
                  std::invalid_argument);
  CHECK_THROWS_AS(graph::regular_adjacency_list(data, 3),
                  std::invalid_argument);
}

TEST_CASE("Destination ranks with 64-bit node offsets", "[graph]")
{
  // One node per rank, connected in a chain, with global indices beyond
  // the 32-bit range
  const int rank = dolfinx::MPI::rank(MPI_COMM_WORLD);
  const int size = dolfinx::MPI::size(MPI_COMM_WORLD);
  constexpr std::int64_t offset = std::int64_t(1) << 33;
  std::vector<std::int64_t> node_disp(size + 1);
  std::iota(node_disp.begin(), node_disp.end(), offset);

  // The owner comes first, then the neighbours in any order
  std::vector<std::int64_t> edges;
  std::vector<int> expected{rank};
  for (int r : {rank - 1, rank + 1})
  {
    if (r >= 0 and r < size)
    {
      edges.push_back(offset + r);
      expected.push_back(r);
    }
  }

  const std::vector<std::int32_t> offsets
      = {0, static_cast<std::int32_t>(edges.size())};
  const graph::AdjacencyList<std::int64_t> graph(std::move(edges), offsets);
  std::vector<int> dest
      = graph::compute_destination_ranks(MPI_COMM_WORLD, graph, node_disp,
                                         std::vector<int>{rank})
            .array();
  REQUIRE(!dest.empty());
  CHECK(dest.front() == rank);
  std::ranges::sort(dest);
  std::ranges::sort(expected);
  CHECK(dest == expected);
}
