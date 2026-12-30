// Copyright (C) 2025-2026 Garth N. Wells
//
// This file is part of DOLFINx (https://www.fenicsproject.org)
//
// SPDX-License-Identifier:    LGPL-3.0-or-later

#include <algorithm>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <cstdint>
#include <dolfinx/common/IndexMap.h>
#include <dolfinx/common/MPI.h>
#include <dolfinx/graph/AdjacencyList.h>
#include <dolfinx/graph/partition.h>
#include <dolfinx/graph/partitioners.h>
#include <dolfinx/graph/utils.h>
#include <mpi.h>
#include <numeric>
#include <random>
#include <stdexcept>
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

TEST_CASE("Destination ranks for a directed graph with 64-bit offsets",
          "[graph]")
{
  // One node per rank, with global indices beyond the 32-bit range. Every
  // node has an edge to the same target node, so the number of ranks sent
  // to and received from differ
  const int rank = dolfinx::MPI::rank(MPI_COMM_WORLD);
  const int size = dolfinx::MPI::size(MPI_COMM_WORLD);
  const int target = size / 2;
  constexpr std::int64_t offset = std::int64_t(1) << 33;
  std::vector<std::int64_t> node_disp(size + 1);
  std::iota(node_disp.begin(), node_disp.end(), offset);
  const graph::AdjacencyList<std::int64_t> graph
      = graph::regular_adjacency_list(
          std::vector<std::int64_t>{offset + target}, 1);

  // The target node goes to all ranks, other nodes to their owner only
  std::vector<int> expected{rank};
  if (rank == target)
  {
    expected.resize(size);
    std::iota(expected.begin(), expected.end(), 0);
  }

  // The owner comes first, then the other ranks in any order
  std::vector<int> dest
      = graph::compute_destination_ranks(MPI_COMM_WORLD, graph, node_disp,
                                         std::vector<int>{rank})
            .array();
  REQUIRE(!dest.empty());
  CHECK(dest.front() == rank);
  std::ranges::sort(dest);
  CHECK(dest == expected);
}

TEST_CASE("Invalid destination rank arguments", "[graph]")
{
  const graph::AdjacencyList<std::int64_t> graph(1);
  const std::vector<std::int64_t> node_disp{0, 1};
  const std::vector<int> part{0};

  CHECK_THROWS_AS(graph::compute_destination_ranks(
                      MPI_COMM_SELF, graph, std::vector<std::int64_t>{0}, part),
                  std::invalid_argument);
  CHECK_THROWS_AS(
      graph::compute_destination_ranks(MPI_COMM_SELF, graph,
                                       std::vector<std::int64_t>{0, 2}, part),
      std::invalid_argument);
  CHECK_THROWS_AS(graph::compute_destination_ranks(
                      MPI_COMM_SELF, graph, node_disp, std::vector<int>{}),
                  std::invalid_argument);
}

TEST_CASE("Local-to-local map", "[graph]")
{
  // Contiguous global indices from zero, and indices with gaps. There
  // are enough of them to use several threads.
  const std::int64_t stride = GENERATE(1, 3);
  std::vector<std::int64_t> global1(50'000);
  for (std::size_t i = 0; i < global1.size(); ++i)
    global1[i] = stride * i;
  std::vector<std::int64_t> global0 = global1;
  std::mt19937 engine;
  std::ranges::shuffle(global0, engine);

  for (int num_threads : {1, 2, 7})
  {
    const std::vector<std::int32_t> map
        = graph::build::compute_local_to_local(global0, global1, num_threads);
    CHECK(std::ranges::equal(map, global0, {}, [&global1](std::int32_t i)
                             { return global1[i]; }));
  }
}

TEST_CASE("Local index maps reject num_threads < 1", "[graph]")
{
  // Includes empty input, e.g. a rank with no cells
  CHECK_THROWS_AS(graph::build::compute_local_to_global({}, {}, 0),
                  std::invalid_argument);
  CHECK_THROWS_AS(graph::build::compute_local_to_local({}, {}, 0),
                  std::invalid_argument);
}
