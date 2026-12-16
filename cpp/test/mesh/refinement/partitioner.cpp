// Copyright (C) 2026 Garth N. Wells
//
// This file is part of DOLFINx (https://www.fenicsproject.org)
//
// SPDX-License-Identifier:    LGPL-3.0-or-later

#include <catch2/catch_test_macros.hpp>
#include <cstdint>
#include <dolfinx/common/IndexMap.h>
#include <dolfinx/common/MPI.h>
#include <dolfinx/graph/AdjacencyList.h>
#include <dolfinx/graph/partition.h>
#include <dolfinx/mesh/Mesh.h>
#include <dolfinx/mesh/Topology.h>
#include <dolfinx/mesh/cell_types.h>
#include <dolfinx/mesh/generation.h>
#include <dolfinx/mesh/types.h>
#include <dolfinx/refinement/refine.h>
#include <memory>
#include <mpi.h>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <vector>

using namespace dolfinx;

TEST_CASE("Identity partitioner sends cells to the parent cell owner",
          "[refinement]")
{
  // Ghosted parent, so that on several ranks some parent cells are
  // ghosts
  mesh::Mesh<double> m = mesh::create_box<double>(
      MPI_COMM_WORLD, {{{0, 0, 0}, {1, 1, 1}}}, {6, 5, 4},
      mesh::CellType::tetrahedron, {}, mesh::GhostMode::shared_facet);
  std::shared_ptr<const common::IndexMap> cell_map
      = m.topology()->index_map(m.topology()->dim());
  const std::int32_t num_owned = cell_map->size_local();
  std::span<const int> owners = cell_map->owners();

  // One cell per owned and ghost parent cell, with no dual graph edges
  std::vector<std::int32_t> parent_cell(num_owned + owners.size());
  std::iota(parent_cell.begin(), parent_cell.end(), 0);
  const graph::AdjacencyList<std::int64_t> dual_graph(
      std::vector<std::int64_t>{},
      std::vector<std::int32_t>(parent_cell.size() + 1, 0));

  const graph::partition_fn partitioner
      = refinement::create_identity_partitioner(m, parent_cell);
  const graph::AdjacencyList<std::int32_t> dest
      = partitioner(MPI_COMM_WORLD, dolfinx::MPI::size(MPI_COMM_WORLD),
                    dual_graph, std::nullopt, std::nullopt, false);

  // Owned cells stay on this rank, ghosts go to their owner
  std::vector<std::int32_t> expected(num_owned,
                                     dolfinx::MPI::rank(MPI_COMM_WORLD));
  expected.insert(expected.end(), owners.begin(), owners.end());
  CHECK(dest.array() == expected);
}

TEST_CASE("Identity partitioner outlives its arguments", "[refinement]")
{
  // The parent mesh and parent cells are destroyed on return
  constexpr int num_cells = 4;
  auto create = []() -> graph::partition_fn
  {
    mesh::Mesh<double> m
        = mesh::create_interval<double>(MPI_COMM_SELF, num_cells, {0.0, 1.0});
    std::vector<std::int32_t> parent_cell(num_cells);
    std::iota(parent_cell.begin(), parent_cell.end(), 0);
    return refinement::create_identity_partitioner(m, parent_cell);
  };
  const graph::partition_fn partitioner = create();

  const graph::AdjacencyList<std::int64_t> dual_graph(num_cells);
  const std::vector<std::int32_t> expected(num_cells, 0);
  for (MPI_Comm comm : {MPI_COMM_SELF, MPI_COMM_NULL})
  {
    const graph::AdjacencyList<std::int32_t> dest
        = partitioner(comm, 1, dual_graph, std::nullopt, std::nullopt, false);
    CHECK(dest.array() == expected);
  }

  // Number of graph nodes differs from number of parent cells
  const graph::AdjacencyList<std::int64_t> empty_graph(0);
  CHECK_THROWS_AS(partitioner(MPI_COMM_SELF, 1, empty_graph, std::nullopt,
                              std::nullopt, false),
                  std::invalid_argument);
}

TEST_CASE("Default refinement partitioner includes ghosts", "[refinement]")
{
  const mesh::Mesh<double> m
      = mesh::create_interval<double>(MPI_COMM_WORLD, 20, {0.0, 1.0});
  REQUIRE(m.topology()->index_map(1)->num_ghosts() == 0);
  const auto [refined, parent_cell, parent_facet]
      = refinement::refine(m, std::nullopt);

  std::int64_t num_ghosts = refined.topology()->index_map(1)->num_ghosts();
  MPI_Allreduce(MPI_IN_PLACE, &num_ghosts, 1, MPI_INT64_T, MPI_SUM,
                MPI_COMM_WORLD);
  CHECK((num_ghosts > 0) == (dolfinx::MPI::size(MPI_COMM_WORLD) > 1));
}
