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
#include <cstdint>
#include <dolfinx/graph/AdjacencyList.h>
#include <dolfinx/mesh/Mesh.h>
#include <dolfinx/mesh/Topology.h>
#include <dolfinx/mesh/generation.h>
#include <dolfinx/refinement/option.h>
#include <dolfinx/refinement/plaza.h>
#include <dolfinx/refinement/refine.h>
#include <mpi.h>
#include <optional>
#include <span>
#include <stdexcept>
#include <vector>

using namespace dolfinx;

namespace
{
/// Mesh of triangles (tdim = 2) or tetrahedra (tdim = 3), with edges.
template <typename T>
mesh::Mesh<T> create_test_mesh(int tdim)
{
  mesh::Mesh<T> m
      = (tdim == 2)
            ? mesh::create_rectangle<T>(MPI_COMM_WORLD, {{{0, 0}, {1, 1}}},
                                        {24, 20}, mesh::CellType::triangle)
            : mesh::create_box<T>(MPI_COMM_WORLD, {{{0, 0, 0}, {1, 1, 1}}},
                                  {8, 7, 6}, mesh::CellType::tetrahedron);
  m.topology_mutable()->create_entities(1);
  return m;
}

/// Edges of every 7th owned cell, sorted and unique.
std::vector<std::int32_t> marked_edges(const mesh::Topology& topology)
{
  const int tdim = topology.dim();
  auto c_to_e = topology.connectivity(tdim, 1);
  std::vector<std::int32_t> edges;
  for (std::int32_t c = 0; c < topology.index_map(tdim)->size_local(); c += 7)
  {
    std::span<const std::int32_t> e = c_to_e->links(c);
    edges.insert(edges.end(), e.begin(), e.end());
  }
  std::ranges::sort(edges);
  auto [unique_end, range_end] = std::ranges::unique(edges);
  edges.erase(unique_end, range_end);
  return edges;
}
} // namespace

TEMPLATE_TEST_CASE("Threaded Plaza refinement data", "[refinement][threading]",
                   float, double)
{
  using T = TestType;
  const int tdim = GENERATE(2, 3);
  const bool uniform = GENERATE(true, false);

  mesh::Mesh<T> m = create_test_mesh<T>(tdim);
  const std::vector<std::int32_t> edges = marked_edges(*m.topology());
  std::optional<std::span<const std::int32_t>> marked;
  if (!uniform)
    marked = std::span<const std::int32_t>(edges);

  constexpr refinement::Option option
      = refinement::Option::parent_cell_and_facet;
  auto [cells0, x0, shape0, parent_cell0, parent_facet0]
      = refinement::plaza::compute_refinement_data(m, marked, option, 1);
  REQUIRE(parent_cell0);
  REQUIRE(parent_facet0);

  for (int num_threads : {2, 3, 7, 64})
  {
    auto [cells, x, shape, parent_cell, parent_facet]
        = refinement::plaza::compute_refinement_data(m, marked, option,
                                                     num_threads);
    CHECK(cells.array() == cells0.array());
    CHECK(cells.offsets() == cells0.offsets());
    CHECK(x == x0);
    CHECK(shape == shape0);
    REQUIRE(parent_cell);
    CHECK(*parent_cell == *parent_cell0);
    REQUIRE(parent_facet);
    CHECK(*parent_facet == *parent_facet0);
  }

  CHECK_THROWS_AS(
      refinement::plaza::compute_refinement_data(m, marked, option, 0),
      std::invalid_argument);
}

TEMPLATE_TEST_CASE("Threaded refine", "[refinement][threading]", float, double)
{
  using T = TestType;
  const int tdim = GENERATE(2, 3);
  const bool uniform = GENERATE(true, false);

  mesh::Mesh<T> m = create_test_mesh<T>(tdim);
  const std::vector<std::int32_t> edges = marked_edges(*m.topology());
  std::optional<std::span<const std::int32_t>> marked;
  if (!uniform)
    marked = std::span<const std::int32_t>(edges);

  auto refine = [&m, marked](int num_threads)
  {
    return refinement::refine(m, marked,
                              refinement::IdentityPartitionerPlaceholder(),
                              refinement::Option::parent_cell_and_facet,
                              mesh::GhostMode::none, num_threads);
  };

  auto [m0, parent_cell0, parent_facet0] = refine(1);
  auto topology0 = m0.topology();
  for (int num_threads : {2, 3, 7, 64})
  {
    auto [m1, parent_cell, parent_facet] = refine(num_threads);
    auto topology1 = m1.topology();
    for (int d : {0, tdim})
    {
      CHECK(topology1->index_map(d)->local_range()
            == topology0->index_map(d)->local_range());
      CHECK(std::ranges::equal(topology1->index_map(d)->ghosts(),
                               topology0->index_map(d)->ghosts()));
    }
    CHECK(topology1->connectivity(tdim, 0)->array()
          == topology0->connectivity(tdim, 0)->array());
    CHECK(topology1->original_cell_index == topology0->original_cell_index);
    CHECK(std::ranges::equal(m1.geometry().x(), m0.geometry().x()));
    CHECK(m1.geometry().input_global_indices()
          == m0.geometry().input_global_indices());
    CHECK(parent_cell == parent_cell0);
    CHECK(parent_facet == parent_facet0);
  }

  CHECK_THROWS_AS(refine(0), std::invalid_argument);
}
