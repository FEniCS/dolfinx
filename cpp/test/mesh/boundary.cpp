// Copyright (C) 2026 Garth N. Wells
//
// This file is part of DOLFINx (https://www.fenicsproject.org)
//
// SPDX-License-Identifier:    LGPL-3.0-or-later

#include <algorithm>
#include <basix/mdspan.h>
#include <catch2/catch_test_macros.hpp>
#include <cstddef>
#include <cstdint>
#include <dolfinx/graph/AdjacencyList.h>
#include <dolfinx/mesh/Mesh.h>
#include <dolfinx/mesh/Topology.h>
#include <dolfinx/mesh/cell_types.h>
#include <dolfinx/mesh/generation.h>
#include <dolfinx/mesh/utils.h>
#include <iterator>
#include <memory>
#include <mpi.h>
#include <set>
#include <stdexcept>
#include <vector>

using namespace dolfinx;

TEST_CASE("Boundary entities of a mesh with two facet types", "[mesh]")
{
  using mdspan3x_t
      = md::mdspan<const double,
                   md::extents<std::size_t, 3, md::dynamic_extent>>;
  auto left = [](mdspan3x_t x)
  {
    std::vector<std::int8_t> m(x.extent(1));
    for (std::size_t i = 0; i < x.extent(1); ++i)
      m[i] = x(0, i) < 1e-10;
    return m;
  };

  // Prisms have triangle and quadrilateral facets
  constexpr std::int64_t n = 3;
  mesh::Mesh<double> mesh
      = mesh::create_box<double>(MPI_COMM_WORLD, {{{0, 0, 0}, {1, 1, 1}}},
                                 {n, n, n}, mesh::CellType::prism);
  std::shared_ptr<const mesh::Topology> topology = mesh.topology();
  const int tdim = topology->dim();
  const std::vector<mesh::CellType>& facet_types
      = topology->entity_types(tdim - 1);
  const int num_facet_types = facet_types.size();
  REQUIRE(num_facet_types == 2);
  mesh.topology_mutable()->create_entities(tdim - 1);
  mesh.topology_mutable()->create_connectivity(tdim - 1, tdim);

  // The box boundary has 4n^2 triangles (top and bottom) and 4n^2
  // quadrilaterals (sides)
  std::vector<std::vector<std::int32_t>> ext(num_facet_types);
  for (int i = 0; i < num_facet_types; ++i)
  {
    ext[i] = mesh::exterior_facet_indices(*topology, i);
    std::int64_t num_ext = ext[i].size();
    MPI_Allreduce(MPI_IN_PLACE, &num_ext, 1, MPI_INT64_T, MPI_SUM,
                  MPI_COMM_WORLD);
    CHECK(num_ext == 4 * n * n);
  }

  for (int dim = 0; dim < tdim; ++dim)
  {
    mesh.topology_mutable()->create_connectivity(tdim - 1, dim);
    const int num_entity_types = topology->entity_types(dim).size();
    for (int e = 0; e < num_entity_types; ++e)
    {
      INFO("dim = " << dim << ", entity type = " << e);

      // Entities of type (dim, e) attached to the boundary facets
      std::set<std::int32_t> attached;
      for (int i = 0; i < num_facet_types; ++i)
      {
        // Null when the entities are facets of another type
        auto f_to_e = topology->connectivity({tdim - 1, i}, {dim, e});
        if (!f_to_e)
          continue;
        for (std::int32_t f : ext[i])
        {
          auto entities = f_to_e->links(f);
          attached.insert(entities.begin(), entities.end());
        }
      }

      // Attached entities with all vertices marked
      std::vector<std::int32_t> expected;
      std::ranges::set_intersection(attached,
                                    mesh::locate_entities(mesh, dim, left, e),
                                    std::back_inserter(expected));

      CHECK(mesh::locate_entities_boundary(mesh, dim, left, e) == expected);
      if (num_entity_types == 1)
        CHECK(mesh::locate_entities_boundary(mesh, dim, left) == expected);
    }
  }

  // The left side is n^2 quadrilaterals
  const int quad = facet_types[0] == mesh::CellType::quadrilateral ? 0 : 1;
  std::int64_t num_left
      = mesh::locate_entities_boundary(mesh, tdim - 1, left, quad).size();
  MPI_Allreduce(MPI_IN_PLACE, &num_left, 1, MPI_INT64_T, MPI_SUM,
                MPI_COMM_WORLD);
  CHECK(num_left == n * n);

  CHECK_THROWS_AS(mesh::locate_entities_boundary(mesh, tdim - 1, left),
                  std::runtime_error);
  CHECK_THROWS_AS(mesh::locate_entities_boundary(mesh, tdim - 1, left, 2),
                  std::out_of_range);
}
