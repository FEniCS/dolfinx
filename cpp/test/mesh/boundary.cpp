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
  REQUIRE(facet_types.size() == 2);
  mesh.topology_mutable()->create_entities(tdim - 1);
  mesh.topology_mutable()->create_connectivity(tdim - 1, tdim);

  // The box boundary has 4n^2 triangles (top and bottom) and 4n^2
  // quadrilaterals (sides)
  std::vector<std::vector<std::int32_t>> ext(facet_types.size());
  for (std::size_t i = 0; i < facet_types.size(); ++i)
  {
    ext[i] = mesh::exterior_facet_indices(*topology, i);
    std::int64_t num_ext = ext[i].size();
    MPI_Allreduce(MPI_IN_PLACE, &num_ext, 1, MPI_INT64_T, MPI_SUM,
                  MPI_COMM_WORLD);
    CHECK(num_ext == 4 * n * n);
  }

  // Marked vertices, from the coordinates of all vertices
  const auto [x, xshape] = mesh::impl::compute_vertex_coords(mesh);
  const std::vector<std::int8_t> marked = left(mdspan3x_t(x.data(), xshape[1]));

  for (int dim = 0; dim < tdim; ++dim)
  {
    mesh.topology_mutable()->create_connectivity(dim, 0);
    for (std::size_t e = 0; e < topology->entity_types(dim).size(); ++e)
    {
      INFO("dim = " << dim << ", entity type = " << e);
      const int ei = static_cast<int>(e);

      // Entities of type (dim, e) on the boundary facets with all
      // vertices marked
      std::vector<std::int32_t> expected;
      auto e_to_v = topology->connectivity({dim, ei}, {0, 0});
      auto is_marked = [&e_to_v, &marked](std::int32_t entity)
      {
        return std::ranges::all_of(e_to_v->links(entity),
                                   [&marked](std::int32_t v)
                                   { return marked[v] != 0; });
      };
      if (dim == tdim - 1)
        std::ranges::copy_if(ext[e], std::back_inserter(expected), is_marked);
      else
      {
        mesh.topology_mutable()->create_connectivity(tdim - 1, dim);
        for (std::size_t i = 0; i < facet_types.size(); ++i)
        {
          auto f_to_e = topology->connectivity({tdim - 1, static_cast<int>(i)},
                                               {dim, ei});
          for (std::int32_t f : ext[i])
          {
            std::ranges::copy_if(f_to_e->links(f), std::back_inserter(expected),
                                 is_marked);
          }
        }
        std::ranges::sort(expected);
        auto [unique_end, range_end] = std::ranges::unique(expected);
        expected.erase(unique_end, range_end);
      }

      CHECK(mesh::locate_entities_boundary(mesh, dim, left, ei) == expected);
      if (topology->entity_types(dim).size() == 1)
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
