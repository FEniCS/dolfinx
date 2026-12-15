// Copyright (C) 2026 Garth N. Wells
//
// This file is part of DOLFINx (https://www.fenicsproject.org)
//
// SPDX-License-Identifier:    LGPL-3.0-or-later

#include <algorithm>
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstdint>
#include <dolfinx/geometry/BoundingBoxTree.h>
#include <dolfinx/mesh/Mesh.h>
#include <dolfinx/mesh/cell_types.h>
#include <dolfinx/mesh/generation.h>
#include <dolfinx/mesh/utils.h>
#include <mpi.h>
#include <optional>
#include <span>
#include <stdexcept>
#include <vector>

using namespace dolfinx;

namespace
{
/// Check that two trees have the same nodes, children and boxes.
template <typename T>
void check_equal(const geometry::BoundingBoxTree<T>& a,
                 const geometry::BoundingBoxTree<T>& b)
{
  REQUIRE(a.num_bboxes() == b.num_bboxes());
  bool same_children = true;
  for (std::int32_t i = 0; i < a.num_bboxes(); ++i)
    same_children = same_children and a.bbox(i) == b.bbox(i);
  REQUIRE(same_children);
  REQUIRE(std::ranges::equal(a.bbox_coordinates(), b.bbox_coordinates()));
}

/// Check that trees built with several thread counts equal the serial
/// tree.
template <typename T>
void check_threads(const mesh::Mesh<T>& mesh, int dim, double padding,
                   std::optional<std::span<const std::int32_t>> entities
                   = std::nullopt)
{
  geometry::BoundingBoxTree<T> ref(mesh, dim, padding, entities, 1);
  for (int num_threads : {2, 3, 7, 64})
  {
    geometry::BoundingBoxTree<T> tree(mesh, dim, padding, entities,
                                      num_threads);
    check_equal(ref, tree);
  }
}

/// Move each coordinate by a small deterministic amount, so that box
/// midpoints are rarely equal.
template <typename T>
void perturb(mesh::Mesh<T>& mesh)
{
  std::span<T> x = mesh.geometry().x();
  for (std::size_t i = 0; i < x.size(); ++i)
    x[i] += T(1e-3) * std::sin(T(12.9898) * T(i));
}
} // namespace

TEMPLATE_TEST_CASE("Threaded bounding box tree", "[geometry][threading]", float,
                   double)
{
  using T = TestType;

  // 48,000 cells, so the threaded tree build is used. A structured mesh
  // has many equal box midpoints.
  mesh::Mesh<T> mesh
      = mesh::create_box<T>(MPI_COMM_WORLD, {{{0, 0, 0}, {1, 1, 1}}},
                            {20, 20, 20}, mesh::CellType::tetrahedron);
  const int tdim = mesh.topology()->dim();

  SECTION("cells")
  {
    check_threads(mesh, tdim, 0.0);
    check_threads(mesh, tdim, 0.01);
  }

  SECTION("facets")
  {
    mesh.topology_mutable()->create_entities(tdim - 1);
    check_threads(mesh, tdim - 1, 0.0);
  }

  SECTION("subset of cells")
  {
    const std::int32_t num_cells
        = mesh.topology()->index_map(tdim)->size_local();
    std::vector<std::int32_t> cells;
    for (std::int32_t c = 0; c < num_cells; c += 3)
      cells.push_back(c);
    check_threads(mesh, tdim, 0.0, std::span<const std::int32_t>(cells));
  }

  SECTION("perturbed")
  {
    perturb(mesh);
    check_threads(mesh, tdim, 0.0);
  }
}

TEMPLATE_TEST_CASE("Threaded bounding box tree, small meshes",
                   "[geometry][threading]", float, double)
{
  using T = TestType;

  SECTION("triangles")
  {
    mesh::Mesh<T> mesh
        = mesh::create_rectangle<T>(MPI_COMM_WORLD, {{{0, 0}, {1, 1}}},
                                    {150, 150}, mesh::CellType::triangle);
    check_threads(mesh, 2, 0.0);
    check_threads(mesh, 1, 0.0);
  }

  SECTION("one cube")
  {
    mesh::Mesh<T> mesh
        = mesh::create_box<T>(MPI_COMM_SELF, {{{0, 0, 0}, {1, 1, 1}}},
                              {1, 1, 1}, mesh::CellType::tetrahedron);
    check_threads(mesh, 3, 0.0);

    // One entity, and no entities
    std::vector<std::int32_t> one{2};
    check_threads(mesh, 3, 0.0, std::span<const std::int32_t>(one));
    check_threads(mesh, 3, 0.0, std::span<const std::int32_t>());
  }

  SECTION("invalid thread count")
  {
    mesh::Mesh<T> mesh
        = mesh::create_box<T>(MPI_COMM_SELF, {{{0, 0, 0}, {1, 1, 1}}},
                              {1, 1, 1}, mesh::CellType::tetrahedron);
    REQUIRE_THROWS_AS(
        geometry::BoundingBoxTree<T>(mesh, 3, 0.0, std::nullopt, 0),
        std::invalid_argument);
  }
}
