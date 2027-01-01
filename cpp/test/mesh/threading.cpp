// Copyright (C) 2026 Garth N. Wells
//
// This file is part of DOLFINx (https://www.fenicsproject.org)
//
// SPDX-License-Identifier:    LGPL-3.0-or-later
//
// Unit tests for threaded mesh creation. Mesh construction and entity
// computation are split across threads by range, with each range
// writing its own output and the ranges joined in order, so a threaded
// run must reproduce a serial one exactly -- not merely agree on
// entity counts.
//
// Note: run on more than one rank for full cover. The dual graph only
// reaches the result through the partitioner, and entity sharing only
// exists between ranks, so a single-rank run exercises the threading in
// graphbuild.cpp and topologycomputation.cpp without being able to
// observe it.

#include "cube.h"
#include <algorithm>
#include <array>
#include <basix/finite-element.h>
#include <basix/mdspan.h>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <dolfinx/common/IndexMap.h>
#include <dolfinx/common/MPI.h>
#include <dolfinx/fem/CoordinateElement.h>
#include <dolfinx/fem/interpolate_geometry.h>
#include <dolfinx/graph/AdjacencyList.h>
#include <dolfinx/graph/ordering.h>
#include <dolfinx/graph/partition.h>
#include <dolfinx/graph/partitioners.h>
#include <dolfinx/mesh/Geometry.h>
#include <dolfinx/mesh/Mesh.h>
#include <dolfinx/mesh/Topology.h>
#include <dolfinx/mesh/cell_types.h>
#include <dolfinx/mesh/generation.h>
#include <dolfinx/mesh/graphbuild.h>
#include <dolfinx/mesh/utils.h>
#include <iterator>
#include <memory>
#include <mpi.h>
#include <numeric>
#include <optional>
#include <random>
#include <span>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

using namespace dolfinx;

namespace
{

/// @brief Everything about a mesh's topology and geometry that
/// threading must not perturb: for each dimension, the index map
/// (local/ghost counts, ghost global indices and their owners),
/// entity-vertex and cell-entity connectivity, plus permutations,
/// inter-process facets, and the geometry index map, dofmap, input
/// global indices and coordinates.
struct Fingerprint
{
  std::vector<std::int64_t> ints;
  std::vector<std::uint32_t> perms;
  std::vector<double> x;

  bool operator==(const Fingerprint&) const = default;
};

/// @brief Build the cube mesh with `num_threads` threads and fingerprint
/// its topology and geometry.
Fingerprint build(MPI_Comm comm, std::span<const std::int64_t> cells,
                  std::span<const double> x, std::array<std::size_t, 2> xshape,
                  int num_threads,
                  const graph::partition_fn& partitioner
                  = graph::partition_graph,
                  mesh::GhostMode ghost_mode = mesh::GhostMode::shared_facet)
{
  fem::CoordinateElement<double> element(mesh::CellType::tetrahedron, 1);
  mesh::Mesh<double> mesh = mesh::create_mesh(
      comm, comm, std::vector<std::span<const std::int64_t>>{cells},
      std::vector<fem::CoordinateElement<double>>{element}, comm, x, xshape,
      graph::Partitioner{.fn = partitioner}, ghost_mode, 2, num_threads);

  const int tdim = mesh.topology()->dim();
  for (int d = 1; d < tdim; ++d)
    mesh.topology_mutable()->create_entities(d, num_threads);
  mesh.topology_mutable()->create_cell_permutations(num_threads);

  Fingerprint f;
  for (int d = 0; d <= tdim; ++d)
  {
    auto im = mesh.topology()->index_map(d);
    REQUIRE(im);
    f.ints.insert(f.ints.end(), {im->size_local(), im->num_ghosts()});
    f.ints.insert(f.ints.end(), im->ghosts().begin(), im->ghosts().end());
    f.ints.insert(f.ints.end(), im->owners().begin(), im->owners().end());

    if (auto c = mesh.topology()->connectivity(d, 0))
    {
      f.ints.insert(f.ints.end(), c->array().begin(), c->array().end());
      f.ints.insert(f.ints.end(), c->offsets().begin(), c->offsets().end());
    }
    if (d > 0 and d < tdim)
    {
      auto c = mesh.topology()->connectivity(tdim, d);
      REQUIRE(c);
      f.ints.insert(f.ints.end(), c->array().begin(), c->array().end());
      f.ints.insert(f.ints.end(), c->offsets().begin(), c->offsets().end());
    }
  }

  const std::vector<std::int32_t>& ipf = mesh.topology()->interprocess_facets();
  f.ints.insert(f.ints.end(), ipf.begin(), ipf.end());

  const mesh::Geometry<double>& geometry = mesh.geometry();
  std::shared_ptr<const common::IndexMap> gim = geometry.index_map();
  f.ints.insert(f.ints.end(), {gim->size_local(), gim->num_ghosts()});
  f.ints.insert(f.ints.end(), gim->ghosts().begin(), gim->ghosts().end());
  f.ints.insert(f.ints.end(), gim->owners().begin(), gim->owners().end());
  for (auto dofmap : geometry.dofmaps())
  {
    std::span<const std::int32_t> gdofs(dofmap.data_handle(), dofmap.size());
    f.ints.insert(f.ints.end(), gdofs.begin(), gdofs.end());
  }
  const std::vector<std::int64_t>& igi = geometry.input_global_indices();
  f.ints.insert(f.ints.end(), igi.begin(), igi.end());
  f.x.assign(geometry.x().begin(), geometry.x().end());

  f.perms = mesh.topology()->get_cell_permutation_info();
  return f;
}
} // namespace

TEST_CASE("Threaded mesh creation matches serial", "[mesh][threading]")
{
  MPI_Comm comm = MPI_COMM_WORLD;
  constexpr std::int64_t n = 28;
  auto [cells, x] = test::cube(comm, n);
  std::array<std::size_t, 2> xshape = {x.size() / 3, 3};

  for (mesh::GhostMode ghost_mode :
       {mesh::GhostMode::none, mesh::GhostMode::shared_facet})
  {
    INFO("ghost_mode = " << static_cast<int>(ghost_mode));
    // Partition once: repeated partitioner calls can produce different
    // destinations for the same graph. Compare graphs before replaying.
    std::optional<graph::AdjacencyList<std::int64_t>> serial_graph;
    std::optional<graph::AdjacencyList<std::int32_t>> destinations;
    const graph::partition_fn partitioner =
        [&serial_graph, &destinations](
            MPI_Comm c, int nparts, const graph::AdjacencyList<std::int64_t>& g,
            std::optional<std::span<const std::int32_t>> node_weights,
            std::optional<std::span<const std::int32_t>> edge_weights,
            bool ghosting) -> graph::AdjacencyList<std::int32_t>
    {
      if (!serial_graph)
      {
        serial_graph = g;
        destinations = graph::partition_graph(c, nparts, g, node_weights,
                                              edge_weights, ghosting);
      }
      else
        CHECK(g == *serial_graph);
      return *destinations;
    };

    const Fingerprint serial
        = build(comm, cells, x, xshape, 1, partitioner, ghost_mode);

    // More threads than the hardware has is deliberate: the work split is
    // by range, not by core, so the results must not depend on either
    for (int num_threads : {2, 3, 4, 8, 16})
    {
      INFO("num_threads = " << num_threads);
      CHECK(build(comm, cells, x, xshape, num_threads, partitioner, ghost_mode)
            == serial);
    }
  }
}

TEST_CASE("Threaded dual graph matches serial", "[mesh][threading]")
{
  // With no bound on the number of cells that a facet connects, every
  // facet is matched through a post office when on more than one rank.
  // This gives enough facets to use several threads.
  auto [cells, x] = test::cube(MPI_COMM_WORLD, 16);
  auto build = [&cells](int num_threads)
  {
    return mesh::build_dual_graph(
        MPI_COMM_WORLD, std::vector{mesh::CellType::tetrahedron},
        std::vector<std::span<const std::int64_t>>{cells}, std::nullopt,
        num_threads);
  };

  const graph::AdjacencyList<std::int64_t> serial = build(1);
  for (int num_threads : {2, 7})
  {
    INFO("num_threads = " << num_threads);
    CHECK(build(num_threads) == serial);
  }
}

TEST_CASE("Threaded mixed-topology mesh creation matches serial",
          "[mesh][threading]")
{
  // An n x n x 2 grid of cubes, alternating in x and y between one
  // hexahedron and two prisms. Most of the ~11n^2 facets unmatched
  // within a cell type are shared by the two types, enough to sort on
  // several threads. Two layers give vertices not on the boundary.
  constexpr std::int64_t n = 60;
  constexpr std::int64_t layer_size = (n + 1) * (n + 1);
  std::vector<std::vector<std::int64_t>> cells(2);
  for (std::int64_t i = 0; i < 2 * n * n; ++i)
  {
    const std::int64_t ix = i % n;
    const std::int64_t iy = (i / n) % n;
    const std::int64_t v0 = (i / (n * n)) * layer_size + iy * (n + 1) + ix;
    const std::int64_t v1 = v0 + 1;
    const std::int64_t v2 = v0 + n + 1;
    const std::int64_t v3 = v2 + 1;
    const std::int64_t v4 = v0 + layer_size;
    const std::int64_t v5 = v1 + layer_size;
    const std::int64_t v6 = v2 + layer_size;
    const std::int64_t v7 = v3 + layer_size;
    if ((ix + iy) % 2 == 0)
      cells[0].insert(cells[0].end(), {v0, v1, v2, v3, v4, v5, v6, v7});
    else
    {
      cells[1].insert(cells[1].end(),
                      {v0, v1, v2, v4, v5, v6, v1, v3, v2, v5, v7, v6});
    }
  }

  const std::vector<double> x = mesh::impl::create_geom<double>(
      MPI_COMM_SELF, {{{0, 0, 0}, {n, n, 2}}}, {n, n, 2});

  // Vertices on the boundary of the grid
  std::vector<std::int64_t> boundary;
  for (std::int64_t v = 0; v < 3 * layer_size; ++v)
  {
    const std::int64_t ix = v % (n + 1);
    const std::int64_t iy = (v / (n + 1)) % (n + 1);
    const std::int64_t iz = v / layer_size;
    if (ix == 0 or ix == n or iy == 0 or iy == n or iz != 1)
      boundary.push_back(v);
  }

  const std::vector types{mesh::CellType::hexahedron, mesh::CellType::prism};
  const std::vector elements{fem::CoordinateElement<double>(types[0], 1),
                             fem::CoordinateElement<double>(types[1], 1)};
  const std::vector layouts{elements[0].create_dof_layout(),
                            elements[1].create_dof_layout()};

  // Boundary vertices, which are computed when cells are reordered
  auto boundary_vertices = [&cells, &types, &layouts](int num_threads)
  {
    std::vector<std::vector<std::int64_t>> c = cells;
    std::vector<std::span<std::int64_t>> c_v(c.begin(), c.end());
    std::vector<std::vector<std::int64_t>> original(2);
    for (std::size_t i = 0; i < types.size(); ++i)
      original[i].resize(c[i].size() / mesh::num_cell_vertices(types[i]));
    return mesh::impl::reorder_cells(graph::Reorder{}, {}, 3, 2, types, layouts,
                                     std::vector<std::vector<int>>(2), c, c_v,
                                     original, std::nullopt, num_threads);
  };

  auto create = [&cells, &elements, &x](int num_threads)
  {
    return mesh::create_mesh(
        MPI_COMM_SELF, MPI_COMM_SELF,
        std::vector<std::span<const std::int64_t>>(cells.begin(), cells.end()),
        elements, MPI_COMM_SELF, std::span<const double>(x), {x.size() / 3, 3},
        graph::Partitioner{.fn = graph::partition_fn(nullptr)},
        mesh::GhostMode::none, 2, num_threads);
  };

  CHECK(boundary_vertices(1) == boundary);
  const mesh::Mesh<double> mesh0 = create(1);
  for (int num_threads : {2, 7})
  {
    INFO("num_threads = " << num_threads);
    CHECK(boundary_vertices(num_threads) == boundary);

    const mesh::Mesh<double> mesh1 = create(num_threads);
    CHECK(mesh1.topology()->original_cell_index
          == mesh0.topology()->original_cell_index);
    for (int i : {0, 1})
    {
      CHECK(*mesh1.topology()->connectivity({3, i}, {0, 0})
            == *mesh0.topology()->connectivity({3, i}, {0, 0}));
      auto dofs0 = mesh0.geometry().dofmaps().at(i);
      auto dofs1 = mesh1.geometry().dofmaps().at(i);
      CHECK(std::ranges::equal(std::span(dofs1.data_handle(), dofs1.size()),
                               std::span(dofs0.data_handle(), dofs0.size())));
    }
    CHECK(mesh1.geometry().input_global_indices()
          == mesh0.geometry().input_global_indices());
    CHECK(std::ranges::equal(mesh1.geometry().x(), mesh0.geometry().x()));
  }
}

TEST_CASE("Threaded connectivity includes ghost vertices", "[mesh][threading]")
{
  MPI_Comm comm = MPI_COMM_WORLD;
  if (dolfinx::MPI::size(comm) == 1)
    SKIP("Requires a distributed mesh");

  mesh::Mesh<double> m = mesh::create_box<double>(
      comm, {{{0, 0, 0}, {1, 1, 1}}}, {20, 20, 20}, mesh::CellType::tetrahedron,
      {}, mesh::GhostMode::shared_facet);
  mesh::Topology& serial = *m.topology_mutable();
  serial.create_entities(1);
  serial.create_entities(2);

  // Both computations start from the same numbered entities.
  mesh::Topology threaded(serial);
  serial.create_connectivity(1, 2, 1);
  threaded.create_connectivity(1, 2, 4);
  for (auto [d0, d1] : {std::pair{1, 2}, std::pair{2, 1}})
  {
    auto ref = serial.connectivity(d0, d1);
    auto actual = threaded.connectivity(d0, d1);
    REQUIRE(ref);
    REQUIRE(actual);
    CHECK(*actual == *ref);
  }
}

TEST_CASE("Mesh creation rejects num_threads < 1", "[mesh][threading]")
{
  MPI_Comm comm = MPI_COMM_WORLD;
  constexpr std::int64_t n = 2;
  auto [cells, x] = test::cube(comm, n);
  std::array<std::size_t, 2> xshape = {x.size() / 3, 3};
  CHECK_THROWS_AS(build(comm, cells, x, xshape, 0), std::invalid_argument);

  // Also when there is nothing to reorder
  CHECK_THROWS_AS(mesh::impl::reorder_list(std::span<std::int64_t>{}, {}, 0),
                  std::invalid_argument);
}

TEST_CASE("Cell reordering uses the graph of retained cells",
          "[mesh][threading]")
{
  auto [cells, x] = test::cube(MPI_COMM_SELF, 2);
  constexpr mesh::CellType cell_type = mesh::CellType::tetrahedron;
  const std::array types{cell_type};
  const std::vector elements{fem::CoordinateElement<double>(cell_type, 1)};
  const std::vector<std::span<const std::int64_t>> input{cells};
  const std::array<std::size_t, 2> xshape{x.size() / 3, 3};

  for (int num_dropped : {0, 1})
  {
    INFO("Dropped cells: " << num_dropped);
    const graph::partition_fn partitioner
        = [num_dropped](MPI_Comm, int,
                        const graph::AdjacencyList<std::int64_t>& g,
                        std::optional<std::span<const std::int32_t>>,
                        std::optional<std::span<const std::int32_t>>, bool)
    {
      std::vector<std::int32_t> offsets(g.num_nodes() + 1, 0);
      std::iota(offsets.begin() + num_dropped, offsets.end(), 0);
      std::vector<std::int32_t> destinations(offsets.back(), 0);
      return graph::AdjacencyList(std::move(destinations), std::move(offsets));
    };

    const std::span<const std::int64_t> retained = std::span(cells).subspan(
        num_dropped * mesh::num_cell_vertices(cell_type));
    const auto [graph, facets, facet_width, attached_cells]
        = mesh::build_local_dual_graph(types, {retained}, 2, 1);
    const std::vector<std::int32_t> remap = graph::reorder_rcm(graph, 1);
    const graph::reorder_graph_fn reorder
        = [&graph, &remap](const graph::AdjacencyList<std::int32_t>& actual)
    {
      CHECK(actual == graph);
      return remap;
    };

    const mesh::Mesh<double> m
        = mesh::create_mesh(MPI_COMM_SELF, MPI_COMM_SELF, input, elements,
                            MPI_COMM_SELF, std::span<const double>(x), xshape,
                            graph::Partitioner{.fn = partitioner},
                            mesh::GhostMode::none, 2, 3, reorder);
    std::vector<std::int64_t> original(remap.size());
    for (std::size_t i = 0; i < remap.size(); ++i)
      original[remap[i]] = i + num_dropped;
    CHECK(m.topology()->original_cell_index.front() == original);
  }
}

TEST_CASE("Threaded geometry utilities match serial", "[mesh][threading]")
{
  using mdspan3x_t
      = md::mdspan<const double,
                   md::extents<std::size_t, 3, md::dynamic_extent>>;
  auto x_below = [](double a)
  {
    return [a](mdspan3x_t x)
    {
      std::vector<std::int8_t> m(x.extent(1));
      for (std::size_t i = 0; i < x.extent(1); ++i)
        m[i] = x(0, i) < a + 1e-10;
      return m;
    };
  };
  const auto half = x_below(0.5);
  const auto left = x_below(0);

  // A thin box, so that on one rank there are enough boundary vertices,
  // as well as cells and facets, to use several threads
  constexpr std::int64_t n = 64;
  for (mesh::GhostMode ghost_mode :
       {mesh::GhostMode::none, mesh::GhostMode::shared_facet})
  {
    INFO("ghost_mode = " << static_cast<int>(ghost_mode));
    mesh::Mesh<double> mesh = mesh::create_box<double>(
        MPI_COMM_WORLD, {{{0, 0, 0}, {1, 1, 1}}}, {n, n, 2},
        mesh::CellType::tetrahedron, {}, ghost_mode);
    const int tdim = mesh.topology()->dim();
    mesh.topology_mutable()->create_entities(tdim - 1);
    mesh.topology_mutable()->create_connectivity(tdim - 1, tdim);

    const auto [x_ref, xshape] = mesh::impl::compute_vertex_coords(mesh, 1);
    const std::vector<std::int32_t> ext_ref
        = mesh::exterior_facet_indices(*mesh.topology(), 0, 1);
    std::vector<std::vector<std::int32_t>> located_ref, incident_ref,
        boundary_ref;
    for (int dim = 0; dim <= tdim; ++dim)
      located_ref.push_back(mesh::locate_entities(mesh, dim, half, 0, 1));
    for (int dim = 0; dim < tdim; ++dim)
    {
      boundary_ref.push_back(
          mesh::locate_entities_boundary(mesh, dim, left, 0, 1));
      mesh.topology_mutable()->create_connectivity(tdim - 1, dim);
      incident_ref.push_back(mesh::compute_incident_entities(
          *mesh.topology(), ext_ref, tdim - 1, dim, 1));

      // Marked entities that are attached to a boundary facet
      std::vector<std::int32_t> expected;
      std::ranges::set_intersection(
          incident_ref[dim], mesh::locate_entities(mesh, dim, left, 0, 1),
          std::back_inserter(expected));
      CHECK(boundary_ref[dim] == expected);
    }

    // Boundary vertex coordinates agree with the coordinates of all
    // vertices
    const auto boundary_coords_ref = mesh::impl::compute_vertex_coords_boundary(
        mesh, tdim - 1, 0, {ext_ref}, 1);
    {
      const auto& [entities, xb, vertex_to_pos] = boundary_coords_ref;
      CHECK(entities == ext_ref);
      const std::size_t nb = xb.size() / 3;
      std::vector<double> expected(xb.size());
      for (std::size_t v = 0; v < vertex_to_pos.size(); ++v)
      {
        if (vertex_to_pos[v] >= 0)
        {
          for (std::size_t j = 0; j < 3; ++j)
            expected[j * nb + vertex_to_pos[v]] = x_ref[j * xshape[1] + v];
        }
      }
      CHECK(xb == expected);
    }

    for (int num_threads : {2, 7})
    {
      INFO("num_threads = " << num_threads);
      CHECK(mesh::impl::compute_vertex_coords(mesh, num_threads).first
            == x_ref);
      CHECK(mesh::impl::compute_vertex_coords_boundary(mesh, tdim - 1, 0,
                                                       {ext_ref}, num_threads)
            == boundary_coords_ref);
      CHECK(mesh::exterior_facet_indices(*mesh.topology(), 0, num_threads)
            == ext_ref);
      for (int dim = 0; dim <= tdim; ++dim)
      {
        CHECK(mesh::locate_entities(mesh, dim, half, 0, num_threads)
              == located_ref[dim]);
      }
      for (int dim = 0; dim < tdim; ++dim)
      {
        CHECK(mesh::compute_incident_entities(*mesh.topology(), ext_ref,
                                              tdim - 1, dim, num_threads)
              == incident_ref[dim]);
        CHECK(mesh::locate_entities_boundary(mesh, dim, left, 0, num_threads)
              == boundary_ref[dim]);
      }
    }

    CHECK_THROWS_AS(mesh::locate_entities(mesh, 0, half, 0, 0),
                    std::invalid_argument);
    CHECK_THROWS_AS(mesh::locate_entities_boundary(mesh, 0, left, 0, 0),
                    std::invalid_argument);
    CHECK_THROWS_AS(mesh::exterior_facet_indices(*mesh.topology(), 0, 0),
                    std::invalid_argument);
  }
}

TEST_CASE("Threaded vertex coordinates match serial on a discontinuous "
          "geometry",
          "[mesh][threading]")
{
  // Each cell has its own nodes, moved by a cell-dependent amount, so the
  // coordinates of a vertex depend on the cell they are read from
  auto mesh0 = std::make_shared<mesh::Mesh<double>>(
      mesh::create_box<double>(MPI_COMM_WORLD, {{{0, 0, 0}, {1, 1, 1}}},
                               {64, 64, 2}, mesh::CellType::tetrahedron, {}));
  const fem::CoordinateElement<double> cmap(
      mesh::CellType::tetrahedron, 1, basix::element::lagrange_variant::unset,
      true);
  mesh::Mesh<double> mesh = fem::interpolate_geometry<double>(mesh0, cmap);
  std::span<double> x = mesh.geometry().x();
  auto x_dofmap = mesh.geometry().dofmaps().front();
  for (std::size_t c = 0; c < x_dofmap.extent(0); ++c)
    for (std::size_t i = 0; i < x_dofmap.extent(1); ++i)
      x[3 * x_dofmap(c, i)] += 1e-3 * (c % 7);

  const int tdim = mesh.topology()->dim();
  mesh.topology_mutable()->create_connectivity(tdim - 1, tdim);
  const std::vector<std::int32_t> facets
      = mesh::exterior_facet_indices(*mesh.topology(), 0);
  const auto coords_ref = mesh::impl::compute_vertex_coords(mesh, 1);
  const auto boundary_ref = mesh::impl::compute_vertex_coords_boundary(
      mesh, tdim - 1, 0, {facets}, 1);
  for (int num_threads : {2, 7})
  {
    INFO("num_threads = " << num_threads);
    CHECK(mesh::impl::compute_vertex_coords(mesh, num_threads) == coords_ref);
    CHECK(mesh::impl::compute_vertex_coords_boundary(mesh, tdim - 1, 0,
                                                     {facets}, num_threads)
          == boundary_ref);
  }
}

TEST_CASE("Threaded cell centroids match serial", "[mesh][threading]")
{
  // Two cell types over random points, with every point on every rank so
  // the coordinate exchange is local. Cell vertices are looked up in a
  // table for few points, and in a hash map for many. There are enough
  // points and cells of each type to use several threads.
  const int num_points = GENERATE(50'000, 500'000);
  CAPTURE(num_points);
  std::mt19937 engine;
  std::uniform_real_distribution<double> xdist(0, 1);
  std::uniform_int_distribution<std::int64_t> vdist(0, num_points - 1);
  std::vector<double> x(3 * num_points);
  std::ranges::generate(x, [&xdist, &engine]() { return xdist(engine); });
  std::vector<std::int64_t> tets(4 * 20'000), triangles(3 * 10'000);
  std::ranges::generate(tets, [&vdist, &engine]() { return vdist(engine); });
  std::ranges::generate(triangles,
                        [&vdist, &engine]() { return vdist(engine); });
  const std::vector<std::span<const std::int64_t>> cells{tets, triangles};
  const std::vector<int> num_vertices{4, 3};

  // Reference, accumulated in the same order
  std::vector<double> ref;
  for (std::size_t i = 0; i < cells.size(); ++i)
  {
    const int nv = num_vertices[i];
    for (std::size_t c = 0; c < cells[i].size() / nv; ++c)
    {
      std::array<double, 3> p{0, 0, 0};
      for (int v = 0; v < nv; ++v)
        for (std::size_t d = 0; d < 3; ++d)
          p[d] += (1.0 / nv) * x[3 * cells[i][nv * c + v] + d];
      ref.insert(ref.end(), p.begin(), p.end());
    }
  }

  const std::vector<double> serial = mesh::impl::compute_cell_centroids(
      MPI_COMM_SELF, std::span<const int>(num_vertices), cells, MPI_COMM_SELF,
      std::span<const double>(x), 3, 1);
  // The compiler can fuse multiply-adds differently in the reference loop.
  CHECK(std::ranges::equal(serial, ref, [](double a, double b)
                           { return std::abs(a - b) <= 1e-14 * b; }));

  for (int num_threads : {2, 7})
  {
    INFO("num_threads = " << num_threads);
    CHECK(mesh::impl::compute_cell_centroids(
              MPI_COMM_SELF, std::span<const int>(num_vertices), cells,
              MPI_COMM_SELF, std::span<const double>(x), 3, num_threads)
          == serial);
  }
  CHECK_THROWS_AS(mesh::impl::compute_cell_centroids(
                      MPI_COMM_SELF, std::span<const int>(num_vertices), cells,
                      MPI_COMM_SELF, std::span<const double>(x), 3, 0),
                  std::invalid_argument);
}

TEST_CASE("Cell order by lowest vertex", "[vertex_order]")
{
  // Interval cells {c, c + 1}, which are in a good order
  constexpr int num_cells = 50000;
  std::vector<std::int64_t> cells;
  for (std::int64_t c = 0; c < num_cells; ++c)
    cells.insert(cells.end(), {c, c + 1});
  CHECK(mesh::impl::vertex_order(cells, 2, 1).empty());
  CHECK(mesh::impl::vertex_order({}, 2, 1).empty());
  CHECK(
      !mesh::impl::is_badly_ordered(mesh::impl::count_distant_cells(cells, 2)));

  // Shuffle the cells, which must be sorted
  std::vector<std::int32_t> shuffle(num_cells);
  std::iota(shuffle.begin(), shuffle.end(), 0);
  std::ranges::shuffle(shuffle, std::mt19937(0));
  std::vector<std::int64_t> shuffled;
  for (std::int64_t c : shuffle)
    shuffled.insert(shuffled.end(), {c + 1, c});
  CHECK(mesh::impl::is_badly_ordered(
      mesh::impl::count_distant_cells(shuffled, 2)));
  for (int num_threads : {1, 3})
  {
    const std::vector<std::int32_t> order
        = mesh::impl::vertex_order(shuffled, 2, num_threads);
    REQUIRE(order.size() == num_cells);
    bool sorted = true;
    for (int i = 0; i < num_cells; ++i)
      sorted = sorted and shuffle[order[i]] == i;
    CHECK(sorted);
  }
}

TEST_CASE("Identify default partitioner", "[default_partitioner]")
{
  CHECK(graph::is_default_partitioner(graph::Partitioner{}.fn));
  CHECK(!graph::is_default_partitioner(graph::partition_fn(nullptr)));
  CHECK(!graph::is_default_partitioner(graph::partition_fn(
      [](MPI_Comm comm, int nparts, const graph::AdjacencyList<std::int64_t>& g,
         auto node_weights, auto edge_weights, bool ghosting)
      {
        return graph::partition_graph(comm, nparts, g, node_weights,
                                      edge_weights, ghosting);
      })));
}
