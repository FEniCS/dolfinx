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
#include <basix/mdspan.h>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <cstddef>
#include <cstdint>
#include <dolfinx/common/IndexMap.h>
#include <dolfinx/common/MPI.h>
#include <dolfinx/common/local_range.h>
#include <dolfinx/fem/CoordinateElement.h>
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
#include <memory>
#include <mpi.h>
#include <numeric>
#include <optional>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

using namespace dolfinx;

namespace
{

/// @brief Everything about a mesh's topology that threading must not
/// perturb: for each dimension, the index map (local/ghost counts,
/// ghost global indices and their owners), entity-vertex
/// and cell-entity connectivity, plus permutations and inter-process facets.
struct Fingerprint
{
  std::vector<std::int64_t> ints;
  std::vector<std::uint32_t> perms;

  bool operator==(const Fingerprint&) const = default;
};

/// @brief Build the cube mesh with `num_threads` threads and fingerprint
/// its topology and geometry dofmap.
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

  f.perms = mesh.topology()->get_cell_permutation_info();
  return f;
}
} // namespace

TEST_CASE("Threaded mesh creation matches serial", "[mesh][threading]")
{
  MPI_Comm comm = MPI_COMM_WORLD;
  constexpr std::int64_t n = 12;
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

TEST_CASE("Mesh creation rejects num_threads < 1", "[mesh][threading]")
{
  MPI_Comm comm = MPI_COMM_WORLD;
  constexpr std::int64_t n = 2;
  auto [cells, x] = test::cube(comm, n);
  std::array<std::size_t, 2> xshape = {x.size() / 3, 3};
  CHECK_THROWS_AS(build(comm, cells, x, xshape, 0), std::invalid_argument);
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
    const std::vector<std::int32_t> remap = graph::reorder_rcm(graph);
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

TEST_CASE("Threaded connectivity matches serial", "[mesh][threading]")
{
  auto [cell_type, n]
      = GENERATE(std::pair{mesh::CellType::tetrahedron, std::int64_t(4)},
                 std::pair{mesh::CellType::tetrahedron, std::int64_t(1)},
                 std::pair{mesh::CellType::hexahedron, std::int64_t(3)},
                 std::pair{mesh::CellType::prism, std::int64_t(3)});
  INFO("cell type = " << mesh::to_string(cell_type) << ", n = " << n);
  mesh::Mesh<double> mesh = mesh::create_box<double>(
      MPI_COMM_WORLD, {{{0, 0, 0}, {1, 1, 1}}}, {n, n, n}, cell_type, {},
      mesh::GhostMode::shared_facet);
  std::shared_ptr<mesh::Topology> base = mesh.topology_mutable();
  base->create_entities(1);
  base->create_entities(2);

  constexpr std::array<std::array<int, 2>, 8> pairs{
      {{0, 3}, {1, 3}, {2, 3}, {0, 1}, {0, 2}, {2, 1}, {1, 2}, {3, 3}}};
  auto connectivity = [&base, &pairs](int num_threads)
  {
    std::vector<graph::AdjacencyList<std::int32_t>> c;
    // Edge-to-facet is computed differently if facet-to-edge exists, so
    // create the pairs in both orders
    for (bool reverse : {false, true})
    {
      mesh::Topology topology = *base;
      std::array<std::array<int, 2>, 8> order = pairs;
      if (reverse)
        std::ranges::reverse(order);
      for (std::array<int, 2> p : order)
      {
        topology.create_connectivity(p[0], p[1], num_threads);
        for (std::size_t i0 = 0; i0 < topology.entity_types(p[0]).size(); ++i0)
        {
          for (std::size_t i1 = 0; i1 < topology.entity_types(p[1]).size();
               ++i1)
          {
            std::shared_ptr<const graph::AdjacencyList<std::int32_t>> a
                = topology.connectivity({p[0], int(i0)}, {p[1], int(i1)});
            if (a)
              c.push_back(*a);
          }
        }
      }
    }
    return c;
  };

  const std::vector<graph::AdjacencyList<std::int32_t>> serial
      = connectivity(1);
  for (int num_threads : {2, 3, 7, 64})
  {
    INFO("num_threads = " << num_threads);
    CHECK(connectivity(num_threads) == serial);
  }
  CHECK_THROWS_AS(mesh::Topology(*base).create_connectivity(0, 3, 0),
                  std::invalid_argument);
}

TEST_CASE("Distributed dual graph matches serial", "[mesh][threading]")
{
  // Each rank takes a slice of the cube's cells, either in cube order
  // (few cells share a facet across ranks) or shuffled (most facets
  // are matched on another rank).
  MPI_Comm comm = MPI_COMM_WORLD;
  const int rank = dolfinx::MPI::rank(comm);
  const int size = dolfinx::MPI::size(comm);
  constexpr std::int64_t n = 6;
  const std::vector<std::int64_t> all_cells
      = test::cube(MPI_COMM_SELF, n).first;
  const std::int64_t num_cells = all_cells.size() / 4;
  const std::array types{mesh::CellType::tetrahedron};

  for (bool shuffle : {false, true})
  {
    std::vector<std::int64_t> order(num_cells);
    std::iota(order.begin(), order.end(), 0);
    if (shuffle)
    {
      std::mt19937 rng(11);
      std::ranges::shuffle(order, rng);
    }

    std::array<std::int64_t, 2> range
        = common::local_range(rank, num_cells, size);
    std::vector<std::int64_t> ordered_cells;
    for (std::int64_t c : order)
    {
      std::span cell(all_cells.data() + 4 * c, 4);
      ordered_cells.insert(ordered_cells.end(), cell.begin(), cell.end());
    }
    const std::vector<std::span<const std::int64_t>> input{
        std::span<const std::int64_t>(ordered_cells)
            .subspan(4 * range[0], 4 * (range[1] - range[0]))};

    // Graph of the whole mesh, built without communication
    const graph::AdjacencyList<std::int64_t> reference
        = mesh::build_dual_graph(MPI_COMM_SELF, types, {ordered_cells}, 2, 1);

    // With no bound on the cells per facet, every facet goes to a post
    // office, so each local edge is also returned as a duplicate
    for (std::optional<std::int32_t> max_links :
         {std::optional<std::int32_t>(2), std::optional<std::int32_t>()})
    {
      const graph::AdjacencyList<std::int64_t> serial
          = mesh::build_dual_graph(comm, types, input, max_links, 1);
      REQUIRE(serial.num_nodes() == range[1] - range[0]);
      for (std::int32_t c = 0; c < serial.num_nodes(); ++c)
      {
        // Links are unsorted if the graph is built on one rank
        std::span<const std::int64_t> e = serial.links(c);
        std::span<const std::int64_t> e_ref = reference.links(range[0] + c);
        CHECK(std::ranges::is_permutation(e, e_ref));
      }

      for (int num_threads : {2, 3, 7, 64})
      {
        const graph::AdjacencyList<std::int64_t> threaded
            = mesh::build_dual_graph(comm, types, input, max_links,
                                     num_threads);
        CHECK(threaded == serial);
      }
    }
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

  // A one-cube mesh has fewer boundary facets than the largest thread
  // count
  for (std::int64_t n : {1, 4})
  {
    for (mesh::GhostMode ghost_mode :
         {mesh::GhostMode::none, mesh::GhostMode::shared_facet})
    {
      INFO("n = " << n << ", ghost_mode = " << static_cast<int>(ghost_mode));
      mesh::Mesh<double> mesh = mesh::create_box<double>(
          MPI_COMM_WORLD, {{{0, 0, 0}, {1, 1, 1}}}, {n, n, n},
          mesh::CellType::tetrahedron, {}, ghost_mode);
      const int tdim = mesh.topology()->dim();
      mesh.topology_mutable()->create_entities(tdim - 1);
      mesh.topology_mutable()->create_connectivity(tdim - 1, tdim);

      const auto [x_ref, xshape] = mesh::impl::compute_vertex_coords(mesh, 1);
      const std::vector<std::int32_t> ext_ref
          = mesh::exterior_facet_indices(*mesh.topology(), 0, 1);
      CHECK(ext_ref == mesh::exterior_facet_indices(*mesh.topology()));
      std::vector<std::vector<std::int32_t>> located_ref, boundary_ref;
      for (int dim = 0; dim <= tdim; ++dim)
        located_ref.push_back(mesh::locate_entities(mesh, dim, half, 0, 1));
      for (int dim = 0; dim < tdim; ++dim)
      {
        boundary_ref.push_back(
            mesh::locate_entities_boundary(mesh, dim, left, 0, 1));
      }

      // Boundary vertex coordinates agree with the coordinates of all
      // vertices
      {
        auto [entities, xb, vertex_to_pos]
            = mesh::impl::compute_vertex_coords_boundary(mesh, tdim - 1, 0,
                                                         {ext_ref}, 1);
        CHECK(entities == ext_ref);
        const std::size_t nb = xb.size() / 3;
        for (std::size_t v = 0; v < vertex_to_pos.size(); ++v)
        {
          if (vertex_to_pos[v] >= 0)
          {
            for (std::size_t j = 0; j < 3; ++j)
            {
              CHECK(xb[j * nb + vertex_to_pos[v]] == x_ref[j * xshape[1] + v]);
            }
          }
        }
      }

      // Boundary entities with all vertices marked, found directly
      {
        std::vector<std::int8_t> marked
            = left(mdspan3x_t(x_ref.data(), xshape[1]));
        for (int dim = 0; dim < tdim; ++dim)
        {
          mesh.topology_mutable()->create_connectivity(tdim - 1, dim);
          auto f_to_e = mesh.topology()->connectivity(tdim - 1, dim);
          auto e_to_v = mesh.topology()->connectivity(dim, 0);
          std::vector<std::int32_t> expected;
          for (std::int32_t f : ext_ref)
          {
            for (std::int32_t e : f_to_e->links(f))
            {
              if (std::ranges::all_of(e_to_v->links(e),
                                      [&marked](std::int32_t v)
                                      { return marked[v] != 0; }))
              {
                expected.push_back(e);
              }
            }
          }
          std::ranges::sort(expected);
          auto [unique_end, range_end] = std::ranges::unique(expected);
          expected.erase(unique_end, range_end);
          CHECK(boundary_ref[dim] == expected);
        }
      }

      for (int num_threads : {2, 3, 7, 64})
      {
        INFO("num_threads = " << num_threads);
        CHECK(mesh::impl::compute_vertex_coords(mesh, num_threads).first
              == x_ref);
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
                == mesh::compute_incident_entities(*mesh.topology(), ext_ref,
                                                   tdim - 1, dim, 1));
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
}

TEST_CASE("Threaded cell centroids match serial", "[mesh][threading]")
{
  // Two cell types over random points, with every point on every rank so
  // the coordinate exchange is local. Cell vertices are looked up in a
  // table for few points, and in a hash map for many.
  const int num_points = GENERATE(50, 5000);
  CAPTURE(num_points);
  std::mt19937 engine;
  std::uniform_real_distribution<double> xdist(0, 1);
  std::uniform_int_distribution<std::int64_t> vdist(0, num_points - 1);
  std::vector<double> x(3 * num_points);
  std::ranges::generate(x, [&xdist, &engine]() { return xdist(engine); });
  std::vector<std::int64_t> tets(4 * 37), triangles(3 * 11);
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
  REQUIRE(serial.size() == ref.size());
  // The compiler can fuse multiply-adds differently in the reference loop.
  for (std::size_t i = 0; i < ref.size(); ++i)
  {
    CAPTURE(i);
    CHECK_THAT(serial[i], Catch::Matchers::WithinRel(ref[i], 1e-15));
  }

  for (int num_threads : {2, 3, 7, 64})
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
