// Copyright (C) 2026 Garth N. Wells
//
// This file is part of DOLFINx (https://www.fenicsproject.org)
//
// SPDX-License-Identifier:    LGPL-3.0-or-later
//
// Unit tests for the geometric (space-filling curve) cell partitioner

#include "cube.h"
#include <algorithm>
#include <array>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers.hpp>
#include <catch2/matchers/catch_matchers_exception.hpp>
#include <cmath>
#include <cstdint>
#include <dolfinx/common/MPI.h>
#include <dolfinx/common/local_range.h>
#include <dolfinx/fem/CoordinateElement.h>
#include <dolfinx/graph/kmeans.h>
#include <dolfinx/graph/partition.h>
#include <dolfinx/graph/partitioners.h>
#include <dolfinx/graph/sfc.h>
#include <dolfinx/mesh/Mesh.h>
#include <dolfinx/mesh/cell_types.h>
#include <dolfinx/mesh/utils.h>
#include <numeric>
#include <optional>
#include <random>
#include <span>
#include <stdexcept>
#include <tuple>
#include <vector>

using namespace dolfinx;

TEST_CASE("Geometric cell partitioner", "[geometric_partitioner]")
{
  MPI_Comm comm = MPI_COMM_WORLD;
  constexpr std::int64_t n = 12;
  auto [cells, x] = test::cube(comm, n);
  std::array<std::size_t, 2> xshape = {x.size() / 3, 3};
  fem::CoordinateElement<double> element(mesh::CellType::tetrahedron, 1);

  // Global entity counts for each entity dimension
  auto counts
      = [&cells, &x, xshape, &element, comm](
            const graph::AnyPartitionFunction& part, mesh::GhostMode ghost_mode)
  {
    mesh::Mesh<double> mesh = mesh::create_mesh(
        comm, comm,
        std::vector<std::span<const std::int64_t>>{
            std::span<const std::int64_t>(cells)},
        std::vector<fem::CoordinateElement<double>>{element}, comm, x, xshape,
        graph::Partitioner{.fn = part}, ghost_mode, 2, 1);
    mesh.topology_mutable()->create_entities(1);
    mesh.topology_mutable()->create_entities(2);

    std::array<std::int64_t, 5> c;
    for (int d = 0; d < 4; ++d)
      c[d] = mesh.topology()->index_map(d)->size_global();

    // Largest number of owned cells on any rank
    std::int64_t num_local = mesh.topology()->index_map(3)->size_local();
    MPI_Allreduce(&num_local, c.data() + 4, 1, MPI_INT64_T, MPI_MAX, comm);
    return c;
  };

  std::array<std::int64_t, 5> c0n
      = counts(graph::partition_graph, mesh::GhostMode::none);
  std::array<std::int64_t, 5> c1
      = counts(graph::partition_sfc_hilbert, mesh::GhostMode::none);

  CHECK(c0n[0] == (n + 1) * (n + 1) * (n + 1));
  CHECK(c0n[3] == 6 * n * n * n);
  for (int d = 0; d < 4; ++d)
    CHECK(c1[d] == c0n[d]);

  // Cells are shared out evenly (the partition is by equal count)
  const int size = dolfinx::MPI::size(comm);
  CHECK(c1[4] * size <= 1.1 * c1[3] + size);

#ifdef HAS_PARMETIS
  std::array<std::int64_t, 5> c3
      = counts(graph::parmetis::geom_partitioner, mesh::GhostMode::none);
  for (int d = 0; d < 4; ++d)
    CHECK(c3[d] == c0n[d]);
#endif

  for (mesh::GhostMode gm :
       {mesh::GhostMode::none, mesh::GhostMode::shared_facet})
  {
    std::array<std::int64_t, 5> c0 = counts(graph::partition_graph, gm);

    // Global entity counts do not depend on the partitioner
    CHECK(c0[0] == (n + 1) * (n + 1) * (n + 1));
    CHECK(c0[3] == 6 * n * n * n);

#ifdef HAS_PARMETIS
    std::array<std::int64_t, 5> c2
        = counts(graph::parmetis::geom_partitioner_kway(), gm);
    for (int d = 0; d < 4; ++d)
      CHECK(c2[d] == c0[d]);
#endif
  }
}

TEST_CASE("Ghost cells with a geometric partitioner", "[geometric_partitioner]")
{
  MPI_Comm comm = MPI_COMM_WORLD;
  const int rank = dolfinx::MPI::rank(comm);
  const int size = dolfinx::MPI::size(comm);
  constexpr std::int64_t n = 8;
  fem::CoordinateElement<double> element(mesh::CellType::tetrahedron, 1);

  auto create = [&element, comm](MPI_Comm commt, auto& cells, auto& x,
                                 const graph::AnyPartitionFunction& part,
                                 mesh::GhostMode ghost_mode)
  {
    return mesh::create_mesh(
        comm, commt,
        std::vector<std::span<const std::int64_t>>{
            std::span<const std::int64_t>(cells)},
        std::vector<fem::CoordinateElement<double>>{element}, comm, x,
        {x.size() / 3, 3}, graph::Partitioner{.fn = part}, ghost_mode, 2, 1);
  };

  for (auto partition :
       {&graph::partition_sfc_morton, &graph::partition_sfc_hilbert,
        &graph::partition_kmeans})
  {
    // Cells on all ranks, and on rank 0 only
    for (bool root : {false, true})
    {
      std::vector<std::int64_t> cells;
      std::vector<double> x;
      MPI_Comm commt = comm;
      if (!root)
        std::tie(cells, x) = test::cube(comm, n);
      else if (rank == 0)
        std::tie(cells, x) = test::cube(MPI_COMM_SELF, n);
      if (root)
        commt = rank == 0 ? MPI_COMM_SELF : MPI_COMM_NULL;

      mesh::Mesh<double> mesh0
          = create(commt, cells, x, partition, mesh::GhostMode::none);
      mesh::Mesh<double> mesh1
          = create(commt, cells, x, partition, mesh::GhostMode::shared_facet);
      auto map0 = mesh0.topology()->index_map(3);
      auto map1 = mesh1.topology()->index_map(3);
      CHECK(map0->num_ghosts() == 0);
      CHECK(map1->size_global() == 6 * n * n * n);

      // Ghosting does not change the number of owned cells
      CHECK(map1->size_local() == map0->size_local());
      if (size > 1)
        CHECK(map1->num_ghosts() > 0);

      // The owner of a facet has both cells of an interior facet, so
      // facets with one cell are on the exterior of the cube
      mesh1.topology_mutable()->create_entities(2);
      mesh1.topology_mutable()->create_connectivity(2, 3);
      auto f_to_c = mesh1.topology()->connectivity(2, 3);
      std::int64_t num_exterior = 0;
      for (int f = 0; f < mesh1.topology()->index_map(2)->size_local(); ++f)
        num_exterior += f_to_c->num_links(f) == 1;
      MPI_Allreduce(MPI_IN_PLACE, &num_exterior, 1, MPI_INT64_T, MPI_SUM, comm);
      CHECK(num_exterior == 12 * n * n);
    }
  }

  // Failure on one rank gives an exception on all ranks
  auto [cells, x] = test::cube(comm, n);
  graph::geom_partition_fn short_part
      = [rank](MPI_Comm, int, std::span<const double> x, int gdim,
               std::optional<std::span<const std::int32_t>>)
  { return std::vector<int>(x.size() / gdim - (rank == 0 ? 1 : 0), 0); };
  CHECK_THROWS_AS(create(comm, cells, x, short_part, mesh::GhostMode::none),
                  std::runtime_error);
  CHECK_THROWS_AS(
      create(comm, cells, x, short_part, mesh::GhostMode::shared_facet),
      std::runtime_error);
}

TEST_CASE("SFC point partition", "[partition_sfc]")
{
  MPI_Comm comm = MPI_COMM_WORLD;
  const int size = dolfinx::MPI::size(comm);
  const int rank = dolfinx::MPI::rank(comm);

  // Points on a line, distributed in blocks
  constexpr int num_points = 100;
  std::vector<double> x(num_points);
  for (int i = 0; i < num_points; ++i)
    x[i] = (num_points * rank + i) / static_cast<double>(num_points * size);

  for (auto partition :
       {&graph::partition_sfc_morton, &graph::partition_sfc_hilbert})
  {
    graph::AdjacencyList<std::int32_t> dest = graph::regular_adjacency_list(
        partition(comm, size, x, 1, std::nullopt), 1);
    REQUIRE(dest.num_nodes() == num_points);

    // There is exactly one destination per point (no graph, so no
    // ghosting is possible)
    CHECK(dest.array().size() == std::size_t(num_points));
    std::span<const std::int32_t> part = dest.array();
    CHECK(std::ranges::all_of(part,
                              [size](int p) { return p >= 0 and p < size; }));

    // Partition sizes are (approximately) equal
    std::vector<std::int64_t> count(size, 0), total(size, 0);
    for (int p : part)
      ++count[p];
    MPI_Allreduce(count.data(), total.data(), size, MPI_INT64_T, MPI_SUM, comm);
    const std::int64_t mx = *std::ranges::max_element(total);
    CHECK(mx <= 1.2 * num_points + 1);

    // Points are assigned in space-filling-curve order, which in one
    // dimension is sorted order for both curves
    CHECK(std::ranges::is_sorted(part));

    // Unit weights must take the same path through the weighted sampler
    // without changing the result.
    std::vector<std::int32_t> weights(num_points, 1);
    std::vector<int> weighted_part
        = partition(comm, size, x, 1, std::span<const std::int32_t>(weights));
    CHECK(weighted_part == std::vector<int>(part.begin(), part.end()));

    for (int i = 0; i < num_points; ++i)
      weights[i] = 1 + i % 5;
    weighted_part
        = partition(comm, size, x, 1, std::span<const std::int32_t>(weights));
    CHECK(std::ranges::is_sorted(weighted_part));
    std::vector<std::int64_t> local_weight(size, 0), total_weight(size, 0);
    for (int i = 0; i < num_points; ++i)
      local_weight[weighted_part[i]] += weights[i];
    MPI_Allreduce(local_weight.data(), total_weight.data(), size, MPI_INT64_T,
                  MPI_SUM, comm);
    CHECK(*std::ranges::max_element(total_weight)
          <= 1.2
                     * std::accumulate(total_weight.begin(), total_weight.end(),
                                       std::int64_t(0))
                     / size
                 + 5);

    // A single partition holds everything
    graph::AdjacencyList<std::int32_t> part1 = graph::regular_adjacency_list(
        partition(comm, 1, x, 1, std::nullopt), 1);
    CHECK(std::ranges::all_of(part1.array(), [](int p) { return p == 0; }));
  }
}

TEST_CASE("SFC point partition balance", "[partition_sfc]")
{
  // Points on all ranks cover the whole domain, in no particular order
  // and concentrated close to a corner, with points on rank 0 only in
  // the second case
  MPI_Comm comm = MPI_COMM_WORLD;
  const int rank = dolfinx::MPI::rank(comm);
  constexpr int nparts = 40;

  for (bool all_ranks : {true, false})
  {
    for (int gdim = 1; gdim <= 3; ++gdim)
    {
      const int num_points = all_ranks or rank == 0 ? 20000 : 0;
      std::mt19937 generator(rank);
      std::vector<double> x(num_points * gdim);
      for (double& v : x)
        v = std::pow(generator() / 4294967296.0, 3);
      std::vector<std::int32_t> weights(num_points);
      for (std::int32_t& w : weights)
        w = 1 + generator() % 5;
      const std::vector<std::int32_t> ones(num_points, 1);

      for (auto partition :
           {&graph::partition_sfc_morton, &graph::partition_sfc_hilbert})
      {
        auto check_balance = [&](const std::vector<int>& part,
                                 const std::vector<std::int32_t>& w)
        {
          REQUIRE(part.size() == std::size_t(num_points));
          std::vector<std::int64_t> local(nparts, 0), total(nparts, 0);
          for (int i = 0; i < num_points; ++i)
            local.at(part[i]) += w[i];
          MPI_Allreduce(local.data(), total.data(), nparts, MPI_INT64_T,
                        MPI_SUM, comm);
          const std::int64_t sum
              = std::accumulate(total.begin(), total.end(), std::int64_t(0));
          CHECK(*std::ranges::max_element(total) * nparts <= 1.015 * sum);
        };

        const std::vector<int> part
            = partition(comm, nparts, x, gdim, std::nullopt);
        check_balance(part, ones);
        CHECK(partition(comm, nparts, x, gdim,
                        std::span<const std::int32_t>(ones))
              == part);
        check_balance(partition(comm, nparts, x, gdim,
                                std::span<const std::int32_t>(weights)),
                      weights);
      }
    }
  }
}

TEST_CASE("Geometric partitioning with distributed geometry",
          "[geometric_partitioner]")
{
  MPI_Comm comm = MPI_COMM_WORLD;
  const int rank = dolfinx::MPI::rank(comm);
  const int size = dolfinx::MPI::size(comm);
  const std::int64_t n = std::max<std::int64_t>(8, 2 * size);

  std::vector<std::int64_t> cells;
  MPI_Comm commt = MPI_COMM_NULL;
  if (rank == 0)
  {
    commt = MPI_COMM_SELF;
    cells.resize(2 * n);
    for (std::int64_t i = 0; i < n; ++i)
    {
      cells[2 * i] = i;
      cells[2 * i + 1] = i + 1;
    }
  }

  const auto range = common::local_range(rank, n + 1, size);
  std::vector<double> x(range[1] - range[0]);
  for (std::int64_t i = range[0]; i < range[1]; ++i)
    x[i - range[0]] = static_cast<double>(i) / n;

  fem::CoordinateElement<double> element(mesh::CellType::interval, 1);
  auto check_partitioner = [&](const graph::AnyPartitionFunction& partitioner)
  {
    mesh::Mesh<double> msh = mesh::create_mesh(
        comm, commt, std::span<const std::int64_t>(cells), element, comm, x,
        {x.size(), 1}, graph::Partitioner{.fn = partitioner},
        mesh::GhostMode::none, 2, 1);
    CHECK(msh.topology()->index_map(1)->size_global() == n);
  };

  check_partitioner(graph::partition_sfc_hilbert);
  check_partitioner(graph::partition_kmeans);
#ifdef HAS_PARMETIS
  check_partitioner(graph::parmetis::geom_partitioner);
#endif
}

TEST_CASE("SFC curve properties", "[partition_sfc]")
{
  // One part per point makes a point's part index its curve position,
  // so traversal order can be checked directly. MPI_COMM_SELF lets
  // every rank test the curve over the whole grid.
  constexpr int k = 8;
  std::vector<double> x;
  std::vector<std::array<int, 3>> grid;
  for (int i = 0; i < k; ++i)
  {
    for (int j = 0; j < k; ++j)
    {
      for (int l = 0; l < k; ++l)
      {
        x.insert(x.end(), {double(i), double(j), double(l)});
        grid.push_back({i, j, l});
      }
    }
  }
  const int num_points = grid.size();

  auto curve_order = [&x, num_points](auto partition)
  {
    graph::AdjacencyList<std::int32_t> dest = graph::regular_adjacency_list(
        partition(MPI_COMM_SELF, num_points, x, 3, std::nullopt), 1);
    std::span<const std::int32_t> part = dest.array();

    // The part indices must be a permutation of [0, num_points), i.e.
    // the curve visits every point exactly once
    std::vector<int> sorted(part.begin(), part.end());
    std::ranges::sort(sorted);
    for (int i = 0; i < num_points; ++i)
      REQUIRE(sorted[i] == i);

    std::vector<int> order(num_points);
    for (int i = 0; i < num_points; ++i)
      order[part[i]] = i;
    return order;
  };

  // Largest step in grid units between successive points on the curve
  auto max_step = [&grid](const std::vector<int>& order)
  {
    int step = 0;
    for (std::size_t p = 0; p + 1 < order.size(); ++p)
    {
      std::array<int, 3> a = grid[order[p]], b = grid[order[p + 1]];
      step = std::max(step, std::abs(a[0] - b[0]) + std::abs(a[1] - b[1])
                                + std::abs(a[2] - b[2]));
    }
    return step;
  };

  // Successive points on a Hilbert curve are always neighbours in space.
  // A Morton curve, in contrast, jumps.
  CHECK(max_step(curve_order(&graph::partition_sfc_hilbert)) == 1);
  CHECK(max_step(curve_order(&graph::partition_sfc_morton)) > 1);
}

TEST_CASE("SFC partition balance with a coarse sample", "[partition_sfc]")
{
  // Samples are shared between ranks by number of points. Ranks other
  // than rank 0 have few points with a large weight, and hence a coarse
  // sample, which must be corrected to balance the partitions.
  MPI_Comm comm = MPI_COMM_WORLD;
  const int rank = dolfinx::MPI::rank(comm);
  constexpr int nparts = 10;
  const int num_points = rank == 0 ? 100000 : 4000;
  const std::vector<std::int32_t> weights(num_points, rank == 0 ? 1 : 250);
  std::mt19937 generator(rank);
  std::vector<double> x(3 * num_points);
  for (double& v : x)
    v = generator() / 4294967296.0;

  for (auto partition :
       {&graph::partition_sfc_morton, &graph::partition_sfc_hilbert})
  {
    const std::vector<int> part
        = partition(comm, nparts, x, 3, std::span<const std::int32_t>(weights));
    REQUIRE(part.size() == weights.size());
    std::vector<std::int64_t> local(nparts, 0), total(nparts, 0);
    for (int i = 0; i < num_points; ++i)
      local.at(part[i]) += weights[i];
    MPI_Allreduce(local.data(), total.data(), nparts, MPI_INT64_T, MPI_SUM,
                  comm);
    const std::int64_t sum
        = std::accumulate(total.begin(), total.end(), std::int64_t(0));
    CHECK(*std::ranges::max_element(total) * nparts <= 1.015 * sum);
  }
}

TEST_CASE("Balanced k-means point partition", "[partition_kmeans]")
{
  // Points on all ranks in no particular order, with points on rank 0
  // only in the second case
  MPI_Comm comm = MPI_COMM_WORLD;
  const int rank = dolfinx::MPI::rank(comm);
  constexpr int nparts = 12;

  for (bool all_ranks : {true, false})
  {
    for (int gdim = 1; gdim <= 3; ++gdim)
    {
      const int num_points = all_ranks or rank == 0 ? 20000 : 0;
      std::mt19937 generator(rank);
      std::vector<double> x(num_points * gdim);
      for (double& v : x)
        v = generator() / 4294967296.0;
      std::vector<std::int32_t> weights(num_points);
      for (std::int32_t& w : weights)
        w = 1 + generator() % 5;

      // Largest weight relative to the average, and mean squared distance
      // to the centroid of the partition
      auto quality = [&](const std::vector<int>& part, bool weighted)
      {
        REQUIRE(part.size() == std::size_t(num_points));
        std::vector<double> data(5 * nparts, 0);
        for (int i = 0; i < num_points; ++i)
        {
          REQUIRE(part[i] >= 0);
          REQUIRE(part[i] < nparts);
          double* v = data.data() + 5 * part[i];
          const double w = weighted ? weights[i] : 1;
          v[0] += w;
          for (int d = 0; d < gdim; ++d)
          {
            v[1 + d] += w * x[gdim * i + d];
            v[4] += w * x[gdim * i + d] * x[gdim * i + d];
          }
        }
        MPI_Allreduce(MPI_IN_PLACE, data.data(), data.size(), MPI_DOUBLE,
                      MPI_SUM, comm);
        double total = 0;
        double max = 0;
        double dist2 = 0;
        for (int p = 0; p < nparts; ++p)
        {
          const double* v = data.data() + 5 * p;
          total += v[0];
          max = std::max(max, v[0]);
          dist2 += v[4] - (v[1] * v[1] + v[2] * v[2] + v[3] * v[3]) / v[0];
        }
        return std::pair(max * nparts / total, dist2 / total);
      };

      const std::span<const std::int32_t> w(weights);
      for (bool weighted : {false, true})
      {
        std::optional<std::span<const std::int32_t>> node_weights;
        if (weighted)
          node_weights = w;
        const auto [balance0, dist0] = quality(
            graph::partition_sfc_hilbert(comm, nparts, x, gdim, node_weights),
            weighted);
        const auto [balance1, dist1] = quality(
            graph::partition_kmeans(comm, nparts, x, gdim, node_weights),
            weighted);
        CHECK(balance1 <= 1.021);

        // Partitions are more compact. In 1D, both are intervals.
        if (gdim > 1)
          CHECK(dist1 < 0.97 * dist0);
      }
    }
  }

  // Points that cannot be separated, and more partitions than points
  const std::vector<double> x(30, 1.0);
  CHECK(graph::partition_kmeans(comm, nparts, x, 3).size() == 10);
  CHECK(graph::partition_kmeans(comm, 1, x, 3) == std::vector<int>(10, 0));
}

TEST_CASE("SFC partition of a long domain", "[partition_sfc]")
{
  // Partitions of a grid of 64 x 8 points should be squares of 8 x 8
  // points, and not follow the shape of the domain
  constexpr int k = 8;
  std::vector<double> x;
  for (int i = 0; i < k * k; ++i)
  {
    for (int j = 0; j < k; ++j)
      x.insert(x.end(), {double(i), double(j)});
  }

  for (auto partition :
       {&graph::partition_sfc_morton, &graph::partition_sfc_hilbert})
  {
    const std::vector<int> part
        = partition(MPI_COMM_SELF, k, x, 2, std::nullopt);
    REQUIRE(part.size() == x.size() / 2);

    std::vector<int> block_part(k, -1);
    for (std::size_t p = 0; p < part.size(); ++p)
    {
      int& b = block_part[p / (k * k)];
      if (b < 0)
        b = part[p];
      CHECK(part[p] == b);
    }
    std::ranges::sort(block_part);
    for (int i = 0; i < k; ++i)
      CHECK(block_part[i] == i);
  }
}

TEST_CASE("Geometric cell reordering", "[geometric_partitioner]")
{
  const std::vector<std::int64_t> cells = {0, 1, 2, 1, 3, 2};
  const std::vector<double> x = {0, 0, 1, 0, 0, 1, 1, 1};
  const fem::CoordinateElement<double> element(mesh::CellType::triangle, 1);

  const graph::Reorder reorder = graph::reorder_geom_fn(
      [](std::span<const double> centroids, int gdim)
      {
        REQUIRE(gdim == 2);
        REQUIRE(centroids.size() == 4);
        return std::vector<std::int32_t>{1, 0};
      });
  mesh::Mesh<double> msh = mesh::create_mesh(
      MPI_COMM_SELF, MPI_COMM_SELF, std::span<const std::int64_t>(cells),
      element, MPI_COMM_SELF, x, {4, 2}, graph::Partitioner{},
      mesh::GhostMode::none, 2, 1, reorder);

  CHECK(msh.topology()->original_cell_index[0]
        == std::vector<std::int64_t>{1, 0});
}

TEST_CASE("Default RCM cell reordering", "[geometric_partitioner]")
{
  const std::vector<std::int64_t> cells = {0, 1, 2, 1, 3, 2};
  const std::vector<double> x = {0, 0, 1, 0, 0, 1, 1, 1};
  const fem::CoordinateElement<double> element(mesh::CellType::triangle, 1);

  mesh::Mesh<double> msh_default = mesh::create_mesh(
      MPI_COMM_SELF, MPI_COMM_SELF, std::span<const std::int64_t>(cells),
      element, MPI_COMM_SELF, x, {4, 2}, graph::Partitioner{},
      mesh::GhostMode::none, 2, 1);
  const graph::Reorder reorder
      = graph::reorder_graph_fn([](const graph::AdjacencyList<std::int32_t>& g)
                                { return graph::reorder_rcm(g, 1); });
  mesh::Mesh<double> msh_rcm = mesh::create_mesh(
      MPI_COMM_SELF, MPI_COMM_SELF, std::span<const std::int64_t>(cells),
      element, MPI_COMM_SELF, x, {4, 2}, graph::Partitioner{},
      mesh::GhostMode::none, 2, 1, reorder);

  CHECK(msh_rcm.topology()->original_cell_index
        == msh_default.topology()->original_cell_index);
}

TEST_CASE("SFC cell reordering", "[geometric_partitioner]")
{
  const std::vector<std::int64_t> cells = {1, 3, 2, 0, 1, 2};
  const std::vector<double> x = {0, 0, 1, 0, 0, 1, 1, 1};
  const fem::CoordinateElement<double> element(mesh::CellType::triangle, 1);

  for (auto reorder_sfc :
       {graph::reorder_sfc_morton, graph::reorder_sfc_hilbert})
  {
    const graph::Reorder reorder = graph::reorder_geom_fn(reorder_sfc);
    mesh::Mesh<double> msh = mesh::create_mesh(
        MPI_COMM_SELF, MPI_COMM_SELF, std::span<const std::int64_t>(cells),
        element, MPI_COMM_SELF, x, {4, 2}, graph::Partitioner{},
        mesh::GhostMode::none, 2, 1, reorder);
    CHECK(msh.topology()->original_cell_index[0]
          == std::vector<std::int64_t>{1, 0});
  }
}

TEST_CASE("Empty geometric cell reordering", "[geometric_partitioner]")
{
  const std::vector<std::int64_t> cells = {0, 1, 2, 1, 3, 2};
  const std::vector<double> x = {0, 0, 1, 0, 0, 1, 1, 1};
  const fem::CoordinateElement<double> element(mesh::CellType::triangle, 1);
  const graph::Reorder reorder = graph::reorder_geom_fn{};

  // The exception from the reordering function reaches the caller with
  // its own type, not flattened into the std::runtime_error that
  // mpi_check throws on ranks that did not themselves fail.
  REQUIRE_THROWS_MATCHES(
      mesh::create_mesh(MPI_COMM_SELF, MPI_COMM_SELF,
                        std::span<const std::int64_t>(cells), element,
                        MPI_COMM_SELF, x, {4, 2}, graph::Partitioner{},
                        mesh::GhostMode::none, 2, 1, reorder),
      std::invalid_argument,
      Catch::Matchers::Message("Geometric cell reordering function is empty."));
}

TEST_CASE("SFC point reordering", "[partition_sfc]")
{
  const std::vector<double> x = {3, 1, 2, 0};
  for (auto reorder : {graph::reorder_sfc_morton, graph::reorder_sfc_hilbert})
  {
    const std::vector<std::int32_t> map = reorder(x, 1);
    std::vector<double> x_ordered(x.size());
    for (std::size_t i = 0; i < x.size(); ++i)
      x_ordered[map[i]] = x[i];
    CHECK(std::ranges::is_sorted(x_ordered));
  }
}
