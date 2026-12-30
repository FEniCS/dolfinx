// Copyright (C) 2024 Paul T. Kühner
//
// This file is part of DOLFINX (https://www.fenicsproject.org)
//
// SPDX-License-Identifier:    LGPL-3.0-or-later

#include <catch2/catch_test_macros.hpp>

#include <basix/finite-element.h>

#include <algorithm>
#include <cstdint>
#include <dolfinx/fem/CoordinateElement.h>
#include <dolfinx/fem/ElementDofLayout.h>
#include <dolfinx/fem/FunctionSpace.h>
#include <dolfinx/fem/dofmapbuilder.h>
#include <dolfinx/fem/functionspace_factory.h>
#include <dolfinx/graph/AdjacencyList.h>
#include <dolfinx/graph/ordering.h>
#include <dolfinx/mesh/Mesh.h>
#include <dolfinx/mesh/Topology.h>
#include <dolfinx/mesh/cell_types.h>
#include <dolfinx/mesh/generation.h>
#include <dolfinx/mesh/types.h>
#include <functional>
#include <memory>
#include <mpi.h>
#include <numeric>
#include <set>
#include <span>
#include <stdexcept>
#include <vector>

using namespace dolfinx;

TEST_CASE("Create Function Space (mismatch of elements)", "[functionspace]")
{
  auto mesh = std::make_shared<mesh::Mesh<double>>(
      dolfinx::mesh::create_rectangle<double>(
          MPI_COMM_SELF, {{{0, 0}, {1, 1}}}, {1, 1}, mesh::CellType::triangle));

  auto element = basix::create_element<double>(
      basix::element::family::P, basix::cell::type::interval, 1,
      basix::element::lagrange_variant::unset,
      basix::element::dpc_variant::unset, false);

  CHECK_THROWS(fem::create_functionspace<double>(
      mesh, std::make_shared<fem::FiniteElement<double>>(
                element, mesh->geometry().dim())));
}

TEST_CASE("Threaded dofmap data matches serial", "[functionspace]")
{
  mesh::Mesh<double> mesh = mesh::create_box<double>(
      MPI_COMM_WORLD, {{{0, 0, 0}, {1, 1, 1}}}, {20, 20, 20},
      mesh::CellType::tetrahedron, {}, mesh::GhostMode::shared_facet);
  std::shared_ptr<mesh::Topology> topology = mesh.topology();
  topology->create_entities(1);

  // P2 places dofs on vertices and edges
  const std::vector<fem::ElementDofLayout> layouts{
      fem::CoordinateElement<double>(mesh::CellType::tetrahedron, 2)
          .create_dof_layout()};

  using graph_t = graph::AdjacencyList<std::int32_t>;
  std::vector<std::int32_t> edges, offsets;
  const std::function<std::vector<int>(const graph_t&)> rcm
      = [&edges, &offsets](const graph_t& g)
  {
    edges = g.array();
    offsets = g.offsets();
    return graph::reorder_rcm(g, 1);
  };

  for (const auto& reorder_fn : {decltype(rcm)(nullptr), rcm})
  {
    auto [map0, bs0, dofmaps0] = fem::build_dofmap_data(
        MPI_COMM_WORLD, *topology, layouts, reorder_fn, 1);
    const std::vector<std::int32_t> edges0(edges), offsets0(offsets);
    for (int num_threads : {2, 3, 64})
    {
      auto [map, bs, dofmaps] = fem::build_dofmap_data(
          MPI_COMM_WORLD, *topology, layouts, reorder_fn, num_threads);
      CHECK(bs == bs0);
      CHECK(map.size_local() == map0.size_local());
      CHECK(std::ranges::equal(map.ghosts(), map0.ghosts()));
      CHECK(dofmaps == dofmaps0);
      CHECK(edges == edges0);
      CHECK(offsets == offsets0);
    }
  }

  CHECK_THROWS_AS(
      fem::build_dofmap_data(MPI_COMM_WORLD, *topology, layouts, nullptr, 0),
      std::invalid_argument);
}

TEST_CASE("Dof graph connects dofs that share a cell", "[functionspace]")
{
  mesh::Mesh<double> mesh = mesh::create_box<double>(
      MPI_COMM_WORLD, {{{0, 0, 0}, {1, 1, 1}}}, {4, 4, 4},
      mesh::CellType::tetrahedron, {}, mesh::GhostMode::shared_facet);
  std::shared_ptr<mesh::Topology> topology = mesh.topology();
  topology->create_entities(1);
  const std::vector<fem::ElementDofLayout> layouts{
      fem::CoordinateElement<double>(mesh::CellType::tetrahedron, 2)
          .create_dof_layout()};

  // Keep the order, so that the graph uses the returned dof indices
  std::vector<std::vector<std::int32_t>> graph;
  auto identity = [&graph](const graph::AdjacencyList<std::int32_t>& g)
  {
    for (std::int32_t i = 0; i < g.num_nodes(); ++i)
      graph.emplace_back(g.links(i).begin(), g.links(i).end());
    std::vector<int> map(g.num_nodes());
    std::iota(map.begin(), map.end(), 0);
    return map;
  };
  auto [map, bs, dofmaps]
      = fem::build_dofmap_data(MPI_COMM_WORLD, *topology, layouts, identity, 2);

  const std::int32_t num_owned = map.size_local();
  const std::size_t width = layouts.front().num_dofs();
  std::vector<std::set<std::int32_t>> links(num_owned);
  for (std::size_t c = 0; c < dofmaps.front().size(); c += width)
  {
    std::span<const std::int32_t> dofs(dofmaps.front().data() + c, width);
    for (std::int32_t i : dofs)
      for (std::int32_t j : dofs)
        if (i != j and i < num_owned and j < num_owned)
          links[i].insert(j);
  }

  REQUIRE(graph.size() == links.size());
  for (std::size_t i = 0; i < links.size(); ++i)
    CHECK(std::ranges::equal(graph[i], links[i]));
}
