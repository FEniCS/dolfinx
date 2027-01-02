// Copyright (C) 2024 Paul T. Kühner
//
// This file is part of DOLFINX (https://www.fenicsproject.org)
//
// SPDX-License-Identifier:    LGPL-3.0-or-later

#include <catch2/catch_test_macros.hpp>

#include <basix/e-lagrange.h>
#include <basix/finite-element.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <dolfinx/fem/CoordinateElement.h>
#include <dolfinx/fem/DofMap.h>
#include <dolfinx/fem/ElementDofLayout.h>
#include <dolfinx/fem/FiniteElement.h>
#include <dolfinx/fem/FunctionSpace.h>
#include <dolfinx/fem/dofmapbuilder.h>
#include <dolfinx/fem/functionspace_factory.h>
#include <dolfinx/graph/AdjacencyList.h>
#include <dolfinx/graph/partition.h>
#include <dolfinx/mesh/Mesh.h>
#include <dolfinx/mesh/Topology.h>
#include <dolfinx/mesh/cell_types.h>
#include <dolfinx/mesh/generation.h>
#include <dolfinx/mesh/types.h>
#include <dolfinx/mesh/utils.h>
#include <memory>
#include <mpi.h>
#include <numeric>
#include <set>
#include <span>
#include <stdexcept>
#include <vector>

using namespace dolfinx;

namespace
{
// Mixed (vector P2, P1) element on a triangle. Dofs 0-11 are the
// (blocked) P2 dofs and 12-14 the P1 dofs.
std::shared_ptr<const fem::FiniteElement<double>> create_mixed_element()
{
  const basix::FiniteElement<double> P2
      = basix::element::create_lagrange<double>(
          basix::cell::type::triangle, 2,
          basix::element::lagrange_variant::gll_warped, false);
  const basix::FiniteElement<double> P1
      = basix::element::create_lagrange<double>(
          basix::cell::type::triangle, 1,
          basix::element::lagrange_variant::gll_warped, false);
  return std::make_shared<const fem::FiniteElement<double>>(
      std::vector<fem::BasixElementData<double>>{
          {P2, std::vector<std::size_t>{2}}, {P1}},
      2);
}

// Reordering function that keeps the order and copies the dof graph to
// `graph`
auto copy_graph(graph::AdjacencyList<std::int32_t>& graph)
{
  return [&graph](const graph::AdjacencyList<std::int32_t>& g)
  {
    graph = g;
    std::vector<int> map(g.num_nodes());
    std::iota(map.begin(), map.end(), 0);
    return map;
  };
}

// Check that the dof graph connects the owned dofs that share a cell
void check_dof_graph(const mesh::Topology& topology,
                     const std::vector<fem::ElementDofLayout>& layouts)
{
  // The order is kept, so the graph uses the returned dof indices
  graph::AdjacencyList<std::int32_t> graph(0);
  auto [map, bs, dofmaps] = fem::build_dofmap_data(
      topology.comm(), topology, layouts, copy_graph(graph), 1);

  const std::int32_t num_owned = map.size_local();
  std::vector<std::set<std::int32_t>> links(num_owned);
  REQUIRE(dofmaps.size() == layouts.size());
  for (std::size_t k = 0; k < layouts.size(); ++k)
  {
    const std::size_t width = layouts[k].num_dofs();
    for (std::size_t c = 0; c < dofmaps[k].size(); c += width)
    {
      std::span<const std::int32_t> dofs(dofmaps[k].data() + c, width);
      for (std::int32_t i : dofs)
        for (std::int32_t j : dofs)
          if (i != j and i < num_owned and j < num_owned)
            links[i].insert(j);
    }
  }

  CHECK(graph == graph::AdjacencyList<std::int32_t>(links));
}
} // namespace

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

TEST_CASE("Collapsed dofmap is not a view", "[functionspace]")
{
  auto mesh
      = std::make_shared<mesh::Mesh<double>>(mesh::create_rectangle<double>(
          MPI_COMM_SELF, {{{0, 0}, {1, 1}}}, {2, 2}, mesh::CellType::triangle));
  const fem::FunctionSpace<double> W
      = fem::create_functionspace<double>(mesh, create_mixed_element());

  // The dofmap is rebuilt when collapsing the vector sub-space, and
  // extracted when collapsing the scalar one
  for (int i : {0, 1})
  {
    const fem::FunctionSpace<double> V = W.sub({i});
    CHECK(V.dofmap()->element_dof_layout().is_view());

    const fem::FunctionSpace<double> Vc = V.collapse().first;
    CHECK(Vc.dofmap()->bs() == (i == 0 ? 2 : 1));
    CHECK(!Vc.dofmap()->element_dof_layout().is_view());
  }
}

TEST_CASE("Dofmap creation requires topology data", "[functionspace]")
{
  mesh::Mesh<double> mesh = mesh::create_rectangle<double>(
      MPI_COMM_SELF, {{{0, 0}, {1, 1}}}, {2, 2}, mesh::CellType::triangle);
  const fem::FiniteElement<double> e(
      basix::element::create_lagrange<double>(
          basix::cell::type::triangle, 3,
          basix::element::lagrange_variant::gll_warped, false),
      2);
  REQUIRE(e.needs_dof_permutations());
  const fem::ElementDofLayout layout = fem::create_element_dof_layout(e);
  auto create = [&mesh, &e, &layout]()
  {
    return fem::create_dofmap(mesh.comm(), layout, *mesh.topology(),
                              e.dof_permutation_fn(true, true), nullptr, 1);
  };

  // Edges, then cell permutations, are missing
  CHECK_THROWS_AS(create(), std::runtime_error);
  fem::create_dof_entities(*mesh.topology(), layout, 1);
  CHECK_THROWS_AS(create(), std::runtime_error);
  mesh.topology()->create_cell_permutations();
  CHECK(create().map().extent(1) == 10);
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

  graph::AdjacencyList<std::int32_t> graph(0);
  auto [map0, bs0, dofmaps0] = fem::build_dofmap_data(
      MPI_COMM_WORLD, *topology, layouts, copy_graph(graph), 1);
  const graph::AdjacencyList<std::int32_t> graph0 = graph;
  for (int num_threads : {2, 3, 64})
  {
    auto [map, bs, dofmaps] = fem::build_dofmap_data(
        MPI_COMM_WORLD, *topology, layouts, copy_graph(graph), num_threads);
    CHECK(bs == bs0);
    CHECK(map.size_local() == map0.size_local());
    CHECK(std::ranges::equal(map.ghosts(), map0.ghosts()));
    CHECK(dofmaps == dofmaps0);
    CHECK(graph == graph0);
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
  mesh.topology()->create_entities(1);
  check_dof_graph(*mesh.topology(), {fem::CoordinateElement<double>(
                                         mesh::CellType::tetrahedron, 2)
                                         .create_dof_layout()});
}

TEST_CASE("Dof graph for a mesh with two cell types", "[functionspace]")
{
  // Two triangles on [0, 1]^2 and a quadrilateral on [1, 2]x[0, 1]
  const std::vector<std::int64_t> triangles{0, 1, 2, 1, 2, 3};
  const std::vector<std::int64_t> quads{1, 4, 3, 5};
  const std::vector<double> x{0, 0, 1, 0, 0, 1, 1, 1, 2, 0, 2, 1};
  const std::vector<fem::CoordinateElement<double>> elements{
      fem::CoordinateElement<double>(mesh::CellType::triangle, 1),
      fem::CoordinateElement<double>(mesh::CellType::quadrilateral, 1)};
  mesh::Mesh<double> mesh = mesh::create_mesh(
      MPI_COMM_SELF, MPI_COMM_SELF, {triangles, quads}, elements, MPI_COMM_SELF,
      x, {x.size() / 2, 2},
      graph::Partitioner{.fn = graph::partition_fn(nullptr)},
      mesh::GhostMode::none, 2, 1);
  mesh.topology_mutable()->create_entities(1);
  check_dof_graph(
      *mesh.topology(),
      {fem::CoordinateElement<double>(mesh::CellType::triangle, 2)
           .create_dof_layout(),
       fem::CoordinateElement<double>(mesh::CellType::quadrilateral, 2)
           .create_dof_layout()});
}

TEST_CASE("Nested component of an element dof layout", "[functionspace]")
{
  const std::shared_ptr<const fem::FiniteElement<double>> mixed
      = create_mixed_element();
  const fem::ElementDofLayout layout = fem::create_element_dof_layout(*mixed);

  // Components of the vector P2 sub-element
  CHECK(layout.sub_view(std::vector{0, 0}) == std::vector{0, 2, 4, 6, 8, 10});
  CHECK(layout.sub_view(std::vector{0, 1}) == std::vector{1, 3, 5, 7, 9, 11});
  for (int i : {0, 1})
  {
    const fem::ElementDofLayout& sub = layout.sub_layout(std::vector{0, i});
    CHECK(sub.num_dofs() == 6);
    CHECK(sub.block_size() == 1);
    CHECK(sub == layout.sub_layout(std::vector{0}).sub_layout(std::vector{i}));
  }

  // P1 has no sub-elements
  CHECK_THROWS_AS(layout.sub_view(std::vector{1, 0}), std::out_of_range);
  CHECK_THROWS_AS(layout.sub_layout(std::vector{1, 0}), std::out_of_range);

  // Three levels: (P1, (vector P2, P1))
  const fem::FiniteElement<double> nested(
      std::vector{mixed->sub_elements()[1], mixed});
  const fem::ElementDofLayout layout1 = fem::create_element_dof_layout(nested);
  CHECK(layout1.sub_view(std::vector{1, 1}) == std::vector{15, 16, 17});
  CHECK(layout1.sub_view(std::vector{1, 0, 1})
        == std::vector{4, 6, 8, 10, 12, 14});
  CHECK(layout1.sub_layout(std::vector{1, 0, 1}).num_dofs() == 6);
}

TEST_CASE("Nested component of a function space", "[functionspace]")
{
  auto mesh
      = std::make_shared<mesh::Mesh<double>>(mesh::create_rectangle<double>(
          MPI_COMM_SELF, {{{0, 0}, {1, 1}}}, {2, 2}, mesh::CellType::triangle));
  const fem::FunctionSpace<double> W
      = fem::create_functionspace<double>(mesh, create_mixed_element());

  for (int i : {0, 1})
  {
    // Extract in one step and one level at a time
    const fem::FunctionSpace<double> V0 = W.sub({0, i});
    const fem::FunctionSpace<double> V1 = W.sub({0}).sub({i});
    CHECK(V0.component() == V1.component());
    CHECK(*V0.dofmap() == *V1.dofmap());
    CHECK(V0.dofmap()->element_dof_layout()
          == V1.dofmap()->element_dof_layout());
    CHECK(*V0.collapse().first.dofmap() == *V1.collapse().first.dofmap());
  }
}
