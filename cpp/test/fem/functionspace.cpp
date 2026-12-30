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
#include <dolfinx/mesh/Mesh.h>
#include <dolfinx/mesh/Topology.h>
#include <dolfinx/mesh/cell_types.h>
#include <dolfinx/mesh/generation.h>
#include <dolfinx/mesh/types.h>
#include <memory>
#include <mpi.h>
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

  auto [map0, bs0, dofmaps0]
      = fem::build_dofmap_data(MPI_COMM_WORLD, *topology, layouts, nullptr, 1);
  for (int num_threads : {2, 3, 64})
  {
    auto [map, bs, dofmaps] = fem::build_dofmap_data(
        MPI_COMM_WORLD, *topology, layouts, nullptr, num_threads);
    CHECK(bs == bs0);
    CHECK(map.size_local() == map0.size_local());
    CHECK(std::ranges::equal(map.ghosts(), map0.ghosts()));
    CHECK(dofmaps == dofmaps0);
  }

  CHECK_THROWS_AS(
      fem::build_dofmap_data(MPI_COMM_WORLD, *topology, layouts, nullptr, 0),
      std::invalid_argument);
}
