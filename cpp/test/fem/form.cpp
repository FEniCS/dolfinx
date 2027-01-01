// Copyright (C) 2025-2026 Garth N. Wells and Jørgen S. Dokken
//
// This file is part of DOLFINX (https://www.fenicsproject.org)
//
// SPDX-License-Identifier:    LGPL-3.0-or-later

#include "expr.h"
#include <algorithm>
#include <array>
#include <basix/finite-element.h>
#include <basix/mdspan.h>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <cstddef>
#include <cstdint>
#include <dolfinx/fem/Expression.h>
#include <dolfinx/fem/FiniteElement.h>
#include <dolfinx/fem/Form.h>
#include <dolfinx/fem/Function.h>
#include <dolfinx/fem/FunctionSpace.h>
#include <dolfinx/fem/assembler.h>
#include <dolfinx/fem/expression_evaluate.h>
#include <dolfinx/fem/expression_factory.h>
#include <dolfinx/fem/form_factory.h>
#include <dolfinx/fem/functionspace_factory.h>
#include <dolfinx/fem/pack.h>
#include <dolfinx/graph/partition.h>
#include <dolfinx/mesh/Mesh.h>
#include <dolfinx/mesh/cell_types.h>
#include <dolfinx/mesh/generation.h>
#include <dolfinx/mesh/types.h>
#include <dolfinx/mesh/utils.h>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <ranges>
#include <span>
#include <stdexcept>
#include <tuple>
#include <ufcx.h>
#include <vector>

using namespace dolfinx;

TEST_CASE("Form with a null coefficient or constant", "[form_coefficient]")
{
  std::array<std::uint64_t, 1> hashes{0};

  ufcx_form form_w{};
  form_w.num_coefficients = 1;
  form_w.finite_element_hashes = hashes.data();
  CHECK_THROWS_AS(fem::create_form_factory<double>({std::cref(form_w)}, {},
                                                   {nullptr}, {}, {}, {}),
                  std::invalid_argument);

  ufcx_form form_c{};
  form_c.num_constants = 1;
  form_c.finite_element_hashes = hashes.data();
  CHECK_THROWS_AS(fem::create_form_factory<double>({std::cref(form_c)}, {}, {},
                                                   {nullptr}, {}, {}),
                  std::invalid_argument);
}

namespace
{
void test_form_cmap_compat(const auto& V)
{
  fem::create_form<double>(*form_expr_L1, {V}, {}, {}, {}, {});
  CHECK_THROWS_AS(fem::create_form<double>(*form_expr_L2, {V}, {}, {}, {}, {}),
                  std::invalid_argument);
}

void test_expression_cmap_compat(const auto& V)
{
  auto u = std::make_shared<fem::Function<double>>(V);
  auto mesh = u->function_space()->mesh();

  std::vector<std::int32_t> cells(1);

  // Create Expression that expects P1 geometry
  dolfinx::fem::Expression<double> expr1
      = dolfinx::fem::create_expression<double>(*expression_expr_Q6_P1,
                                                {{"u1", u}}, {}, {});
  auto [Xc, Xshape] = expr1.X();
  std::vector<double> grad_e(3 * Xshape[0] * cells.size());
  fem::tabulate_expression(std::span(grad_e), expr1, *mesh,
                           md::mdspan(cells.data(), cells.size()));

  // Create Expression that expects P2 geometry. Should throw because
  // mesh is P1.
  dolfinx::fem::Expression<double> expr2
      = dolfinx::fem::create_expression<double>(*expression_expr_Q6_P2,
                                                {{"u2", u}}, {}, {});
  CHECK_THROWS(fem::tabulate_expression(
      std::span(grad_e), expr2, *mesh, md::mdspan(cells.data(), cells.size())));
}
} // namespace

TEST_CASE("Create Expression/Form (mismatch of mesh geometry)",
          "[geometry_compat]")
{
  auto mesh = std::make_shared<mesh::Mesh<double>>(mesh::create_box<double>(
      MPI_COMM_WORLD, {{{0.0, 0.0, 0.0}, {0.96, 4.5, 2.0}}}, {2, 4, 5},
      mesh::CellType::hexahedron, graph::partition_graph));
  auto element = basix::create_element<double>(
      basix::element::family::P, basix::cell::type::hexahedron, 1,
      basix::element::lagrange_variant::unset,
      basix::element::dpc_variant::unset, false);

  auto V = std::make_shared<fem::FunctionSpace<double>>(
      fem::create_functionspace<double>(
          mesh,
          std::make_shared<fem::FiniteElement<double>>(
              element, mesh->geometry().dim(), std::vector<std::size_t>{3})));

  test_form_cmap_compat(V);
  test_expression_cmap_compat(V);
}

TEST_CASE("Form with data on a mesh of the wrong dimension",
          "[form_entity_domain]")
{
  // `Form` maps an integration entity to a *cell* of the argument's
  // mesh, so a ridge integral cannot take data on a facet submesh. FFCx
  // rejects the combination when compiling a kernel, so this is reached
  // only by building a Form directly, as here.
  auto mesh = std::make_shared<mesh::Mesh<double>>(mesh::create_box<double>(
      MPI_COMM_WORLD, {{{0.0, 0.0, 0.0}, {1.0, 1.0, 1.0}}}, {2, 2, 2},
      mesh::CellType::tetrahedron, graph::partition_graph));
  const int tdim = mesh->topology()->dim();
  mesh->topology_mutable()->create_entities(tdim - 1);
  mesh->topology_mutable()->create_entities(tdim - 2);
  mesh->topology_mutable()->create_connectivity(tdim, tdim - 2);

  // A submesh of the facets, i.e. one dimension too high for a ridge
  auto facets = mesh::locate_entities(
      *mesh, tdim - 1,
      [](auto x) { return std::vector<std::int8_t>(x.extent(1), 1); }, 0);
  auto [submesh, e_map, v_map, g_map]
      = mesh::create_submesh(*mesh, tdim - 1, facets);
  auto smesh = std::make_shared<mesh::Mesh<double>>(std::move(submesh));

  auto element = basix::create_element<double>(
      basix::element::family::P, basix::cell::type::triangle, 1,
      basix::element::lagrange_variant::unset,
      basix::element::dpc_variant::unset, false);
  auto V = std::make_shared<fem::FunctionSpace<double>>(
      fem::create_functionspace<double>(
          smesh,
          std::make_shared<fem::FiniteElement<double>>(
              element, mesh->geometry().dim(), std::vector<std::size_t>{})));

  auto kernel = [](double*, const double*, const double*, const double*,
                   const int*, const std::uint8_t*, void*) {};
  std::map integrals{
      std::pair{std::tuple{fem::IntegralType::ridge, -1, 0},
                fem::integral_data<double>(kernel, std::vector<std::int32_t>{},
                                           std::vector<int>{})}};

  auto build_form = [&V, &integrals, &mesh, &e_map]()
  {
    return fem::Form<double, double>({V}, integrals, mesh, {}, {}, false,
                                     {std::cref(e_map)});
  };

  CHECK_THROWS_WITH(build_form(), Catch::Matchers::ContainsSubstring(
                                      "Cannot map entities of dimension"));
}

TEST_CASE("Expression with data on a mesh of the wrong dimension",
          "[expression_entity_domain]")
{
  // As for `Form`, an Expression maps an evaluation entity to a *cell*
  // of the mesh of a coefficient or argument, so an Expression on
  // ridges cannot take data on a facet submesh. FFCx rejects the
  // combination when compiling a kernel, so this is reached only by
  // building an Expression directly, as here.
  auto mesh = std::make_shared<mesh::Mesh<double>>(mesh::create_box<double>(
      MPI_COMM_WORLD, {{{0.0, 0.0, 0.0}, {1.0, 1.0, 1.0}}}, {2, 2, 2},
      mesh::CellType::tetrahedron, graph::partition_graph));
  const int tdim = mesh->topology()->dim();
  mesh->topology_mutable()->create_entities(tdim - 1);
  mesh->topology_mutable()->create_entities(tdim - 2);
  mesh->topology_mutable()->create_connectivity(tdim, tdim - 2);

  // A submesh of the facets, i.e. one dimension too high for a ridge
  std::vector<std::int32_t> facets = mesh::locate_entities(
      *mesh, tdim - 1,
      [](auto x) { return std::vector<std::int8_t>(x.extent(1), 1); }, 0);
  auto [submesh, e_map, v_map, g_map]
      = mesh::create_submesh(*mesh, tdim - 1, facets);
  auto smesh = std::make_shared<mesh::Mesh<double>>(std::move(submesh));

  auto element = basix::create_element<double>(
      basix::element::family::P, basix::cell::type::triangle, 1,
      basix::element::lagrange_variant::unset,
      basix::element::dpc_variant::unset, false);
  auto V = std::make_shared<fem::FunctionSpace<double>>(
      fem::create_functionspace<double>(
          smesh,
          std::make_shared<fem::FiniteElement<double>>(
              element, mesh->geometry().dim(), std::vector<std::size_t>{})));

  // Evaluate at the midpoint of the first ridge of cell 0
  std::vector<double> X = {0.5};
  std::vector<std::int32_t> ridges = {0, 0};
  md::mdspan<const std::int32_t,
             md::extents<std::size_t, md::dynamic_extent, 2>>
      entities(ridges.data(), 1, 2);

  auto kernel = [](double*, const double*, const double*, const double*,
                   const int*, const std::uint8_t*, void*) {};
  const std::uint64_t hash = mesh->geometry().cmaps().front().hash();

  SECTION("coefficient")
  {
    auto u = std::make_shared<fem::Function<double>>(V);
    fem::Expression<double> e({u}, {}, X, {1, 1}, kernel, {},
                              {std::cref(e_map)}, hash);
    std::vector<double> values(entities.extent(0));
    CHECK_THROWS_WITH(
        fem::tabulate_expression(std::span(values), e, *mesh, entities),
        Catch::Matchers::ContainsSubstring("Cannot map entities of dimension"));
  }

  SECTION("argument")
  {
    fem::Expression<double> e({}, {}, X, {1, 1}, kernel, {}, {std::cref(e_map)},
                              hash, V);
    std::vector<double> values(entities.extent(0)
                               * V->dofmap()->element_dof_layout().num_dofs());
    CHECK_THROWS_WITH(
        fem::tabulate_expression(std::span(values), e, *mesh, entities),
        Catch::Matchers::ContainsSubstring("Cannot map entities of dimension"));
  }
}

TEST_CASE("Form with several default kernels of one integral type",
          "[form_default_kernels]")
{
  auto mesh = std::make_shared<mesh::Mesh<double>>(mesh::create_box<double>(
      MPI_COMM_WORLD, {{{0.0, 0.0, 0.0}, {1.0, 1.0, 1.0}}}, {3, 2, 2},
      mesh::CellType::hexahedron, graph::partition_graph,
      mesh::GhostMode::shared_facet));
  const int tdim = mesh->topology()->dim();
  for (int d = 0; d < tdim; ++d)
  {
    mesh->topology_mutable()->create_entities(d);
    mesh->topology_mutable()->create_connectivity(d, tdim);
    mesh->topology_mutable()->create_connectivity(tdim, d);
    mesh->topology_mutable()->create_entity_permutations(d);
  }

  // Copy the form, with each kernel twice and the id -1 for both
  const ufcx_form& form = *form_expr_M_entities;
  constexpr int num_types = ufcx_integral_type::ridge + 1;
  std::vector<ufcx_integral*> kernels;
  std::vector<int> ids;
  std::array<int, num_types + 1> offsets{0};
  for (int t = 0; t < num_types; ++t)
  {
    for (int j = form.form_integral_offsets[t];
         j < form.form_integral_offsets[t + 1]; ++j)
    {
      kernels.insert(kernels.end(), 2, form.form_integrals[j]);
      ids.insert(ids.end(), 2, form.form_integral_ids[j]);
    }
    offsets[t + 1] = kernels.size();
  }
  ufcx_form form2 = form;
  form2.form_integrals = kernels.data();
  form2.form_integral_ids = ids.data();
  form2.form_integral_offsets = offsets.data();

  fem::Form<double> M
      = fem::create_form<double, double>(form, {}, {}, {}, {}, {}, mesh);
  fem::Form<double> M2
      = fem::create_form<double, double>(form2, {}, {}, {}, {}, {}, mesh);

  // Each default kernel integrates over every entity once
  for (fem::IntegralType type :
       {fem::IntegralType::exterior_facet, fem::IntegralType::interior_facet,
        fem::IntegralType::ridge, fem::IntegralType::vertex})
  {
    REQUIRE(M.num_integrals(type, 0) == 1);
    REQUIRE(M2.num_integrals(type, 0) == 2);
    for (int i = 0; i < 2; ++i)
      CHECK(std::ranges::equal(M2.domain(type, i, 0), M.domain(type, 0, 0)));
  }

  const double m = fem::assemble_scalar(M);
  CHECK_THAT(fem::assemble_scalar(M2),
             Catch::Matchers::WithinRel(
                 2 * m, 10 * std::numeric_limits<double>::epsilon()));
}

TEST_CASE("Pack form coefficients for selected entities", "[form_coefficient]")
{
  auto mesh = std::make_shared<mesh::Mesh<double>>(mesh::create_box<double>(
      MPI_COMM_SELF, {{{0.0, 0.0, 0.0}, {1.0, 1.0, 1.0}}}, {2, 2, 2},
      mesh::CellType::tetrahedron, graph::partition_graph));
  const int tdim = mesh->topology()->dim();
  mesh->topology_mutable()->create_entities(tdim - 1);
  mesh->topology_mutable()->create_connectivity(tdim - 1, tdim);
  mesh->topology_mutable()->create_connectivity(tdim, tdim - 1);

  auto element = basix::create_element<double>(
      basix::element::family::P, basix::cell::type::tetrahedron, 1,
      basix::element::lagrange_variant::unset,
      basix::element::dpc_variant::unset, false);
  auto V = std::make_shared<fem::FunctionSpace<double>>(
      fem::create_functionspace<double>(
          mesh, std::make_shared<fem::FiniteElement<double>>(
                    element, mesh->geometry().dim(), std::nullopt, false)));
  auto f = std::make_shared<fem::Function<double>>(V);
  std::ranges::copy(std::views::iota(1, int(f->x()->array().size()) + 1),
                    f->x()->array().begin());

  // Form with the coefficient in each type of integral
  auto kernel = [](double*, const double*, const double*, const double*,
                   const int*, const std::uint8_t*, void*) {};
  std::map<std::tuple<fem::IntegralType, int, int>, fem::integral_data<double>>
      integrals;
  std::vector<std::int32_t> cells(
      mesh->topology()->index_map(tdim)->size_local());
  std::iota(cells.begin(), cells.end(), 0);
  integrals.insert(
      {{fem::IntegralType::cell, 0, 0}, {kernel, cells, std::vector<int>{0}}});
  integrals.insert({{fem::IntegralType::exterior_facet, 0, 0},
                    {kernel, std::vector<std::int32_t>{3, 0, 7, 1, 1, 2},
                     std::vector<int>{0}}});
  integrals.insert(
      {{fem::IntegralType::interior_facet, 0, 0},
       {kernel, std::vector<std::int32_t>{0, 0, 1, 1, 4, 2, 5, 3, 2, 0, 6, 1},
        std::vector<int>{0}}});
  fem::Form<double> M({}, integrals, mesh, {f}, {}, false, {});

  auto all = fem::allocate_coefficient_storage(M);
  fem::pack_coefficients(M, all);
  for (auto& [key, data] : all)
  {
    auto& [c, cstride] = data;
    auto [type, idx] = key;
    REQUIRE(cstride == 4);
    const std::size_t row
        = c.size() / (M.domain(type, idx, 0).size() / fem::entity_width(type));

    // There is a row for each selected entity
    const std::vector<std::int32_t> active = {0, 2};
    std::vector<double> some(active.size() * row);
    fem::impl::pack_coefficients(M, type, idx, active, std::span(some));
    for (std::size_t i = 0; i < active.size(); ++i)
    {
      CHECK(std::ranges::equal(std::span(some).subspan(i * row, row),
                               std::span(c).subspan(active[i] * row, row)));
    }
  }

  // Zeros are packed for a cell that is not in the coefficient mesh
  const std::vector<std::int32_t> absent = {0, -1};
  std::vector<double> c(8, -1);
  fem::impl::pack_coefficient_entity(
      std::span(c), 4, *f, {}, md::mdspan(absent.data(), absent.size()),
      std::views::iota(std::int32_t(0), std::int32_t(2)), 0);
  CHECK(std::ranges::all_of(std::span(c).first(4),
                            [](double v) { return v > 0; }));
  CHECK(std::ranges::all_of(std::span(c).last(4),
                            [](double v) { return v == 0; }));
}
