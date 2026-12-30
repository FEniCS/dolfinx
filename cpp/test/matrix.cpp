// Copyright (C) 2022-2026 Igor A. Baratta and Garth N. Wells
//
// This file is part of DOLFINx (https://www.fenicsproject.org)
//
// SPDX-License-Identifier:    LGPL-3.0-or-later
//
// Unit tests for Distributed la::MatrixCSR

#include "poisson.h"
#include <algorithm>
#include <array>
#include <basix/mdspan.h>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers.hpp>
#include <cmath>
#include <concepts>
#include <cstdint>
#include <dolfinx.h>
#include <dolfinx/common/IndexMap.h>
#include <dolfinx/la/MatrixCSR.h>
#include <dolfinx/la/SparsityPattern.h>
#include <dolfinx/la/Vector.h>
#include <dolfinx/la/matmul.h>
#include <dolfinx/la/mattrans.h>
#include <functional>
#include <limits>
#include <memory>
#include <mpi.h>
#include <numeric>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

using namespace dolfinx;

namespace
{
// Matrix insertion callbacks must return void
template <typename R>
using insert_fn
    = R (*)(std::span<const std::int32_t>, int, std::span<const std::int32_t>,
            int, std::span<const double>);
static_assert(la::MatSet<insert_fn<void>, double>);
static_assert(!la::MatSet<insert_fn<int>, double>);

/// @brief Create a matrix operator
/// @param comm The communicator to builf the matrix on
/// @return The assembled matrix
template <std::floating_point T>
la::MatrixCSR<T> create_operator(MPI_Comm comm)
{
  auto part = graph::partition_graph;
  auto mesh = std::make_shared<mesh::Mesh<T>>(
      mesh::create_box(comm, {{{0.0, 0.0, 0.0}, {1.0, 1.0, 1.0}}}, {12, 12, 12},
                       mesh::CellType::tetrahedron, part));
  auto element = basix::create_element<T>(
      basix::element::family::P, basix::cell::type::tetrahedron, 2,
      basix::element::lagrange_variant::unset,
      basix::element::dpc_variant::unset, false);

  auto V = std::make_shared<fem::FunctionSpace<T>>(fem::create_functionspace<T>(
      mesh, std::make_shared<fem::FiniteElement<T>>(element,
                                                    mesh->geometry().dim())));

  // Prepare and set Constants for the bilinear form
  auto kappa = std::make_shared<fem::Constant<T>>(2.0);
  auto a = std::make_shared<fem::Form<T, T>>(fem::create_form<T, T>(
      *form_poisson_a, {V, V}, {}, {{"kappa", kappa}}, {}, {}));

  la::SparsityPattern sp = fem::create_sparsity_pattern(*a);
  sp.finalize();
  la::MatrixCSR<T> A(sp);
  fem::assemble_matrix(A.mat_add_values(), *a, {});
  A.scatter_rev();

  return A;
}

void test_matrix_norm()
{
  la::MatrixCSR A0 = create_operator<double>(MPI_COMM_SELF);
  la::MatrixCSR A1 = create_operator<double>(MPI_COMM_WORLD);
  CHECK(A1.squared_norm() == Catch::Approx(A0.squared_norm()).epsilon(1e-8));
}

void test_matrix_apply()
{
  MPI_Comm comm = MPI_COMM_WORLD;
  auto part = graph::partition_graph;
  auto mesh = std::make_shared<mesh::Mesh<double>>(
      mesh::create_box(comm, {{{0.0, 0.0, 0.0}, {1.0, 1.0, 1.0}}}, {12, 12, 12},
                       mesh::CellType::tetrahedron, part));

  auto element = basix::create_element<double>(
      basix::element::family::P, basix::cell::type::tetrahedron, 2,
      basix::element::lagrange_variant::unset,
      basix::element::dpc_variant::unset, false);

  auto V = std::make_shared<fem::FunctionSpace<double>>(
      fem::create_functionspace<double>(
          mesh, std::make_shared<fem::FiniteElement<double>>(
                    element, mesh->geometry().dim())));

  // Prepare and set Constants for the bilinear form
  auto kappa = std::make_shared<fem::Constant<double>>(2.0);
  auto ui = std::make_shared<fem::Function<double, double>>(V);

  // Define variational forms
  auto a = std::make_shared<fem::Form<double, double>>(
      fem::create_form<double, double>(*form_poisson_a, {V, V}, {},
                                       {{"kappa", kappa}}, {}, {}));

  // Create sparsity pattern
  la::SparsityPattern sp = fem::create_sparsity_pattern(*a);
  sp.finalize();

  // Assemble matrix
  la::MatrixCSR<double> A(sp);
  auto add = A.mat_add_values();
  int num_calls = 0;
  int num_static = 0;
  auto mat_add = [&add, &num_calls,
                  &num_static](std::span<const std::int32_t> rows, auto bs0,
                               std::span<const std::int32_t> cols, auto bs1,
                               std::span<const double> data)
  {
    using One = std::integral_constant<int, 1>;
    ++num_calls;
    if constexpr (std::same_as<decltype(bs0), One>
                  and std::same_as<decltype(bs1), One>)
    {
      ++num_static;
    }
    add(rows, bs0, cols, bs1, data);
  };
  fem::assemble_matrix(mat_add, *a, {});
  CHECK(num_calls > 0);
  CHECK(num_static == num_calls);
  A.scatter_rev();
  CHECK((V->dofmap()->index_map->size_local() == A.num_owned_rows()));

  // Get compatible vectors
  auto col_map = A.index_map(1);

  la::Vector<double> x(col_map, 1);
  la::Vector<double> y(col_map, 1);

  std::size_t col_size = col_map->size_local() + col_map->num_ghosts();
  CHECK(x.array().size() == col_size);

  // Fill x vector with 1 (Constant)
  std::ranges::fill(x.array(), 1);

  // Matrix A represents the action of the Laplace operator, so when
  // applied to a constant vector the result should be zero
  A.mult(x, y);

  std::ranges::for_each(y.array(),
                        [](auto a) { REQUIRE(std::abs(a) < 1e-13); });
}

/// @brief P2 space on a unit cube, and the sparsity pattern of its
/// dofmap over all local cells including ghost cells. No form is needed
/// as nothing is assembled into the pattern.
template <std::floating_point T>
std::pair<std::shared_ptr<fem::FunctionSpace<T>>, la::SparsityPattern>
create_p2_space_and_pattern()
{
  auto mesh = std::make_shared<mesh::Mesh<T>>(mesh::create_box<T>(
      MPI_COMM_WORLD, {{{0.0, 0.0, 0.0}, {1.0, 1.0, 1.0}}}, {4, 5, 3},
      mesh::CellType::tetrahedron, graph::partition_graph));
  auto element = basix::create_element<T>(
      basix::element::family::P, basix::cell::type::tetrahedron, 2,
      basix::element::lagrange_variant::unset,
      basix::element::dpc_variant::unset, false);
  auto V = std::make_shared<fem::FunctionSpace<T>>(fem::create_functionspace<T>(
      mesh, std::make_shared<fem::FiniteElement<T>>(element,
                                                    mesh->geometry().dim())));

  std::shared_ptr<const common::IndexMap> map = V->dofmap()->index_map;
  const int bs = V->dofmap()->index_map_bs();
  std::shared_ptr<const common::IndexMap> cmap
      = mesh->topology()->index_map(mesh->topology()->dim());
  std::vector<std::int32_t> cells(cmap->size_local() + cmap->num_ghosts());
  std::iota(cells.begin(), cells.end(), 0);
  la::SparsityPattern sp(MPI_COMM_WORLD, {map, map}, {bs, bs});
  fem::sparsitybuild::cells(sp, std::pair{std::span(cells), std::span(cells)},
                            {{*V->dofmap(), *V->dofmap()}});
  sp.finalize();
  return {std::move(V), std::move(sp)};
}

/// Adding 1 to the diagonal of owned rows must give the same matrix,
/// after scatter_rev, as adding 1/n to the diagonal of every local row
/// (owned and ghost), where n is the number of ranks sharing the row.
template <std::floating_point T>
void test_set_diagonal_shared()
{
  auto [V, sp] = create_p2_space_and_pattern<T>();
  std::shared_ptr<const common::IndexMap> map = V->dofmap()->index_map;
  const int bs = V->dofmap()->index_map_bs();
  la::MatrixCSR<T> A0(sp);
  la::MatrixCSR<T> A1(sp);

  std::vector<std::int32_t> owned(bs * map->size_local());
  std::iota(owned.begin(), owned.end(), 0);
  std::vector<std::int32_t> local(bs * (map->size_local() + map->num_ghosts()));
  std::iota(local.begin(), local.end(), 0);

  // A0: 1 on owned rows
  la::set_diagonal(A0.mat_add_values(), owned, T(1));

  // A1: 1/n on all local rows, n the number of sharing ranks
  std::vector<std::int32_t> n = common::num_sharing_ranks(*map, local, bs);
  std::vector<T> diagonals(n.size());
  std::ranges::transform(n, diagonals.begin(),
                         [](std::int32_t ni) { return T(1) / T(ni); });
  la::set_diagonal(A1.mat_add_values(), local, std::span<const T>(diagonals));

  A0.scatter_rev();
  A1.scatter_rev();

  // In parallel, some rows must be shared for the test to be meaningful
  const std::int32_t n_max_local = n.empty() ? 1 : std::ranges::max(n);
  std::int32_t n_max = 0;
  MPI_Allreduce(&n_max_local, &n_max, 1, MPI_INT32_T, MPI_MAX, MPI_COMM_WORLD);
  if (dolfinx::MPI::size(MPI_COMM_WORLD) > 1)
    CHECK(n_max > 1);

  // Compare owned rows
  const std::size_t num_owned_entries = A0.row_ptr()[owned.size()];
  std::span<const T> v0(A0.values().data(), num_owned_entries);
  std::span<const T> v1(A1.values().data(), num_owned_entries);
  const T tol = 4 * std::numeric_limits<T>::epsilon();
  for (std::size_t i = 0; i < num_owned_entries; ++i)
    CHECK(std::abs(v1[i] - v0[i]) <= tol);
}

/// @brief Test that set_diagonal() sets a row once when more than one
/// boundary condition constrains it, and that DirichletBC rejects a dof
/// list that is not strictly increasing.
template <std::floating_point T>
void test_set_diagonal_duplicate_bc_rows()
{
  auto [V, sp] = create_p2_space_and_pattern<T>();
  std::shared_ptr<const common::IndexMap> map = V->dofmap()->index_map;

  // Constrain the first few owned dof blocks, with the second condition
  // covering a subset of the first
  const std::int32_t n = std::min<std::int32_t>(map->size_local(), 8);
  std::vector<std::int32_t> dofs0(n);
  std::iota(dofs0.begin(), dofs0.end(), 0);
  std::vector<std::int32_t> dofs1(dofs0.begin(), dofs0.begin() + n / 2);

  // Adjoining ranges sharing their end point: the concatenation is
  // already sorted, but still holds a duplicate
  const std::int32_t mid = n / 2;
  std::vector<std::int32_t> dofs_lo(dofs0.begin(),
                                    dofs0.begin() + (n > 0 ? mid + 1 : 0));
  std::vector<std::int32_t> dofs_hi(dofs0.begin() + mid, dofs0.end());

  auto bc0 = std::make_shared<const fem::DirichletBC<T, T>>(T(1), dofs0, V);
  auto bc1 = std::make_shared<const fem::DirichletBC<T, T>>(T(2), dofs1, V);
  auto bc_lo = std::make_shared<const fem::DirichletBC<T, T>>(T(4), dofs_lo, V);
  auto bc_hi = std::make_shared<const fem::DirichletBC<T, T>>(T(5), dofs_hi, V);

  // Reference: the rows of bc0 alone
  la::MatrixCSR<T> A_ref(sp);
  fem::set_diagonal<T>(
      A_ref.mat_add_values(), *V,
      {std::cref(static_cast<const fem::DirichletBC<T, T>&>(*bc0))}, T(1));
  A_ref.scatter_rev();

  // bc1 constrains a subset of the rows of bc0, so the diagonal must
  // match the reference rather than doubling on the shared rows
  la::MatrixCSR<T> A_overlap(sp);
  fem::set_diagonal<T>(
      A_overlap.mat_add_values(), *V,
      {std::cref(static_cast<const fem::DirichletBC<T, T>&>(*bc0)),
       std::cref(static_cast<const fem::DirichletBC<T, T>&>(*bc1))},
      T(1));
  A_overlap.scatter_rev();

  // Two conditions covering the same rows as bc0, concatenating into a
  // sorted list with the shared row duplicated
  la::MatrixCSR<T> A_adjoining(sp);
  fem::set_diagonal<T>(
      A_adjoining.mat_add_values(), *V,
      {std::cref(static_cast<const fem::DirichletBC<T, T>&>(*bc_lo)),
       std::cref(static_cast<const fem::DirichletBC<T, T>&>(*bc_hi))},
      T(1));
  A_adjoining.scatter_rev();

  const std::size_t num_entries = A_ref.values().size();
  std::span<const T> ref = A_ref.values();
  std::span<const T> overlap = A_overlap.values();
  std::span<const T> adjoining = A_adjoining.values();
  const T tol = 4 * std::numeric_limits<T>::epsilon();
  T sum = 0;
  for (std::size_t i = 0; i < num_entries; ++i)
  {
    CHECK(std::abs(overlap[i] - ref[i]) <= tol);
    CHECK(std::abs(adjoining[i] - ref[i]) <= tol);
    sum += ref[i];
  }

  // Where this rank owns dofs, the reference must have set some rows
  if (n > 0)
    CHECK(sum > T(0));

#ifndef NDEBUG
  // A non-unique or unsorted dof list violates the DirichletBC
  // precondition, which is checked in Debug builds
  if (n > 1)
  {
    std::vector<std::int32_t> dofs_repeated;
    for (std::int32_t dof : dofs0)
      dofs_repeated.insert(dofs_repeated.end(), 2, dof);
    CHECK_THROWS_AS((fem::DirichletBC<T, T>(T(1), dofs_repeated, V)),
                    std::invalid_argument);

    std::vector<std::int32_t> dofs_unsorted(dofs0.rbegin(), dofs0.rend());
    CHECK_THROWS_AS((fem::DirichletBC<T, T>(T(1), dofs_unsorted, V)),
                    std::invalid_argument);
  }
#endif
}

/// A matrix moved between scatter_rev_begin() and scatter_rev_end()
/// carries the in-flight request to the target, which completes the
/// scatter and gets the same values as a matrix that was not moved.
///
/// The request transfer itself is asserted directly in
/// common/mpi.cpp; this checks that a moved matrix still delivers the
/// scattered values. The scalar type is irrelevant to the transfer, so
/// one type is enough.
void test_move_scatter_in_flight()
{
  using T = double;
  auto [V, sp] = create_p2_space_and_pattern<T>();
  std::shared_ptr<const common::IndexMap> map = V->dofmap()->index_map;
  const int bs = V->dofmap()->index_map_bs();

  // Put 1 on every local row, owned and ghost, so that ghost rows carry
  // data for the scatter to deliver
  std::vector<std::int32_t> local(bs * (map->size_local() + map->num_ghosts()));
  std::iota(local.begin(), local.end(), 0);
  auto fill = [&local](la::MatrixCSR<T>& A)
  { la::set_diagonal(A.mat_add_values(), local, T(1)); };

  // Reference: scattered without an intervening move
  la::MatrixCSR<T> A(sp);
  fill(A);
  A.scatter_rev();

  // Move-constructed while the scatter is in flight
  la::MatrixCSR<T> B(sp);
  fill(B);
  B.scatter_rev_begin();
  la::MatrixCSR<T> B1(std::move(B));
  B1.scatter_rev_end();

  // Move-assigned while the scatter is in flight
  la::MatrixCSR<T> C(sp);
  fill(C);
  C.scatter_rev_begin();
  la::MatrixCSR<T> C1(sp);
  C1 = std::move(C);
  C1.scatter_rev_end();

  // Every value is a sum of T(1) accumulated in the same order from the
  // same buffers, so the comparison is exact
  const std::size_t n = A.row_ptr()[bs * map->size_local()];
  CHECK(std::ranges::equal(std::span(A.values()).first(n),
                           std::span(B1.values()).first(n)));
  CHECK(std::ranges::equal(std::span(A.values()).first(n),
                           std::span(C1.values()).first(n)));
}

void test_matrix_cast()
{
  la::MatrixCSR A0 = create_operator<double>(MPI_COMM_WORLD);
  la::MatrixCSR<float> A1(A0);
  la::MatrixCSR<std::complex<double>> A2(A1);
}

void test_matrix()
{
  auto map0 = std::make_shared<common::IndexMap>(MPI_COMM_WORLD, 8);
  la::SparsityPattern p(MPI_COMM_WORLD, {map0, map0}, {1, 1});
  p.insert(0, 0);
  p.insert(4, 5);
  p.insert(5, 4);
  p.finalize();

  using T = float;
  la::MatrixCSR<T> A(p);
  A.add(std::vector{0}, 1, std::vector{0}, 1,
        std::vector<decltype(A)::value_type>{1});
  A.add(std::vector{4}, 1, std::vector{5}, 1,
        std::vector<decltype(A)::value_type>{2.3});

#ifndef NDEBUG
  CHECK_THROWS_WITH(A.add(std::vector<std::int32_t>{A.num_all_rows()}, 1,
                          std::vector<std::int32_t>{0}, 1, std::vector<T>{1}),
                    "Local row out of range");
  CHECK_THROWS_WITH(A.add(std::vector<std::int32_t>{-1}, 1,
                          std::vector<std::int32_t>{0}, 1, std::vector<T>{1}),
                    "Local row out of range");

  // Non-blocked insertion into a blocked matrix checks the block row,
  // and a negative row must not be truncated to block row 0
  {
    auto map1 = std::make_shared<common::IndexMap>(MPI_COMM_WORLD, 5);
    la::SparsityPattern p1(MPI_COMM_WORLD, {map1, map1}, {2, 2});
    p1.insert(std::array<std::int32_t, 5>{0, 1, 2, 3, 4},
              std::array<std::int32_t, 1>{0});
    p1.finalize();
    la::MatrixCSR<T> B(p1);
    CHECK_THROWS_WITH(B.add(std::vector<std::int32_t>{2 * B.num_all_rows()}, 1,
                            std::vector<std::int32_t>{0}, 1, std::vector<T>{1}),
                      "Local row out of range");
    CHECK_THROWS_WITH(B.add(std::vector<std::int32_t>{-1}, 1,
                            std::vector<std::int32_t>{0}, 1, std::vector<T>{1}),
                      "Local row out of range");
    CHECK_THROWS_WITH(B.add(std::vector<std::int32_t>{0}, 1,
                            std::vector<std::int32_t>{-1}, 1,
                            std::vector<T>{1}),
                      "Entry not in sparsity");
  }

  // A blocked insertion writes rows [row, row + BS0) and columns [col,
  // col + BS1), so all of them must be in range and in the sparsity, not
  // just the first. Every row has columns {0, 2}.
  {
    auto map1 = std::make_shared<common::IndexMap>(MPI_COMM_WORLD, 5);
    la::SparsityPattern p1(MPI_COMM_WORLD, {map1, map1}, {1, 1});
    p1.insert(std::array<std::int32_t, 5>{0, 1, 2, 3, 4},
              std::array<std::int32_t, 2>{0, 2});
    p1.finalize();
    la::MatrixCSR<T> B(p1);
    const std::vector<T> x{1, 2, 3, 4};

    // Last block row is incomplete: 5 rows is not a multiple of 2
    CHECK_THROWS_WITH((B.add(std::vector<std::int32_t>{2}, 2,
                             std::vector<std::int32_t>{0}, 2, x)),
                      "Local row out of range");

    // Column 1 is missing, column 2 follows column 0
    CHECK_THROWS_WITH((B.add(std::vector<std::int32_t>{0}, 2,
                             std::vector<std::int32_t>{0}, 2, x)),
                      "Entry not in sparsity");

    // Column 3 is missing, column 2 ends the row
    CHECK_THROWS_WITH((B.add(std::vector<std::int32_t>{0}, 2,
                             std::vector<std::int32_t>{1}, 2, x)),
                      "Entry not in sparsity");
  }
#endif

  const std::vector Adense0 = A.to_dense();

  // Note: we cut off the ghost rows by intent here! But therefore we are not
  // able to work with the dimensions of Adense0 to compute indices, these
  // contain the ghost rows, which also vary between processes.
  md::mdspan<const T, md::extents<std::size_t, 8, md::dynamic_extent>> Adense(
      Adense0.data(), 8, A.index_map(1)->size_global());

  std::vector<T> Aref_data(8 * A.index_map(1)->size_global(), 0);
  md::mdspan<T, md::extents<std::size_t, 8, md::dynamic_extent>> Aref(
      Aref_data.data(), 8, A.index_map(1)->size_global());

  auto to_global_col = [&A](auto col)
  {
    std::array<std::int64_t, 1> tmp;
    A.index_map(1)->local_to_global(std::vector<std::int32_t>{col}, tmp);
    return tmp[0];
  };
  Aref(0, to_global_col(0)) = 1;
  Aref(4, to_global_col(5)) = 2.3;

  for (std::size_t i = 0; i < Adense.extent(0); ++i)
    for (std::size_t j = 0; j < Adense.extent(1); ++j)
      CHECK(Adense(i, j) == Aref(i, j));

  Aref(4, to_global_col(4)) = 2.3;
  CHECK(Adense(4, to_global_col(4)) != Aref(4, to_global_col(4)));
}

void test_sparsity_pattern_common_index_map()
{
  // Preserve a shared IndexMap when no ghost columns are added.
  auto map0 = std::make_shared<common::IndexMap>(MPI_COMM_SELF, 8);
  la::SparsityPattern p(MPI_COMM_SELF, {map0, map0}, {1, 1});
  p.insert(0, 0);
  p.insert(4, 5);
  p.insert(5, 4);
  p.finalize();
  CHECK(p.index_map(0) == p.index_map(1));
  CHECK(p.input_index_map(0) == p.index_map(0));
  CHECK(p.input_index_map(1) == p.index_map(1));
}

void test_sparsity_pattern_shared_map_column_ghost_growth()
{
  // A square pattern built from one IndexMap keeps it as both input maps,
  // even where finalization adds column ghosts to index_map(1).
  MPI_Comm comm = MPI_COMM_WORLD;
  const int rank = dolfinx::MPI::rank(comm);
  if (dolfinx::MPI::size(comm) < 2)
    return;

  std::vector<std::int64_t> ghosts;
  std::vector<int> ghost_owners;
  if (rank == 1)
  {
    ghosts.push_back(0);
    ghost_owners.push_back(0);
  }
  auto map = std::make_shared<common::IndexMap>(comm, 1, ghosts, ghost_owners);
  la::SparsityPattern p(comm, {map, map}, {1, 1});

  // Rank 1 adds to rank 0's row, at a column rank 0 does not hold
  if (rank == 1)
    p.insert(1, 0);
  p.finalize();

  CHECK(p.input_index_map(0) == map);
  CHECK(p.input_index_map(1) == map);
  CHECK(p.index_map(0) == map);
  CHECK(p.index_map(1) != map);
  if (rank == 0)
  {
    CHECK(p.index_map(1)->ghosts().size() == 1);
    CHECK(p.index_map(1)->ghosts().front() == 1);
  }
}

void test_sparsity_pattern_asymmetric_column_ghost_growth()
{
  MPI_Comm comm = MPI_COMM_WORLD;
  const int rank = dolfinx::MPI::rank(comm);
  if (dolfinx::MPI::size(comm) < 2)
    return;

  std::vector<std::int64_t> row_ghosts;
  std::vector<int> row_ghost_owners;
  if (rank == 1)
  {
    row_ghosts.push_back(0);
    row_ghost_owners.push_back(0);
  }

  auto row_map = std::make_shared<common::IndexMap>(comm, 1, row_ghosts,
                                                    row_ghost_owners);
  auto column_map = std::make_shared<common::IndexMap>(comm, 1);
  la::SparsityPattern p(comm, {row_map, column_map}, {1, 1});

  // Rank 1 adds to rank 0's ghost row, creating a column ghost on rank 0.
  if (rank == 1)
  {
    p.insert(std::array<std::int32_t, 2>{1, 1},
             std::array<std::int32_t, 2>{0, 0});
  }
  p.finalize();

  CHECK(p.input_index_map(1) == column_map);
  if (rank == 0)
  {
    CHECK(p.index_map(1)->ghosts().size() == 1);
    CHECK(p.index_map(1)->ghosts().front() == 1);
  }
  else
    CHECK(p.index_map(1)->ghosts().empty());
}

void test_sparsity_pattern_empty_columns()
{
  auto map = std::make_shared<common::IndexMap>(MPI_COMM_SELF, 2);
  la::SparsityPattern p(MPI_COMM_SELF, {map, map}, {1, 1});
  p.insert(std::array<std::int32_t, 1>{0}, std::span<const std::int32_t>{});
  p.insert(1, 0);
  p.finalize();

  const auto [edges, offsets] = p.graph();
  CHECK(std::ranges::equal(edges, std::array<std::int32_t, 1>{0}));
  CHECK(std::ranges::equal(offsets, std::array<std::int64_t, 3>{0, 0, 1}));
}

void test_sparsity_pattern_duplicate_blocks()
{
  auto map = std::make_shared<common::IndexMap>(MPI_COMM_SELF, 3);
  la::SparsityPattern p(MPI_COMM_SELF, {map, map}, {1, 1});
  const std::array<std::int32_t, 3> rows{0, 0, 1};
  const std::array<std::int32_t, 3> cols{1, 1, 2};
  p.insert(rows, cols);
  p.insert(rows, cols);
  p.insert_diagonal(std::array<std::int32_t, 2>{1, 1});
  p.finalize();

  const auto [edges, offsets] = p.graph();
  CHECK(std::ranges::equal(edges, std::array<std::int32_t, 4>{1, 2, 1, 2}));
  CHECK(std::ranges::equal(offsets, std::array<std::int64_t, 4>{0, 2, 4, 4}));
}

void test_stacked_sparsity_pattern_blocks()
{
  auto map = std::make_shared<common::IndexMap>(MPI_COMM_SELF, 3);
  la::SparsityPattern p(MPI_COMM_SELF, {map, map}, {1, 1});
  const std::array<std::int32_t, 3> rows{0, 0, 2};
  const std::array<std::int32_t, 3> cols{1, 1, 2};
  p.insert(rows, cols);
  p.insert(rows, cols);

  std::vector<std::vector<const la::SparsityPattern*>> patterns{{&p}};
  using MapData
      = std::pair<std::reference_wrapper<const common::IndexMap>, int>;
  std::array<std::vector<MapData>, 2> maps;
  maps[0].emplace_back(std::cref(*map), 2);
  maps[1].emplace_back(std::cref(*map), 3);
  std::array<std::vector<int>, 2> bs{{{2}, {3}}};

  la::SparsityPattern stacked(MPI_COMM_SELF, patterns, maps, bs);
  stacked.finalize();

  const auto [edges, offsets] = stacked.graph();
  const std::array<std::int32_t, 24> expected_edges{
      3, 4, 5, 6, 7, 8, 3, 4, 5, 6, 7, 8, 3, 4, 5, 6, 7, 8, 3, 4, 5, 6, 7, 8};
  CHECK(std::ranges::equal(edges, expected_edges));
  CHECK(std::ranges::equal(
      offsets, std::array<std::int64_t, 7>{0, 6, 12, 12, 12, 18, 24}));
}

/// @brief Matrix product and transpose when some ranks have no
/// neighbours.
///
/// Only rank 0 holds a ghost column, so on ranks greater than 1 the
/// column IndexMap of A has neither source nor destination ranks. Those
/// ranks must still take part in the communicator creation and IndexMap
/// collectives inside matmul/transpose, otherwise their peers deadlock.
template <std::floating_point T>
void test_matmul_transpose_no_neighbours()
{
  MPI_Comm comm = MPI_COMM_WORLD;
  const int rank = dolfinx::MPI::rank(comm);
  if (dolfinx::MPI::size(comm) < 3)
    return;

  constexpr std::int32_t nlocal = 2;
  std::vector<std::int64_t> ghosts;
  std::vector<int> owners;
  if (rank == 0)
  {
    ghosts.push_back(nlocal); // first index owned by rank 1
    owners.push_back(1);
  }

  auto row_map = std::make_shared<common::IndexMap>(comm, nlocal);
  auto col_map
      = std::make_shared<common::IndexMap>(comm, nlocal, ghosts, owners);

  std::vector<std::int32_t> rows(nlocal);
  std::iota(rows.begin(), rows.end(), 0);
  std::vector<std::int32_t> cols(nlocal + ghosts.size());
  std::iota(cols.begin(), cols.end(), 0);

  // A: all owned columns of each owned row, plus the ghost column
  la::SparsityPattern pa(comm, {row_map, col_map}, {1, 1});
  pa.insert(rows, cols);
  pa.finalize();
  la::MatrixCSR<T> A(pa);
  std::ranges::fill(A.values(), T(1));

  // B: owned columns only
  la::SparsityPattern pb(comm, {row_map, row_map}, {1, 1});
  pb.insert(rows, rows);
  pb.finalize();
  la::MatrixCSR<T> B(pb);
  std::ranges::fill(B.values(), T(1));

  la::MatrixCSR<T> C = la::matmul(A, B);
  CHECK(C.index_map(0)->size_global() == A.index_map(0)->size_global());
  CHECK(C.index_map(1)->size_global() == B.index_map(1)->size_global());

  la::MatrixCSR<T> At = la::transpose<T, 1, 1>(A);
  CHECK(At.index_map(0)->size_global() == A.index_map(1)->size_global());
  CHECK(At.index_map(1)->size_global() == A.index_map(0)->size_global());

  if (rank > 1)
  {
    // These rows couple to owned columns only, so each row of C and of
    // Aᵀ holds nlocal entries, and each entry of C is a sum of nlocal
    // unit products.
    CHECK(C.row_ptr()[nlocal] == nlocal * nlocal);
    CHECK(At.row_ptr()[nlocal] == nlocal * nlocal);
    for (T v : C.values())
      CHECK(v == T(nlocal));
  }
}

} // namespace

TEST_CASE("Linear Algebra CSR Matrix", "[la_matrix]")
{
  CHECK_NOTHROW(test_matrix());
  CHECK_NOTHROW(test_matrix_apply());
  CHECK_NOTHROW(test_matrix_norm());
  CHECK_NOTHROW(test_matrix_cast());
  CHECK_NOTHROW(test_move_scatter_in_flight());
  CHECK_NOTHROW(test_sparsity_pattern_common_index_map());
  CHECK_NOTHROW(test_sparsity_pattern_shared_map_column_ghost_growth());
  CHECK_NOTHROW(test_sparsity_pattern_asymmetric_column_ghost_growth());
  CHECK_NOTHROW(test_sparsity_pattern_empty_columns());
  CHECK_NOTHROW(test_sparsity_pattern_duplicate_blocks());
  CHECK_NOTHROW(test_stacked_sparsity_pattern_blocks());
}

TEST_CASE("Insert mismatched CSR data blocks", "[la_matrix]")
{
  auto map = std::make_shared<common::IndexMap>(MPI_COMM_WORLD, 2);
  la::SparsityPattern pattern(MPI_COMM_WORLD, {map, map}, {2, 3});
  pattern.insert(0, 0);
  pattern.insert(0, 1);
  pattern.finalize();
  la::MatrixCSR<double> A(pattern);

  using One = std::integral_constant<int, 1>;
  using Two = std::integral_constant<int, 2>;
  using Three = std::integral_constant<int, 3>;
  constexpr std::array<std::int32_t, 1> rows{1}, col0{0}, col1{1};
  constexpr std::array<double, 3> values{1, 2, 3};
  A.mat_add_values()(rows, One{}, col0, Three{}, values);
  constexpr std::array<double, 12> expected{0, 0, 0, 1, 2, 3, 0, 0, 0, 0, 0, 0};
  CHECK(std::ranges::equal(A.values(), expected));

  // Data block 1 starts at scalar column 2 and spans both matrix blocks.
  constexpr std::array<double, 2> crossing{4, 5};
  constexpr std::array<double, 12> added{0, 0, 0, 1, 2, 7, 0, 0, 0, 5, 0, 0};
  A.mat_add_values()(rows, 1, col1, 2, crossing);
  CHECK(std::ranges::equal(A.values(), added));

  constexpr std::array<double, 12> assigned{0, 0, 0, 1, 2, 4, 0, 0, 0, 5, 0, 0};
  A.mat_set_values()(rows, One{}, col1, Two{}, crossing);
  CHECK(std::ranges::equal(A.values(), assigned));

  constexpr std::array<double, 2> increments{3, 0};
  A.add(rows, One{}, col1, 2, increments);
  CHECK(std::ranges::equal(A.values(), added));
  A.set(rows, 1, col1, Two{}, crossing);
  CHECK(std::ranges::equal(A.values(), assigned));

  std::ranges::fill(A.values(), 0.0);
  constexpr std::array<std::int32_t, 1> row_blocks{0};
  constexpr std::array<double, 4> square{1, 2, 3, 4};
  constexpr std::array<double, 12> square_expected{1, 2, 0, 3, 4, 0,
                                                   0, 0, 0, 0, 0, 0};
  A.mat_add_values()(row_blocks, 2, col0, 2, square);
  CHECK(std::ranges::equal(A.values(), square_expected));

  A.mat_set_values()(row_blocks, 2, col0, 2, square);
  CHECK(std::ranges::equal(A.values(), square_expected));
  A.mat_set_values()(row_blocks, Two{}, col0, Two{}, square);
  CHECK(std::ranges::equal(A.values(), square_expected));

  A.mat_set_values()(rows, One{}, col1, 2, crossing);
  A.mat_add_values()(rows, 1, col1, Two{}, increments);
  constexpr std::array<double, 12> callback_expected{1, 2, 0, 3, 4, 7,
                                                     0, 0, 0, 5, 0, 0};
  CHECK(std::ranges::equal(A.values(), callback_expected));

#ifndef NDEBUG
  // Block sizes are checked in Debug builds only
  CHECK_THROWS_AS(A.add(rows, 0, col1, 2, increments), std::invalid_argument);
  CHECK_THROWS_AS(A.set(rows, 1, col1, 0, crossing), std::invalid_argument);
#endif
}

TEST_CASE("Set diagonal on shared rows", "[la_matrix_set_diagonal_shared]")
{
  CHECK_NOTHROW(test_set_diagonal_shared<float>());
  CHECK_NOTHROW(test_set_diagonal_shared<double>());
}

TEST_CASE("Set diagonal with duplicate bc rows",
          "[la_matrix_set_diagonal_duplicate]")
{
  test_set_diagonal_duplicate_bc_rows<float>();
  test_set_diagonal_duplicate_bc_rows<double>();
}

TEST_CASE("Matrix product and transpose with no-neighbour ranks",
          "[la_matrix_matmul_no_neighbours]")
{
  CHECK_NOTHROW(test_matmul_transpose_no_neighbours<float>());
  CHECK_NOTHROW(test_matmul_transpose_no_neighbours<double>());
}

TEST_CASE("MatrixCSR lazy reverse scatter setup", "[la_matrix]")
{
  const int size = dolfinx::MPI::size(MPI_COMM_WORLD);
  std::vector<std::int64_t> ghosts;
  std::vector<int> owners;
  if (size > 1)
  {
    const int next = (dolfinx::MPI::rank(MPI_COMM_WORLD) + 1) % size;
    ghosts.push_back(next);
    owners.push_back(next);
  }
  auto map
      = std::make_shared<common::IndexMap>(MPI_COMM_WORLD, 1, ghosts, owners);
  la::SparsityPattern sp(MPI_COMM_WORLD, {map, map}, {1, 1});
  sp.insert(0, 0);
  if (size > 1)
  {
    sp.insert(0, 1);
    sp.insert(1, 1);
  }
  sp.finalize();

  la::MatrixCSR<double> A(sp);
  la::MatrixCSR<double> B(sp);
  CHECK(A.row_ptr() == B.row_ptr());
  CHECK(A.cols() == B.cols());
  // Before setup_scatter_rev(), comm() returns MPI_COMM_NULL.

  // Each rank assembles the full diagonal locally in A. In B the
  // preceding rank contributes half through its ghost row.
  A.values()[0] = size > 1 ? 2 : 1;
  B.values()[0] = 1;
  if (size > 1)
    B.values()[B.row_ptr()[1]] = 1;
  B.scatter_rev();
  CHECK(A.values() == B.values());
  CHECK(A.squared_norm() == B.squared_norm());

  // scatter_rev_end() without a preceding scatter_rev_begin() throws.
  CHECK_THROWS_AS(A.scatter_rev_end(), std::runtime_error);

  // Copy before setup: scatter_rev_end() also throws.
  la::MatrixCSR<float> C(A);
  CHECK(C.squared_norm() == A.squared_norm());
  CHECK_THROWS_AS(C.scatter_rev_end(), std::runtime_error);

  // scatter_rev_begin() lazily sets up the communication plan on first call.
  CHECK_NOTHROW(A.scatter_rev_begin());
  CHECK_NOTHROW(A.scatter_rev_end());
}
