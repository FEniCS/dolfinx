// Copyright (C) 2026 Jack S. Hale and Garth N. Wells
//
// This file is part of DOLFINx (https://www.fenicsproject.org)
//
// SPDX-License-Identifier:    LGPL-3.0-or-later
//
// Unit tests for the la::petsc wrappers

#ifdef HAS_PETSC

#include "common/petsc_test.h"
#include <algorithm>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <dolfinx/common/IndexMap.h>
#include <dolfinx/common/MPI.h>
#include <dolfinx/common/petsc.h>
#include <dolfinx/fem/assembler.h>
#include <dolfinx/la/SparsityPattern.h>
#include <dolfinx/la/petsc.h>
#include <memory>
#include <mpi.h>
#include <numeric>
#include <petscksp.h>
#include <petscmat.h>
#include <petscsys.h>
#include <petscvec.h>
#include <span>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

using namespace dolfinx;
using dolfinx_test::init_petsc;

TEST_CASE("PETSc exceptions describe the current failure", "[petsc]")
{
  init_petsc();
  constexpr std::string_view prior_message = "Unrelated prior failure";
  dolfinx_test::without_petsc_traceback(
      [prior_message]
      {
        REQUIRE(PetscError(PETSC_COMM_SELF, __LINE__, __func__, __FILE__,
                           PETSC_ERR_USER_INPUT, PETSC_ERROR_INITIAL, "%s",
                           prior_message.data())
                == PETSC_ERR_USER_INPUT);
      });

  // A callback can return an error code without setting an error message.
  try
  {
    common::petsc::check(PETSC_ERR_LIB, "example callback");
    FAIL("Expected the PETSc error code to throw.");
  }
  catch (const std::runtime_error& e)
  {
    const std::string_view message(e.what());
    CHECK(message.find("example callback") != std::string_view::npos);
    CHECK(message.find(prior_message) == std::string_view::npos);
  }
}

TEST_CASE("PETSc wrappers reject null handles", "[petsc]")
{
  init_petsc();

  // Wrapping a null handle stored it and then dereferenced it in
  // PetscObjectReference, where PetscValidHeaderSpecific is a no-op in
  // optimised PETSc builds. The null check happens before inc_ref_count
  // is examined, so both values must be rejected.
  CHECK_THROWS_AS(la::petsc::Vector(nullptr, true), std::invalid_argument);
  CHECK_THROWS_AS(la::petsc::Vector(nullptr, false), std::invalid_argument);
  CHECK_THROWS_AS(la::petsc::Matrix(nullptr, true), std::invalid_argument);
  CHECK_THROWS_AS(la::petsc::Matrix(nullptr, false), std::invalid_argument);
  CHECK_THROWS_AS(la::petsc::KrylovSolver(nullptr, true),
                  std::invalid_argument);
  CHECK_THROWS_AS(la::petsc::KrylovSolver(nullptr, false),
                  std::invalid_argument);
}

TEST_CASE("PETSc insertion for any matrix and data block sizes", "[petsc]")
{
  init_petsc();

  // n is a multiple of all the block sizes
  constexpr int n = 6;
  auto create = [](int bs, bool scalar_maps)
  {
    auto map = std::make_shared<common::IndexMap>(MPI_COMM_SELF, n / bs);
    la::SparsityPattern sp(MPI_COMM_SELF, {map, map}, {bs, bs});
    for (std::int32_t i = 0; i < n / bs; ++i)
      for (std::int32_t j = 0; j < n / bs; ++j)
        sp.insert(i, j);
    sp.finalize();

    Mat A = la::petsc::create_matrix(MPI_COMM_SELF, sp);
    if (scalar_maps)
    {
      // Reverse the numbering, which does not preserve blocks
      std::vector<PetscInt> idx(n);
      std::iota(idx.rbegin(), idx.rend(), 0);
      ISLocalToGlobalMapping l2g = nullptr;
      CHECK(ISLocalToGlobalMappingCreate(MPI_COMM_SELF, 1, n, idx.data(),
                                         PETSC_COPY_VALUES, &l2g)
            == 0);
      CHECK(MatSetLocalToGlobalMapping(A, l2g, l2g) == 0);
      CHECK(ISLocalToGlobalMappingDestroy(&l2g) == 0);
    }
    return A;
  };

  // Add x to the last and first row blocks and the last column block,
  // and compare with the same entries computed by scalar index. Assembly
  // drops unused entries from the pattern, so use a new matrix each time.
  auto check = [&create](int bs, bool scalar_maps, auto bs0, auto bs1)
  {
    CAPTURE(bs, scalar_maps, bs0 + 0, bs1 + 0);
    Mat A = create(bs, scalar_maps);

    const std::vector<std::int32_t> rows = {n / bs0 - 1, 0};
    const std::vector<std::int32_t> cols = {n / bs1 - 1};
    std::vector<PetscScalar> x(rows.size() * bs0 * bs1);
    std::iota(x.begin(), x.end(), 1);

    std::vector<PetscScalar> expected(n * n, 0);
    for (std::size_t i = 0; i < rows.size(); ++i)
    {
      for (int k0 = 0; k0 < bs0; ++k0)
      {
        for (int k1 = 0; k1 < bs1; ++k1)
        {
          const int r = rows[i] * bs0 + k0;
          const int c = cols[0] * bs1 + k1;
          const int pos = scalar_maps ? (n - 1 - r) * n + n - 1 - c : r * n + c;
          expected[pos] += x[(i * bs0 + k0) * bs1 + k1];
        }
      }
    }

    la::petsc::Matrix::set_fn(A, ADD_VALUES)(rows, bs0, cols, bs1, x);
    CHECK(MatAssemblyBegin(A, MAT_FINAL_ASSEMBLY) == 0);
    CHECK(MatAssemblyEnd(A, MAT_FINAL_ASSEMBLY) == 0);

    std::vector<PetscInt> idx(n);
    std::iota(idx.begin(), idx.end(), 0);
    std::vector<PetscScalar> values(n * n);
    CHECK(MatGetValues(A, n, idx.data(), n, idx.data(), values.data()) == 0);
    CHECK(values == expected);
    CHECK(MatDestroy(&A) == 0);
  };

  for (int bs : {1, 2, 3})
  {
    for (bool scalar_maps : {false, true})
    {
      for (int bs0 : {1, 2, 3})
        for (int bs1 : {1, 2, 3})
          check(bs, scalar_maps, bs0, bs1);

      // Compile-time block sizes
      using One = std::integral_constant<int, 1>;
      using Two = std::integral_constant<int, 2>;
      check(bs, scalar_maps, One{}, One{});
      check(bs, scalar_maps, Two{}, Two{});
      check(bs, scalar_maps, Two{}, One{});
    }
  }
}

TEST_CASE("PETSc insertion outside the sparsity pattern throws", "[petsc]")
{
  init_petsc();

  // Block diagonal matrix with 2x2 blocks
  constexpr int bs = 2;
  auto map = std::make_shared<common::IndexMap>(MPI_COMM_SELF, 2);
  la::SparsityPattern sp(MPI_COMM_SELF, {map, map}, {bs, bs});
  sp.insert(0, 0);
  sp.insert(1, 1);
  sp.finalize();

  // Add to a full row of (data) blocks
  auto insert = [&sp](int data_bs)
  {
    CAPTURE(data_bs);
    Mat A = la::petsc::create_matrix(MPI_COMM_SELF, sp);
    const std::vector<std::int32_t> rows{0};
    std::vector<std::int32_t> cols(2 * bs / data_bs);
    std::iota(cols.begin(), cols.end(), 0);
    const std::vector<PetscScalar> x(data_bs * 2 * bs, 1);
    CHECK_THROWS_AS(dolfinx_test::without_petsc_traceback(
                        [A, data_bs, &rows, &cols, &x]
                        {
                          la::petsc::Matrix::set_fn(A, ADD_VALUES)(
                              rows, data_bs, cols, data_bs, x);
                        }),
                    std::runtime_error);
    CHECK(MatDestroy(&A) == 0);
  };

  insert(bs); // MatSetValuesBlockedLocal
  insert(1);  // MatSetValuesLocal
}

TEST_CASE("PETSc wrappers manage reference counts", "[petsc]")
{
  init_petsc();

  PetscInt refs = 0;

  SECTION("Matrix, inc_ref_count = true shares ownership")
  {
    Mat A = nullptr;
    CHECK(MatCreate(MPI_COMM_WORLD, &A) == 0);
    CHECK(MatSetSizes(A, PETSC_DECIDE, PETSC_DECIDE, 1, 1) == 0);
    CHECK(MatSetType(A, MATAIJ) == 0);
    CHECK(MatSetUp(A) == 0);
    CHECK(MatAssemblyBegin(A, MAT_FINAL_ASSEMBLY) == 0);
    CHECK(MatAssemblyEnd(A, MAT_FINAL_ASSEMBLY) == 0);

    {
      la::petsc::Matrix op(A, true);
      CHECK(PetscObjectGetReference((PetscObject)A, &refs) == 0);
      CHECK(refs == 2);
    }

    // Wrapper released its share; A must still be alive and usable
    CHECK(PetscObjectGetReference((PetscObject)A, &refs) == 0);
    CHECK(refs == 1);
    CHECK(MatDestroy(&A) == 0);
  }

  SECTION("Matrix, inc_ref_count = false takes ownership")
  {
    Mat A = nullptr;
    CHECK(MatCreate(MPI_COMM_WORLD, &A) == 0);
    CHECK(MatSetSizes(A, PETSC_DECIDE, PETSC_DECIDE, 1, 1) == 0);
    CHECK(MatSetType(A, MATAIJ) == 0);
    CHECK(MatSetUp(A) == 0);
    CHECK(MatAssemblyBegin(A, MAT_FINAL_ASSEMBLY) == 0);
    CHECK(MatAssemblyEnd(A, MAT_FINAL_ASSEMBLY) == 0);

    // No caller-side reference remains once the wrapper is constructed;
    // destroying it must be the only thing that frees A (nothing left
    // here to double-destroy).
    la::petsc::Matrix op(A, false);
    CHECK(PetscObjectGetReference((PetscObject)op.mat(), &refs) == 0);
    CHECK(refs == 1);
  }

  SECTION("Vector, inc_ref_count = true shares ownership")
  {
    Vec x = nullptr;
    CHECK(VecCreate(MPI_COMM_WORLD, &x) == 0);
    CHECK(VecSetSizes(x, PETSC_DECIDE, 1) == 0);
    CHECK(VecSetFromOptions(x) == 0);

    {
      la::petsc::Vector v(x, true);
      CHECK(PetscObjectGetReference((PetscObject)x, &refs) == 0);
      CHECK(refs == 2);
    }

    CHECK(PetscObjectGetReference((PetscObject)x, &refs) == 0);
    CHECK(refs == 1);
    CHECK(VecDestroy(&x) == 0);
  }

  SECTION("KrylovSolver, inc_ref_count = true shares ownership")
  {
    KSP ksp = nullptr;
    CHECK(KSPCreate(MPI_COMM_WORLD, &ksp) == 0);

    {
      la::petsc::KrylovSolver solver(ksp, true);
      CHECK(PetscObjectGetReference((PetscObject)ksp, &refs) == 0);
      CHECK(refs == 2);
    }

    CHECK(PetscObjectGetReference((PetscObject)ksp, &refs) == 0);
    CHECK(refs == 1);
    CHECK(KSPDestroy(&ksp) == 0);
  }
}

TEST_CASE("PETSc Krylov solver", "[petsc]")
{
  init_petsc();

  constexpr PetscInt N = 10;

  // Identity matrix, so the solution of Ax = b is b
  Mat A = nullptr;
  CHECK(MatCreate(MPI_COMM_WORLD, &A) == 0);
  CHECK(MatSetSizes(A, PETSC_DECIDE, PETSC_DECIDE, N, N) == 0);
  CHECK(MatSetType(A, MATAIJ) == 0);
  CHECK(MatSetUp(A) == 0);
  PetscInt r0 = 0, r1 = 0;
  CHECK(MatGetOwnershipRange(A, &r0, &r1) == 0);
  for (PetscInt i = r0; i < r1; ++i)
  {
    PetscScalar v = 1.0;
    CHECK(MatSetValues(A, 1, &i, 1, &i, &v, INSERT_VALUES) == 0);
  }
  CHECK(MatAssemblyBegin(A, MAT_FINAL_ASSEMBLY) == 0);
  CHECK(MatAssemblyEnd(A, MAT_FINAL_ASSEMBLY) == 0);

  SECTION("Solve returns the convergence reason")
  {
    la::petsc::KrylovSolver solver(MPI_COMM_WORLD);
    solver.set_operator(A);

    Vec x = nullptr, b = nullptr;
    CHECK(MatCreateVecs(A, &x, &b) == 0);
    CHECK(VecSet(b, 1.0) == 0);

    CHECK(solver.solve(x, b, false) > 0);

    // The number of iterations is available via the raw PETSc API
    PetscInt num_it = -1;
    CHECK(KSPGetIterationNumber(solver.ksp(), &num_it) == 0);
    CHECK(num_it >= 0);

    // A is the identity, so x == b
    PetscReal norm = 0;
    CHECK(VecAXPY(x, -1.0, b) == 0);
    CHECK(VecNorm(x, NORM_2, &norm) == 0);
    CHECK(norm < 100 * PETSC_SMALL);

    CHECK(VecDestroy(&x) == 0);
    CHECK(VecDestroy(&b) == 0);
  }

  SECTION("ksp() exposes a handle usable with the raw PETSc API")
  {
    // Bypass the class entirely and drive ksp() with the raw PETSc API
    la::petsc::KrylovSolver solver(MPI_COMM_WORLD);
    CHECK(KSPSetOperators(solver.ksp(), A, A) == 0);

    Vec x = nullptr, b = nullptr;
    CHECK(MatCreateVecs(A, &x, &b) == 0);
    CHECK(VecSet(b, 1.0) == 0);

    CHECK(KSPSolve(solver.ksp(), b, x) == 0);

    KSPConvergedReason reason;
    CHECK(KSPGetConvergedReason(solver.ksp(), &reason) == 0);
    CHECK(reason > 0);

    // A is the identity, so x == b
    PetscReal norm = 0;
    CHECK(VecAXPY(x, -1.0, b) == 0);
    CHECK(VecNorm(x, NORM_2, &norm) == 0);
    CHECK(norm < 100 * PETSC_SMALL);

    CHECK(VecDestroy(&x) == 0);
    CHECK(VecDestroy(&b) == 0);
  }

  SECTION("Solving the transpose system")
  {
    // A is symmetric (identity), so the transpose solve has the same
    // solution and exercises the KSPSolveTranspose path in solve()
    la::petsc::KrylovSolver solver(MPI_COMM_WORLD);
    solver.set_operator(A);

    Vec x = nullptr, b = nullptr;
    CHECK(MatCreateVecs(A, &x, &b) == 0);
    CHECK(VecSet(b, 1.0) == 0);

    CHECK(solver.solve(x, b, true) > 0);

    PetscReal norm = 0;
    CHECK(VecAXPY(x, -1.0, b) == 0);
    CHECK(VecNorm(x, NORM_2, &norm) == 0);
    CHECK(norm < 100 * PETSC_SMALL);

    CHECK(VecDestroy(&x) == 0);
    CHECK(VecDestroy(&b) == 0);
  }

  SECTION("Solving with a distinct preconditioner matrix")
  {
    la::petsc::KrylovSolver solver(MPI_COMM_WORLD);
    solver.set_operators(A, A);

    Vec x = nullptr, b = nullptr;
    CHECK(MatCreateVecs(A, &x, &b) == 0);
    CHECK(VecSet(b, 1.0) == 0);

    CHECK(solver.solve(x, b, false) > 0);

    CHECK(VecDestroy(&x) == 0);
    CHECK(VecDestroy(&b) == 0);
  }

  SECTION("Solving through a wrapped external KSP handle")
  {
    // KrylovSolver(ksp, inc_ref_count) must produce a wrapper that is
    // fully usable via solve(), not just safe to destroy
    for (bool inc_ref_count : {true, false})
    {
      KSP ksp = nullptr;
      CHECK(KSPCreate(MPI_COMM_WORLD, &ksp) == 0);
      CHECK(KSPSetOperators(ksp, A, A) == 0);

      la::petsc::KrylovSolver solver(ksp, inc_ref_count);

      Vec x = nullptr, b = nullptr;
      CHECK(MatCreateVecs(A, &x, &b) == 0);
      CHECK(VecSet(b, 1.0) == 0);

      CHECK(solver.solve(x, b, false) > 0);

      PetscReal norm = 0;
      CHECK(VecAXPY(x, -1.0, b) == 0);
      CHECK(VecNorm(x, NORM_2, &norm) == 0);
      CHECK(norm < 100 * PETSC_SMALL);

      CHECK(VecDestroy(&x) == 0);
      CHECK(VecDestroy(&b) == 0);

      if (inc_ref_count)
        CHECK(KSPDestroy(&ksp) == 0);
    }
  }

  SECTION("Solving before setting an operator throws")
  {
    // KSPGetOperators cannot detect this: PCGetOperators creates an
    // empty Mat when none is set, so it never reports null. The error
    // comes from KSPSolve failing on that untyped Mat
    la::petsc::KrylovSolver solver(MPI_COMM_WORLD);
    Vec x = nullptr, b = nullptr;
    CHECK(MatCreateVecs(A, &x, &b) == 0);
    CHECK(VecSet(b, 1.0) == 0);
    CHECK_THROWS_AS(dolfinx_test::without_petsc_traceback(
                        [&solver, x, b]
                        { static_cast<void>(solver.solve(x, b, false)); }),
                    std::runtime_error);
    CHECK(VecDestroy(&x) == 0);
    CHECK(VecDestroy(&b) == 0);
  }

  SECTION("Options prefix round-trips")
  {
    la::petsc::KrylovSolver solver(MPI_COMM_WORLD);
    solver.set_options_prefix("mysolver_");
    CHECK(solver.get_options_prefix() == "mysolver_");
  }

  SECTION("Move leaves the source safe to destroy")
  {
    la::petsc::KrylovSolver a(MPI_COMM_WORLD);
    KSP raw = a.ksp();
    la::petsc::KrylovSolver b(std::move(a));
    CHECK(b.ksp() == raw);
    CHECK(a.ksp() == nullptr);
  }

  SECTION("Move assignment releases the target's prior handle")
  {
    la::petsc::KrylovSolver a(MPI_COMM_WORLD);
    la::petsc::KrylovSolver b(MPI_COMM_WORLD);
    KSP raw_a = a.ksp();
    KSP raw_b = b.ksp();

    PetscInt refs = 0;
    CHECK(PetscObjectGetReference((PetscObject)raw_b, &refs) == 0);
    CHECK(refs == 1);

    b = std::move(a);
    CHECK(b.ksp() == raw_a);
    CHECK(a.ksp() == raw_b);

    // a now holds b's former handle and destroys it going out of scope;
    // nothing else references raw_b, so it must not leak
    CHECK(PetscObjectGetReference((PetscObject)raw_b, &refs) == 0);
    CHECK(refs == 1);
  }

  CHECK(MatDestroy(&A) == 0);
}

TEST_CASE("PETSc Mat re-assembly keeps zero entries in the pattern", "[petsc]")
{
  init_petsc();

  // Check both orderings documented on la::petsc::create_matrix.
  MPI_Comm comm = MPI_COMM_WORLD;
  constexpr std::int32_t n = 4;

  for (int bs : {1, 2})
  {
    auto map = std::make_shared<common::IndexMap>(comm, n);
    la::SparsityPattern sp(comm, {map, map}, {bs, bs});
    for (std::int32_t i = 0; i < n; ++i)
      for (std::int32_t j = 0; j < n; ++j)
        sp.insert(i, j);
    sp.finalize();

    // Diagonal-only values make every off-diagonal insertion zero.
    std::vector<PetscScalar> vals(bs * n * bs * n, 0);
    for (std::int32_t i = 0; i < bs * n; ++i)
      vals[bs * n * i + i] = 1.0 + i;

    std::vector<PetscInt> idx(bs * n);
    std::iota(idx.begin(), idx.end(), 0);

    auto fill = [&](Mat A)
    {
      CHECK(MatSetValuesLocal(A, idx.size(), idx.data(), idx.size(), idx.data(),
                              vals.data(), ADD_VALUES)
            == 0);
      CHECK(MatAssemblyBegin(A, MAT_FINAL_ASSEMBLY) == 0);
      CHECK(MatAssemblyEnd(A, MAT_FINAL_ASSEMBLY) == 0);
    };

    // 0: disabled, 1: enabled after first assembly, 2: enabled before.
    auto assemble = [&](int when) -> std::pair<double, double>
    {
      Mat A = la::petsc::create_matrix(comm, sp);
      if (when == 2)
        CHECK(MatSetOption(A, MAT_IGNORE_ZERO_ENTRIES, PETSC_TRUE) == 0);

      fill(A);
      if (when == 1)
        CHECK(MatSetOption(A, MAT_IGNORE_ZERO_ENTRIES, PETSC_TRUE) == 0);

      // Re-assemble as a time-dependent or non-linear problem would.
      CHECK(MatZeroEntries(A) == 0);
      fill(A);

      MatInfo info;
      CHECK(MatGetInfo(A, MAT_GLOBAL_SUM, &info) == 0);
      PetscReal norm;
      CHECK(MatNorm(A, NORM_FROBENIUS, &norm) == 0);
      CHECK(MatDestroy(&A) == 0);
      return {info.nz_used, norm};
    };

    const int size = dolfinx::MPI::size(comm);
    const double nnz_full = static_cast<double>(bs * n * bs * n * size);
    const double nnz_diag = static_cast<double>(bs * n * size);

    auto [nnz_plain, norm_plain] = assemble(0);
    auto [nnz_after, norm_after] = assemble(1);
    auto [nnz_before, norm_before] = assemble(2);

    // Enabling after the first assembly preserves the pattern.
    CHECK(nnz_plain == Catch::Approx(nnz_full));
    CHECK(nnz_after == Catch::Approx(nnz_full));
    CHECK(norm_after == Catch::Approx(norm_plain));

    // Enabling beforehand creates only the diagonal, with equal values.
    CHECK(nnz_before == Catch::Approx(nnz_diag));
    CHECK(norm_before == Catch::Approx(norm_plain));
  }
}

TEST_CASE("MATIS diagonal sums the contributions of the sharing ranks",
          "[petsc]")
{
  init_petsc();

  // A MATIS matrix holds an unassembled local matrix per rank, the
  // global operator being the sum of the local contributions. A rank
  // must therefore add a share of a diagonal value for every local row
  // it holds, rather than only for the rows it owns, or its local
  // matrix is singular where a row is shared. Adding 1/n on every
  // local row, n being the number of sharing ranks, must reproduce the
  // assembled matrix that adding 1 on the owned rows alone gives.
  MPI_Comm comm = MPI_COMM_WORLD;
  const int size = dolfinx::MPI::size(comm);
  const int rank = dolfinx::MPI::rank(comm);

  // Each rank owns n indices and ghosts the first index of every other
  // rank, so each of those is shared by all ranks
  constexpr std::int32_t n = 4;
  std::vector<std::int64_t> ghosts;
  std::vector<int> owners;
  for (int r = 0; r < size; ++r)
  {
    if (r != rank)
    {
      ghosts.push_back(static_cast<std::int64_t>(r) * n);
      owners.push_back(r);
    }
  }
  auto map = std::make_shared<common::IndexMap>(comm, n, ghosts, owners);

  std::vector<std::int32_t> owned(map->size_local());
  std::iota(owned.begin(), owned.end(), 0);
  std::vector<std::int32_t> local(map->size_local() + map->num_ghosts());
  std::iota(local.begin(), local.end(), 0);

  // Diagonal-only pattern over all local rows
  la::SparsityPattern sp(comm, {map, map}, {1, 1});
  for (std::int32_t i : local)
    sp.insert(i, i);
  sp.finalize();

  const std::vector<std::int32_t> nshare
      = common::num_sharing_ranks(*map, local, 1);

  // The test is only meaningful if a row is genuinely shared
  if (size > 1)
    CHECK(std::ranges::max(nshare) == size);

  std::vector<PetscScalar> diagonals(nshare.size());
  std::ranges::transform(nshare, diagonals.begin(), [](std::int32_t ni)
                         { return PetscScalar(1) / PetscScalar(ni); });

  // 1/n on every local row of a MATIS matrix
  Mat A_is = la::petsc::create_matrix(comm, sp, MATIS);
  PetscBool is_matis = PETSC_FALSE;
  CHECK(PetscObjectTypeCompare((PetscObject)A_is, MATIS, &is_matis) == 0);
  CHECK(is_matis == PETSC_TRUE);
  la::set_diagonal(la::petsc::Matrix::set_fn(A_is, ADD_VALUES), local,
                   std::span<const PetscScalar>(diagonals));
  CHECK(MatAssemblyBegin(A_is, MAT_FINAL_ASSEMBLY) == 0);
  CHECK(MatAssemblyEnd(A_is, MAT_FINAL_ASSEMBLY) == 0);

  // 1 on the owned rows of an AIJ matrix
  Mat A_aij = la::petsc::create_matrix(comm, sp, MATAIJ);
  la::set_diagonal(la::petsc::Matrix::set_fn(A_aij, ADD_VALUES), owned,
                   PetscScalar(1));
  CHECK(MatAssemblyBegin(A_aij, MAT_FINAL_ASSEMBLY) == 0);
  CHECK(MatAssemblyEnd(A_aij, MAT_FINAL_ASSEMBLY) == 0);

  // Sum the MATIS local matrices into an assembled matrix
  Mat A_sum = nullptr;
  CHECK(MatConvert(A_is, MATAIJ, MAT_INITIAL_MATRIX, &A_sum) == 0);

  // Compare the owned rows. Columns absent from a row are returned as
  // zero, so this compares the operators and not their patterns
  PetscInt r0 = 0, r1 = 0, N = 0;
  CHECK(MatGetOwnershipRange(A_aij, &r0, &r1) == 0);
  CHECK(MatGetSize(A_aij, nullptr, &N) == 0);
  std::vector<PetscInt> rows(r1 - r0), cols(N);
  std::iota(rows.begin(), rows.end(), r0);
  std::iota(cols.begin(), cols.end(), 0);

  std::vector<PetscScalar> v_sum(rows.size() * cols.size());
  std::vector<PetscScalar> v_aij(v_sum.size());
  CHECK(MatGetValues(A_sum, rows.size(), rows.data(), cols.size(), cols.data(),
                     v_sum.data())
        == 0);
  CHECK(MatGetValues(A_aij, rows.size(), rows.data(), cols.size(), cols.data(),
                     v_aij.data())
        == 0);
  for (std::size_t i = 0; i < v_sum.size(); ++i)
    CHECK(std::abs(v_sum[i] - v_aij[i]) < 100 * PETSC_SMALL);

  CHECK(MatDestroy(&A_is) == 0);
  CHECK(MatDestroy(&A_aij) == 0);
  CHECK(MatDestroy(&A_sum) == 0);
}

#endif
