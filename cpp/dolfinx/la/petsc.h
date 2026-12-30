// Copyright (C) 2004-2026 Johan Hoffman, Johan Jansson, Anders Logg,
// Garth N. Wells and Jack S. Hale
//
// This file is part of DOLFINx (https://www.fenicsproject.org)
//
// SPDX-License-Identifier:    LGPL-3.0-or-later

#pragma once

#ifdef HAS_PETSC

#include "Vector.h"
#include "utils.h"
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <dolfinx/common/petsc.h>
#include <dolfinx/common/types.h>
#include <functional>
#include <iterator>
#include <optional>
#include <petscksp.h>
#include <petscmat.h>
#include <petscvec.h>
#include <ranges>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace dolfinx::common
{
class IndexMap;
} // namespace dolfinx::common

namespace dolfinx::la
{
class SparsityPattern;

/// @brief PETSc linear algebra functions
namespace petsc
{
/// @brief Create PETSc vectors from the local data. The data is
/// copied into the PETSc vectors and is not shared. Each vector's
/// global size is determined by summing the corresponding local size
/// across all ranks in `comm`.
/// @note Caller is responsible for destroying the returned object
/// @param[in] comm The MPI communicator
/// @param[in] x The vector data owned by the calling rank
/// @return Array of PETSc vectors
std::vector<Vec>
create_vectors(MPI_Comm comm,
               const std::vector<std::span<const PetscScalar>>& x);

/// @brief Create a ghosted PETSc Vec.
/// @note Caller is responsible for destroying the returned object
/// @param[in] map The index map describing the parallel layout (by block)
/// @param[in] bs The block size
/// @returns A PETSc Vec
Vec create_vector(const common::IndexMap& map, int bs);

/// @brief Create a ghosted PETSc Vec from a local range and ghost
/// indices.
/// @note Caller is responsible for freeing the returned object
/// @param[in] comm The MPI communicator
/// @param[in] range The local ownership range (by blocks)
/// @param[in] ghosts Ghost blocks
/// @param[in] bs The block size. The total number of local entries is
/// `bs * (range[1] - range[0])`.
/// @returns A PETSc Vec
Vec create_vector(MPI_Comm comm, std::array<std::int64_t, 2> range,
                  std::span<const std::int64_t> ghosts, int bs);

/// @brief Create a PETSc Vec that wraps the data in an array.
/// @param[in] map The index map that describes the parallel layout of
/// the distributed vector (by block)
/// @param[in] bs Block size
/// @param[in] x The local part of the vector, including ghost entries.
/// Must have size at least `bs * (map.size_local() + map.num_ghosts())`.
/// @return A PETSc Vec object that shares the data in @p x
/// @note The array `x` must be kept alive to use the PETSc Vec object
/// @note The caller should call VecDestroy to free the return PETSc
/// vector
Vec create_vector_wrap(const common::IndexMap& map, int bs,
                       std::span<const PetscScalar> x);

/// @brief Create a PETSc Vec that wraps the data in an array.
/// @param[in] x The vector to be wrapped
/// @return A PETSc Vec object that shares the data in @p x
template <class V>
Vec create_vector_wrap(const la::Vector<V>& x)
{
  assert(x.index_map());
  return create_vector_wrap(*x.index_map(), x.bs(), x.array());
}

/// @brief Index sets addressing a stack of index maps in the calling
/// rank's local numbering.
///
/// Each set covers one map's owned *and ghost* entries, at the offset
/// that map occupies in the stack, so the sets address a rank's local
/// block of a stacked problem, such as a sub-block of a blocked matrix.
///
/// If `map[0]` has 7 local entries (owned plus ghost) and `map[1]` has
/// 4, then `IS[0] = {0, 1, 2, 3, 4, 5, 6}` and `IS[1] = {7, 8, 9, 10}`.
/// The sets are rank-private: every rank numbers from zero.
///
/// @see create_global_index_sets for sets that describe a field of the
/// distributed problem in global numbering.
///
/// @todo This function could take just the local sizes.
///
/// @note The caller is responsible for destruction of each IS.
///
/// @param[in] maps Index maps and corresponding block sizes.
/// @return One index set per map, created on `PETSC_COMM_SELF`.
std::vector<IS> create_index_sets(
    const std::vector<
        std::pair<std::reference_wrapper<const common::IndexMap>, int>>& maps);

/// @brief Index sets describing each field of a stack of index maps in
/// the global numbering of the stacked problem.
///
/// Each set covers one map's *owned* entries. Ghosts are excluded, as
/// each is owned by exactly one rank, so the sets of all ranks
/// partition the stacked problem. Preconditioners that split a problem
/// into fields, such as PCBDDC and PCFIELDSPLIT, take sets of this
/// form.
///
/// @see create_index_sets for rank-local sets that include ghosts.
///
/// @note The caller is responsible for destruction of each IS.
///
/// @param[in] maps Index maps and corresponding block sizes. All maps
/// must share a communicator.
/// @return One index set per map, created on the maps' communicator.
/// @throws std::invalid_argument If the maps do not share a
/// communicator.
std::vector<IS> create_global_index_sets(
    const std::vector<
        std::pair<std::reference_wrapper<const common::IndexMap>, int>>& maps);

/// Copy blocks from Vec into local arrays
std::vector<std::vector<PetscScalar>> get_local_vectors(
    const Vec x,
    const std::vector<
        std::pair<std::reference_wrapper<const common::IndexMap>, int>>& maps);

/// Scatter local vectors to Vec
void scatter_local_vectors(
    Vec x, const std::vector<std::span<const PetscScalar>>& x_b,
    const std::vector<
        std::pair<std::reference_wrapper<const common::IndexMap>, int>>& maps);

/// @brief Create a PETSc Mat. Caller is responsible for destroying the
/// returned object.
///
/// @note `MAT_IGNORE_ZERO_ENTRIES` skips exact-zero insertions. Enable it
/// before assembly to reduce storage only if the matrix is assembled
/// once. For re-assembly, enable it after the first full assembly so
/// initially zero entries remain in the sparsity pattern. Otherwise, a
/// later non-zero insertion can fail because
/// `MAT_NEW_NONZERO_ALLOCATION_ERR` is set.
///
/// @param[in] comm The MPI communicator
/// @param[in] sp The sparsity pattern that determines the layout and
/// non-zero structure of the matrix
/// @param[in] type The PETSc Mat type to create. If `std::nullopt` or
/// an empty string, the PETSc default is used.
/// @param[in] rlgmap Row local-to-global map to attach to the matrix.
/// If `std::nullopt`, a map is built from the row input index map of
/// `sp`.
/// @param[in] clgmap Column local-to-global map to attach to the
/// matrix. If `std::nullopt`, a map is built from the column input
/// index map of `sp`.
/// @note A supplied map must be created on `comm`; `MATIS` requires the
/// maps to share the matrix communicator.
Mat create_matrix(MPI_Comm comm, const SparsityPattern& sp,
                  std::optional<std::string_view> type = std::nullopt,
                  std::optional<ISLocalToGlobalMapping> rlgmap = std::nullopt,
                  std::optional<ISLocalToGlobalMapping> clgmap = std::nullopt);

/// @brief Create PETSc MatNullSpace. Caller is responsible for
/// destruction returned object.
/// @param[in] comm The MPI communicator
/// @param[in] basis The nullspace basis vectors
/// @return A PETSc nullspace object
MatNullSpace create_nullspace(MPI_Comm comm, std::span<const Vec> basis);

/// A simple wrapper for a PETSc vector pointer (Vec). Its main purpose
/// is to assist with memory/lifetime management of PETSc Vec objects.
///
/// Access the underlying PETSc Vec pointer using the function
/// Vector::vec() and use the full PETSc interface.
class Vector
{
public:
  /// @brief Create a vector.
  /// @note Collective
  /// @param[in] map Index map describing the parallel layout
  /// @param[in] bs the block size
  Vector(const common::IndexMap& map, int bs);

  // Delete copy constructor to avoid accidental copying of 'heavy' data
  Vector(const Vector& x) = delete;

  /// Move constructor
  Vector(Vector&& x) noexcept;

  /// @brief Create holder of a PETSc Vec object/pointer. The Vec x
  /// object should already be created. If inc_ref_count is true, the
  /// reference counter of the Vec object will be increased. The Vec
  /// reference count will always be decreased upon destruction of the
  /// PETScVector.
  ///
  /// @note Collective
  ///
  /// @param[in] x The PETSc Vec
  /// @param[in] inc_ref_count True if the reference count of `x` should
  /// be incremented
  Vector(Vec x, bool inc_ref_count);

  /// Destructor
  ~Vector();

  // Assignment operator (disabled)
  Vector& operator=(const Vector& x) = delete;

  /// Move Assignment operator
  Vector& operator=(Vector&& x) noexcept;

  /// @brief Create a copy of the vector.
  /// @note Collective
  Vector copy() const;

  /// Return global size of the vector
  std::int64_t size() const;

  /// Return local size of vector (belonging to the call rank)
  std::int32_t local_size() const;

  /// Return ownership range for calling rank
  std::array<std::int64_t, 2> local_range() const;

  /// Return MPI communicator
  MPI_Comm comm() const;

  /// Sets the prefix used by PETSc when searching the options database
  void set_options_prefix(std::string_view options_prefix);

  /// Returns the prefix used by PETSc when searching the options
  /// database
  std::string get_options_prefix() const;

  /// Call PETSc function VecSetFromOptions on the underlying Vec object
  void set_from_options();

  /// Return pointer to PETSc Vec object
  Vec vec() const;

private:
  // PETSc Vec pointer
  Vec _x;
};

/// It is a simple wrapper for a PETSc matrix pointer (Mat). Its main
/// purpose is to assist memory management of PETSc Mat objects.
///
/// For advanced usage, access the PETSc Mat pointer using the function
/// mat() and use the standard PETSc interface.
class Matrix
{
public:
  /// @brief Return a function with an interface for adding or inserting
  /// values into the matrix A (calls MatSetValuesLocal).
  ///
  /// The function satisfies la::MatSet. Its indices are scalar
  /// (unblocked) indices, so the data block sizes must be 1. This is
  /// checked in Debug builds only.
  ///
  /// @param[in] A The matrix to set values in
  /// @param[in] mode The PETSc insert mode (ADD_VALUES, INSERT_VALUES, ...)
  static auto set_fn(Mat A, InsertMode mode)
  {
    return
        [A, mode, cache = std::vector<PetscInt>()](
            const common::LocalIndexRange auto& rows, [[maybe_unused]] int bs0,
            const common::LocalIndexRange auto& cols, [[maybe_unused]] int bs1,
            std::span<const PetscScalar> vals) mutable -> int
    {
#ifndef NDEBUG
      if (bs0 != 1 or bs1 != 1)
        throw std::invalid_argument("set_fn requires data block size 1.");
#endif
      PetscErrorCode ierr;
#ifdef PETSC_USE_64BIT_INDICES
      cache.resize(std::ranges::size(rows) + std::ranges::size(cols));
      std::ranges::copy(rows, cache.begin());
      std::ranges::copy(cols,
                        std::next(cache.begin(), std::ranges::size(rows)));
      const PetscInt* _rows = cache.data();
      const PetscInt* _cols = cache.data() + std::ranges::size(rows);
      ierr = MatSetValuesLocal(A, std::ranges::size(rows), _rows,
                               std::ranges::size(cols), _cols, vals.data(),
                               mode);
#else
      ierr = MatSetValuesLocal(A, std::ranges::size(rows),
                               std::ranges::data(rows), std::ranges::size(cols),
                               std::ranges::data(cols), vals.data(), mode);
#endif

#ifndef NDEBUG
      common::petsc::check(ierr, "MatSetValuesLocal");
#endif
      return ierr;
    };
  }

  /// @brief Return a function with an interface for adding or
  /// inserting values into the matrix A using blocked indices (calls
  /// MatSetValuesBlockedLocal).
  ///
  /// The function satisfies la::MatSet. The data block sizes are
  /// ignored: PETSc uses the block size of `A`.
  ///
  /// @param[in] A The matrix to set values in
  /// @param[in] mode The PETSc insert mode (ADD_VALUES, INSERT_VALUES, ...)
  static auto set_block_fn(Mat A, InsertMode mode)
  {
    return [A, mode, cache = std::vector<PetscInt>()](
               const common::LocalIndexRange auto& rows, int,
               const common::LocalIndexRange auto& cols, int,
               std::span<const PetscScalar> vals) mutable -> int
    {
      PetscErrorCode ierr;
#ifdef PETSC_USE_64BIT_INDICES
      cache.resize(std::ranges::size(rows) + std::ranges::size(cols));
      std::ranges::copy(rows, cache.begin());
      std::ranges::copy(cols,
                        std::next(cache.begin(), std::ranges::size(rows)));
      const PetscInt* _rows = cache.data();
      const PetscInt* _cols = cache.data() + std::ranges::size(rows);
      ierr = MatSetValuesBlockedLocal(A, std::ranges::size(rows), _rows,
                                      std::ranges::size(cols), _cols,
                                      vals.data(), mode);
#else
      ierr = MatSetValuesBlockedLocal(
          A, std::ranges::size(rows), std::ranges::data(rows),
          std::ranges::size(cols), std::ranges::data(cols), vals.data(), mode);
#endif

#ifndef NDEBUG
      common::petsc::check(ierr, "MatSetValuesBlockedLocal");
#endif
      return ierr;
    };
  }

  /// @brief Return a function with an interface for adding or inserting
  /// blocked values to the matrix A using non-blocked insertion (calls
  /// MatSetValuesLocal).
  ///
  /// The function satisfies la::MatSet. It expands the blocked indices
  /// into non-blocked arrays using the data block sizes.
  ///
  /// @param[in] A The matrix to set values in
  /// @param[in] mode The PETSc insert mode (ADD_VALUES, INSERT_VALUES, ...)
  static auto set_block_expand_fn(Mat A, InsertMode mode)
  {
    return [A, mode, cache0 = std::vector<PetscInt>(),
            cache1 = std::vector<PetscInt>()](
               const common::LocalIndexRange auto& rows, la::BlockSize auto bs0,
               const common::LocalIndexRange auto& cols, la::BlockSize auto bs1,
               std::span<const PetscScalar> vals) mutable -> int
    {
      PetscErrorCode ierr;
      const std::int32_t* _rows = std::ranges::data(rows);
      const std::int32_t* _cols = std::ranges::data(cols);
      const std::size_t num_rows = std::ranges::size(rows);
      const std::size_t num_cols = std::ranges::size(cols);
      cache0.resize(bs0 * num_rows);
      cache1.resize(bs1 * num_cols);
      for (std::size_t i = 0; i < num_rows; ++i)
        for (int k = 0; k < bs0; ++k)
          cache0[bs0 * i + k] = bs0 * _rows[i] + k;

      for (std::size_t i = 0; i < num_cols; ++i)
        for (int k = 0; k < bs1; ++k)
          cache1[bs1 * i + k] = bs1 * _cols[i] + k;

      ierr = MatSetValuesLocal(A, cache0.size(), cache0.data(), cache1.size(),
                               cache1.data(), vals.data(), mode);
#ifndef NDEBUG
      common::petsc::check(ierr, "MatSetValuesLocal");
#endif
      return ierr;
    };
  }

  /// Create holder for a PETSc Mat object from a sparsity pattern
  Matrix(MPI_Comm comm, const SparsityPattern& sp,
         std::optional<std::string_view> type = std::nullopt);

  /// @brief Create holder of a PETSc Mat object/pointer. The Mat A object
  /// should already be created.
  /// @param[in] A PETSc Mat object, which must already have been
  /// created. The reference count of `A` is always decreased when this
  /// Matrix is destroyed.
  /// @param[in] inc_ref_count True if the reference count of `A` should
  /// be incremented.
  Matrix(Mat A, bool inc_ref_count);

  // Copy constructor (deleted)
  Matrix(const Matrix& A) = delete;

  /// Move constructor
  Matrix(Matrix&& A) noexcept;

  /// Destructor
  ~Matrix();

  // Assignment operator (deleted)
  Matrix& operator=(const Matrix& A) = delete;

  /// Move assignment operator
  Matrix& operator=(Matrix&& A) noexcept;

  /// Return number of rows and columns (num_rows, num_cols). PETSc
  /// returns -1 if size has not been set.
  std::array<std::int64_t, 2> size() const;

  /// @brief Initialize vector to be compatible with the matrix-vector
  /// product y = Ax. In the parallel case, size and layout are both
  /// important.
  ///
  /// @param[in] dim The dimension (axis): dim = 0 --> z = y, dim = 1
  /// --> z = x
  Vec create_vector(std::size_t dim) const;

  /// Return PETSc Mat pointer
  Mat mat() const;

  //--- Special PETSc Functions ---

  /// Sets the prefix used by PETSc when searching the options
  /// database
  void set_options_prefix(std::string_view options_prefix);

  /// Returns the prefix used by PETSc when searching the options
  /// database
  std::string get_options_prefix() const;

  /// Call PETSc function MatSetFromOptions on the PETSc Mat object
  void set_from_options();

private:
  // PETSc Mat pointer
  Mat _matA;
};

/// This class implements Krylov methods for linear systems of the form
/// Ax = b. It is a wrapper for the Krylov solvers of PETSc.
class KrylovSolver
{
public:
  /// @brief Create a Krylov solver.
  /// @param[in] comm MPI communicator.
  explicit KrylovSolver(MPI_Comm comm);

  /// @brief Create solver wrapper of a PETSc KSP object.
  /// @param[in] ksp PETSc KSP object, which must already have been
  /// created. The reference count of `ksp` is always decreased when this
  /// KrylovSolver is destroyed.
  /// @param[in] inc_ref_count True if the reference count of `ksp`
  /// should be incremented.
  KrylovSolver(KSP ksp, bool inc_ref_count);

  // Copy constructor (deleted)
  KrylovSolver(const KrylovSolver& solver) = delete;

  /// Move constructor
  KrylovSolver(KrylovSolver&& solver) noexcept;

  /// Destructor
  ~KrylovSolver();

  // Assignment operator (deleted)
  KrylovSolver& operator=(const KrylovSolver&) = delete;

  /// Move assignment
  KrylovSolver& operator=(KrylovSolver&& solver) noexcept;

  /// Set operator (Mat)
  void set_operator(const Mat A);

  /// Set operator and preconditioner matrix (Mat)
  void set_operators(const Mat A, const Mat P);

  /// @brief Solve linear system Ax = b (A^t x = b if `transpose` is
  /// true).
  ///
  /// Non-convergence is not treated as an error (a warning is
  /// logged); check the returned convergence reason.
  ///
  /// @return The PETSc convergence reason (positive on convergence,
  /// negative on divergence).
  [[nodiscard(
      "check the converged reason - positive on convergence, negative on "
      "divergence")]] KSPConvergedReason
  solve(Vec x, const Vec b, bool transpose = false);

  /// Sets the prefix used by PETSc when searching the PETSc options
  /// database
  void set_options_prefix(std::string_view options_prefix);

  /// Returns the prefix used by PETSc when searching the PETSc options
  /// database
  std::string get_options_prefix() const;

  /// Set options from PETSc options database
  void set_from_options() const;

  /// Return PETSc KSP pointer
  KSP ksp() const;

private:
  // PETSc solver pointer
  KSP _ksp;
};
} // namespace petsc
} // namespace dolfinx::la

#endif
