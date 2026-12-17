// Copyright (C) 2021-2026 Garth N. Wells and Chris N. Richardson
//
// This file is part of DOLFINx (https://www.fenicsproject.org)
//
// SPDX-License-Identifier:    LGPL-3.0-or-later

#pragma once

#include "SparsityPattern.h"
#include "Vector.h"
#include "matrix_csr_impl.h"
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <dolfinx/common/IndexMap.h>
#include <dolfinx/common/MPI.h>
#include <dolfinx/common/types.h>
#include <dolfinx/graph/AdjacencyList.h>
#include <format>
#include <functional>
#include <iterator>
#include <memory>
#include <mpi.h>
#include <numeric>
#include <ranges>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

// Define requirements on sparsity pattern required for MatrixCSR constructor
// allowing alternative implementations that can provide these essentials.
template <typename T>
concept SparsityImplementation = requires(T sp, int i) {
  { sp.graph() };
  requires std::forward_iterator<typename decltype(sp.graph().first)::iterator>;
  requires std::convertible_to<std::int32_t,
                               typename decltype(sp.graph().first)::value_type>;
  requires std::forward_iterator<
      typename decltype(sp.graph().second)::iterator>;
  requires std::convertible_to<
      std::int64_t, typename decltype(sp.graph().second)::value_type>;

  { sp.block_size(i) } -> std::same_as<int>;
  {
    sp.index_map(i)
  } -> std::same_as<std::shared_ptr<const dolfinx::common::IndexMap>>;
};

namespace dolfinx::la
{
/// @brief Modes for representing block structured matrices.
enum class BlockMode : int
{
  compact = 0, /// Each entry in the sparsity pattern of the matrix refers to a
               /// block of data of size (bs[0], bs[1]).
  expanded = 1 /// The sparsity pattern is expanded by (bs[0], bs[1]), and each
               /// matrix entry refers to one data item, i.e. the resulting
               /// matrix has a block size of (1, 1).
};

/// @brief Distributed sparse matrix using compressed sparse row
/// storage.
///
/// @warning The class is experimental and subject to change.
///
/// The matrix storage format is compressed sparse row, and is
/// partitioned by row across MPI ranks. The matrix can be assembled
/// into using the usual DOLFINx assembly routines. Matrix internal data
/// can be accessed for interfacing with other code.
///
/// @tparam Scalar Scalar type of matrix entries
/// @tparam Container Container type for storing matrix entries
/// @tparam ColContainer Column index container type
/// @tparam RowPtrContainer Row pointer container type
template <typename Scalar, typename Container = std::vector<Scalar>,
          typename ColContainer = std::vector<std::int32_t>,
          typename RowPtrContainer = std::vector<std::int64_t>>
class MatrixCSR
{
  static_assert(std::is_same_v<typename Container::value_type, Scalar>);
  static_assert(std::is_integral_v<typename ColContainer::value_type>);
  static_assert(std::is_integral_v<typename RowPtrContainer::value_type>);

  template <typename, typename, typename, typename>
  friend class MatrixCSR;

public:
  /// Scalar type
  using value_type = Scalar;

  /// Matrix entries container type
  using container_type = Container;

  /// Column index container type
  using column_container_type = ColContainer;

  /// Row pointer container type
  using rowptr_container_type = RowPtrContainer;

  /// @brief Insertion functor for setting values in a matrix. It is
  /// typically used in finite element assembly functions.
  ///
  /// Create a function to set values in a MatrixCSR. The function
  /// signature is `int mat_set_fn(rows, cols, std::span<const value_type>
  /// data)`, where `rows` and `cols` are common::LocalIndexRange, e.g.
  /// `std::span<const std::int32_t>` of static or dynamic extent. The rows and
  /// columns use process local indexing, and the given rows and columns must
  /// pre-exist in the sparsity pattern of the matrix. Insertion into "ghost"
  /// rows (in the ghost region of the row `IndexMap`) is permitted, so long as
  /// there are correct entries in the sparsity pattern.
  ///
  /// @note Using rows or columns which are not in the sparsity is
  /// undefined behaviour. Debug builds throw `std::out_of_range`.
  ///
  /// @note The data and matrix block sizes may differ. See set().
  ///
  /// @tparam BS0 Row block size of data for insertion
  /// @tparam BS1 Column block size of data for insertion
  ///
  /// @return Function for inserting values into `A`
  template <int BS0 = 1, int BS1 = 1>
  auto mat_set_values()
  {
    return mat_set_values(std::integral_constant<int, BS0>{},
                          std::integral_constant<int, BS1>{});
  }

  /// @brief Insertion functor for adding values to a matrix. It is
  /// typically used in finite element assembly functions.
  ///
  /// Create a function to add values to a MatrixCSR. The function
  /// signature is `int mat_add_fn(rows, cols, std::span<const value_type>
  /// data)`, where `rows` and `cols` are common::LocalIndexRange, e.g.
  /// `std::span<const std::int32_t>` of static or dynamic extent. The rows and
  /// columns use process local indexing, and the given rows and columns must
  /// pre-exist in the sparsity pattern of the matrix. Insertion into "ghost"
  /// rows (in the ghost region of the row `IndexMap`) is permitted, so long as
  /// there are correct entries in the sparsity pattern.
  ///
  /// @note Using rows or columns which are not in the sparsity is
  /// undefined behaviour. Debug builds throw `std::out_of_range`.
  ///
  /// @note The data and matrix block sizes may differ. See add().
  ///
  /// @tparam BS0 Row block size of data for insertion
  /// @tparam BS1 Column block size of data for insertion
  ///
  /// @return Function for inserting values into `A`
  template <int BS0 = 1, int BS1 = 1>
  auto mat_add_values()
  {
    return mat_add_values(std::integral_constant<int, BS0>{},
                          std::integral_constant<int, BS1>{});
  }

  /// @brief Insertion functor for setting values in a matrix, with the
  /// data block size given as an argument.
  ///
  /// As mat_set_values<BS0, BS1>(), which this is with
  /// `std::integral_constant` block sizes. With `int` block sizes, for
  /// sizes known only at run time, insertion is slower, so prefer
  /// compile-time block sizes where they are known.
  ///
  /// @param[in] bs0 Row block size of data for insertion
  /// @param[in] bs1 Column block size of data for insertion
  /// @return Function for inserting values into `A`
  auto mat_set_values(impl::BlockSizeArg auto bs0, impl::BlockSizeArg auto bs1)
  {
    return mat_insert_values<false>(bs0, bs1);
  }

  /// @brief Insertion functor for adding values to a matrix, with the
  /// data block size given as an argument.
  ///
  /// As mat_add_values<BS0, BS1>(), which this is with
  /// `std::integral_constant` block sizes. With `int` block sizes, for
  /// sizes known only at run time, insertion is slower, so prefer
  /// compile-time block sizes where they are known.
  ///
  /// @param[in] bs0 Row block size of data for insertion
  /// @param[in] bs1 Column block size of data for insertion
  /// @return Function for inserting values into `A`
  auto mat_add_values(impl::BlockSizeArg auto bs0, impl::BlockSizeArg auto bs1)
  {
    return mat_insert_values<true>(bs0, bs1);
  }

  /// @brief Create a distributed matrix.
  ///
  /// The structure of the matrix depends entirely on the input
  /// `SparsityPattern`, which must be finalized. The matrix storage is
  /// distributed Compressed Sparse Row: the matrix is distributed by
  /// row across processes, and on each process, there is a list of
  /// column indices and matrix entries for each row stored. This
  /// exactly matches the layout of the `SparsityPattern`. There is some
  /// overlap of matrix rows between processes to allow for independent
  /// Finite Element assembly, after which, the ghost rows should be
  /// sent to the row owning processes by calling `scatter_rev()`.
  ///
  /// @note The block size of the matrix is given by the block size of
  /// the input `SparsityPattern`.
  ///
  /// @param[in] p The sparsity pattern which describes the parallel
  /// distribution and the non-zero structure.
  /// @param[in] mode Block mode. When the block size is greater than
  /// one, the storage can be "compact" where each matrix entry refers
  /// to a block of data (stored row major), or "expanded" where each
  /// matrix entry is individual. In the "expanded" case, the sparsity
  /// is expanded for every entry in the block, and the block size of
  /// the matrix is set to `(1, 1)`.
  template <SparsityImplementation T>
  MatrixCSR(const T& p, BlockMode mode = BlockMode::compact);

  // Copy constructor (deleted). Copying deep-copies the matrix data and
  // duplicates the communicator, which is collective.
  MatrixCSR(const MatrixCSR& A) = delete;

  /// Move constructor
  /// @note A scatter in flight transfers to the new matrix, which must
  /// complete it with scatter_rev_end().
  MatrixCSR(MatrixCSR&& A) = default;

  /// Destructor
  ~MatrixCSR() = default;

  // Copy assignment (deleted). Same reasons as the copy constructor.
  MatrixCSR& operator=(const MatrixCSR& A) = delete;

  /// Move assignment
  /// @note A scatter in flight on `A` transfers to this matrix. Any
  /// scatter in flight on this matrix is dropped, so a prior
  /// scatter_rev_begin() on it must already have a matching
  /// scatter_rev_end().
  MatrixCSR& operator=(MatrixCSR&& A) = default;

  /// @brief Copy-convert matrix, possibly using to different container
  /// types.
  ///
  /// Examples of use for this constructor include copying a matrix to a
  /// different value type, or copying the matrix to a GPU.
  ///
  /// @tparam Scalar0 Scalar type of the matrix being copied.
  /// @tparam Container0 Data container type of the matrix being copied.
  /// @tparam ColContainer0 Column index container type of the matrix
  /// being copied.
  /// @tparam RowPtrContainer0 Row pointer container type of the matrix
  /// being copied.
  /// @param A Matrix to copy.
  template <typename Scalar0, typename Container0, typename ColContainer0,
            typename RowPtrContainer0>
  explicit MatrixCSR(
      const MatrixCSR<Scalar0, Container0, ColContainer0, RowPtrContainer0>& A)
      : _index_maps(A._index_maps), _block_mode(A.block_mode()),
        _bs(A.block_size()), _data(A._data.begin(), A._data.end()),
        _cols(A.cols().begin(), A.cols().end()),
        _row_ptr(A.row_ptr().begin(), A.row_ptr().end()),
        _off_diagonal_offset(A.off_diag_offset().begin(),
                             A.off_diag_offset().end()),
        _comm(A.comm()), _unpack_pos(A._unpack_pos),
        _val_send_disp(A._val_send_disp), _val_recv_disp(A._val_recv_disp),
        _ghost_row_to_rank(A._ghost_row_to_rank), _finalized(A._finalized)
  {
  }

  /// @deprecated Use `std::ranges::fill(A.values(), x)` instead.
  /// @brief Set all non-zero local entries to a value, including
  /// entries in ghost rows.
  /// @param[in] x The value to set non-zero matrix entries to
  [[deprecated("Use std::ranges::fill(A.values(), v) instead.")]]
  void set(value_type x)
  {
    check_not_finalized();
    std::ranges::fill(_data, x);
  }

  /// @brief Set values in the matrix.
  ///
  /// @note Only entries included in the sparsity pattern used to
  /// initialize the matrix can be set.
  /// @note All indices are local to the calling MPI rank and entries
  /// cannot be set in ghost rows.
  /// @note This should be called after `scatter_rev`. Using before
  /// `scatter_rev` will set the values correctly, but incoming values
  /// may get added to them during a subsequent reverse scatter
  /// operation.
  /// @tparam BS0 Data row block size
  /// @tparam BS1 Data column block size
  /// @param[in] x The `m` by `n` dense block of values (row-major) to
  /// set in the matrix
  /// @param[in] rows The row indices of `x`
  /// @param[in] cols The column indices of `x`
  template <int BS0, int BS1>
  void set(std::span<const value_type> x, std::span<const std::int32_t> rows,
           std::span<const std::int32_t> cols)
  {
    set(x, rows, cols, std::integral_constant<int, BS0>{},
        std::integral_constant<int, BS1>{});
  }

  /// @brief Set values in the matrix, with the data block size given as
  /// an argument.
  ///
  /// As set<BS0, BS1>(). The data block size may differ from the matrix
  /// block size. Insertion locates one entry per block when the matrix
  /// block size is `(bs0, bs1)` or `(1, 1)`, and otherwise one per
  /// scalar row and matrix block it spans.
  ///
  /// @param[in] x The `m` by `n` dense block of values (row-major) to
  /// set in the matrix
  /// @param[in] rows The row indices of `x`
  /// @param[in] cols The column indices of `x`
  /// @param[in] bs0 Data row block size, an `int` or a
  /// `std::integral_constant`
  /// @param[in] bs1 Data column block size, an `int` or a
  /// `std::integral_constant`
  /// @pre `bs0` and `bs1` are positive, which is checked in debug
  /// builds only, as insertion is in hot loops.
  void set(std::span<const value_type> x, std::span<const std::int32_t> rows,
           std::span<const std::int32_t> cols, impl::BlockSizeArg auto bs0,
           impl::BlockSizeArg auto bs1)
  {
    insert(
        x, rows, cols, [](value_type& y, const value_type& v) { y = v; }, bs0,
        bs1);
  }

  /// @brief Accumulate values in the matrix
  /// @note Only entries included in the sparsity pattern used to
  /// initialize the matrix can be accumulated into.
  /// @note All indices are local to the calling MPI rank and entries
  /// may go into ghost rows.
  /// @note Use `scatter_rev` after all entries have been added to send
  /// ghost rows to owners. Adding more entries after `scatter_rev` is
  /// allowed, but another call to `scatter_rev` will then be required.
  ///
  /// @tparam BS0 Row block size of data
  /// @tparam BS1 Column block size of data
  /// @param[in] x The `m` by `n` dense block of values (row-major) to
  /// add to the matrix
  /// @param[in] rows The row indices of `x`
  /// @param[in] cols The column indices of `x`
  template <int BS0 = 1, int BS1 = 1>
  void add(std::span<const value_type> x, std::span<const std::int32_t> rows,
           std::span<const std::int32_t> cols)
  {
    add(x, rows, cols, std::integral_constant<int, BS0>{},
        std::integral_constant<int, BS1>{});
  }

  /// @brief Accumulate values in the matrix, with the data block size
  /// given as an argument.
  ///
  /// As add<BS0, BS1>(). The data block size may differ from the matrix
  /// block size. Insertion locates one entry per block when the matrix
  /// block size is `(bs0, bs1)` or `(1, 1)`, and otherwise one per
  /// scalar row and matrix block it spans.
  ///
  /// @param[in] x The `m` by `n` dense block of values (row-major) to
  /// add to the matrix
  /// @param[in] rows The row indices of `x`
  /// @param[in] cols The column indices of `x`
  /// @param[in] bs0 Data row block size, an `int` or a
  /// `std::integral_constant`
  /// @param[in] bs1 Data column block size, an `int` or a
  /// `std::integral_constant`
  /// @pre `bs0` and `bs1` are positive, which is checked in debug
  /// builds only, as insertion is in hot loops.
  void add(std::span<const value_type> x, std::span<const std::int32_t> rows,
           std::span<const std::int32_t> cols, impl::BlockSizeArg auto bs0,
           impl::BlockSizeArg auto bs1)
  {
    insert(
        x, rows, cols, [](value_type& y, const value_type& v) { y += v; }, bs0,
        bs1);
  }

  /// Number of local rows excluding ghost rows
  std::int32_t num_owned_rows() const { return _index_maps[0]->size_local(); }

  /// Number of local rows including ghost rows
  std::int32_t num_all_rows() const { return _row_ptr.size() - 1; }

  /// @brief Copy to a dense matrix.
  /// @note This function is typically used for debugging and not used
  /// in production.
  /// @note Ghost rows are also returned, and these can be truncated
  /// manually by using num_owned_rows() if required.
  /// @note If the block size is greater than 1, the entries are
  /// expanded.
  /// @return Dense copy of the part of the matrix on the calling rank.
  /// Storage is row-major.
  std::vector<value_type> to_dense() const
  {
    const std::size_t nrows = num_all_rows();
    const std::size_t ncols = _index_maps[1]->size_global();
    std::vector<value_type> A(nrows * ncols * _bs[0] * _bs[1], value_type(0));
    for (std::size_t r = 0; r < nrows; ++r)
    {
      for (std::int32_t j = _row_ptr[r]; j < _row_ptr[r + 1]; ++j)
      {
        for (int i0 = 0; i0 < _bs[0]; ++i0)
        {
          for (int i1 = 0; i1 < _bs[1]; ++i1)
          {
            std::array<std::int32_t, 1> local_col{_cols[j]};
            std::array<std::int64_t, 1> global_col{0};
            _index_maps[1]->local_to_global(local_col, global_col);
            A[(r * _bs[0] + i0) * ncols * _bs[1] + global_col[0] * _bs[1] + i1]
                = _data[j * _bs[0] * _bs[1] + i0 * _bs[1] + i1];
          }
        }
      }
    }

    return A;
  }

  /// @brief Transfer ghost row data to the owning ranks accumulating
  /// received values on the owned rows, and zeroing any existing data
  /// in ghost rows.
  ///
  /// This process is analogous to `scatter_rev` for `Vector` except
  /// that the values are always accumulated on the owning process.
  void scatter_rev()
  {
    scatter_rev_begin();
    scatter_rev_end();
  }

  /// @brief Begin transfer of ghost row data to owning ranks, where it
  /// will be accumulated into existing owned rows.
  ///
  /// @note Calls to this function must be followed by
  /// MatrixCSR::scatter_rev_end(). Between the two calls matrix values
  /// must not be changed.
  ///
  /// @note This function does not change the matrix data. Data update
  /// only occurs with `scatter_rev_end()`.
  void scatter_rev_begin()
  {
    check_not_finalized();
    const std::int32_t local_size0 = _index_maps[0]->size_local();
    const std::int32_t num_ghosts0 = _index_maps[0]->num_ghosts();
    const int bs2 = _bs[0] * _bs[1];

    // For each ghost row, pack and send values to send to neighborhood
    std::vector<int> insert_pos = _val_send_disp;
    _ghost_value_data.resize(_val_send_disp.back());
    for (int i = 0; i < num_ghosts0; ++i)
    {
      int rank = _ghost_row_to_rank[i];

      // Get position in send buffer to place data to send to this
      // neighbour
      std::int32_t val_pos = insert_pos[rank];
      std::copy(std::next(_data.data(), _row_ptr[local_size0 + i] * bs2),
                std::next(_data.data(), _row_ptr[local_size0 + i + 1] * bs2),
                std::next(_ghost_value_data.begin(), val_pos));
      insert_pos[rank]
          += bs2 * (_row_ptr[local_size0 + i + 1] - _row_ptr[local_size0 + i]);
    }

    _ghost_value_data_in.resize(_val_recv_disp.back());

    // Compute data sizes for send and receive from displacements
    std::vector<int> val_send_count(_val_send_disp.size() - 1);
    std::adjacent_difference(std::next(_val_send_disp.begin()),
                             _val_send_disp.end(), val_send_count.begin());

    std::vector<int> val_recv_count(_val_recv_disp.size() - 1);
    std::adjacent_difference(std::next(_val_recv_disp.begin()),
                             _val_recv_disp.end(), val_recv_count.begin());

    // impl::data_ptr extracts a raw pointer from container::data(),
    // handling both host (std::vector) and device containers
    // (thrust::device_vector, whose data() returns a fancy pointer).
    int status = MPI_Ineighbor_alltoallv(
        impl::data_ptr(_ghost_value_data), val_send_count.data(),
        _val_send_disp.data(), dolfinx::MPI::mpi_t<value_type>,
        impl::data_ptr(_ghost_value_data_in), val_recv_count.data(),
        _val_recv_disp.data(), dolfinx::MPI::mpi_t<value_type>, _comm.comm(),
        &_request.request());
    dolfinx::MPI::check_error(_comm.comm(), status);
  }

  /// @brief End transfer of ghost row data to owning ranks.
  /// @note Must be preceded by MatrixCSR::scatter_rev_begin().
  /// @note Matrix data received from other processes will be
  /// accumulated into locally owned rows, and ghost rows will be
  /// zeroed.
  void scatter_rev_end()
  {
    check_not_finalized();
    int status = MPI_Wait(&_request.request(), MPI_STATUS_IGNORE);
    dolfinx::MPI::check_error(_comm.comm(), status);

    _ghost_value_data.clear();
    _ghost_value_data.shrink_to_fit();

    // Add to local rows
    int bs2 = _bs[0] * _bs[1];
    assert(_ghost_value_data_in.size() == _unpack_pos.size() * bs2);
    for (std::size_t i = 0; i < _unpack_pos.size(); ++i)
      for (int j = 0; j < bs2; ++j)
        _data[_unpack_pos[i] * bs2 + j] += _ghost_value_data_in[i * bs2 + j];

    _ghost_value_data_in.clear();
    _ghost_value_data_in.shrink_to_fit();

    // Set ghost row data to zero
    std::int32_t local_size0 = _index_maps[0]->size_local();
    std::fill(std::next(_data.begin(), _row_ptr[local_size0] * bs2),
              _data.end(), 0);
  }

  /// @brief Compute the Frobenius norm squared across all processes.
  ///
  /// @note MPI Collective
  double squared_norm() const
  {
    const std::size_t num_owned_rows = _index_maps[0]->size_local();
    const int bs2 = _bs[0] * _bs[1];
    assert(num_owned_rows < _row_ptr.size());
    double norm_sq_local = std::accumulate(
        _data.cbegin(),
        std::next(_data.cbegin(), _row_ptr[num_owned_rows] * bs2), double(0),
        [](auto norm, value_type y) { return norm + std::norm(y); });
    double norm_sq;
    MPI_Allreduce(&norm_sq_local, &norm_sq, 1, MPI_DOUBLE, MPI_SUM,
                  _comm.comm());
    return norm_sq;
  }

  /// @brief Compute the product `y += Ax`.
  ///
  /// The vectors `x` and `y` must have parallel layouts that are
  /// compatible with `A`. In detail, `x` must have the same `IndexMap` as
  /// the matrix columns, `A.index_map(1)` and `y` must have the same owned
  /// indices as the matrix rows in `A.index_map(0)`. Only owned entries of `y`
  /// are updated, so any ghost entries of `y` are not affected.
  ///
  /// @param[in] x Vector to apply `A` to.
  /// @param[in,out] y Vector to accumulate the result into.
  void mult(Vector<value_type>& x, Vector<value_type>& y) const;

  /// @brief Compute the product `y += A^T x`.
  ///
  /// Performs the distributed sparse matrix–vector product with the
  /// *transpose* of the matrix.  The computation is split into two phases:
  ///
  /// 1. **Off-diagonal phase** — contributions from the off-diagonal block
  ///    (ghost columns of A, i.e. columns owned by remote ranks) are
  ///    accumulated into the ghost region of `y`.  The ghost entries of
  ///    `y` are zeroed before this phase so that stale values do not
  ///    pollute the result.  A reverse scatter (`scatter_rev`) then
  ///    reduces those ghost contributions back to the owning ranks.
  ///
  /// 2. **Diagonal phase** — contributions from the diagonal block
  ///    (locally owned columns of A) are accumulated into the owned
  ///    entries of `y`.
  ///
  /// **Layout requirements:**
  /// - `x` must share the same `IndexMap` as the matrix *rows*,
  ///   `A.index_map(0)`.
  /// - `y` must share the same *owned* indices as the matrix *columns*,
  ///   `A.index_map(1)`.  Only owned entries of `y` are meaningful after
  ///   the call; ghost entries are used as scratch and left in an
  ///   unspecified state.
  ///
  /// @note `y` is accumulated *into* (not overwritten) on the owned
  ///       entries.  Zero `y` before the first call if a fresh result is
  ///       required.
  ///
  /// @param[in]     x Vector to apply `A^T` to; must cover the row space of A.
  /// @param[in,out] y Vector accumulated into; covers the column space of A.
  void multT(Vector<value_type>& x, Vector<value_type>& y) const;

  /// @brief Get MPI communicator that matrix is defined on.
  MPI_Comm comm() const { return _comm.comm(); }

  /// @brief Index map for the row or column space.
  ///
  /// The row index map contains ghost entries for rows which may be
  /// inserted into and the column index map contains all local and
  /// ghost columns that may exist in the owned rows.
  ///
  /// @return Row (0) or column (1) index map.
  std::shared_ptr<const common::IndexMap> index_map(int dim) const
  {
    return _index_maps.at(dim);
  }

  /// @brief Get local data values.
  /// @note Includes ghost values.
  container_type& values() { return _data; }

  /// @brief Get local values (const version).
  /// @note Includes ghost values
  const container_type& values() const { return _data; }

  /// @brief Get local row pointers.
  /// @note Includes pointers to ghost rows
  const rowptr_container_type& row_ptr() const { return _row_ptr; }

  /// Get local column indices
  /// @note Includes columns in ghost rows
  const column_container_type& cols() const { return _cols; }

  /// @brief Get the start of off-diagonal (unowned columns) on each
  /// row, allowing the matrix to be split (virtually) into two parts.
  ///
  /// Operations (such as matrix-vector multiply) between the owned
  /// parts of the matrix and vector can then be performed separately
  /// from operations on the unowned parts.
  ///
  /// @note Includes ghost rows, which should be 'truncated' by the
  /// caller if not required.
  const rowptr_container_type& off_diag_offset() const
  {
    return _off_diagonal_offset;
  }

  /// @brief Get block sizes.
  /// @return Block sizes for rows (0) and columns (1).
  std::array<int, 2> block_size() const { return _bs; }

  /// @brief Get 'block mode'.
  BlockMode block_mode() const { return _block_mode; }

  /// @brief Remove any zero entries in the matrix data.
  ///
  /// For a blocked matrix (block_size(0) * block_size(1) > 1), a block
  /// is only removed if *all* of its entries are within tolerance of
  /// zero. If any entry in the block exceeds the tolerance, the whole
  /// block is retained unchanged, since a block shares a single column
  /// index/sparsity entry and cannot be partially removed.
  ///
  /// @note This is a terminal, finalizing operation: it reduces the
  /// matrix's sparsity, which invalidates the precomputed scatter_rev
  /// communication pattern for ghost rows. After calling this, the
  /// matrix must not be modified further -- calling `add()`, `set()`,
  /// `scatter_rev_begin()`, `scatter_rev_end()`, or `scatter_rev()`
  /// (bound to Python as `scatter_reverse()`) will throw. Only call
  /// this once, after the matrix is fully assembled (i.e. after the
  /// final `scatter_rev()`).
  ///
  /// @param[in] tol Tolerance for considering a value to be zero.
  void eliminate_zeros(value_type tol = 0)
  {
    // Remove any zero entries (blocks, where all entries in the block
    // are within tolerance of zero) in data, and update the column
    // indices and row pointers accordingly.
    const std::size_t bs2 = _bs[0] * _bs[1];

    // True if every entry of the block starting at block index j is
    // within tolerance of zero, i.e. the whole block can be dropped.
    auto is_zero_block = [this, bs2, tol](std::int64_t j)
    {
      return std::all_of(std::next(_data.begin(), j * bs2),
                         std::next(_data.begin(), (j + 1) * bs2),
                         [tol](value_type x)
                         { return std::abs(x) <= std::abs(tol); });
    };

    std::int64_t ptr_out = 0;
    std::vector<std::int64_t> new_row_ptr = {0};
    std::vector<std::int64_t> new_off_diagonal_offset;
    new_row_ptr.reserve(_row_ptr.size());
    new_off_diagonal_offset.reserve(_off_diagonal_offset.size());
    for (std::size_t i = 0; i < _row_ptr.size() - 1; ++i)
    {
      for (std::int64_t j = _row_ptr[i]; j < _off_diagonal_offset[i]; ++j)
      {
        if (!is_zero_block(j))
        {
          _cols[ptr_out] = _cols[j];
          std::copy_n(std::next(_data.begin(), j * bs2), bs2,
                      std::next(_data.begin(), ptr_out * bs2));
          ++ptr_out;
        }
      }
      new_off_diagonal_offset.push_back(ptr_out);
      for (std::int64_t j = _off_diagonal_offset[i]; j < _row_ptr[i + 1]; ++j)
      {
        if (!is_zero_block(j))
        {
          _cols[ptr_out] = _cols[j];
          std::copy_n(std::next(_data.begin(), j * bs2), bs2,
                      std::next(_data.begin(), ptr_out * bs2));
          ++ptr_out;
        }
      }
      new_row_ptr.push_back(ptr_out);
    }
    _data.resize(ptr_out * bs2);
    _cols.resize(ptr_out);
    _row_ptr = new_row_ptr;
    _off_diagonal_offset = new_off_diagonal_offset;
    _finalized = true;
  }

private:
  // Parallel distribution of the rows and columns
  std::array<std::shared_ptr<const common::IndexMap>, 2> _index_maps;

  // Block mode (compact or expanded)
  BlockMode _block_mode;

  // Block sizes
  std::array<int, 2> _bs;

  // Matrix data
  container_type _data;
  column_container_type _cols;
  rowptr_container_type _row_ptr;

  // Start of off-diagonal (unowned columns) on each row
  rowptr_container_type _off_diagonal_offset;

  // Communicator with neighborhood (ghost->owner communicator for rows)
  dolfinx::MPI::Comm _comm;

  // -- Precomputed data for scatter_rev/update

  // Request for a scatter in flight. Transfers on move, so that the
  // moved-from matrix does not name the target's request.
  dolfinx::MPI::Request _request;

  // Position in _data to add received data
  std::vector<std::size_t> _unpack_pos;

  // Displacements for alltoall for each neighbor when sending and
  // receiving
  std::vector<int> _val_send_disp, _val_recv_disp;

  // Ownership of each row, by neighbor (for the neighbourhood defined
  // on _comm)
  std::vector<int> _ghost_row_to_rank;

  // Temporary stores for data during non-blocking communication
  container_type _ghost_value_data;
  container_type _ghost_value_data_in;

  // Set by eliminate_zeros(). Once true, the sparsity may have been
  // reduced and the precomputed scatter_rev communication pattern
  // (_unpack_pos, _val_send_disp, _val_recv_disp) is no longer valid,
  // so further modification of the matrix is disallowed.
  bool _finalized = false;

  // Throw if the matrix has been finalized by eliminate_zeros().
  void check_not_finalized() const
  {
    if (_finalized)
    {
      throw std::runtime_error(
          "MatrixCSR has been finalized by eliminate_zeros() and can no "
          "longer be modified or scattered.");
    }
  }

  // Throw if a data block size is not positive.
  static void check_block_size(int bs0, int bs1)
  {
    if (bs0 < 1 or bs1 < 1)
    {
      throw std::invalid_argument(
          std::format("Invalid data block size ({}, {})", bs0, bs1));
    }
  }

  // Combine x into the matrix entries by op(entry, value), dispatching
  // on the matrix and data block sizes. Implements set() and add().
  void insert(std::span<const value_type> x, std::span<const std::int32_t> rows,
              std::span<const std::int32_t> cols, auto op,
              impl::BlockSizeArg auto bs0, impl::BlockSizeArg auto bs1)
  {
    check_not_finalized();
    auto b0 = impl::int_block_size(bs0);
    auto b1 = impl::int_block_size(bs1);
#ifndef NDEBUG
    check_block_size(b0, b1);
#endif

    assert(x.size() == rows.size() * cols.size() * b0 * b1);
    if (_bs[0] == b0 and _bs[1] == b1)
    {
      impl::insert_csr(_data, _cols, _row_ptr, x, rows, cols, op, b0, b1);
    }
    else if (_bs[0] == 1 and _bs[1] == 1)
    {
      // Blocked data in a regular CSR matrix (_bs[0]=1, _bs[1]=1)
      impl::insert_blocked_csr(_data, _cols, _row_ptr, x, rows, cols, op, b0,
                               b1);
    }
    else
    {
      // Data in a blocked CSR matrix of another block size
      impl::insert_nonblocked_csr(_data, _cols, _row_ptr, x, rows, cols, op,
                                  _bs[0], _bs[1], b0, b1);
    }
  }

  // Insertion functor calling add() (Add = true) or set().
  template <bool Add>
  auto mat_insert_values(impl::BlockSizeArg auto bs0,
                         impl::BlockSizeArg auto bs1)
  {
    check_block_size(bs0, bs1);
    return [this, bs0, bs1](const common::LocalIndexRange auto& rows,
                            const common::LocalIndexRange auto& cols,
                            std::span<const value_type> data) -> int
    {
      std::span<const std::int32_t> r(std::ranges::data(rows),
                                      std::ranges::size(rows));
      std::span<const std::int32_t> c(std::ranges::data(cols),
                                      std::ranges::size(cols));
      if constexpr (Add)
        this->add(data, r, c, bs0, bs1);
      else
        this->set(data, r, c, bs0, bs1);
      return 0;
    };
  }
};
//-----------------------------------------------------------------------------

/** @copydoc MatrixCSR::MatrixCSR */
template <typename U, typename V, typename W, typename X>
template <SparsityImplementation SparsityType>
MatrixCSR<U, V, W, X>::MatrixCSR(const SparsityType& p, BlockMode mode)
    : _index_maps({p.index_map(0), p.index_map(1)}), _block_mode(mode),
      _bs({p.block_size(0), p.block_size(1)}),
      _data(p.graph().first.size() * _bs[0] * _bs[1], 0),
      _cols(p.graph().first.begin(), p.graph().first.end()),
      _row_ptr(p.graph().second.begin(), p.graph().second.end()),
      _comm(MPI_COMM_NULL)
{
  if (_block_mode == BlockMode::expanded)
  {
    // Rebuild IndexMaps
    for (int i = 0; i < 2; ++i)
    {
      auto im = _index_maps[i];
      std::int32_t size_local = im->size_local() * _bs[i];
      std::span ghost_i = im->ghosts();
      std::vector<std::int64_t> ghosts;
      const std::vector<int> ghost_owner_i(im->owners().begin(),
                                           im->owners().end());
      std::vector<int> src_rank;
      for (std::size_t j = 0; j < ghost_i.size(); ++j)
      {
        for (int k = 0; k < _bs[i]; ++k)
        {
          ghosts.push_back(ghost_i[j] * _bs[i] + k);
          src_rank.push_back(ghost_owner_i[j]);
        }
      }

      std::array<std::vector<int>, 2> src_dest0
          = {std::vector(_index_maps[i]->src().begin(),
                         _index_maps[i]->src().end()),
             std::vector(_index_maps[i]->dest().begin(),
                         _index_maps[i]->dest().end())};
      _index_maps[i] = std::make_shared<common::IndexMap>(
          _index_maps[i]->comm(), size_local, src_dest0, ghosts, src_rank);
    }

    // Convert sparsity pattern and set _bs to 1

    column_container_type new_cols;
    new_cols.reserve(_data.size());
    rowptr_container_type new_row_ptr{0};
    new_row_ptr.reserve(_row_ptr.size() * _bs[0]);
    std::span<const std::int32_t> num_diag_nnz = p.off_diagonal_offsets();
    for (std::size_t i = 0; i < _row_ptr.size() - 1; ++i)
    {
      // Repeat row _bs[0] times
      for (int q0 = 0; q0 < _bs[0]; ++q0)
      {
        _off_diagonal_offset.push_back(new_row_ptr.back()
                                       + num_diag_nnz[i] * _bs[1]);
        for (auto j = _row_ptr[i]; j < _row_ptr[i + 1]; ++j)
        {
          for (int q1 = 0; q1 < _bs[1]; ++q1)
            new_cols.push_back(_cols[j] * _bs[1] + q1);
        }
        new_row_ptr.push_back(new_cols.size());
      }
    }
    _cols = new_cols;
    _row_ptr = new_row_ptr;
    _bs[0] = 1;
    _bs[1] = 1;
  }
  else
  {
    // Compute off-diagonal offset for each row (compact)
    std::span<const std::int32_t> num_diag_nnz = p.off_diagonal_offsets();
    _off_diagonal_offset.reserve(num_diag_nnz.size());
    std::ranges::transform(num_diag_nnz, _row_ptr,
                           std::back_inserter(_off_diagonal_offset),
                           std::plus{});
  }

  // Some short-hand
  std::array local_size
      = {_index_maps[0]->size_local(), _index_maps[1]->size_local()};
  std::array local_range
      = {_index_maps[0]->local_range(), _index_maps[1]->local_range()};
  std::span ghosts1 = _index_maps[1]->ghosts();

  std::span ghosts0 = _index_maps[0]->ghosts();
  std::span src_ranks = _index_maps[0]->src();
  std::span dest_ranks = _index_maps[0]->dest();

  // Create neighbourhood communicator (owner <- ghost)
  MPI_Comm comm;
  MPI_Dist_graph_create_adjacent(_index_maps[0]->comm(), dest_ranks.size(),
                                 dest_ranks.data(), MPI_UNWEIGHTED,
                                 src_ranks.size(), src_ranks.data(),
                                 MPI_UNWEIGHTED, MPI_INFO_NULL, false, &comm);
  _comm = dolfinx::MPI::Comm(comm, false);

  // Build map from ghost row index position to owning (neighborhood)
  // rank
  _ghost_row_to_rank.reserve(_index_maps[0]->owners().size());
  for (int r : _index_maps[0]->owners())
  {
    auto it = std::ranges::lower_bound(src_ranks, r);
    assert(it != src_ranks.end() and *it == r);
    std::size_t pos = std::ranges::distance(src_ranks.begin(), it);
    _ghost_row_to_rank.push_back(pos);
  }

  // Compute size of data to send to each neighbor
  std::vector<std::int32_t> data_per_proc(src_ranks.size(), 0);
  for (std::size_t i = 0; i < _ghost_row_to_rank.size(); ++i)
  {
    assert(_ghost_row_to_rank[i] < (int)data_per_proc.size());
    std::size_t pos = local_size[0] + i;
    data_per_proc[_ghost_row_to_rank[i]] += _row_ptr[pos + 1] - _row_ptr[pos];
  }

  // Compute send displacements
  _val_send_disp.resize(src_ranks.size() + 1, 0);
  std::partial_sum(data_per_proc.begin(), data_per_proc.end(),
                   std::next(_val_send_disp.begin()));

  // For each ghost row, pack and send indices to neighborhood
  std::vector<std::int64_t> ghost_index_data(2 * _val_send_disp.back());
  {
    std::vector<int> insert_pos = _val_send_disp;
    for (std::size_t i = 0; i < _ghost_row_to_rank.size(); ++i)
    {
      int rank = _ghost_row_to_rank[i];
      std::int32_t row_id = local_size[0] + i;
      for (int j = _row_ptr[row_id]; j < _row_ptr[row_id + 1]; ++j)
      {
        // Get position in send buffer
        std::int32_t idx_pos = 2 * insert_pos[rank];

        // Pack send data (row, col) as global indices
        ghost_index_data[idx_pos] = ghosts0[i];
        if (std::int32_t col_local = _cols[j]; col_local < local_size[1])
          ghost_index_data[idx_pos + 1] = col_local + local_range[1][0];
        else
          ghost_index_data[idx_pos + 1] = ghosts1[col_local - local_size[1]];

        insert_pos[rank] += 1;
      }
    }
  }

  // Communicate data with neighborhood
  std::vector<std::int64_t> ghost_index_array;
  std::vector<int> recv_disp;
  {
    std::vector<int> send_sizes;
    std::ranges::transform(data_per_proc, std::back_inserter(send_sizes),
                           [](auto x) { return 2 * x; });

    std::vector<int> recv_sizes(dest_ranks.size());
    send_sizes.reserve(1);
    recv_sizes.reserve(1);
    MPI_Neighbor_alltoall(send_sizes.data(), 1, MPI_INT, recv_sizes.data(), 1,
                          MPI_INT, _comm.comm());

    // Build send/recv displacement
    std::vector<int> send_disp{0};
    std::partial_sum(send_sizes.begin(), send_sizes.end(),
                     std::back_inserter(send_disp));
    recv_disp = {0};
    std::partial_sum(recv_sizes.begin(), recv_sizes.end(),
                     std::back_inserter(recv_disp));

    ghost_index_array.resize(recv_disp.back());
    MPI_Neighbor_alltoallv(ghost_index_data.data(), send_sizes.data(),
                           send_disp.data(), MPI_INT64_T,
                           ghost_index_array.data(), recv_sizes.data(),
                           recv_disp.data(), MPI_INT64_T, _comm.comm());
  }

  // Store receive displacements for future use, when transferring
  // data values
  _val_recv_disp.resize(recv_disp.size());
  int bs2 = _bs[0] * _bs[1];
  std::ranges::transform(recv_disp, _val_recv_disp.begin(),
                         [&bs2](auto d) { return bs2 * d / 2; });
  std::ranges::transform(_val_send_disp, _val_send_disp.begin(),
                         [&bs2](auto d) { return d * bs2; });

  // Global-to-local map for ghost columns
  std::vector<std::pair<std::int64_t, std::int32_t>> global_to_local;
  global_to_local.reserve(ghosts1.size());
  for (std::int64_t idx : ghosts1)
    global_to_local.push_back({idx, global_to_local.size() + local_size[1]});
  std::ranges::sort(global_to_local);

  // Compute location in which data for each index should be stored
  // when received
  for (std::size_t i = 0; i < ghost_index_array.size(); i += 2)
  {
    // Row must be on this process
    std::int32_t local_row = ghost_index_array[i] - local_range[0][0];
    assert(local_row >= 0 and local_row < local_size[0]);

    // Column may be owned or unowned
    std::int32_t local_col = ghost_index_array[i + 1] - local_range[1][0];
    if (local_col < 0 or local_col >= local_size[1])
    {
      auto it = std::ranges::lower_bound(
          global_to_local, std::pair(ghost_index_array[i + 1], -1),
          [](auto a, auto b) { return a.first < b.first; });
      assert(it != global_to_local.end()
             and it->first == ghost_index_array[i + 1]);
      local_col = it->second;
    }
    // Find position of column index and insert data
    std::size_t row_end = _row_ptr[local_row + 1];
    std::size_t d
        = impl::csr_position(_cols, _row_ptr[local_row], row_end, local_col);
    assert(d != row_end);
    _unpack_pos.push_back(d);
  }

  _unpack_pos.shrink_to_fit();
}
//-----------------------------------------------------------------------------

// The matrix A is distributed across P  processes by blocks of rows:
//  A = |   A_0  |
//      |   A_1  |
//      |   ...  |
//      |  A_P-1 |
//
// Each submatrix A_i is owned by a single process "i" and can be further
// decomposed into diagonal (Ai[0]) and off diagonal (Ai[1]) blocks:
//  Ai = |Ai[0] Ai[1]|
//
// If A is square, the diagonal block Ai[0] is also square and contains
// only owned columns and rows. The block Ai[1] contains ghost columns
// (unowned dofs).

// Likewise, a local vector x can be decomposed into owned and ghost blocks:
// xi = |   x[0]  |
//      |   x[1]  |
//
// So the product y = Ax can be computed into two separate steps:
//  y[0] = |Ai[0] Ai[1]| |   x[0]  | = Ai[0] x[0] + Ai[1] x[1]
//                       |   x[1]  |
//
/// Computes y += A*x for a parallel CSR matrix A and parallel dense vectors
/// x,y
template <typename Scalar, typename V, typename W, typename X>
void MatrixCSR<Scalar, V, W, X>::mult(la::Vector<Scalar>& x,
                                      la::Vector<Scalar>& y) const
{
  // start communication (update ghosts)
  x.scatter_fwd_begin();

  std::int32_t nrowslocal = num_owned_rows();
  // impl::data_ptr converts a fancy pointer (e.g. thrust::device_ptr)
  // to a raw pointer, as required by std::span's constructor.
  std::span<const std::int64_t> Arow_ptr(impl::data_ptr(row_ptr()),
                                         nrowslocal + 1);
  std::span<const std::int32_t> Acols(impl::data_ptr(cols()),
                                      Arow_ptr[nrowslocal]);
  std::span<const std::int64_t> Aoff_diag_offset(
      impl::data_ptr(off_diag_offset()), nrowslocal);
  std::span<const Scalar> Avalues(impl::data_ptr(values()),
                                  Arow_ptr[nrowslocal] * _bs[0] * _bs[1]);

  std::span<const Scalar> _x = x.array();
  std::span<Scalar> _y = y.array();

  std::span<const std::int64_t> Arow_begin(Arow_ptr.data(), nrowslocal);
  std::span<const std::int64_t> Arow_end(Arow_ptr.data() + 1, nrowslocal);

  // First stage:  spmv - diagonal
  // yi[0] += Ai[0] * xi[0]
  if (_bs[1] == 1)
  {
    impl::spmv<Scalar>(Avalues, Arow_begin, Aoff_diag_offset, Acols, _x, _y,
                       _bs[0], std::integral_constant<int, 1>{});
  }
  else if (_bs[1] == 2)
  {
    impl::spmv<Scalar>(Avalues, Arow_begin, Aoff_diag_offset, Acols, _x, _y,
                       _bs[0], std::integral_constant<int, 2>{});
  }
  else if (_bs[1] == 3)
  {
    impl::spmv<Scalar>(Avalues, Arow_begin, Aoff_diag_offset, Acols, _x, _y,
                       _bs[0], std::integral_constant<int, 3>{});
  }
  else
  {
    impl::spmv<Scalar>(Avalues, Arow_begin, Aoff_diag_offset, Acols, _x, _y,
                       _bs[0], _bs[1]);
  }

  // finalize ghost update
  x.scatter_fwd_end();

  // Second stage:  spmv - off-diagonal
  // yi[0] += Ai[1] * xi[1]
  if (_bs[1] == 1)
  {
    impl::spmv<Scalar>(Avalues, Aoff_diag_offset, Arow_end, Acols, _x, _y,
                       _bs[0], std::integral_constant<int, 1>{});
  }
  else if (_bs[1] == 2)
  {
    impl::spmv<Scalar>(Avalues, Aoff_diag_offset, Arow_end, Acols, _x, _y,
                       _bs[0], std::integral_constant<int, 2>{});
  }
  else if (_bs[1] == 3)
  {
    impl::spmv<Scalar>(Avalues, Aoff_diag_offset, Arow_end, Acols, _x, _y,
                       _bs[0], std::integral_constant<int, 3>{});
  }
  else
  {
    impl::spmv<Scalar>(Avalues, Aoff_diag_offset, Arow_end, Acols, _x, _y,
                       _bs[0], _bs[1]);
  }
}

/// @brief Out-of-line implementation of MatrixCSR::multT.
/// @see MatrixCSR::multT for the full specification.
template <typename Scalar, typename V, typename W, typename X>
void MatrixCSR<Scalar, V, W, X>::multT(la::Vector<Scalar>& x,
                                       la::Vector<Scalar>& y) const
{
  std::int32_t nrowslocal = num_owned_rows();
  // impl::data_ptr converts a fancy pointer (e.g. thrust::device_ptr)
  // to a raw pointer, as required by std::span's constructor.
  std::span<const std::int64_t> Arow_ptr(impl::data_ptr(row_ptr()),
                                         nrowslocal + 1);
  std::span<const std::int32_t> Acols(impl::data_ptr(cols()),
                                      Arow_ptr[nrowslocal]);
  std::span<const std::int64_t> Aoff_diag_offset(
      impl::data_ptr(off_diag_offset()), nrowslocal);
  std::span<const Scalar> Avalues(impl::data_ptr(values()),
                                  Arow_ptr[nrowslocal] * _bs[0] * _bs[1]);

  std::span<const Scalar> _x = x.array();
  std::span<Scalar> _y = y.array();

  std::span<const std::int64_t> Arow_begin(Arow_ptr.data(), nrowslocal);
  std::span<const std::int64_t> Arow_end(Arow_ptr.data() + 1, nrowslocal);

  // Compute ghost region contribution and scatter back. Zero only the
  // ghost portion of y so the caller's owned values are preserved (multT
  // accumulates).
  std::int32_t ncolslocal = index_map(1)->size_local();
  std::fill(std::next(_y.begin(), ncolslocal * _bs[1]), _y.end(), Scalar(0));
  if (_bs[1] == 1)
  {
    impl::spmvT<Scalar>(Avalues, Aoff_diag_offset, Arow_end, Acols, _x, _y,
                        _bs[0], std::integral_constant<int, 1>{});
  }
  else if (_bs[1] == 2)
  {
    impl::spmvT<Scalar>(Avalues, Aoff_diag_offset, Arow_end, Acols, _x, _y,
                        _bs[0], std::integral_constant<int, 2>{});
  }
  else if (_bs[1] == 3)
  {
    impl::spmvT<Scalar>(Avalues, Aoff_diag_offset, Arow_end, Acols, _x, _y,
                        _bs[0], std::integral_constant<int, 3>{});
  }
  else
  {
    impl::spmvT<Scalar>(Avalues, Aoff_diag_offset, Arow_end, Acols, _x, _y,
                        _bs[0], _bs[1]);
  }

  y.scatter_rev(std::plus<Scalar>{});

  if (_bs[1] == 1)
  {
    impl::spmvT<Scalar>(Avalues, Arow_begin, Aoff_diag_offset, Acols, _x, _y,
                        _bs[0], std::integral_constant<int, 1>{});
  }
  else if (_bs[1] == 2)
  {
    impl::spmvT<Scalar>(Avalues, Arow_begin, Aoff_diag_offset, Acols, _x, _y,
                        _bs[0], std::integral_constant<int, 2>{});
  }
  else if (_bs[1] == 3)
  {
    impl::spmvT<Scalar>(Avalues, Arow_begin, Aoff_diag_offset, Acols, _x, _y,
                        _bs[0], std::integral_constant<int, 3>{});
  }
  else
  {
    impl::spmvT<Scalar>(Avalues, Arow_begin, Aoff_diag_offset, Acols, _x, _y,
                        _bs[0], _bs[1]);
  }
}
} // namespace dolfinx::la
