// Copyright (C) 2018-2022 Garth N. Wells
//
// This file is part of DOLFINx (https://www.fenicsproject.org)
//
// SPDX-License-Identifier:    LGPL-3.0-or-later

#pragma once

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <dolfinx/common/types.h>
#include <format>
#include <ranges>
#include <span>
#include <stdexcept>
#include <type_traits>

namespace dolfinx::la
{
/// Norm types
enum class Norm : std::int8_t
{
  l1,
  l2,
  linf,
  frobenius
};

namespace impl
{
/// @cond
template <typename T>
inline constexpr bool is_int_constant = false;
template <int N>
inline constexpr bool is_int_constant<std::integral_constant<int, N>> = true;
/// @endcond
} // namespace impl

/// @brief Block size given as an `int` or a
/// `std::integral_constant<int, N>`.
template <typename T>
concept BlockSize = std::same_as<std::remove_cvref_t<T>, int>
                    or impl::is_int_constant<std::remove_cvref_t<T>>;

/// @brief Matrix insertion callback.
///
/// Called as `(rows, bs0, cols, bs1, x)`: process-local row block
/// indices, the row data block size, process-local column block
/// indices, the column data block size, and a row-major array of values
/// of shape `(rows.size() * bs0, cols.size() * bs1)`. Block sizes
/// satisfy BlockSize. Must return `void`; report errors by throwing an
/// exception.
template <class U, class T>
concept MatSet
    = std::is_void_v<std::invoke_result_t<U, std::span<const std::int32_t>, int,
                                          std::span<const std::int32_t>, int,
                                          std::span<const T>>>;

/// @brief Set a value on the diagonal of a matrix for specified rows.
///
/// This function is typically called after assembly. The assembly
/// function zeroes Dirichlet rows and columns. For block matrices, this
/// function should normally be called only on the diagonal blocks, i.e.
/// blocks for which the test and trial spaces are the same.
///
/// @note `set_fn` decides whether the value replaces the existing
/// entry or is added to it. A row repeated in `rows` is passed to
/// `set_fn` once per occurrence, which an adding `set_fn` accumulates.
///
/// @param[in] set_fn The function for setting values to a matrix.
/// @param[in] rows Row blocks, in local indices, whose diagonal to
/// set. May have static or dynamic extent.
/// @param[in] diagonal Value for the diagonal of each row in `rows`.
template <dolfinx::scalar T>
void set_diagonal(MatSet<T> auto&& set_fn,
                  const common::LocalIndexRange auto& rows, T diagonal = T(1))
{
  using One = std::integral_constant<int, 1>;
  std::span<const T, 1> diag_span(&diagonal, 1);
  for (std::size_t i = 0; i < std::ranges::size(rows); ++i)
  {
    std::span<const std::int32_t, 1> row(std::ranges::data(rows) + i, 1);
    set_fn(row, One{}, row, One{}, diag_span);
  }
}

/// @brief Set values on the diagonal of a matrix for specified rows,
/// with a value per row.
///
/// See the single-value set_diagonal for usage.
///
/// @param[in] set_fn The function for setting values to a matrix.
/// @param[in] rows Row blocks, in local indices, whose diagonal to
/// set. May have static or dynamic extent.
/// @param[in] diagonals Diagonal values, with `diagonals[i]` the value
/// for `rows[i]`. Must have the same length as `rows`.
template <dolfinx::scalar T>
void set_diagonal(MatSet<T> auto&& set_fn,
                  const common::LocalIndexRange auto& rows,
                  std::span<const T> diagonals)
{
  if (diagonals.size() != std::ranges::size(rows))
  {
    throw std::invalid_argument(
        std::format("Number of diagonal values ({}) does not match number "
                    "of rows ({}).",
                    diagonals.size(), std::ranges::size(rows)));
  }

  for (std::size_t i = 0; i < diagonals.size(); ++i)
  {
    set_diagonal(
        set_fn,
        std::span<const std::int32_t, 1>(std::ranges::data(rows) + i, 1),
        diagonals[i]);
  }
}
} // namespace dolfinx::la
