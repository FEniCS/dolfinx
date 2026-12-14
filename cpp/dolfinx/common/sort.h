// Copyright (C) 2021-2025 Igor Baratta and Paul T. Kühner
//
// This file is part of DOLFINx (https://www.fenicsproject.org)
//
// SPDX-License-Identifier:    LGPL-3.0-or-later

#pragma once

#include <algorithm>
#include <bit>
#include <boost/sort/sample_sort/sample_sort.hpp>
#include <cassert>
#include <concepts>
#include <cstdint>
#include <functional>
#include <iterator>
#include <limits>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace dolfinx
{
struct _unsigned_projection
{
  // Transforms the projected value to an unsigned int (if signed),
  // while maintaining relative order by
  //    x ↦ x + |std::numeric_limits<I>::min()|
  template <std::signed_integral T>
  constexpr std::make_unsigned_t<T> operator()(T e) const noexcept
  {
    using uT = std::make_unsigned_t<T>;

    // Assert binary structure for bit shift
    static_assert(static_cast<uT>(std::numeric_limits<T>::min())
                      + static_cast<uT>(std::numeric_limits<T>::max())
                  == static_cast<uT>(T(-1)));
    static_assert(std::numeric_limits<uT>::digits
                  == std::numeric_limits<T>::digits + 1);
    static_assert(std::bit_cast<uT>(std::numeric_limits<T>::min())
                  == (uT(1) << (sizeof(T) * 8 - 1)));

    return std::bit_cast<uT>(e) ^ (uT(1) << (sizeof(T) * 8 - 1));
  }
};

/// Projection from signed to signed int
inline constexpr _unsigned_projection unsigned_projection{};

/// @brief Sort a range with radix sorting algorithm. The bucket size is
/// determined by the number of bits to sort at a time (2^BITS).
///
/// This allows usage with standard range containers of integral types,
/// for example
/// @code
/// std::array<std::int16_t, 3> a{2, 3, 1};
/// dolfinx::radix_sort(a); // a = {1, 2, 3}
/// @endcode
/// Additionally the projection based approach of the STL library is
/// adapted, which allows for versatile usage, for example the easy
/// realization of an argsort
/// @code
/// std::array<std::int16_t, 3> a{2, 3, 1};
/// std::array<std::int16_t, 3> i{0, 1, 2};
/// dolfinx::radix_sort(i, [&a](auto i){ return a[i]; }); // yields i = {2, 0,
/// 1} and a[i] = {1, 2, 3};
/// @endcode
/// @tparam BITS The number of bits to sort at a time.
/// @tparam P Projection type to be applied on range elements to produce
/// a sorting index.
/// @tparam R Type of the range to sort.
/// @param[in, out] range The range to sort.
/// @param[in] proj Element projection.
/// @note Stable: elements that compare equal under `proj` retain their
/// relative order from the input range.
template <int BITS = 8, typename P = std::identity,
          std::ranges::random_access_range R>
constexpr void radix_sort(R&& range, P proj = {})
{
  using bits_t = std::make_unsigned_t<
      std::remove_cvref_t<std::invoke_result_t<P, std::iter_value_t<R>>>>;
  constexpr bits_t _BITS = BITS;

  // Value type
  using T = std::iter_value_t<R>;

  // Index type (if no projection is provided it holds I == T)
  using I = std::remove_cvref_t<std::invoke_result_t<P, T>>;
  using uI = std::make_unsigned_t<I>;

  if constexpr (!std::is_same_v<uI, I>)
  {
    radix_sort<_BITS>(std::forward<R>(range), [&proj](const T& e) -> uI
                      { return unsigned_projection(proj(e)); });
    return;
  }

  if (range.size() <= 1)
    return;

  // Sort N bits at a time
  constexpr uI bucket_size = 1 << _BITS;
  uI mask = (uI(1) << _BITS) - 1;
  constexpr uI top_bit = uI(1) << (sizeof(uI) * 8 - 1);

  // Adjacency list arrays for computing insertion position. counter is
  // pre-filled below with the first pass's histogram (bucketing on the
  // low BITS bits, which is always the correct pass-0 bucket regardless
  // of the top-bit special case), so that pass can skip a second full
  // traversal to build it.
  std::array<I, bucket_size> counter{};
  std::array<I, bucket_size> offset;

  // Single pass computing the maximum projected value, whether all
  // elements share the top bit (in which case it carries no ordering
  // information and can be dropped, reducing the iteration count), and
  // the first pass's histogram
  uI max_value = 0;
  bool all_first_bit = true;
  for (const auto& e : range)
  {
    uI v = proj(e);
    max_value = std::max(max_value, v);
    all_first_bit = all_first_bit && (v & top_bit);
    counter[v & mask]++;
  }

  if (all_first_bit)
    max_value = max_value & ~top_bit;

  // Compute number of iterations, most significant digit (N bits) of
  // maxvalue
  I its = 0;
  while (max_value)
  {
    max_value >>= _BITS;
    its++;
  }

  uI mask_offset = 0;
  std::vector<T> buffer(range.size());
  std::span<T> current_perm = range;
  std::span<T> next_perm = buffer;
  for (I i = 0; i < its; i++)
  {
    if (i > 0)
    {
      // Zero counter array
      std::ranges::fill(counter, 0);

      // Count number of elements per bucket
      for (auto c : current_perm)
        counter[(proj(c) & mask) >> mask_offset]++;
    }

    // Exclusive prefix sum, used directly as the insertion cursor for
    // each bucket
    std::exclusive_scan(counter.begin(), counter.end(), offset.begin(), I(0));
    for (auto c : current_perm)
    {
      uI bucket = (proj(c) & mask) >> mask_offset;
      next_perm[offset[bucket]++] = c;
    }

    mask = mask << _BITS;
    mask_offset += _BITS;

    std::swap(current_perm, next_perm);
  }

  // Copy data back to array
  if (its % 2 != 0)
    std::ranges::copy(buffer, range.begin());
}

/// @brief Compute the permutation array that sorts a 2D array by row.
///
/// @param[in] x The flattened 2D array to compute the permutation array
/// for (row-major storage).
/// @param[in] shape1 The number of columns of `x`.
/// @param[in] ncols Number of leading columns of `x` (columns `0` to
/// `ncols - 1`) to sort by; column `0` is the most significant.
/// `std::nullopt` (the default) sorts by all `shape1` columns. Pass a
/// value less than `shape1` to exclude trailing payload columns (e.g.
/// an attached index carried alongside the sort key) from the
/// comparison entirely, saving one radix-sort pass per excluded
/// column.
/// @return The permutation array such that `x[perm[i]] <= x[perm[i
/// +1]]` when compared on the leading `ncols` columns.
/// @pre `x.size()` must be a multiple of `shape1`.
/// @pre `ncols <= shape1`.
/// @note Stable: rows that compare equal on the leading `ncols` columns
/// retain their relative order from the input.
/// @note This function is suitable for small values of `shape1`. Each
/// column of `x` is copied into an array that is then sorted.
template <typename T, int BITS = 16>
std::vector<std::int32_t> sort_by_perm(std::span<const T> x, std::size_t shape1,
                                       std::optional<std::size_t> ncols
                                       = std::nullopt)
{
  static_assert(std::is_integral_v<T>, "Integral required.");

  if (x.empty())
    return std::vector<std::int32_t>{};

  if (shape1 == 0)
    throw std::invalid_argument("sort_by_perm: shape1 must be positive");
  if (x.size() % shape1 != 0)
  {
    throw std::invalid_argument(
        "sort_by_perm: x.size() must be a multiple of shape1");
  }
  std::size_t n = ncols.value_or(shape1);
  if (n > shape1)
    throw std::invalid_argument("sort_by_perm: ncols must not exceed shape1");
  const std::size_t shape0 = x.size() / shape1;
  std::vector<std::int32_t> perm(shape0);
  std::iota(perm.begin(), perm.end(), 0);

  // Sort by each of the leading `n` columns, right to left. Col 0 has
  // the most significant "digit"; any columns from `n` to `shape1 - 1`
  // are excluded from the key.
  std::vector<T> column(shape0);
  for (std::size_t i = 0; i < n; ++i)
  {
    std::size_t col = n - 1 - i;
    for (std::size_t j = 0; j < shape0; ++j)
      column[j] = x[j * shape1 + col];
    radix_sort<BITS>(perm, [column = std::cref(column)](auto index)
                     { return column.get()[index]; });
  }

  return perm;
}

/// @cond
namespace sort_impl
{
/// @brief Stable sort of the rows of a column-major 2D array: counting
/// sort on the first column, then a stable sort of each run of equal
/// first-column values on the other columns.
///
/// @param[in] x Columns to sort by, most to least significant.
/// @param[in] x0_min Minimum value of `x[0]`.
/// @param[in] num_buckets `max(x[0]) - x0_min + 1`.
/// @return Permutation array, as for sort_by_perm().
template <std::integral T>
std::vector<std::int32_t> sort_by_perm_counting(std::span<std::span<const T>> x,
                                                T x0_min,
                                                std::size_t num_buckets)
{
  using uT = std::make_unsigned_t<T>;
  std::span<const T> x0 = x.front();
  auto bucket = [x0_min](T v) -> std::size_t
  { return static_cast<uT>(v) - static_cast<uT>(x0_min); };

  // Counting sort on the first column. After the scatter, `offsets[b]`
  // is the end of bucket `b`.
  std::vector<std::int32_t> offsets(num_buckets + 1, 0);
  for (T v : x0)
    ++offsets[bucket(v) + 1];
  std::partial_sum(offsets.begin(), offsets.end(), offsets.begin());
  std::vector<std::int32_t> perm(x0.size());
  for (std::size_t i = 0; i < x0.size(); ++i)
    perm[offsets[bucket(x0[i])]++] = i;

  if (x.size() == 1)
    return perm;

  // Stable sort of each bucket on the remaining columns. Buckets are
  // typically small, so insertion sort is used below a size limit.
  auto less = [x](std::int32_t a, std::int32_t b)
  {
    for (std::size_t c = 1; c < x.size(); ++c)
    {
      if (x[c][a] != x[c][b])
        return x[c][a] < x[c][b];
    }
    return false;
  };
  constexpr std::int32_t insertion_sort_max = 32;
  std::int32_t b0 = 0;
  for (std::size_t b = 0; b < num_buckets; ++b)
  {
    const std::int32_t b1 = offsets[b];
    if (b1 - b0 > insertion_sort_max)
      std::stable_sort(perm.begin() + b0, perm.begin() + b1, less);
    else
    {
      for (std::int32_t i = b0 + 1; i < b1; ++i)
      {
        const std::int32_t p = perm[i];
        std::int32_t j = i;
        for (; j > b0 and less(p, perm[j - 1]); --j)
          perm[j] = perm[j - 1];
        perm[j] = p;
      }
    }
    b0 = b1;
  }

  return perm;
}
} // namespace sort_impl
/// @endcond

/// @brief Compute the permutation array that sorts a 2D array, stored
/// column-major, by row. Overload of the row-major sort_by_perm()
/// above, selected when `x` is passed as spans of columns rather than
/// one flattened span.
///
/// If the range of the first column, `max - min + 1`, is no larger than
/// the number of rows, rows are bucketed by a counting sort on the
/// first column and each bucket is sorted on the other columns.
/// Otherwise the columns are radix sorted.
///
/// @param[in] x Columns to sort by, most (`x[0]`) to least
/// (`x.back()`) significant. To exclude a column from the sort key,
/// omit it -- there is no separate `ncols` as in the row-major
/// overload.
/// @return Permutation array such that `x[k][perm[i]] <=
/// x[k][perm[i + 1]]` for every column `k`.
/// @pre All spans in `x` have equal length.
/// @note Stable: rows that compare equal on every included column
/// retain their relative order from the input.
/// @note Columns are already contiguous, so (unlike the row-major
/// overload) no column needs copying before it is sorted.
template <typename T, int BITS = 16>
std::vector<std::int32_t> sort_by_perm(std::span<std::span<const T>> x)
{
  static_assert(std::is_integral_v<T>, "Integral required.");
  if (x.empty())
    return {};

  std::size_t shape1 = x.size();
  std::size_t shape0 = x.front().size();

  if (shape0 > 0)
  {
    auto [x0_min, x0_max] = std::ranges::minmax(x.front());
    using uT = std::make_unsigned_t<T>;
    const std::uint64_t width
        = static_cast<uT>(x0_max) - static_cast<uT>(x0_min);
    if (width < shape0)
      return sort_impl::sort_by_perm_counting(x, x0_min, width + 1);
  }

  std::vector<std::int32_t> perm(shape0);
  std::iota(perm.begin(), perm.end(), 0);

  // Each column is already its own contiguous span -- no copy needed,
  // just index into `x` for the column itself.
  for (std::size_t i = 0; i < shape1; ++i)
  {
    std::size_t col = shape1 - 1 - i;
    assert(x[col].size() == shape0);
    std::span<const T> column = x[col];
    radix_sort<BITS>(perm, [column](auto index) { return column[index]; });
  }
  return perm;
}

/// @brief Compute the permutation array that sorts a 2D array, stored
/// column-major, by row, using up to `num_threads` threads.
///
/// @param[in] x Columns to sort by, most (`x[0]`) to least
/// (`x.back()`) significant.
/// @param[in] num_threads Number of threads to use. Must be >= 1.
/// @return Permutation array, as for the serial overload.
/// @pre All spans in `x` have equal length.
/// @note Stable, so the result does not depend on `num_threads`.
/// @throws std::invalid_argument If `num_threads < 1`.
template <std::integral T>
std::vector<std::int32_t> sort_by_perm(std::span<const std::span<T>> x,
                                       int num_threads)
{
  if (num_threads < 1)
    throw std::invalid_argument("sort_by_perm: num_threads must be >= 1");

  if (num_threads == 1)
  {
    std::vector<std::span<const T>> cols(x.begin(), x.end());
    return sort_by_perm(std::span(cols));
  }

  std::vector<std::int32_t> perm(x.empty() ? 0 : x.front().size());
  std::iota(perm.begin(), perm.end(), 0);
  // Stable, so no tie-break is needed
  boost::sort::sample_sort(
      perm.begin(), perm.end(),
      [x](std::int32_t i0, std::int32_t i1)
      {
        for (std::span<const T> col : x)
        {
          if (col[i0] != col[i1])
            return col[i0] < col[i1];
        }
        return false;
      },
      num_threads);
  return perm;
}

} // namespace dolfinx
