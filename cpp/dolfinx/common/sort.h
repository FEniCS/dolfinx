// Copyright (C) 2021-2025 Igor Baratta and Paul T. Kühner
//
// This file is part of DOLFINx (https://www.fenicsproject.org)
//
// SPDX-License-Identifier:    LGPL-3.0-or-later

#pragma once

#include "threading.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <boost/sort/block_indirect_sort/block_indirect_sort.hpp>
#include <cassert>
#include <concepts>
#include <cstdint>
#include <functional>
#include <iterator>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <ranges>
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
/// @tparam BITS Number of bits to sort at a time. At most half the
/// key width is used, e.g. 4 bits for 8-bit keys.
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
  static_assert(BITS >= 1, "BITS must be positive");

  // Value type
  using T = std::iter_value_t<R>;

  // Index type (if no projection is provided it holds I == T)
  using I = std::remove_cvref_t<std::invoke_result_t<P, T>>;
  using uI = std::make_unsigned_t<I>;

  if constexpr (!std::is_same_v<uI, I>)
  {
    radix_sort<BITS>(std::forward<R>(range), [&proj](const T& e) -> uI
                     { return unsigned_projection(proj(e)); });
    return;
  }

  if (range.size() <= 1)
    return;

  // Sort `digit` bits at a time. Wider digits than half the key would
  // make the counters cost more than the sort.
  constexpr int digit = std::min(BITS, std::numeric_limits<uI>::digits / 2);
  constexpr std::size_t bucket_size = std::size_t{1} << digit;
  uI mask = (uI(1) << digit) - 1;
  constexpr uI top_bit = uI(1) << (sizeof(uI) * 8 - 1);

  // Count per bucket, then the bucket's insertion cursor. Pre-filled
  // below with the first pass's histogram (bucketing on the low `digit`
  // bits, which is always the correct pass-0 bucket regardless of the
  // top-bit special case), so that pass can skip a second traversal.
  // Heap-allocated: with 16-bit digits it takes 512 KiB, as much as a
  // worker thread's whole stack on some platforms.
  std::vector<std::size_t> counter(bucket_size, 0);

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
    max_value >>= digit;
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

    // In-place exclusive prefix sum: counts become insertion cursors
    std::exclusive_scan(counter.begin(), counter.end(), counter.begin(),
                        std::size_t{0});
    for (auto c : current_perm)
    {
      uI bucket = (proj(c) & mask) >> mask_offset;
      next_perm[counter[bucket]++] = c;
    }

    mask = mask << digit;
    mask_offset += digit;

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
// Promote narrow types before subtracting in unsigned arithmetic.
template <std::integral T>
std::uint64_t unsigned_distance(T value, T lower)
{
  using U = std::make_unsigned_t<decltype(+value)>;
  return static_cast<U>(value) - static_cast<U>(lower);
}

template <typename S>
bool row_less(std::span<const S> x, std::int32_t a, std::int32_t b,
              std::size_t first_col)
{
  for (const S& col : x.subspan(first_col))
  {
    if (col[a] != col[b])
      return col[a] < col[b];
  }
  return false;
}

/// @brief Stable radix sort of `rows` by columns `x`, most (`x[0]`) to
/// least significant. 16-bit digits only pay off for many rows: each
/// pass zeroes 2^16 counters.
template <typename S>
void radix_sort_rows(std::span<std::int32_t> rows, std::span<const S> x)
{
  for (const S& col : x | std::views::reverse)
  {
    auto key = [col](std::int32_t i) { return col[i]; };
    if (rows.size() > (1 << 16))
      radix_sort<16>(rows, key);
    else
      radix_sort<8>(rows, key);
  }
}

/// @brief Stable sort of rows of a column-major 2D array: counting sort
/// on the first column, then a stable sort of each run of equal
/// first-column values on the other columns.
///
/// @param[in] rows Rows to sort, as indices into the columns.
/// @param[out] out Sorted `rows`. Same size as `rows`.
/// @param[in] x Columns to sort by, most to least significant.
/// @param[in] x0_min Minimum value of `x[0]`.
/// @param[in] bucket0 Bucket (`x[0][i] - x0_min`) of the smallest value
/// in `rows`.
/// @param[in] num_buckets Number of buckets spanned by the values in
/// `rows`.
template <typename S, typename R>
void counting_sort(const R& rows, std::span<std::int32_t> out,
                   std::span<const S> x, typename S::value_type x0_min,
                   std::uint64_t bucket0, std::size_t num_buckets)
{
  const S x0 = x.front();
  auto bucket = [x0, x0_min, bucket0](std::int32_t i) -> std::size_t
  { return unsigned_distance(x0[i], x0_min) - bucket0; };

  // Counting sort on the first column. After the scatter, `offsets[b]`
  // is the end of bucket `b`.
  std::vector<std::int32_t> offsets(num_buckets + 1, 0);
  for (std::int32_t i : rows)
    ++offsets[bucket(i) + 1];
  std::partial_sum(offsets.begin(), offsets.end(), offsets.begin());
  for (std::int32_t i : rows)
    out[offsets[bucket(i)]++] = i;

  if (x.size() == 1)
    return;

  // Stable sort of each bucket on the remaining columns: insertion
  // sort for small buckets, radix sort for large ones.
  auto less
      = [x](std::int32_t a, std::int32_t b) { return row_less(x, a, b, 1); };
  constexpr std::int32_t insertion_sort_max = 32;
  constexpr std::int32_t radix_sort_min = 512;
  std::int32_t b0 = 0;
  for (std::size_t b = 0; b < num_buckets; ++b)
  {
    const std::int32_t b1 = offsets[b];
    if (b1 - b0 > radix_sort_min)
      radix_sort_rows(out.subspan(b0, b1 - b0), x.subspan(1));
    else if (b1 - b0 > insertion_sort_max)
      std::ranges::stable_sort(out.subspan(b0, b1 - b0), less);
    else
    {
      for (std::int32_t i = b0 + 1; i < b1; ++i)
      {
        const std::int32_t p = out[i];
        std::int32_t j = i;
        for (; j > b0 and less(p, out[j - 1]); --j)
          out[j] = out[j - 1];
        out[j] = p;
      }
    }
    b0 = b1;
  }
}

/// @brief Sort all rows, using up to `num_threads` threads.
///
/// Rows are scattered stably into coarse bands of buckets, using
/// per-thread band counts. The bands are split into balanced groups,
/// and each group is sorted on one thread: by counting_sort() if its
/// buckets are at most four times its rows, otherwise by
/// radix_sort_rows(). Rows of a band stay in input order, so the
/// result equals the serial one. With one sub-range, the rows are
/// sorted by counting_sort().
/// @pre `width < x.front().size()`, or common::num_sub_ranges of
/// `x.front().size()` and `num_threads` is greater than one.
template <typename S>
common::uninit_vector<std::int32_t>
banded_sort(std::span<const S> x, typename S::value_type x0_min,
            std::uint64_t width, int num_threads)
{
  const S x0 = x.front();
  const std::size_t n = x0.size();
  const int num_ranges = common::num_sub_ranges(n, num_threads);
  // Not initialised here. Each thread sets the entries of its groups.
  common::uninit_vector<std::int32_t> perm(n);
  if (num_ranges == 1)
  {
    counting_sort(
        std::views::iota(std::int32_t{0}, static_cast<std::int32_t>(n)),
        std::span(perm), x, x0_min, 0, width + 1);
    return perm;
  }

  // Bands of 2^shift buckets
  const int shift = common::band_shift(width, num_threads);
  const std::size_t num_bands = (width >> shift) + 1;
  auto band = [x0, x0_min, shift](std::size_t i) -> std::size_t
  { return unsigned_distance(x0[i], x0_min) >> shift; };

  // Scatter rows into bands, in input order within a band
  std::unique_ptr<std::int32_t[]> banded
      = std::make_unique_for_overwrite<std::int32_t[]>(n);
  const std::vector<std::int32_t> band_size = common::counting_scatter(
      n, num_bands, num_threads,
      [&band](std::size_t i0, std::size_t i1, std::span<std::int32_t> count)
      {
        for (std::size_t i = i0; i < i1; ++i)
          ++count[band(i)];
      },
      [&band, &banded](std::size_t i0, std::size_t i1,
                       std::span<std::int32_t> pos)
      {
        for (std::size_t i = i0; i < i1; ++i)
          banded[pos[band(i)]++] = i;
      });
  std::vector<std::int32_t> band_start(num_bands + 1, 0);
  std::partial_sum(band_size.begin(), band_size.end(),
                   std::next(band_start.begin()));

  // Split the bands into groups of about n / num_ranges rows
  const std::vector<std::size_t> group_band
      = common::balanced_groups(band_start, num_ranges);

  // Each item is a group of rows, so one group per thread
  common::for_each_range(
      num_ranges, num_threads,
      [&group_band, &band_start, &banded, &perm, x, x0_min, shift, width,
       num_bands](std::size_t g0, std::size_t g1)
      {
        for (std::size_t g = g0; g < g1; ++g)
        {
          const std::size_t b0 = group_band[g], b1 = group_band[g + 1];
          const std::size_t r0 = band_start[b0], r1 = band_start[b1];
          if (r0 == r1)
            continue;
          std::span<const std::int32_t> rows_in(banded.get() + r0, r1 - r0);
          std::span<std::int32_t> rows_out(perm.data() + r0, r1 - r0);

          // Buckets [bucket0, bucket_last] of the group
          const std::uint64_t bucket0 = static_cast<std::uint64_t>(b0) << shift;
          const std::uint64_t bucket_last
              = b1 == num_bands ? width
                                : (static_cast<std::uint64_t>(b1) << shift) - 1;
          if (bucket_last - bucket0 < 4 * (r1 - r0))
          {
            counting_sort(rows_in, rows_out, x, x0_min, bucket0,
                          bucket_last - bucket0 + 1);
          }
          else
          {
            std::ranges::copy(rows_in, rows_out.begin());
            radix_sort_rows(rows_out, x);
          }
        }
      },
      1);

  return perm;
}
} // namespace sort_impl
/// @endcond

/// @brief Compute the permutation array that sorts a 2D array, stored
/// column-major, by row.
///
/// If the range of the first column, `max - min + 1`, is no larger than
/// the number of rows, rows are bucketed by a counting sort on the
/// first column and each bucket is sorted on the other columns.
/// Otherwise a serial sort radix sorts the columns, and a threaded sort
/// scatters rows into bands of first-column values that are sorted
/// concurrently.
///
/// @param[in] x Columns to sort by, most (`x[0]`) to least
/// (`x.back()`) significant, e.g. a `std::vector` of `std::span`s or
/// of `std::vector`s. To exclude a column from the sort key, omit it.
/// @param[in] num_threads Maximum number of threads to use; small
/// inputs use fewer (see common::num_sub_ranges). Must be >= 1.
/// @return Permutation array such that `x[k][perm[i]] <=
/// x[k][perm[i + 1]]` for every column `k`.
/// @pre All columns in `x` have equal length.
/// @note Stable: rows that compare equal on every column retain their
/// relative order from the input, so the result does not depend on
/// `num_threads`.
/// @throws std::invalid_argument If `num_threads < 1`.
template <std::ranges::input_range R>
  requires std::ranges::contiguous_range<std::ranges::range_reference_t<R>>
           and std::integral<
               std::ranges::range_value_t<std::ranges::range_reference_t<R>>>
common::uninit_vector<std::int32_t> sort_by_perm(const R& x,
                                                 int num_threads = 1)
{
  using T = std::ranges::range_value_t<std::ranges::range_reference_t<R>>;
  if (num_threads < 1)
    throw std::invalid_argument("sort_by_perm: num_threads must be >= 1");

  const std::vector<std::span<const T>> cols(std::ranges::begin(x),
                                             std::ranges::end(x));
  const std::size_t shape0 = cols.empty() ? 0 : cols.front().size();
  if (shape0 == 0)
    return {};

  auto [x0_min, x0_max] = common::parallel_minmax(cols.front(), num_threads);
  const std::uint64_t width = sort_impl::unsigned_distance(x0_max, x0_min);
  if (width < shape0 or common::num_sub_ranges(shape0, num_threads) > 1)
    return sort_impl::banded_sort(std::span(cols), x0_min, width, num_threads);

  common::uninit_vector<std::int32_t> perm(shape0);
  std::iota(perm.begin(), perm.end(), 0);
  sort_impl::radix_sort_rows(std::span(perm), std::span(cols));

  return perm;
}

/// @brief Test whether two rows of a column-major 2D array are equal.
/// @param[in] x Columns of the array, e.g. a `std::vector` or
/// `std::span` of `std::span`s or of `std::vector`s.
/// @param[in] a First row.
/// @param[in] b Second row.
/// @return `true` if `x[k][a] == x[k][b]` for every column `k`.
template <std::ranges::input_range R>
  requires std::ranges::random_access_range<std::ranges::range_reference_t<R>>
bool rows_equal(const R& x, std::int32_t a, std::int32_t b)
{
  return std::ranges::all_of(x,
                             [a, b](auto&& col) { return col[a] == col[b]; });
}

/// @brief Visit the runs of equal entries of `perm` that start at
/// positions `[p0, p1)`.
///
/// A run that starts before `p0` is skipped, and the last run is
/// followed past `p1` to its end. Calls over consecutive sub-ranges of
/// `perm` therefore visit every run exactly once, in order.
///
/// @param[in] perm Indices, ordered so that equal entries are
/// consecutive.
/// @param[in] p0 First position at which a visited run may start.
/// @param[in] p1 One past the last position at which a visited run may
/// start.
/// @param[in] equal Equality of two entries of `perm`.
/// @param[in] f Called as `f(first, last)` for each run of positions
/// `[first, last)`.
/// @return Positions `[begin, end)` spanned by the visited runs;
/// `begin == end == p1` if no run starts in `[p0, p1)`.
template <typename Eq, typename F>
std::array<std::size_t, 2> for_each_run(std::span<const std::int32_t> perm,
                                        std::size_t p0, std::size_t p1,
                                        Eq equal, F f)
{
  std::size_t p = p0;
  if (p0 > 0)
  {
    while (p < p1 and equal(perm[p0 - 1], perm[p]))
      ++p;
  }

  const std::size_t begin = p;
  while (p < p1)
  {
    const std::size_t first = p;
    const std::int32_t idx0 = perm[p];
    while (p < perm.size() and equal(idx0, perm[p]))
      ++p;
    f(first, p);
  }

  return {begin, p};
}

/// @brief Sorted union of `lists`, i.e. the sorted unique values of
/// their concatenation, using up to `num_threads` threads.
///
/// If the values span a range no wider than their number, each value
/// is marked in a byte array over the range, which is then read in
/// order. This avoids copying and sorting the values, and needs less
/// memory than the copy. Otherwise the values are copied and sorted.
///
/// @param[in] lists Lists of values.
/// @param[in] num_threads Number of threads to use. Must be >= 1.
/// @return Sorted unique values.
/// @throws std::invalid_argument If `num_threads < 1`.
template <std::integral T>
std::vector<T> sorted_union(const std::vector<std::span<const T>>& lists,
                            int num_threads)
{
  if (num_threads < 1)
    throw std::invalid_argument("sorted_union: num_threads must be >= 1");

  std::size_t size = 0;
  for (std::span<const T> l : lists)
    size += l.size();
  if (size == 0)
    return {};

  // Range of the values
  T vmin = std::numeric_limits<T>::max();
  T vmax = std::numeric_limits<T>::lowest();
  for (std::span<const T> l : lists)
  {
    auto [lmin, lmax] = common::parallel_minmax(l, num_threads);
    vmin = std::min(vmin, lmin);
    vmax = std::max(vmax, lmax);
  }

  if (const std::uint64_t width = sort_impl::unsigned_distance(vmax, vmin);
      width < size)
  {
    // Mark values. Threads may mark the same value, so stores are
    // atomic.
    std::vector<std::uint8_t> marked(width + 1, 0);
    for (std::span<const T> l : lists)
    {
      common::for_each_range(
          l.size(), num_threads,
          [l, &marked, vmin](std::size_t i0, std::size_t i1)
          {
            for (T v : l.subspan(i0, i1 - i0))
            {
              std::atomic_ref<std::uint8_t>(
                  marked[sort_impl::unsigned_distance(v, vmin)])
                  .store(1, std::memory_order_relaxed);
            }
          });
    }

    // Read marked values in order
    return common::collect<T>(marked.size(), num_threads,
                              [&marked, vmin](std::int64_t i0, std::int64_t i1,
                                              std::vector<T>& values)
                              {
                                for (std::int64_t i = i0; i < i1; ++i)
                                {
                                  if (marked[i])
                                    values.push_back(vmin + i);
                                }
                              });
  }
  else
  {
    std::vector<T> values;
    values.reserve(size);
    for (std::span<const T> l : lists)
      values.insert(values.end(), l.begin(), l.end());

    if (num_threads > 1)
    {
      boost::sort::block_indirect_sort(values.begin(), values.end(),
                                       num_threads);
    }
    else
      radix_sort(values);

    auto [unique_end, range_end] = std::ranges::unique(values);
    values.erase(unique_end, range_end);
    return values;
  }
}

} // namespace dolfinx
