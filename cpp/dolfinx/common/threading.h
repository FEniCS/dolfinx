// Copyright (C) 2026 Garth N. Wells
//
// This file is part of DOLFINx (https://www.fenicsproject.org)
//
// SPDX-License-Identifier:    LGPL-3.0-or-later

#pragma once

#include "local_range.h"
#include <algorithm>
#include <atomic>
#include <cassert>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <iterator>
#include <limits>
#include <memory>
#include <new>
#include <numeric>
#include <ranges>
#include <span>
#include <stdexcept>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

namespace dolfinx::common
{
/// @brief Allocator that default-initialises elements constructed
/// without a value, so that sizing a container does not zero-fill
/// trivial types.
/// @tparam V Element type.
template <typename V>
struct default_init_allocator : std::allocator<V>
{
  using std::allocator<V>::allocator;

  /// @brief Default-initialise an element.
  /// @param[in] p Storage for the element.
  template <typename U>
  void construct(U* p) noexcept(std::is_nothrow_default_constructible_v<U>)
  {
    ::new (static_cast<void*>(p)) U;
  }
};

/// @brief Vector that does not initialise elements of trivial type when
/// it is sized.
///
/// Use for a large array that threads fill. Zero-filling it first would
/// be serial, and would include the cost of the page faults. Elements
/// must be written before they are read.
/// @tparam V Element type.
template <typename V>
using uninit_vector = std::vector<V, default_init_allocator<V>>;

/// @brief Default minimum number of items in a sub-range of
/// common::for_each_range, so that small ranges use fewer threads.
/// Starting a thread takes several microseconds; for sorting and
/// similar per-item work, threads pay off from a few thousand items
/// each.
inline constexpr std::int64_t min_sub_range_size = 4096;

/// @brief Number of sub-ranges common::for_each_range splits `[0, n)`
/// into: `min(num_threads, n / min_size)`, and at least one.
/// @param[in] n Size of the range.
/// @param[in] num_threads Maximum number of threads. Must be >= 1.
/// @param[in] min_size Minimum number of items in a sub-range. Pass 1
/// when each item is a large amount of work, e.g. a whole sub-range of
/// a larger problem. Must be >= 1.
/// @return Number of sub-ranges.
inline int num_sub_ranges(std::int64_t n, int num_threads,
                          std::int64_t min_size = min_sub_range_size)
{
  return std::max<std::int64_t>(
      1, std::min<std::int64_t>(num_threads, n / min_size));
}

/// @brief Add `v` to `x` and return the old value of `x`.
/// Addition wraps on overflow in both modes.
/// @param[in,out] x Value to add to.
/// @param[in] v Value to add.
/// @param[in] atomic Add atomically (relaxed order), for when other
/// threads may add to `x` at the same time.
/// @return The value of `x` before the addition.
template <std::integral T>
  requires(!std::same_as<std::remove_cv_t<T>, bool>)
T fetch_add(T& x, std::type_identity_t<T> v, bool atomic)
{
  if (atomic)
    return std::atomic_ref<T>(x).fetch_add(v, std::memory_order_relaxed);

  using U = std::make_unsigned_t<decltype(+x)>;
  return std::exchange(x,
                       static_cast<T>(static_cast<U>(x) + static_cast<U>(v)));
}

/// @brief A function on sub-ranges, called as `f(i0, i1)` or, to also
/// receive the sub-range index, `f(t, i0, i1)`.
template <typename F>
concept sub_range_function
    = std::invocable<const F&, std::int64_t, std::int64_t>
      or std::invocable<const F&, int, std::int64_t, std::int64_t>;

/// @cond
namespace impl
{
template <sub_range_function F>
decltype(auto) call_sub_range(const F& f, int t, std::int64_t i0,
                              std::int64_t i1)
{
  if constexpr (std::invocable<const F&, int, std::int64_t, std::int64_t>)
    return f(t, i0, i1);
  else
    return f(i0, i1);
}
} // namespace impl
/// @endcond

/// @brief Apply a function to non-overlapping sub-ranges of `[0, n)`
/// using multiple threads.
///
/// `[0, n)` is split by common::local_range into
/// common::num_sub_ranges contiguous sub-ranges, and `f(i0, i1)` is
/// called once for each sub-range `[i0, i1)`. The first sub-range is
/// processed by the calling thread. Returns when all calls have
/// completed.
///
/// If `f` is invocable as `f(t, i0, i1)`, it is also passed the
/// sub-range index `t`, which increases with `i0`. Use it to index
/// per-sub-range output buffers sized for `num_threads`.
///
/// If any call throws, the exception from the lowest-indexed sub-range
/// that threw is rethrown after all threads have been joined.
///
/// @param[in] n Size of the range.
/// @param[in] num_threads Maximum number of threads to use. Must be
/// >= 1.
/// @param[in] f Function to call. Must be safe to call concurrently on
/// non-overlapping sub-ranges.
/// @param[in] min_size Minimum number of items in a sub-range, as for
/// common::num_sub_ranges.
template <sub_range_function F>
void for_each_range(std::int64_t n, int num_threads, const F& f,
                    std::int64_t min_size = min_sub_range_size)
{
  if (num_threads < 1)
    throw std::invalid_argument("num_threads must be >= 1.");
  if (n < 0)
    throw std::invalid_argument("Range size must be non-negative.");
  if (min_size < 1)
    throw std::invalid_argument("min_size must be >= 1.");

  num_threads = num_sub_ranges(n, num_threads, min_size);
  if (num_threads == 1)
  {
    impl::call_sub_range(f, 0, 0, n);
    return;
  }

  // Declared before the threads, so it outlives them if thread creation
  // throws
  std::vector<std::exception_ptr> errors(num_threads);
  auto f_t = [&f, &errors, n, num_threads](int t)
  {
    try
    {
      auto [i0, i1] = local_range(t, n, num_threads);
      impl::call_sub_range(f, t, i0, i1);
    }
    catch (...)
    {
      errors[t] = std::current_exception();
    }
  };

  {
    std::vector<std::jthread> threads;
    threads.reserve(num_threads - 1);
    for (int t = 1; t < num_threads; ++t)
      threads.emplace_back(f_t, t);
    f_t(0);
  } // Join threads

  if (auto it = std::ranges::find_if(errors, [](const std::exception_ptr& e)
                                     { return static_cast<bool>(e); });
      it != errors.end())
  {
    std::rethrow_exception(*it);
  }
}

/// @brief Apply a counting function to sub-ranges of `[0, n)`, as
/// common::for_each_range, and return the offsets of the counts.
///
/// Use it to size outputs that each sub-range then writes from its own
/// offset, in sub-range order.
///
/// @param[in] n Size of the range.
/// @param[in] num_threads Maximum number of threads to use. Must be
/// >= 1.
/// @param[in] f Function returning the count for a sub-range, called as
/// `f(i0, i1)` or `f(t, i0, i1)` as for common::for_each_range. Counts
/// must be non-negative and their total must fit in `I`.
/// @return Exclusive prefix sums of the counts: entry `t` is the total
/// count of the sub-ranges before sub-range `t`, and the last entry is
/// the total. Size common::num_sub_ranges + 1.
template <std::integral I = std::int32_t, sub_range_function F>
std::vector<I> for_each_range_offsets(std::int64_t n, int num_threads,
                                      const F& f)
{
  std::vector<I> offsets(num_sub_ranges(n, num_threads) + 1, 0);
  for_each_range(
      n, num_threads, [&f, &offsets](int t, std::int64_t i0, std::int64_t i1)
      { offsets[t + 1] = static_cast<I>(impl::call_sub_range(f, t, i0, i1)); });
  std::partial_sum(offsets.begin(), offsets.end(), offsets.begin());
  return offsets;
}

/// @brief Stable counting sort by key of the items of `[0, n)`, using
/// multiple threads.
///
/// `[0, n)` is split into sub-ranges as by common::for_each_range, each
/// of which may hold any number of items. Positions are assigned key by
/// key and, within a key, in sub-range order, so items with equal keys
/// keep their order and the result does not depend on `num_threads`.
///
/// @param[in] n Size of the range.
/// @param[in] num_keys Number of keys. Keys are in `[0, num_keys)`.
/// @param[in] num_threads Maximum number of threads to use. Must be
/// >= 1.
/// @param[in] count Called as `count(i0, i1, c)` to add to `c[k]` the
/// number of items with key `k` in `[i0, i1)`.
/// @param[in] scatter Called as `scatter(i0, i1, pos)` to place each
/// item of `[i0, i1)` with key `k`, in order, at position `pos[k]++`.
/// @return Number of items with each key.
/// @note Uses `num_keys` counts per sub-range, each sub-range's
/// counts padded to whole cache lines.
template <typename C, typename S>
  requires std::invocable<const C&, std::int64_t, std::int64_t,
                          std::span<std::int32_t>>
           and std::invocable<const S&, std::int64_t, std::int64_t,
                              std::span<std::int32_t>>
std::vector<std::int32_t> counting_scatter(std::int64_t n, std::size_t num_keys,
                                           int num_threads, const C& count,
                                           const S& scatter)
{
  // Pad each sub-range's table to whole, aligned cache lines, so that
  // threads updating their tables do not share cache lines
  constexpr std::size_t line_size = 64 / sizeof(std::int32_t);
  const std::size_t stride = (num_keys + line_size - 1) / line_size * line_size;
  const int num_ranges = num_sub_ranges(n, num_threads);
  std::vector<std::int32_t> storage(num_ranges * stride + line_size, 0);
  void* data = storage.data();
  std::size_t space = storage.size() * sizeof(std::int32_t);
  std::span<std::int32_t> pos(
      static_cast<std::int32_t*>(std::align(
          64, num_ranges * stride * sizeof(std::int32_t), data, space)),
      num_ranges * stride);
  auto range_pos = [pos, stride, num_keys](int t)
  { return pos.subspan(t * stride, num_keys); };

  for_each_range(n, num_threads,
                 [&count, &range_pos](int t, std::int64_t i0, std::int64_t i1)
                 { count(i0, i1, range_pos(t)); });

  // Turn the counts into key-major, then sub-range, positions
  std::vector<std::int32_t> key_count(num_keys);
  std::int32_t offset = 0;
  for (std::size_t k = 0; k < num_keys; ++k)
  {
    const std::int32_t start = offset;
    for (int t = 0; t < num_ranges; ++t)
      offset += std::exchange(pos[t * stride + k], offset);
    key_count[k] = offset - start;
  }

  for_each_range(n, num_threads,
                 [&scatter, &range_pos](int t, std::int64_t i0, std::int64_t i1)
                 { scatter(i0, i1, range_pos(t)); });

  return key_count;
}

/// @brief Base-2 logarithm of the width of the bands that group keys for
/// a threaded counting sort.
///
/// Bands of consecutive keys keep the per-thread counts of
/// common::counting_scatter small when there are many keys.
///
/// @param[in] max_key Largest key. Keys are in `[0, max_key]`.
/// @param[in] num_threads Number of threads. Must be >= 1.
/// @return Smallest `shift` for which key `k` being in band `k >>
/// shift` gives at most `256 * num_threads` bands.
inline int band_shift(std::uint64_t max_key, int num_threads)
{
  assert(num_threads >= 1);
  const std::uint64_t max_bands = 256 * static_cast<std::uint64_t>(num_threads);
  int shift = 0;
  while ((max_key >> shift) >= max_bands)
    ++shift;
  return shift;
}

/// @brief Split consecutive bands of items into groups with similar
/// numbers of items.
/// @param[in] band_start Offset of the first item of each band, followed
/// by the number of items. Must not be empty.
/// @param[in] num_groups Number of groups. Must be >= 1.
/// @return First band of each group, followed by the number of bands.
/// Groups may be empty.
inline std::vector<std::size_t>
balanced_groups(std::span<const std::int32_t> band_start, int num_groups)
{
  assert(!band_start.empty());
  assert(num_groups >= 1);
  std::vector<std::size_t> group_band(num_groups + 1, band_start.size() - 1);
  group_band.front() = 0;
  const std::int64_t num_items = band_start.back();
  for (int g = 1; g < num_groups; ++g)
  {
    const std::int64_t target = num_items * g / num_groups;
    group_band[g] = std::ranges::distance(
        band_start.begin(), std::ranges::lower_bound(band_start, target));
  }
  return group_band;
}

/// @brief Minimum and maximum of values, using multiple threads.
///
/// The per-value work is small, so each thread processes at least
/// `8 * common::min_sub_range_size` values.
///
/// @param[in] values Values, e.g. a `std::vector` or `std::span`.
/// @param[in] num_threads Maximum number of threads to use. Must be
/// >= 1.
/// @return Minimum and maximum of `values`. If `values` is empty,
/// `std::numeric_limits<T>::max()` and
/// `std::numeric_limits<T>::lowest()`, where `T` is the value type.
template <typename R>
  requires std::ranges::contiguous_range<R> and std::ranges::sized_range<R>
           and (std::integral<std::ranges::range_value_t<R>>
                or std::floating_point<std::ranges::range_value_t<R>>)
std::pair<std::ranges::range_value_t<R>, std::ranges::range_value_t<R>>
parallel_minmax(const R& values, int num_threads)
{
  using T = std::ranges::range_value_t<R>;
  constexpr std::int64_t min_size = 8 * min_sub_range_size;
  const std::span<const T> x(values);
  std::vector<std::pair<T, T>> range_t(
      num_sub_ranges(x.size(), num_threads, min_size),
      {std::numeric_limits<T>::max(), std::numeric_limits<T>::lowest()});
  for_each_range(
      x.size(), num_threads,
      [x, &range_t](int t, std::int64_t i0, std::int64_t i1)
      {
        if (i0 < i1)
        {
          auto [it0, it1] = std::ranges::minmax_element(x.subspan(i0, i1 - i0));
          range_t[t] = {*it0, *it1};
        }
      },
      min_size);

  std::pair<T, T> r = range_t.front();
  for (std::pair<T, T> r_t : range_t)
    r = {std::min(r.first, r_t.first), std::max(r.second, r_t.second)};
  return r;
}

/// @brief Concatenate per-sub-range buffers, in order.
///
/// @param[in] chunks Buffers to join, e.g. one per sub-range of
/// common::for_each_range. A single buffer is moved into the result;
/// otherwise each buffer is released once joined. Use
/// common::uninit_vector buffers to avoid zero-filling the result.
/// @param[in] num_threads Maximum number of threads to use. Must be
/// >= 1.
/// @return The buffers, joined end to end.
template <typename T, typename A>
  requires(!std::same_as<T, bool>)
std::vector<T, A> concatenate(std::vector<std::vector<T, A>>&& chunks,
                              int num_threads)
{
  if (chunks.size() == 1)
    return std::move(chunks.front());

  std::vector<std::size_t> offsets(chunks.size() + 1, 0);
  for (std::size_t i = 0; i < chunks.size(); ++i)
    offsets[i + 1] = offsets[i] + chunks[i].size();

  std::vector<T, A> joined;
  num_threads = num_sub_ranges(offsets.back(), num_threads);
  if (num_threads == 1)
  {
    // Append, to avoid initialising the entries before the copy
    joined.reserve(offsets.back());
    for (std::vector<T, A>& c : chunks)
    {
      joined.insert(joined.end(), c.begin(), c.end());
      c = std::vector<T, A>();
    }
    return joined;
  }

  // The minimum range size is 1, as each item is a whole buffer
  joined.resize(offsets.back());
  for_each_range(
      chunks.size(), num_threads,
      [&chunks, &offsets, &joined](std::size_t i0, std::size_t i1)
      {
        for (std::size_t i = i0; i < i1; ++i)
        {
          std::ranges::copy(chunks[i], std::next(joined.begin(), offsets[i]));
          chunks[i] = std::vector<T, A>();
        }
      },
      1);
  return joined;
}

/// @brief Collect values from sub-ranges of `[0, n)` using multiple
/// threads, e.g. the members of a range that satisfy a condition.
///
/// @tparam T Type of the collected values.
/// @param[in] n Size of the range.
/// @param[in] num_threads Maximum number of threads to use. Must be
/// >= 1.
/// @param[in] f Called as `f(i0, i1, values)` for each sub-range of
/// common::for_each_range. Appends to `values`, which is initially empty
/// and private to the sub-range.
/// @return Values from each sub-range, joined in sub-range order.
template <typename T, typename F>
  requires std::invocable<const F&, std::int64_t, std::int64_t, std::vector<T>&>
std::vector<T> collect(std::int64_t n, int num_threads, const F& f)
{
  std::vector<std::vector<T>> values_t(num_sub_ranges(n, num_threads));
  for_each_range(n, num_threads,
                 [&f, &values_t](int t, std::int64_t i0, std::int64_t i1)
                 {
                   // Filled locally, as the entries of `values_t` share
                   // cache lines
                   std::vector<T> values;
                   f(i0, i1, values);
                   values_t[t] = std::move(values);
                 });
  return concatenate(std::move(values_t), num_threads);
}

/// @brief View buffers as one contiguous array, copying only if there
/// is more than one.
///
/// @param[in] chunks Buffers to view, in order.
/// @param[out] storage Receives the joined buffers if `chunks` has more
/// than one; otherwise left unchanged.
/// @return `chunks.front()` if `chunks` has one buffer, otherwise
/// `storage`.
template <typename T, typename A>
std::span<const T>
view_or_concatenate(const std::vector<std::vector<T, A>>& chunks,
                    std::vector<T, A>& storage)
{
  if (chunks.size() == 1)
    return chunks.front();

  std::size_t size = 0;
  for (const std::vector<T, A>& c : chunks)
    size += c.size();
  storage.clear();
  storage.reserve(size);
  for (const std::vector<T, A>& c : chunks)
    storage.insert(storage.end(), c.begin(), c.end());
  return storage;
}
} // namespace dolfinx::common
