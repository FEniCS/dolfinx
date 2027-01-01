// Copyright (C) 2026 Garth N. Wells
//
// This file is part of DOLFINx (https://www.fenicsproject.org)
//
// SPDX-License-Identifier:    LGPL-3.0-or-later

#include "sfc.h"
#include "AdjacencyList.h"
#include "partition.h"
#include <algorithm>
#include <array>
#include <bit>
#include <boost/multiprecision/cpp_int.hpp>
#include <cassert>
#include <compare>
#include <cstdint>
#include <dolfinx/common/MPI.h>
#include <dolfinx/common/Timer.h>
#include <dolfinx/common/sort.h>
#include <iterator>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <ranges>
#include <span>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

using namespace dolfinx;

namespace
{
/// Number of bits per coordinate used to quantise positions before a
/// space-filling curve key is computed. With three dimensions this gives
/// a 63-bit key.
constexpr int nbits = 21;

/// @brief Spread the low `nbits` bits of `v` out so that they occupy
/// every `gdim`-th bit position.
template <int gdim>
constexpr std::uint64_t spread_bits(std::uint64_t v)
{
  static_assert(gdim >= 1 and gdim <= 3);
  if constexpr (gdim == 2)
  {
    v = (v | v << 16) & 0x0000ffff0000ffff;
    v = (v | v << 8) & 0x00ff00ff00ff00ff;
    v = (v | v << 4) & 0x0f0f0f0f0f0f0f0f;
    v = (v | v << 2) & 0x3333333333333333;
    v = (v | v << 1) & 0x5555555555555555;
  }
  else if constexpr (gdim == 3)
  {
    v = (v | v << 32) & 0x1f00000000ffff;
    v = (v | v << 16) & 0x1f0000ff0000ff;
    v = (v | v << 8) & 0x100f00f00f00f00f;
    v = (v | v << 4) & 0x10c30c30c30c30c3;
    v = (v | v << 2) & 0x1249249249249249;
  }
  return v;
}

/// @brief Morton ('Z-order') curve key: the interleaved bits of the
/// quantised coordinates, using `gdim * nbits` bits.
template <int gdim>
struct MortonKey
{
  std::uint64_t operator()(const std::array<std::uint32_t, gdim>& c) const
  {
    std::uint64_t key = 0;
    for (int i = 0; i < gdim; ++i)
      key |= spread_bits<gdim>(c[i]) << i;
    return key;
  }
};

/// Rank count below which post-office routing uses PCX. PCX uses O(P) memory;
/// NBX is used above this limit to bound memory use.
constexpr int pcx_rank_limit = 10000;

/// Number of samples per output partition.
constexpr int oversample = 256;

/// Largest partition weight, relative to the average, for which the
/// partitions are not corrected.
constexpr double balance_tol = 1.01;

/// Maximum number of times that partitions are corrected.
constexpr int max_corrections = 6;

/// @brief A plan for routing values to the MPI rank that "owns" them,
/// via a sparse neighbourhood exchange.
///
/// The neighbourhood communicator (`neigh_comm`) must be freed by the
/// caller with `MPI_Comm_free`.
struct RoutingPlan
{
  MPI_Comm neigh_comm;
  std::vector<std::int32_t> perm; // reorders local entries by owner rank
  std::vector<int> send_counts, send_disp; // sized to unique owners
  std::vector<int> recv_counts, recv_disp; // sized to discovered sources
};

/// @brief Compute a RoutingPlan that sends each local entry `i` to rank
/// `owner[i]`.
///
/// @note Collective.
RoutingPlan compute_routing_plan(MPI_Comm comm,
                                 std::span<const std::int32_t> owner)
{
  RoutingPlan plan;
  plan.perm.resize(owner.size());
  std::iota(plan.perm.begin(), plan.perm.end(), 0);
  dolfinx::radix_sort(plan.perm, [&owner](std::int32_t i) { return owner[i]; });

  std::vector<int> dest;
  {
    std::size_t i = 0;
    while (i < plan.perm.size())
    {
      std::int32_t r = owner[plan.perm[i]];
      dest.push_back(r);
      std::size_t j = i;
      while (j < plan.perm.size() and owner[plan.perm[j]] == r)
        ++j;
      plan.send_counts.push_back(static_cast<int>(j - i));
      i = j;
    }
  }

  const int size = dolfinx::MPI::size(comm);
  std::vector<int> src
      = size < pcx_rank_limit
            ? dolfinx::MPI::compute_graph_edges_pcx(comm, dest)
            : dolfinx::MPI::compute_graph_edges_nbx(comm, dest);
  std::ranges::sort(src);

  MPI_Dist_graph_create_adjacent(comm, src.size(), src.data(), MPI_UNWEIGHTED,
                                 dest.size(), dest.data(), MPI_UNWEIGHTED,
                                 MPI_INFO_NULL, false, &plan.neigh_comm);

  plan.recv_counts.resize(src.size());
  plan.send_counts.reserve(1); // ensure data is not a nullptr
  plan.recv_counts.reserve(1); // ensure data is not a nullptr
  MPI_Neighbor_alltoall(plan.send_counts.data(), 1, MPI_INT,
                        plan.recv_counts.data(), 1, MPI_INT, plan.neigh_comm);

  plan.send_disp.assign(dest.size() + 1, 0);
  std::partial_sum(plan.send_counts.begin(), plan.send_counts.end(),
                   std::next(plan.send_disp.begin()));
  plan.recv_disp.assign(src.size() + 1, 0);
  std::partial_sum(plan.recv_counts.begin(), plan.recv_counts.end(),
                   std::next(plan.recv_disp.begin()));

  return plan;
}

/// @brief Route (key, weight) pairs (one pair per RoutingPlan::perm
/// entry) to their owning ranks, in a single combined exchange since
/// both share the same routing plan. A key, reinterpreted as
/// std::int64_t, is exchanged alongside its weight in one
/// MPI_Neighbor_alltoallv call by doubling the plan's per-rank
/// counts/displacements, rather than issuing two separate calls.
/// @return Received keys and weights, grouped by sending rank.
std::pair<std::vector<std::uint64_t>, std::vector<std::int64_t>>
route_key_weight(const RoutingPlan& plan, std::span<const std::uint64_t> keys,
                 std::span<const std::int64_t> weights)
{
  std::vector<std::int64_t> send_buf(2 * plan.perm.size());
  for (std::size_t i = 0; i < plan.perm.size(); ++i)
  {
    send_buf[2 * i] = static_cast<std::int64_t>(keys[plan.perm[i]]);
    send_buf[2 * i + 1] = weights[plan.perm[i]];
  }

  auto scale2 = [](int c) { return 2 * c; };
  std::vector<int> send_counts(plan.send_counts.size());
  std::ranges::transform(plan.send_counts, send_counts.begin(), scale2);
  std::vector<int> send_disp(plan.send_disp.size());
  std::ranges::transform(plan.send_disp, send_disp.begin(), scale2);
  std::vector<int> recv_counts(plan.recv_counts.size());
  std::ranges::transform(plan.recv_counts, recv_counts.begin(), scale2);
  std::vector<int> recv_disp(plan.recv_disp.size());
  std::ranges::transform(plan.recv_disp, recv_disp.begin(), scale2);

  std::vector<std::int64_t> recv_buf(recv_disp.back());
  send_buf.reserve(1);    // ensure data is not a nullptr
  send_counts.reserve(1); // ensure data is not a nullptr
  recv_counts.reserve(1); // ensure data is not a nullptr
  recv_buf.reserve(1);    // ensure data is not a nullptr
  MPI_Neighbor_alltoallv(send_buf.data(), send_counts.data(), send_disp.data(),
                         MPI_INT64_T, recv_buf.data(), recv_counts.data(),
                         recv_disp.data(), MPI_INT64_T, plan.neigh_comm);

  std::vector<std::uint64_t> recv_keys(recv_disp.back() / 2);
  std::vector<std::int64_t> recv_weights(recv_keys.size());
  for (std::size_t i = 0; i < recv_keys.size(); ++i)
  {
    recv_keys[i] = static_cast<std::uint64_t>(recv_buf[2 * i]);
    recv_weights[i] = recv_buf[2 * i + 1];
  }

  return {std::move(recv_keys), std::move(recv_weights)};
}

/// @brief Assign each of `keys` an owning rank, by slicing
/// `[gmin, gmax]` into `size` equal-width, contiguous ranges (rank `r`
/// owns range `r`). Computed in `double`, so this is an approximate
/// (not exact-integer) partition of the key range -- acceptable here
/// since it only decides which rank does the work of locating a
/// splitter, not the splitter value itself.
std::vector<std::int32_t> key_range_owners(std::span<const std::uint64_t> keys,
                                           std::uint64_t gmin,
                                           std::uint64_t gmax, int size)
{
  const double width = static_cast<double>(gmax - gmin) + 1.0;
  std::vector<std::int32_t> owner(keys.size());
  for (std::size_t j = 0; j < keys.size(); ++j)
  {
    double frac = static_cast<double>(keys[j] - gmin) / width;
    owner[j] = std::clamp(static_cast<std::int32_t>(frac * size), 0, size - 1);
  }
  return owner;
}

/// @brief floor(total * p / n), without overflowing `std::int64_t`.
///
/// `total` must be non-negative, `n` must be positive, and `p` must be
/// in [0, n]. `total`, `p` and `n` are not otherwise bounded -- in
/// particular a call site summing point/weight counts across many
/// ranks can exceed `int` range -- so the intermediate product is
/// formed in 128 bits rather than relying on any tighter bound holding
/// at every call site.
std::int64_t scaled_target(std::int64_t total, std::int64_t p, std::int64_t n)
{
  assert(total >= 0 and n > 0 and p >= 0 and p <= n);
  using boost::multiprecision::uint128_t;
  return static_cast<std::int64_t>(uint128_t(total) * uint128_t(p)
                                   / uint128_t(n));
}

/// @brief Return the local share of a globally bounded sample.
///
/// Every rank with points receives one sample so that its contribution
/// to the weight distribution is retained. Remaining samples are
/// allocated proportionally to the number of additional local points.
std::size_t sample_size(MPI_Comm comm, std::size_t num_points, int nparts)
{
  const int rank = dolfinx::MPI::rank(comm);
  std::array<std::int64_t, 2> local_counts
      = {static_cast<std::int64_t>(num_points), num_points > 0 ? 1 : 0};
  std::array<std::int64_t, 2> global_counts;
  const std::int64_t local_extra_points
      = num_points > 0 ? static_cast<std::int64_t>(num_points) - 1 : 0;
  std::int64_t extra_offset = 0;

  // global_counts and extra_offset each depend only on this rank's local
  // input, not on each other, so start both collectives before waiting on
  // either -- one round-trip latency instead of two.
  std::array<MPI_Request, 2> requests;
  MPI_Iallreduce(local_counts.data(), global_counts.data(), 2, MPI_INT64_T,
                 MPI_SUM, comm, &requests[0]);
  MPI_Iexscan(&local_extra_points, &extra_offset, 1, MPI_INT64_T, MPI_SUM, comm,
              &requests[1]);
  MPI_Waitall(2, requests.data(), MPI_STATUSES_IGNORE);

  const std::int64_t total_points = global_counts[0];
  const std::int64_t num_nonempty_ranks = global_counts[1];
  const std::int64_t num_samples = std::min(
      total_points, std::max(static_cast<std::int64_t>(oversample) * nparts,
                             num_nonempty_ranks));
  const std::int64_t total_extra_points = total_points - num_nonempty_ranks;

  if (rank == 0)
    extra_offset = 0;

  if (num_points == 0)
    return 0;

  const std::int64_t extra_samples = num_samples - num_nonempty_ranks;
  return 1
         + (total_extra_points > 0
                ? scaled_target(extra_samples,
                                extra_offset + local_extra_points,
                                total_extra_points)
                      - scaled_target(extra_samples, extra_offset,
                                      total_extra_points)
                : 0);
}

/// @brief Lookup table that converts coordinates to a position along a
/// Hilbert curve, `levels` bits of each coordinate at a time.
///
/// The curve is that of Skilling's algorithm (J. Skilling, Programming
/// the Hilbert curve, AIP Conf. Proc. 707, 2004). Working from the most
/// significant bit, the algorithm uses one bit of each coordinate to
/// find the next `gdim` bits of the key, and to choose how to transform
/// the lower bits: by inverting coordinates and exchanging them with
/// the first coordinate. The transformations compose to one of a small
/// number of 'states', so the algorithm is a finite state machine that
/// can be tabulated.
template <int gdim>
class HilbertTable
{
public:
  /// Number of bits of each coordinate consumed by one lookup
  static constexpr int levels = 3;
  static_assert(nbits % levels == 0);

  /// Number of key bits produced by one lookup
  static constexpr int width = gdim * levels;

  /// Mask for the key bits of a table entry. The bits above are the next
  /// state, positioned for use as a table offset.
  static constexpr std::uint32_t mask = (std::uint32_t(1) << width) - 1;

  HilbertTable()
  {
    // Find all states reachable from the initial one, with the key bits
    // and the next state for each value of one bit per coordinate
    constexpr int n = 1 << gdim;
    std::vector<State> states(1);
    std::vector<std::array<std::array<std::uint32_t, 2>, n>> steps;
    for (std::size_t s = 0; s < states.size(); ++s)
    {
      auto& step = steps.emplace_back();
      for (int bits = 0; bits < n; ++bits)
      {
        auto [key, next] = advance(states[s], bits);
        auto it = std::ranges::find(states, next);
        step[bits] = {
            key, static_cast<std::uint32_t>(std::distance(states.begin(), it))};
        if (it == states.end())
          states.push_back(next);
      }
    }

    // At most 48 states (gdim = 3), so entries fit in 16 bits
    assert((states.size() << width) <= (std::size_t(1) << 16));

    // Compose `levels` steps into one lookup
    _table.resize(states.size() << width);
    for (std::size_t s = 0; s < states.size(); ++s)
    {
      for (std::uint32_t bits = 0; bits <= mask; ++bits)
      {
        std::uint32_t state = s;
        std::uint32_t key = 0;
        for (int l = levels - 1; l >= 0; --l)
        {
          auto [k, next] = steps[state][(bits >> (l * gdim)) & (n - 1)];
          key = (key << gdim) | k;
          state = next;
        }
        _table[(s << width) | bits]
            = static_cast<std::uint16_t>((state << width) | key);
      }
    }
  }

  /// @brief Table entry for a state and coordinate bits.
  /// @param[in] entry Previous entry (0 for the first lookup).
  /// @param[in] bits Interleaved coordinate bits, the first coordinate
  /// being the most significant.
  std::uint32_t operator()(std::uint32_t entry, std::uint32_t bits) const
  {
    return _table[(entry & ~mask) | bits];
  }

private:
  // Transformation of the not-yet-visited bits of the coordinates:
  // component i is coordinate perm[i], inverted if flip[i]. `parity`
  // is the inversion applied to all bits by the final Gray code step.
  struct State
  {
    std::array<int, 3> perm = {0, 1, 2};
    std::array<int, 3> flip = {0, 0, 0};
    int parity = 0;
    bool operator==(const State&) const = default;
  };

  // Key bits and next state for one bit of each coordinate
  static std::pair<std::uint32_t, State> advance(State s, int bits)
  {
    std::array<int, gdim> c;
    for (int i = 0; i < gdim; ++i)
      c[i] = ((bits >> (gdim - 1 - s.perm[i])) & 1) ^ s.flip[i];

    // Invert or exchange the lower bits
    for (int i = 0; i < gdim; ++i)
    {
      if (c[i])
        s.flip[0] ^= 1;
      else
      {
        std::swap(s.perm[0], s.perm[i]);
        std::swap(s.flip[0], s.flip[i]);
      }
    }

    // Gray encode
    std::uint32_t key = 0;
    int gray = 0;
    for (int i = 0; i < gdim; ++i)
    {
      gray ^= c[i];
      key = (key << 1) | (gray ^ s.parity);
    }
    s.parity ^= gray;

    return {key, s};
  }

  std::vector<std::uint16_t> _table;
};

/// @brief Distance along a Hilbert curve of a point with quantised
/// coordinates, using `gdim * nbits` bits.
///
/// The curve is constructed in `gdim` dimensions.
template <int gdim>
class HilbertKey
{
public:
  std::uint64_t operator()(const std::array<std::uint32_t, gdim>& c) const
  {
    constexpr int width = HilbertTable<gdim>::width;
    constexpr std::uint32_t mask = HilbertTable<gdim>::mask;

    std::uint64_t bits = 0;
    for (int i = 0; i < gdim; ++i)
      bits |= spread_bits<gdim>(c[i]) << (gdim - 1 - i);

    std::uint64_t key = 0;
    std::uint32_t entry = 0;
    for (int shift = gdim * nbits - width; shift >= 0; shift -= width)
    {
      entry = _table(entry, (bits >> shift) & mask);
      key = (key << width) | (entry & mask);
    }
    return key;
  }

private:
  static const HilbertTable<gdim>& shared_table()
  {
    static const HilbertTable<gdim> table;
    return table;
  }

  // Held as a reference, since access via shared_table() checks that the
  // table is initialised, which is slow when repeated for each point
  const HilbertTable<gdim>& _table = shared_table();
};

/// @brief Validate point coordinates and return the number of points.
///
/// @param[in] x Point coordinates, row-major with `gdim` columns.
/// @param[in] gdim Number of coordinate components per point.
/// @return Number of points in `x`.
std::size_t check_point_coordinates(std::span<const double> x, int gdim)
{
  if (gdim < 1 or gdim > 3)
    throw std::invalid_argument("Geometric dimension must be 1, 2 or 3.");
  if (x.size() % gdim != 0)
  {
    throw std::invalid_argument(
        "Point coordinate array size is not a multiple of gdim.");
  }

  return x.size() / gdim;
}

/// @brief Compute point bounds as negated minima and maxima.
///
/// @param[in] x Point coordinates, row-major with `gdim` columns.
/// @param[in] gdim Number of coordinate components per point.
/// @param[in] num_points Number of points in `x`.
/// @return Bounds stored as negated minima followed by maxima.
std::array<double, 6> compute_point_extent(std::span<const double> x, int gdim,
                                           std::size_t num_points)
{
  std::array<double, 6> extent;
  extent.fill(std::numeric_limits<double>::lowest());
  for (std::size_t i = 0; i < num_points; ++i)
  {
    for (int d = 0; d < gdim; ++d)
    {
      extent[d] = std::max(extent[d], -x[gdim * i + d]);
      extent[3 + d] = std::max(extent[3 + d], x[gdim * i + d]);
    }
  }

  return extent;
}

/// @brief Quantise points and compute their space-filling-curve keys.
///
/// @tparam Key Curve key (MortonKey or HilbertKey).
/// @param[in] x Point coordinates, row-major with `gdim` columns.
/// @param[in] num_points Number of points in `x`.
/// @param[in] extent Point bounds as returned by compute_point_extent.
/// @return A key for each point, each less than `2^(gdim * nbits)`.
template <template <int> typename Key, int gdim>
std::vector<std::uint64_t> compute_sfc_keys(std::span<const double> x,
                                            std::size_t num_points,
                                            const std::array<double, 6>& extent)
{
  // Use the same scale for all directions. Scaling each direction by its
  // own width would stretch the curve with the bounding box, e.g. for a
  // long channel or a thin plate, and partitions would be long and thin,
  // with large interfaces.
  constexpr double range = (1 << nbits) - 1;
  double width = 0;
  for (int d = 0; d < gdim; ++d)
    width = std::max(width, extent[3 + d] + extent[d]);
  const double scale = width > 0 ? range / width : 0;

  const Key<gdim> key;
  std::vector<std::uint64_t> keys(num_points);
  for (std::size_t i = 0; i < num_points; ++i)
  {
    std::array<std::uint32_t, gdim> c;
    for (int d = 0; d < gdim; ++d)
    {
      c[d] = static_cast<std::uint32_t>(scale * (x[gdim * i + d] + extent[d]));
    }
    keys[i] = key(c);
  }

  return keys;
}

/// @brief As above, with the number of coordinate components given at
/// run time.
template <template <int> typename Key>
std::vector<std::uint64_t> compute_sfc_keys(std::span<const double> x, int gdim,
                                            std::size_t num_points,
                                            const std::array<double, 6>& extent)
{
  switch (gdim)
  {
  case 1:
    return compute_sfc_keys<Key, 1>(x, num_points, extent);
  case 2:
    return compute_sfc_keys<Key, 2>(x, num_points, extent);
  default:
    return compute_sfc_keys<Key, 3>(x, num_points, extent);
  }
}

/// @brief Buckets that group keys by their leading bits, after the
/// smallest key has been subtracted.
struct KeyBuckets
{
  std::uint64_t min; // Smallest key
  int shift;         // Number of trailing bits that are ignored
  std::size_t size;  // Number of buckets

  /// Bucket of a key
  std::size_t operator()(std::uint64_t key) const
  {
    return (key - min) >> shift;
  }
};

/// @brief Create buckets that hold around 64 keys each if the keys are
/// evenly spread between the smallest and the largest key.
///
/// @param[in] n Number of keys. Must be positive.
/// @param[in] key Function that returns key `i`.
/// @return Buckets, of which there are at most 2^16.
template <typename F>
KeyBuckets create_buckets(std::size_t n, F key)
{
  std::uint64_t min = key(0);
  std::uint64_t max = min;
  for (std::size_t i = 1; i < n; ++i)
  {
    const std::uint64_t k = key(i);
    min = std::min(min, k);
    max = std::max(max, k);
  }

  const int bits = std::clamp(static_cast<int>(std::bit_width(n)) - 6, 0, 16);
  const int shift
      = std::max(static_cast<int>(std::bit_width(max - min)) - bits, 0);
  return {min, shift, ((max - min) >> shift) + 1};
}

/// @brief A key and an attached value. Keys are moved together with their
/// value when sorting, since looking keys up via an index makes a cache
/// miss for almost every access.
struct Entry
{
  std::uint64_t key;
  std::int64_t value;
  auto operator<=>(const Entry&) const = default;
};

void sort_entries(std::span<Entry> entries);

/// @brief Sort entries by key.
///
/// Entries are scattered into buckets that are small enough to stay in
/// cache, and each bucket is then sorted. Buckets that are still large,
/// because the keys are clustered, are divided in the same way.
///
/// @param[in] in Entries. Entries with equal keys must be in ascending
/// order, or their order must not matter.
/// @param[out] out Sorted entries.
template <std::ranges::random_access_range R>
void sort_entries(const R& in, std::span<Entry> out)
{
  if (out.empty())
    return;

  const std::size_t n = out.size();
  const KeyBuckets bucket
      = create_buckets(n, [&in](std::size_t i) { return in[i].key; });
  std::vector<std::size_t> offsets(bucket.size + 1, 0);
  for (std::size_t i = 0; i < n; ++i)
    ++offsets[bucket(in[i].key) + 1];
  std::partial_sum(offsets.begin(), offsets.end(), offsets.begin());
  for (std::size_t i = 0; i < n; ++i)
  {
    const Entry e = in[i];
    out[offsets[bucket(e.key)]++] = e;
  }

  // All keys are equal
  if (bucket.shift == 0 and bucket.size == 1)
    return;

  // offsets[b] is now the end of bucket b
  std::size_t begin = 0;
  for (std::size_t end : offsets)
  {
    sort_entries(out.subspan(begin, end - begin));
    begin = end;
  }
}

/// @brief As above, but sort in place.
void sort_entries(std::span<Entry> entries)
{
  if (entries.size() <= 1024)
    std::ranges::sort(entries);
  else
    sort_entries(std::vector<Entry>(entries.begin(), entries.end()), entries);
}

/// @brief Find the keys at given positions in the cumulative weight of
/// the sorted keys, without sorting all keys.
///
/// The weight of each bucket of keys with the same leading bits is
/// computed first. Only the buckets that hold a requested position are
/// then sorted.
///
/// @param[in] keys Keys. Must not be empty.
/// @param[in] weight Function that returns the (non-negative) weight of
/// key `i`.
/// @param[in] targets Positions, in ascending order.
/// @return For each target, the first key in sorted order for which the
/// weight up to and including the key exceeds the target, or the last
/// key if there is none.
template <typename W>
std::vector<std::uint64_t> select_keys(std::span<const std::uint64_t> keys,
                                       W weight,
                                       std::span<const std::int64_t> targets)
{
  const KeyBuckets bucket_index
      = create_buckets(keys.size(), [keys](std::size_t i) { return keys[i]; });
  std::vector<std::int64_t> bucket_weight(bucket_index.size, 0);
  std::vector<std::int32_t> count(bucket_index.size, 0);
  for (std::size_t i = 0; i < keys.size(); ++i)
  {
    const std::size_t b = bucket_index(keys[i]);
    bucket_weight[b] += weight(i);
    ++count[b];
  }

  // Find the bucket for each target, and the positions of the keys of
  // these buckets in an array that holds keys from these buckets only
  struct Bucket
  {
    std::int64_t weight_before;
    std::size_t begin, end;
    std::size_t num_targets;
  };
  std::vector<Bucket> buckets;
  std::vector<std::int32_t> slot(bucket_index.size, -1);
  std::size_t num_entries = 0;
  {
    std::size_t b = 0;
    std::int64_t before = 0;
    for (std::int64_t target : targets)
    {
      // The last bucket, which holds the largest key, also holds targets
      // that are not exceeded
      while (b + 1 < bucket_index.size and before + bucket_weight[b] <= target)
        before += bucket_weight[b++];
      if (slot[b] < 0)
      {
        slot[b] = static_cast<std::int32_t>(buckets.size());
        buckets.push_back({before, num_entries, num_entries, 0});
        num_entries += count[b];
      }
      ++buckets.back().num_targets;
    }
  }

  auto entries = std::make_unique_for_overwrite<Entry[]>(num_entries);
  for (std::size_t i = 0; i < keys.size(); ++i)
  {
    if (std::int32_t s = slot[bucket_index(keys[i])]; s >= 0)
      entries[buckets[s].end++] = {keys[i], weight(i)};
  }

  std::vector<std::uint64_t> selected;
  selected.reserve(targets.size());
  for (const Bucket& bucket : buckets)
  {
    sort_entries(
        std::span(entries.get() + bucket.begin, entries.get() + bucket.end));
    std::size_t pos = bucket.begin;
    std::int64_t cumulative = bucket.weight_before + entries[pos].value;
    for (std::size_t j = 0; j < bucket.num_targets; ++j)
    {
      const std::int64_t target = targets[selected.size()];
      while (pos + 1 < bucket.end and cumulative <= target)
        cumulative += entries[++pos].value;
      selected.push_back(entries[pos].key);
    }
  }

  return selected;
}

/// @brief Find the partition of each key from sorted splitters.
///
/// The search for a key is limited to the splitters that have the same
/// leading bits as the key, of which there are usually none.
///
/// @param[in] keys Keys.
/// @param[in] key_bits Number of bits used by the keys.
/// @param[in] splitters Splitters, in ascending order.
/// @return For each key, the number of splitters that are not greater
/// than the key.
std::vector<int> find_partitions(std::span<const std::uint64_t> keys,
                                 int key_bits,
                                 std::span<const std::uint64_t> splitters)
{
  // first[b] is the number of splitters in buckets before bucket b
  const int shift = key_bits - 12;
  std::vector<int> first((std::size_t(1) << (key_bits - shift)) + 1, 0);
  for (std::uint64_t s : splitters)
  {
    // A splitter past the end of the curve is greater than all keys
    if (s >> key_bits == 0)
      ++first[(s >> shift) + 1];
  }
  std::partial_sum(first.begin(), first.end(), first.begin());

  std::vector<int> part(keys.size());
  std::ranges::transform(
      keys, part.begin(),
      [&first, splitters, shift](std::uint64_t k) -> int
      {
        const std::uint64_t b = k >> shift;
        auto it = std::upper_bound(splitters.begin() + first[b],
                                   splitters.begin() + first[b + 1], k);
        return static_cast<int>(std::distance(splitters.begin(), it));
      });

  return part;
}

/// @brief Weight of each point.
///
/// Negative weights are not supported. They are treated as zero, so that
/// cumulative weights never decrease.
struct PointWeight
{
  std::optional<std::span<const std::int32_t>> weights;

  /// Weight of point `i`
  std::int64_t operator()(std::size_t i) const
  {
    return weights ? std::max<std::int32_t>((*weights)[i], 0) : 1;
  }
};

/// @brief The part of a distributed sample that this rank owns. Each rank
/// owns the sample keys in one range of the curve, in rank order.
struct Sample
{
  std::vector<std::uint64_t> keys;
  std::vector<std::int64_t> weights;
  std::int64_t offset; // Weight of the sample on lower ranks
  std::int64_t weight; // Weight of the sample on this rank
};

/// @brief Find the keys at given positions in the cumulative weight of a
/// distributed sample.
///
/// @note Collective.
///
/// @param[in] comm MPI communicator.
/// @param[in] sample Distributed sample.
/// @param[in] targets Positions, in ascending order. Must be the same on
/// all ranks.
/// @return Key for each target.
std::vector<std::uint64_t> find_splitters(MPI_Comm comm, const Sample& sample,
                                          std::span<const std::int64_t> targets)
{
  // Each target is on exactly one rank. Contributions are otherwise left
  // at 0, so that the Allreduce can sum them.
  std::vector<std::uint64_t> splitters(targets.size(), 0);
  auto begin = std::ranges::lower_bound(targets, sample.offset);
  auto end = std::ranges::lower_bound(targets, sample.offset + sample.weight);
  if (begin != end)
  {
    std::vector<std::int64_t> local_targets(begin, end);
    for (std::int64_t& target : local_targets)
      target -= sample.offset;
    std::ranges::copy(
        select_keys(
            sample.keys, [&w = sample.weights](std::size_t i) { return w[i]; },
            local_targets),
        std::next(splitters.begin(), std::distance(targets.begin(), begin)));
  }

  MPI_Allreduce(MPI_IN_PLACE, splitters.data(), splitters.size(), MPI_UINT64_T,
                MPI_SUM, comm);
  return splitters;
}

/// @brief Divide the curve into `nparts` partitions of (approximately)
/// equal weight, and find the partition of each point.
///
/// The splitters between partitions are estimated from the sample. They
/// are then corrected, if needed, using the exact weight of each
/// partition.
///
/// @note Collective.
///
/// @param[in] comm MPI communicator.
/// @param[in] nparts Number of partitions.
/// @param[in] keys Keys of the local points.
/// @param[in] key_bits Number of bits used by the keys.
/// @param[in] weight Weight of each local point.
/// @param[in] sample Distributed sample of the points.
/// @param[in] total_weight Weight of all points on all ranks. Must be
/// positive.
/// @return Partition of each local point.
std::vector<int> balanced_partitions(MPI_Comm comm, int nparts,
                                     std::span<const std::uint64_t> keys,
                                     int key_bits, const PointWeight& weight,
                                     const Sample& sample,
                                     std::int64_t total_weight)
{
  std::vector<std::int64_t> targets(nparts - 1);
  for (int p = 1; p < nparts; ++p)
    targets[p - 1] = scaled_target(total_weight, p, nparts);
  std::vector<std::uint64_t> splitters = find_splitters(comm, sample, targets);
  std::vector<int> part = find_partitions(keys, key_bits, splitters);

  // The sample is not exact: each rank contributes an error to the
  // position of a splitter, and the sum of the errors grows with the
  // number of ranks that have points close to the splitter. The global
  // weight of each partition gives the exact weight before each
  // splitter. Use this to correct the splitters until the balance is
  // good enough. All ranks have the same data, and so take the same
  // decisions.

  // Allow for a difference of one point
  const double max_weight
      = balance_tol * static_cast<double>(total_weight) / nparts + 1;

  // Splitters that have been tried, ordered by key
  struct Splitter
  {
    std::uint64_t key;
    std::int64_t before;   // Weight of all points with a smaller key
    std::int64_t position; // Position of the key in the sample
    auto operator<=>(const Splitter&) const = default;
  };
  std::vector<Splitter> tried
      = {{0, 0, 0}, {std::uint64_t(1) << key_bits, total_weight, total_weight}};
  std::vector<std::int64_t> positions = targets;
  for (int k = 0;; ++k)
  {
    std::vector<std::int64_t> partition_weight(nparts, 0);
    for (std::size_t i = 0; i < part.size(); ++i)
      partition_weight[part[i]] += weight(i);
    MPI_Allreduce(MPI_IN_PLACE, partition_weight.data(), nparts, MPI_INT64_T,
                  MPI_SUM, comm);
    if (k == 0
        and static_cast<double>(*std::ranges::max_element(partition_weight))
                <= max_weight)
    {
      return part;
    }

    // Splitters are in ascending order, so the tried splitters stay sorted
    // by merging
    const std::size_t num_tried = tried.size();
    std::int64_t before = 0;
    for (std::size_t p = 0; p < splitters.size(); ++p)
    {
      before += partition_weight[p];
      tried.push_back({splitters[p], before, positions[p]});
    }
    std::ranges::inplace_merge(tried, tried.begin() + num_tried);
    assert(std::ranges::is_sorted(tried));

    // For each target, find the last tried splitter s0 with a weight that
    // does not exceed the target, and the next one, s1. Take the closest,
    // and estimate where between s0 and s1 the target is.
    std::vector<std::uint64_t> best(splitters.size());
    std::int64_t max_diff = 0;
    std::int64_t before_prev = 0;
    auto it = tried.begin();
    for (std::size_t p = 0; p < targets.size(); ++p)
    {
      while (it->before <= targets[p])
        ++it;
      const Splitter& s0 = *std::prev(it);
      const Splitter& s1 = *it;
      const Splitter& s
          = targets[p] - s0.before <= s1.before - targets[p] ? s0 : s1;
      best[p] = s.key;
      max_diff = std::max(max_diff, s.before - before_prev);
      before_prev = s.before;

      // The sample follows the density of the points, but its resolution
      // is limited. Interpolate the position in the sample first, and the
      // key when s0 and s1 are close.
      const double t = static_cast<double>(targets[p] - s0.before)
                       / static_cast<double>(s1.before - s0.before);
      positions[p] = s0.position
                     + static_cast<std::int64_t>(
                         t * static_cast<double>(s1.position - s0.position));
      splitters[p] = s0.key
                     + static_cast<std::uint64_t>(
                         t * static_cast<double>(s1.key - s0.key));
    }
    max_diff = std::max(max_diff, total_weight - before_prev);

    if (k == max_corrections or static_cast<double>(max_diff) <= max_weight)
      return find_partitions(keys, key_bits, best);

    if (k < max_corrections / 2)
      splitters = find_splitters(comm, sample, positions);
    part = find_partitions(keys, key_bits, splitters);
  }
}

/// @brief Partition points into `nparts` groups of (approximately) equal
/// weight by their position along a space-filling curve.
///
/// @tparam Key Curve key (MortonKey or HilbertKey).
/// @param[in] comm MPI communicator the points are distributed across.
/// @param[in] nparts Number of partitions.
/// @param[in] x Point coordinates, row-major with `gdim` columns.
/// @param[in] gdim Number of coordinate components per point.
/// @param[in] weights Point weights, one entry per row of `x`. If
/// `std::nullopt`, points are treated as having equal weight.
/// @return Partition index in `[0, nparts)` for each point.
template <template <int> typename Key>
std::vector<int>
partition_by_curve(MPI_Comm comm, int nparts, std::span<const double> x,
                   int gdim,
                   std::optional<std::span<const std::int32_t>> weights)
{
  const std::size_t num_points = check_point_coordinates(x, gdim);
  if (nparts < 1)
    throw std::invalid_argument("Number of partitions must be > 0.");
  if (weights and weights->size() != num_points)
  {
    throw std::invalid_argument(
        "Number of point weights does not match the number of points.");
  }

  if (nparts == 1)
    return std::vector<int>(num_points, 0);

  std::array<double, 6> extent = compute_point_extent(x, gdim, num_points);
  std::array<double, 6> recv;
  MPI_Allreduce(extent.data(), recv.data(), 6, MPI_DOUBLE, MPI_MAX, comm);
  extent = recv;
  const std::vector<std::uint64_t> keys
      = compute_sfc_keys<Key>(x, gdim, num_points, extent);

  // Sample the local keys/weights, using a global budget that is a
  // fixed factor per partition. A sample is kept for every non-empty
  // rank, with the remainder distributed in proportion to local point
  // counts. Splitters are then found at equal cumulative-weight
  // positions of the *distributed* sample, cutting the global key
  // order into `nparts` pieces of approximately equal weight, without
  // ever sorting the full key set across ranks.
  //
  // Note: the sample is taken by position in the sorted local keys, so
  // that it is a systematic sample of the local (key, cumulative weight)
  // relationship. Sampling in incoming order instead makes the sample a
  // random one, whose much larger variance shows up directly as
  // partition imbalance (measured: 7% versus under 1% for a mesh whose
  // cells arrive in an order unrelated to their position).
  //
  // Splitters are located via a "post office" scheme rather than
  // gathering the sample to every rank (as an Allgatherv would): each
  // rank owns a slice of the key range and only the sample entries
  // that fall in it, so per-rank cost scales with the sample size
  // divided across ranks, not multiplied by the rank count.
  const int size = dolfinx::MPI::size(comm);
  const int rank = dolfinx::MPI::rank(comm);
  const std::size_t n = sample_size(comm, num_points, nparts);

  const PointWeight weight{weights};
  std::int64_t local_total = 0;
  for (std::size_t i = 0; i < num_points; ++i)
    local_total += weight(i);

  std::vector<std::uint64_t> sample_keys;
  if (n > 0)
  {
    // Sample j is the first point whose cumulative weight exceeds target
    // j, which lies in the j-th of n equal ranges of the local weight.
    // The position in the range differs between ranks, since ranks with
    // points from the same region would otherwise pick almost the same
    // samples. Targets need not be exact, so use double to avoid
    // overflow.
    const double shift = (rank + 0.5) / size;
    std::vector<std::int64_t> targets(n);
    for (std::size_t j = 0; j < n; ++j)
    {
      targets[j] = static_cast<std::int64_t>(static_cast<double>(local_total)
                                             * (j + shift) / n);
    }
    sample_keys = select_keys(keys, weight, targets);
  }

  // Exact per-sample representative weight, summing to exactly
  // local_total regardless of how evenly n divides it. Used whether or
  // not `weights` is given, so the cross-rank cumulative tracking below
  // is one exact-integer code path either way.
  //
  // Sample j's weight is the target range it was actually selected to
  // cover -- [scaled_target(local_total, j, n), scaled_target(...,
  // j+1, n)) -- not just any split summing to local_total: the
  // position formula's rounding doesn't spread remainders evenly, so a
  // mismatched split shows up directly as partition imbalance.
  std::vector<std::int64_t> sample_weights(n);
  std::int64_t prev = 0;
  for (std::size_t j = 0; j < n; ++j)
  {
    std::int64_t next = scaled_target(local_total, static_cast<int>(j) + 1,
                                      static_cast<int>(n));
    sample_weights[j] = next - prev;
    prev = next;
  }

  // Reduce {-min, max} in one MPI_MAX, as for the bounding box above.
  // Keys fit in 63 bits, so reinterpreting as std::int64_t and negating
  // is always safe. A rank with no local sample contributes sentinels
  // that always lose the reduction (INT64_MAX negated for the min
  // side, INT64_MIN, never negated, for the max side), so if every
  // rank is empty the reduced max stays negative -- impossible for a
  // real key -- flagging the degenerate case before casting back to
  // std::uint64_t.
  std::array<std::int64_t, 2> local_bounds
      = {n > 0 ? -static_cast<std::int64_t>(sample_keys.front())
               : -std::numeric_limits<std::int64_t>::max(),
         n > 0 ? static_cast<std::int64_t>(sample_keys.back())
               : std::numeric_limits<std::int64_t>::min()};
  std::array<std::int64_t, 2> global_bounds;
  MPI_Allreduce(local_bounds.data(), global_bounds.data(), 2, MPI_INT64_T,
                MPI_MAX, comm);

  // Degenerate case: no points anywhere
  if (global_bounds[1] < 0)
    return std::vector<int>(num_points, 0);

  std::uint64_t gmin = static_cast<std::uint64_t>(-global_bounds[0]);
  std::uint64_t gmax = static_cast<std::uint64_t>(global_bounds[1]);

  std::vector<std::int32_t> owner
      = key_range_owners(sample_keys, gmin, gmax, size);
  RoutingPlan plan = compute_routing_plan(comm, owner);
  Sample sample;
  std::tie(sample.keys, sample.weights)
      = route_key_weight(plan, sample_keys, sample_weights);
  MPI_Comm_free(&plan.neigh_comm);
  sample.weight = std::accumulate(sample.weights.begin(), sample.weights.end(),
                                  std::int64_t(0));

  // Rank order matches key-range order (see key_range_owners), so an
  // exclusive scan of sample.weight gives each rank its offset into the
  // virtual, fully key-sorted, fully merged sample. Exact integer
  // arithmetic matters here: a scan over floating-point weights isn't
  // guaranteed bit-for-bit consistent across ranks, and could leave a
  // target unclaimed, or claimed twice, at a rank boundary.
  // The offset and total_weight both reduce the same sample.weight value but
  // don't depend on each other, so overlap them as above.
  sample.offset = 0;
  std::int64_t total_weight = 0;
  std::array<MPI_Request, 2> weight_requests;
  MPI_Iexscan(&sample.weight, &sample.offset, 1, MPI_INT64_T, MPI_SUM, comm,
              &weight_requests[0]);
  MPI_Iallreduce(&sample.weight, &total_weight, 1, MPI_INT64_T, MPI_SUM, comm,
                 &weight_requests[1]);
  MPI_Waitall(2, weight_requests.data(), MPI_STATUSES_IGNORE);
  if (rank == 0)
    sample.offset = 0; // Exscan leaves rank 0's recvbuf value unspecified

  // Degenerate case: total weight of zero
  if (total_weight <= 0)
    return std::vector<int>(num_points, 0);

  return balanced_partitions(comm, nparts, keys, gdim * nbits, weight, sample,
                             total_weight);
}

/// @brief Reorder points by their space-filling-curve keys.
///
/// @tparam Key Curve key (MortonKey or HilbertKey).
/// @param[in] x Point coordinates, row-major with `gdim` columns.
/// @param[in] gdim Number of coordinate components per point.
/// @return Reordering map from each input point to its output index.
template <template <int> typename Key>
std::vector<std::int32_t> reorder_by_curve(std::span<const double> x, int gdim)
{
  const std::size_t num_points = check_point_coordinates(x, gdim);
  const std::array<double, 6> extent
      = compute_point_extent(x, gdim, num_points);
  const std::vector<std::uint64_t> keys
      = compute_sfc_keys<Key>(x, gdim, num_points, extent);

  auto sorted = std::make_unique_for_overwrite<Entry[]>(num_points);
  sort_entries(std::views::iota(std::size_t(0), num_points)
                   | std::views::transform(
                       [&keys](std::size_t i) -> Entry
                       { return {keys[i], static_cast<std::int64_t>(i)}; }),
               std::span(sorted.get(), num_points));

  std::vector<std::int32_t> map(num_points);
  for (std::size_t pos = 0; pos < num_points; ++pos)
    map[sorted[pos].value] = static_cast<std::int32_t>(pos);
  return map;
}
} // namespace

//-----------------------------------------------------------------------------
std::vector<int> graph::partition_sfc_morton(
    MPI_Comm comm, int nparts, std::span<const double> x, int gdim,
    std::optional<std::span<const std::int32_t>> node_weights)
{
  common::Timer timer("Compute Morton SFC partition of points");
  return partition_by_curve<MortonKey>(comm, nparts, x, gdim, node_weights);
}
//-----------------------------------------------------------------------------
std::vector<int> graph::partition_sfc_hilbert(
    MPI_Comm comm, int nparts, std::span<const double> x, int gdim,
    std::optional<std::span<const std::int32_t>> node_weights)
{
  common::Timer timer("Compute Hilbert SFC partition of points");
  return partition_by_curve<HilbertKey>(comm, nparts, x, gdim, node_weights);
}
//-----------------------------------------------------------------------------
std::vector<std::int32_t> graph::reorder_sfc_morton(std::span<const double> x,
                                                    int gdim)
{
  common::Timer timer("Compute Morton SFC ordering of points");
  return reorder_by_curve<MortonKey>(x, gdim);
}
//-----------------------------------------------------------------------------
std::vector<std::int32_t> graph::reorder_sfc_hilbert(std::span<const double> x,
                                                     int gdim)
{
  common::Timer timer("Compute Hilbert SFC ordering of points");
  return reorder_by_curve<HilbertKey>(x, gdim);
}
//-----------------------------------------------------------------------------
