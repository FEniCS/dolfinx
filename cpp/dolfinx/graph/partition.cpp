// Copyright (C) 2020-2026 Garth N. Wells
//
// This file is part of DOLFINx (https://www.fenicsproject.org)
//
// SPDX-License-Identifier:    LGPL-3.0-or-later

#include "partition.h"
#include "AdjacencyList.h"
#include "partitioners.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <boost/unordered/unordered_flat_map.hpp>
#include <cassert>
#include <cstdint>
#include <dolfinx/common/MPI.h>
#include <dolfinx/common/Timer.h>
#include <dolfinx/common/log.h>
#include <dolfinx/common/sort.h>
#include <dolfinx/common/threading.h>
#include <iterator>
#include <memory>
#include <numeric>
#include <ranges>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

using namespace dolfinx;

namespace
{
/// @brief Setup shared by both graph::build::distribute overloads:
/// determine send/receive ranks and start exchanging item counts,
/// before each overload packs and exchanges its own payload.
///
/// The size exchange (`request`) is left pending so the caller can
/// overlap it with (potentially expensive) send-buffer packing.
struct DistributionPlan
{
  /// Storage for `dest_to_index`.
  std::unique_ptr<std::array<int, 3>[]> dest_to_index_storage;
  /// (destination rank, local index, owning rank) triples for each
  /// entry of `destinations`, one per outgoing edge, stably sorted by
  /// destination rank.
  /// @note Views `dest_to_index_storage`, so it stays valid when the
  /// plan is moved (the heap buffer does not move), until the storage
  /// is reset.
  std::span<std::array<int, 3>> dest_to_index;
  /// Unique destination ranks, i.e. the neighbourhood communicator's
  /// out-edges.
  std::vector<int> dest;
  /// Number of rows sent to each entry of `dest`.
  std::vector<std::int32_t> num_items_per_dest;
  /// Send displacements into `dest_to_index`, size `dest.size() + 1`.
  std::vector<std::int32_t> send_disp;
  /// Source ranks, i.e. the neighbourhood communicator's in-edges.
  std::vector<int> src;
  /// Number of rows received from each entry of `src`. Filled once
  /// `request` completes.
  std::vector<int> num_items_recv;
  /// Neighbourhood communicator. The caller must `MPI_Comm_free` it.
  MPI_Comm neigh_comm;
  /// Pending `MPI_Ineighbor_alltoall` for `num_items_recv`. The caller
  /// must `MPI_Wait` it before reading `num_items_recv`.
  MPI_Request request;
};

DistributionPlan compute_distribution_plan(
    MPI_Comm comm, const graph::AdjacencyList<std::int32_t>& destinations,
    int num_threads)
{
  DistributionPlan plan;

  // Build (dest, index, owning rank) list, stably sorted by destination
  // rank. Only grouping by destination is required downstream, and the
  // key is bounded by the communicator size.
  const std::size_t num_edges = destinations.array().size();
  plan.dest_to_index_storage
      = std::make_unique_for_overwrite<std::array<int, 3>[]>(num_edges);
  plan.dest_to_index = {plan.dest_to_index_storage.get(), num_edges};

  const int size = dolfinx::MPI::size(comm);
  const std::size_t table_size = static_cast<std::size_t>(num_threads) * size;
  if (num_threads > 1 and table_size <= num_edges)
  {
    // Counting sort: count each range's edges per rank, then scatter
    // each range from offsets ordered by rank and then range
    std::vector<std::int32_t> pos(table_size, 0);
    common::for_each_range(
        destinations.num_nodes(), num_threads,
        [&destinations, &pos, size](int t, std::int64_t n0, std::int64_t n1)
        {
          std::span<std::int32_t> count(pos.data() + t * size, size);
          for (std::int64_t i = n0; i < n1; ++i)
            for (int d : destinations.links(i))
              ++count[d];
        });

    std::int32_t offset = 0;
    for (int r = 0; r < size; ++r)
    {
      const std::int32_t start = offset;
      for (int t = 0; t < num_threads; ++t)
      {
        std::int32_t& p = pos[t * size + r];
        const std::int32_t count = p;
        p = offset;
        offset += count;
      }
      if (offset > start)
      {
        plan.dest.push_back(r);
        plan.num_items_per_dest.push_back(offset - start);
      }
    }

    common::for_each_range(
        destinations.num_nodes(), num_threads,
        [&destinations, &pos, size, dest_to_index = plan.dest_to_index](
            int t, std::int64_t n0, std::int64_t n1)
        {
          std::span<std::int32_t> next(pos.data() + t * size, size);
          for (std::int64_t i = n0; i < n1; ++i)
          {
            std::span<const std::int32_t> di = destinations.links(i);
            for (int d : di)
              dest_to_index[next[d]++] = {d, static_cast<int>(i), di.front()};
          }
        });
  }
  else
  {
    std::size_t k = 0;
    for (std::int32_t i = 0; i < destinations.num_nodes(); ++i)
    {
      std::span<const std::int32_t> di = destinations.links(i);
      for (int d : di)
        plan.dest_to_index[k++] = {d, i, di.front()};
    }
    dolfinx::radix_sort(plan.dest_to_index,
                        [](const std::array<int, 3>& e) { return e[0]; });

    // Unique destination ranks and the number of rows sent to each
    auto it = plan.dest_to_index.begin();
    while (it != plan.dest_to_index.end())
    {
      plan.dest.push_back(it->front());
      auto it1 = std::ranges::find_if(
          it, plan.dest_to_index.end(),
          [r = plan.dest.back()](const std::array<int, 3>& e)
          { return e[0] != r; });
      plan.num_items_per_dest.push_back(std::ranges::distance(it, it1));
      it = it1;
    }
  }

  // Determine source ranks. Sort ranks to make distribution
  // deterministic.
  plan.src = dolfinx::MPI::compute_graph_edges_nbx(comm, plan.dest);
  std::ranges::sort(plan.src);

  // Create neighbourhood communicator
  plan.dest.reserve(1);
  MPI_Dist_graph_create_adjacent(
      comm, plan.src.size(), plan.src.data(), MPI_UNWEIGHTED, plan.dest.size(),
      plan.dest.data(), MPI_UNWEIGHTED, MPI_INFO_NULL, false, &plan.neigh_comm);

  // Send number of rows to receivers
  plan.num_items_recv.resize(plan.src.size());
  plan.num_items_per_dest.reserve(1);
  plan.num_items_recv.reserve(1);
  MPI_Ineighbor_alltoall(plan.num_items_per_dest.data(), 1, MPI_INT,
                         plan.num_items_recv.data(), 1, MPI_INT,
                         plan.neigh_comm, &plan.request);

  // Compute send displacements
  plan.send_disp.resize(plan.num_items_per_dest.size() + 1, 0);
  std::partial_sum(plan.num_items_per_dest.begin(),
                   plan.num_items_per_dest.end(),
                   std::next(plan.send_disp.begin()));

  return plan;
}

/// @brief Pack the rows at positions `[i0, i1)` of `dest_to_index`
/// into the send buffer.
///
/// This code is thread-safe: a call writes only the send buffer rows
/// its own range covers.
///
/// @param[in] dest_to_index (destination rank, local index, owning
/// rank) triples, sorted by destination rank.
/// @param[in] i0 First position in `dest_to_index` to pack.
/// @param[in] i1 One past the last position in `dest_to_index` to pack.
/// @param[in] list Rows to distribute, flattened row-major.
/// @param[in] shape1 Number of entries per row of `list`. Buffer rows
/// append the owning rank and the original global index.
/// @param[in] offset_global Global index of this rank's first row.
/// @param[out] send_buffer Packed rows.
void pack_send_rows(std::span<const std::array<int, 3>> dest_to_index,
                    std::size_t i0, std::size_t i1,
                    std::span<const std::int64_t> list, std::size_t shape1,
                    std::int64_t offset_global,
                    std::span<std::int64_t> send_buffer)
{
  const std::size_t buffer_shape1 = shape1 + 2;
  for (std::size_t i = i0; i < i1; ++i)
  {
    const std::array<int, 3>& dest_data = dest_to_index[i];
    const std::size_t pos = dest_data[1];
    std::span b(send_buffer.data() + i * buffer_shape1, buffer_shape1);
    std::span row(list.data() + pos * shape1, shape1);
    std::ranges::copy(row, b.begin());

    auto info = b.last(2);
    info[0] = dest_data[2];        // Owning rank
    info[1] = pos + offset_global; // Original global index
  }
}
//-----------------------------------------------------------------------------

/// Received rows, in source rank order. Rows a rank sends to itself
/// are read in place from its send buffer rather than passed through
/// MPI.
struct RecvRows
{
  /// Rows received from other ranks, flattened row-major.
  std::span<const std::int64_t> remote;
  /// Rows sent to self, flattened row-major.
  std::span<const std::int64_t> self;
  /// Row range `[self0, self1)` of the rows sent to self.
  std::size_t self0, self1;
  /// Number of entries per row.
  std::size_t width;

  /// @brief Received row `q`.
  /// @param[in] q Row index, in source rank order.
  /// @return Entries of row `q`.
  std::span<const std::int64_t> operator()(std::size_t q) const
  {
    if (q < self0)
      return remote.subspan(q * width, width);
    else if (q < self1)
      return self.subspan((q - self0) * width, width);
    else
      return remote.subspan((q - (self1 - self0)) * width, width);
  }
};

/// @brief Unpack the received rows `[q0, q1)` into the output arrays.
///
/// Owned rows are placed before ghost rows, each group keeping the
/// order the rows were received in. Calls on disjoint ranges write
/// disjoint output.
///
/// @param[in] rows Received rows.
/// @param[in] shape1 Number of entries per output row. Received rows
/// have two more: the owning rank and the original global index.
/// @param[in] q0 First received row to unpack.
/// @param[in] q1 One past the last received row to unpack.
/// @param[in] rank This rank.
/// @param[in] recv_disp Receive displacements, one per source rank.
/// @param[in] src Source ranks.
/// @param[in] owned_pos Number of owned rows in `[0, q0)`.
/// @param[in] num_owned Total number of owned rows, i.e. the output
/// row at which the ghost rows start.
/// @param[out] data Unpacked rows, flattened row-major.
/// @param[out] global_indices Original global index of each row.
/// @param[out] src_ranks Source rank of each row.
/// @param[out] ghost_index_owner Owning rank of each ghost row.
void unpack_recv_rows(const RecvRows& rows, std::size_t shape1, std::size_t q0,
                      std::size_t q1, int rank,
                      std::span<const std::int32_t> recv_disp,
                      std::span<const int> src, std::int32_t owned_pos,
                      std::int32_t num_owned, std::span<std::int64_t> data,
                      std::span<std::int64_t> global_indices,
                      std::span<int> src_ranks,
                      std::span<int> ghost_index_owner)
{
  const std::int32_t row0 = q0;
  std::int32_t ghost_pos = row0 - owned_pos;

  // Index of the source rank that sent row q0
  assert(recv_disp.front() == 0);
  std::size_t p
      = std::ranges::distance(recv_disp.begin(),
                              std::ranges::upper_bound(recv_disp, row0))
        - 1;

  for (std::size_t q = q0; q < q1; ++q)
  {
    while (static_cast<std::size_t>(recv_disp[p + 1]) <= q)
      ++p;

    std::span<const std::int64_t> row = rows(q);
    auto info = row.last(2);
    int owner = info[0];
    std::int32_t pos;
    if (owner == rank)
      pos = owned_pos++;
    else
    {
      pos = num_owned + ghost_pos;
      ghost_index_owner[ghost_pos] = owner;
      ++ghost_pos;
    }

    std::ranges::copy_n(row.begin(), shape1,
                        std::next(data.begin(), pos * shape1));
    global_indices[pos] = info[1];
    src_ranks[pos] = src[p];
  }
}
//-----------------------------------------------------------------------------
} // namespace

//-----------------------------------------------------------------------------
bool graph::has_partitioner(const AnyPartitionFunction& partitioner)
{
  return std::visit([](const auto& p) { return static_cast<bool>(p); },
                    partitioner);
}
//-----------------------------------------------------------------------------
graph::AdjacencyList<std::int32_t> graph::partition_graph(
    MPI_Comm comm, int nparts, const AdjacencyList<std::int64_t>& local_graph,
    std::optional<std::span<const std::int32_t>> node_weights,
    std::optional<std::span<const std::int32_t>> edge_weights, bool ghosting)
{
#if HAS_PARMETIS
  return graph::parmetis::partitioner()(comm, nparts, local_graph, node_weights,
                                        edge_weights, ghosting);
#elif HAS_PTSCOTCH
  return graph::scotch::partitioner()(comm, nparts, local_graph, node_weights,
                                      edge_weights, ghosting);
#elif HAS_KAHIP
  return graph::kahip::partitioner()(comm, nparts, local_graph, node_weights,
                                     edge_weights, ghosting);
#else
// Should never reach this point
#endif
}
//-----------------------------------------------------------------------------
std::tuple<graph::AdjacencyList<std::int64_t>, std::vector<int>,
           std::vector<std::int64_t>, std::vector<int>>
graph::build::distribute(MPI_Comm comm,
                         const graph::AdjacencyList<std::int64_t>& list,
                         const graph::AdjacencyList<std::int32_t>& destinations)
{
  common::Timer timer("Distribute AdjacencyList nodes to destination ranks");

  assert(list.num_nodes() == (int)destinations.num_nodes());
  const int rank = dolfinx::MPI::rank(comm);

  // Get global offset for converting local index to global index for
  // nodes in 'list'
  std::int64_t offset_global = 0;
  {
    const std::int64_t num_owned = list.num_nodes();
    MPI_Exscan(&num_owned, &offset_global, 1, MPI_INT64_T, MPI_SUM, comm);
  }

  // TODO: Do this on the neighbourhood only
  // Get the maximum number of edges for a node
  int shape1 = 0;
  {
    int shape1_local = 0;
    for (std::int32_t i = 0; i < list.num_nodes(); ++i)
      shape1_local = std::max(shape1_local, list.num_links(i));
    MPI_Allreduce(&shape1_local, &shape1, 1, MPI_INT, MPI_MAX, comm);
  }

  // Buffer size (max number of edges + 3 for num_edges, owning rank,
  // and node global index)
  const std::size_t buffer_shape1 = shape1 + 3;

  DistributionPlan plan = compute_distribution_plan(comm, destinations, 1);

  // Pack send buffer
  std::vector<std::int64_t> send_buffer(buffer_shape1 * plan.send_disp.back(),
                                        -1);
  {
    assert(plan.send_disp.back() == (std::int32_t)plan.dest_to_index.size());
    for (std::size_t i = 0; i < plan.dest_to_index.size(); ++i)
    {
      std::array<int, 3> dest_data = plan.dest_to_index[i];
      const std::size_t pos = dest_data[1];

      std::span b(send_buffer.data() + i * buffer_shape1, buffer_shape1);
      auto row = list.links(pos);
      std::ranges::copy(row, b.begin());

      auto info = b.last(3);
      info[0] = row.size();          // Number of edges for node
      info[1] = dest_data[2];        // Owning rank
      info[2] = pos + offset_global; // Original global index
    }
  }

  // Prepare receive displacement
  MPI_Wait(&plan.request, MPI_STATUS_IGNORE);
  std::vector<std::int32_t> recv_disp(plan.num_items_recv.size() + 1, 0);
  std::partial_sum(plan.num_items_recv.begin(), plan.num_items_recv.end(),
                   std::next(recv_disp.begin()));

  // Send/receive data facet
  MPI_Datatype compound_type;
  MPI_Type_contiguous(buffer_shape1, MPI_INT64_T, &compound_type);
  MPI_Type_commit(&compound_type);
  std::vector<std::int64_t> recv_buffer(buffer_shape1 * recv_disp.back());
  MPI_Neighbor_alltoallv(send_buffer.data(), plan.num_items_per_dest.data(),
                         plan.send_disp.data(), compound_type,
                         recv_buffer.data(), plan.num_items_recv.data(),
                         recv_disp.data(), compound_type, plan.neigh_comm);
  MPI_Type_free(&compound_type);
  MPI_Comm_free(&plan.neigh_comm);

  // Unpack receive buffer
  std::vector<int> src_ranks, src_ranks1, ghost_index_owner;
  src_ranks.reserve(recv_disp.back());
  src_ranks1.reserve(recv_disp.back());

  std::vector<std::int64_t> data, data1;
  data.reserve((buffer_shape1 - 3) * recv_disp.back());
  data1.reserve((buffer_shape1 - 3) * recv_disp.back());

  std::vector<std::int32_t> offsets{0}, offsets1{0};
  offsets.reserve(recv_disp.back());
  offsets1.reserve(recv_disp.back());

  std::vector<std::int64_t> global_indices, global_indices1;
  global_indices.reserve(recv_disp.back());
  global_indices1.reserve(recv_disp.back());
  for (std::size_t p = 0; p < recv_disp.size() - 1; ++p)
  {
    const int src_rank = plan.src[p];
    for (std::int32_t i = recv_disp[p]; i < recv_disp[p + 1]; ++i)
    {
      std::span row(recv_buffer.data() + i * buffer_shape1, buffer_shape1);
      auto info = row.last(3);
      std::size_t num_edges = info[0];
      std::int64_t orig_global_index = info[2];
      auto edges = row.first(num_edges);
      if (int owner = info[1]; owner == rank)
      {
        data.insert(data.end(), edges.begin(), edges.end());
        offsets.push_back(offsets.back() + num_edges);
        src_ranks.push_back(src_rank);
        global_indices.push_back(orig_global_index);
      }
      else
      {
        data1.insert(data1.end(), edges.begin(), edges.end());
        offsets1.push_back(offsets1.back() + info[0]);
        src_ranks1.push_back(src_rank);
        global_indices1.push_back(orig_global_index);
        ghost_index_owner.push_back(info[1]);
      }
    }
  }

  std::ranges::transform(offsets1, offsets1.begin(),
                         [off = offsets.back()](auto x) { return x + off; });
  data.insert(data.end(), data1.begin(), data1.end());
  offsets.insert(offsets.end(), std::next(offsets1.begin()), offsets1.end());
  src_ranks.insert(src_ranks.end(), src_ranks1.begin(), src_ranks1.end());
  global_indices.insert(global_indices.end(), global_indices1.begin(),
                        global_indices1.end());

  data.shrink_to_fit();
  offsets.shrink_to_fit();
  src_ranks.shrink_to_fit();
  global_indices.shrink_to_fit();
  ghost_index_owner.shrink_to_fit();

  return {
      graph::AdjacencyList<std::int64_t>(std::move(data), std::move(offsets)),
      std::move(src_ranks), std::move(global_indices),
      std::move(ghost_index_owner)};
}
//-----------------------------------------------------------------------------
std::tuple<std::vector<std::int64_t>, std::vector<int>,
           std::vector<std::int64_t>, std::vector<int>>
graph::build::distribute(MPI_Comm comm, std::span<const std::int64_t> list,
                         std::array<std::size_t, 2> shape,
                         const graph::AdjacencyList<std::int32_t>& destinations,
                         int num_threads)
{
  if (num_threads < 1)
    throw std::invalid_argument("num_threads must be >= 1.");

  common::Timer timer(
      "Distribute fixed-degree adjacency list to destination ranks");

  assert(list.size() == shape[0] * shape[1]);
  assert(destinations.num_nodes() == (std::int32_t)shape[0]);
  int rank = dolfinx::MPI::rank(comm);
  std::int64_t num_owned = destinations.num_nodes();

  // Get global offset for converting local index to global index for
  // nodes in 'list'
  std::int64_t offset_global = 0;
  MPI_Exscan(&num_owned, &offset_global, 1, MPI_INT64_T, MPI_SUM, comm);

  // Buffer size (max number of edges + 2 for owning rank,
  // and node global index)
  const std::size_t buffer_shape1 = shape[1] + 2;

  DistributionPlan plan
      = compute_distribution_plan(comm, destinations, num_threads);

  // Pack send buffer (uninitialised: every entry is written below)
  const std::size_t send_size = buffer_shape1 * plan.send_disp.back();
  std::unique_ptr<std::int64_t[]> send_storage
      = std::make_unique_for_overwrite<std::int64_t[]>(send_size);
  std::span<std::int64_t> send_buffer(send_storage.get(), send_size);
  assert(plan.send_disp.back() == std::ssize(plan.dest_to_index));
  common::for_each_range(plan.dest_to_index.size(), num_threads,
                         [dest_to_index = plan.dest_to_index, list, shape,
                          offset_global,
                          send_buffer](std::size_t i0, std::size_t i1)
                         {
                           pack_send_rows(dest_to_index, i0, i1, list, shape[1],
                                          offset_global, send_buffer);
                         });
  plan.dest_to_index_storage.reset();

  // Prepare receive displacement
  MPI_Wait(&plan.request, MPI_STATUS_IGNORE);
  std::vector<std::int32_t> recv_disp(plan.num_items_recv.size() + 1, 0);
  std::partial_sum(plan.num_items_recv.begin(), plan.num_items_recv.end(),
                   std::next(recv_disp.begin()));

  // Rows sent to self bypass MPI. Self is a destination iff it is a
  // source, with the same row count.
  std::vector<int> send_count(plan.num_items_per_dest.begin(),
                              plan.num_items_per_dest.end());
  std::vector<int> recv_count = plan.num_items_recv;
  send_count.reserve(1); // Non-null data() for MPI if empty
  recv_count.reserve(1);
  std::vector<int> mpi_recv_disp(recv_disp.begin(), recv_disp.end());
  std::size_t self0 = recv_disp.back(), self1 = recv_disp.back();
  std::span<const std::int64_t> self_rows;
  if (auto it = std::ranges::lower_bound(plan.src, rank);
      it != plan.src.end() and *it == rank)
  {
    const std::size_t ps = std::ranges::distance(plan.src.begin(), it);
    const std::size_t pd = std::ranges::distance(
        plan.dest.begin(), std::ranges::find(plan.dest, rank));
    assert(pd < plan.dest.size());
    assert(send_count[pd] == recv_count[ps]);
    self0 = recv_disp[ps];
    self1 = recv_disp[ps + 1];
    self_rows = std::span<const std::int64_t>(send_buffer)
                    .subspan(plan.send_disp[pd] * buffer_shape1,
                             (self1 - self0) * buffer_shape1);
    send_count[pd] = 0;
    recv_count[ps] = 0;
    for (std::size_t p = ps + 1; p < mpi_recv_disp.size(); ++p)
      mpi_recv_disp[p] -= self1 - self0;
  }

  // Send/receive data
  MPI_Datatype compound_type;
  MPI_Type_contiguous(buffer_shape1, MPI_INT64_T, &compound_type);
  MPI_Type_commit(&compound_type);
  const std::size_t recv_size = buffer_shape1 * mpi_recv_disp.back();
  std::unique_ptr<std::int64_t[]> recv_storage
      = std::make_unique_for_overwrite<std::int64_t[]>(recv_size);
  std::span<std::int64_t> recv_buffer(recv_storage.get(), recv_size);
  MPI_Neighbor_alltoallv(send_buffer.data(), send_count.data(),
                         plan.send_disp.data(), compound_type,
                         recv_buffer.data(), recv_count.data(),
                         mpi_recv_disp.data(), compound_type, plan.neigh_comm);
  MPI_Type_free(&compound_type);
  MPI_Comm_free(&plan.neigh_comm);

  logger().debug("Received {} data on {} [{}]", recv_disp.back(), rank,
                 shape[1]);

  const RecvRows rows{recv_buffer, self_rows, self0, self1, buffer_shape1};

  // Count owned rows to size the outputs before unpacking.
  const std::size_t num_recv = recv_disp.back();
  std::vector<std::int32_t> owned_offsets(num_threads + 1, 0);
  common::for_each_range(num_recv, num_threads,
                         [&rows, buffer_shape1, rank,
                          &owned_offsets](int i, std::size_t q0, std::size_t q1)
                         {
                           owned_offsets[i + 1] = std::ranges::count_if(
                               std::views::iota(q0, q1),
                               [&rows, buffer_shape1, rank](std::size_t q)
                               { return rows(q)[buffer_shape1 - 2] == rank; });
                         });

  std::partial_sum(std::next(owned_offsets.begin()), owned_offsets.end(),
                   std::next(owned_offsets.begin()));
  const std::int32_t num_owned_rows = owned_offsets.back();

  // Each range starts writing owned rows at the number of owned rows
  // the ranges before it found, and ghost rows at the number of rows
  // before it that were not owned.
  std::vector<std::int64_t> data(num_recv * shape[1]);
  std::vector<std::int64_t> global_indices(num_recv);
  std::vector<int> src_ranks(num_recv);
  std::vector<int> ghost_index_owner(num_recv - num_owned_rows);
  common::for_each_range(
      num_recv, num_threads,
      [&rows, shape, rank, &recv_disp, &plan, &owned_offsets, num_owned_rows,
       &data, &global_indices, &src_ranks,
       &ghost_index_owner](int i, std::size_t q0, std::size_t q1)
      {
        unpack_recv_rows(rows, shape[1], q0, q1, rank, recv_disp, plan.src,
                         owned_offsets[i], num_owned_rows, data, global_indices,
                         src_ranks, ghost_index_owner);
      });

  return {std::move(data), std::move(src_ranks), std::move(global_indices),
          std::move(ghost_index_owner)};
}
//-----------------------------------------------------------------------------
std::vector<std::int64_t> graph::build::compute_ghost_indices(
    MPI_Comm comm, std::span<const std::int64_t> owned_indices,
    std::span<const std::int64_t> ghost_indices,
    std::span<const int> ghost_owners, int num_threads)
{
  common::Timer timer("Compute ghost indices");
  logger().info("Compute ghost indices");

  // Get number of local cells determine global offset
  std::int64_t offset_local = 0;
  MPI_Request request_offset_scan;
  const std::int64_t num_local = owned_indices.size();
  MPI_Iexscan(&num_local, &offset_local, 1, MPI_INT64_T, MPI_SUM, comm,
              &request_offset_scan);

  // Find out how many ghosts are on each neighboring process
  std::vector<int> ghost_index_count;
  std::vector<int> neighbors;
  // A tree map here costs a heap-allocating node lookup/insert on
  // every one of potentially many millions of ghost ranks touched
  // below, even though the map itself stays tiny (bounded by the
  // number of distinct neighbour ranks); an open-addressed map avoids
  // that per-element allocation and pointer-chasing.
  boost::unordered_flat_map<int, int> proc_to_neighbor;
  for (int p : ghost_owners)
  {
    assert(p != dolfinx::MPI::rank(comm));
    auto [it, insert] = proc_to_neighbor.insert({p, neighbors.size()});
    if (insert)
    {
      // New neighbor found
      neighbors.push_back(p);
      ghost_index_count.push_back(0);
    }
    ++ghost_index_count[it->second];
  }

  MPI_Comm neighbor_comm_fwd, neighbor_comm_rev;

  std::vector<int> in_edges
      = dolfinx::MPI::compute_graph_edges_pcx(comm, neighbors);
  in_edges.reserve(1);
  neighbors.reserve(1);
  MPI_Dist_graph_create_adjacent(comm, in_edges.size(), in_edges.data(),
                                 MPI_UNWEIGHTED, neighbors.size(),
                                 neighbors.data(), MPI_UNWEIGHTED,
                                 MPI_INFO_NULL, false, &neighbor_comm_fwd);
  MPI_Dist_graph_create_adjacent(comm, neighbors.size(), neighbors.data(),
                                 MPI_UNWEIGHTED, in_edges.size(),
                                 in_edges.data(), MPI_UNWEIGHTED, MPI_INFO_NULL,
                                 false, &neighbor_comm_rev);

  std::vector<int> send_offsets{0};
  send_offsets.reserve(ghost_index_count.size() + 1);
  std::partial_sum(ghost_index_count.begin(), ghost_index_count.end(),
                   std::back_inserter(send_offsets));

  // Copy offsets to help fill array
  std::vector<std::int64_t> send_data(send_offsets.back());
  {
    std::vector<int> ghost_index_offset = send_offsets;
    for (std::size_t i = 0; i < ghost_owners.size(); ++i)
    {
      // Owning process
      int p = ghost_owners[i];

      // Owning neighbor
      int np = proc_to_neighbor[p];

      // Send data location
      int pos = ghost_index_offset[np];
      send_data[pos] = ghost_indices[i];
      ++ghost_index_offset[np];
    }
  }

  std::vector<int> recv_sizes(in_edges.size());
  ghost_index_count.reserve(1);
  recv_sizes.reserve(1);

  MPI_Neighbor_alltoall(ghost_index_count.data(), 1, MPI_INT, recv_sizes.data(),
                        1, MPI_INT, neighbor_comm_fwd);

  std::vector<int> recv_offsets{0};
  recv_offsets.reserve(recv_sizes.size() + 1);
  std::partial_sum(recv_sizes.begin(), recv_sizes.end(),
                   std::back_inserter(recv_offsets));

  std::vector<std::int64_t> recv_data(recv_offsets.back());
  MPI_Neighbor_alltoallv(send_data.data(), ghost_index_count.data(),
                         send_offsets.data(), MPI_INT64_T, recv_data.data(),
                         recv_sizes.data(), recv_offsets.data(), MPI_INT64_T,
                         neighbor_comm_fwd);

  // Complete global_offset scan
  MPI_Wait(&request_offset_scan, MPI_STATUS_IGNORE);

  // Replace each requested index in `recv_data` with its new index.
  // Only the requested indices are mapped, and the owned indices are
  // scanned once to fill the map, which avoids mapping or sorting
  // every owned index when few are requested.
  if (!recv_data.empty())
  {
    boost::unordered_flat_map<std::int64_t, std::int64_t> old_to_new;
    old_to_new.reserve(recv_data.size());
    for (std::int64_t r : recv_data)
      old_to_new.emplace(r, -1);

    // Owned indices are unique, so each entry is written at most once,
    // and threads write to different entries
    common::for_each_range(owned_indices.size(), num_threads,
                           [&old_to_new, owned_indices,
                            offset_local](std::int64_t i0, std::int64_t i1)
                           {
                             for (std::int64_t i = i0; i < i1; ++i)
                             {
                               if (auto it = old_to_new.find(owned_indices[i]);
                                   it != old_to_new.end())
                               {
                                 it->second = offset_local + i;
                               }
                             }
                           });

    std::ranges::transform(recv_data, recv_data.begin(),
                           [&old_to_new](std::int64_t r)
                           {
                             auto it = old_to_new.find(r);
                             assert(it != old_to_new.end() and it->second >= 0);
                             return it->second;
                           });
  }

  std::vector<std::int64_t> new_recv(send_data.size());
  MPI_Neighbor_alltoallv(recv_data.data(), recv_sizes.data(),
                         recv_offsets.data(), MPI_INT64_T, new_recv.data(),
                         ghost_index_count.data(), send_offsets.data(),
                         MPI_INT64_T, neighbor_comm_rev);
  MPI_Comm_free(&neighbor_comm_fwd);
  MPI_Comm_free(&neighbor_comm_rev);

  // Build old id -> new id map. As above, built once and then queried
  // once per entry of `ghost_indices` -- a hash map replaces the sort
  // and the O(log n) binary search per lookup with an O(1)-average
  // lookup.
  boost::unordered_flat_map<std::int64_t, std::int64_t> old_to_new1;
  old_to_new1.reserve(send_data.size());
  for (std::size_t i = 0; i < send_data.size(); ++i)
    old_to_new1.emplace(send_data[i], new_recv[i]);

  std::vector<std::int64_t> ghost_global_indices(ghost_indices.size());
  std::ranges::transform(ghost_indices, ghost_global_indices.begin(),
                         [&old_to_new1](auto q)
                         {
                           auto it = old_to_new1.find(q);
                           assert(it != old_to_new1.end());
                           return it->second;
                         });

  return ghost_global_indices;
}
//-----------------------------------------------------------------------------
std::vector<std::int64_t>
graph::build::compute_local_to_global(std::span<const std::int64_t> global,
                                      std::span<const std::int32_t> local,
                                      int num_threads)
{
  common::Timer timer(
      "Compute-local-to-global links for global/local adjacency list");

  if (global.empty() and local.empty())
    return std::vector<std::int64_t>();
  if (global.size() != local.size())
    throw std::invalid_argument("Data size mismatch.");

  std::vector<std::int32_t> max_local(num_threads, 0);
  common::for_each_range(
      local.size(), num_threads,
      [local, &max_local](int t, std::int64_t i0, std::int64_t i1)
      {
        max_local[t] = *std::ranges::max_element(local.subspan(i0, i1 - i0));
      });

  // Every link with the same local index has the same global index, so
  // concurrent writes to an entry store the same value
  std::vector<std::int64_t> local_to_global_list(
      std::ranges::max(max_local) + 1, -1);
  common::for_each_range(
      local.size(), num_threads,
      [global, local, &local_to_global_list](std::int64_t i0, std::int64_t i1)
      {
        for (std::int64_t i = i0; i < i1; ++i)
        {
          std::atomic_ref<std::int64_t>(local_to_global_list[local[i]])
              .store(global[i], std::memory_order_relaxed);
        }
      });

  return local_to_global_list;
}
//-----------------------------------------------------------------------------
std::vector<std::int32_t> graph::build::compute_local_to_local(
    std::span<const std::int64_t> local0_to_global,
    std::span<const std::int64_t> local1_to_global, int num_threads)
{
  common::Timer timer("Compute local-to-local map");
  assert(local0_to_global.size() == local1_to_global.size());

  // Global indices of local1, sorted, and for unsorted input the local1
  // index of each sorted entry
  std::span<const std::int64_t> sorted_global = local1_to_global;
  std::vector<std::int64_t> sorted_global_storage;
  std::vector<std::int32_t> perm;
  if (!std::ranges::is_sorted(local1_to_global))
  {
    perm = dolfinx::sort_by_perm(local1_to_global, 1);
    sorted_global_storage.resize(perm.size());
    std::ranges::transform(perm, sorted_global_storage.begin(),
                           [local1_to_global](std::int32_t p)
                           { return local1_to_global[p]; });
    sorted_global = sorted_global_storage;
  }

  // If the sorted global indices are {0, 1, ..., n - 1}, a global index
  // is its own position, and no search is needed
  const bool is_identity
      = !sorted_global.empty() and sorted_global.front() == 0
        and sorted_global.back()
                == static_cast<std::int64_t>(sorted_global.size()) - 1;

  std::vector<std::int32_t> local0_to_local1(local0_to_global.size());
  common::for_each_range(
      local0_to_global.size(), num_threads,
      [local0_to_global, sorted_global, &perm, is_identity,
       &local0_to_local1](std::int64_t i0, std::int64_t i1)
      {
        for (std::int64_t i = i0; i < i1; ++i)
        {
          const std::int64_t l2g = local0_to_global[i];
          std::int32_t pos;
          if (is_identity)
            pos = l2g;
          else
          {
            auto it = std::ranges::lower_bound(sorted_global, l2g);
            assert(it != sorted_global.end() and *it == l2g);
            pos = std::ranges::distance(sorted_global.begin(), it);
          }
          local0_to_local1[i] = perm.empty() ? pos : perm[pos];
        }
      });

  return local0_to_local1;
}
//-----------------------------------------------------------------------------
