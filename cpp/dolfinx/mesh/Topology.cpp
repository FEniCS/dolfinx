// Copyright (C) 2006-2026 Anders Logg, Garth N. Wells and Jørgen S. Dokken
//
// This file is part of DOLFINx (https://www.fenicsproject.org)
//
// SPDX-License-Identifier:    LGPL-3.0-or-later

#include "Topology.h"
#include "cell_types.h"
#include "permutationcomputation.h"
#include "topologycomputation.h"
#include "utils.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <boost/sort/sort.hpp>
#include <boost/unordered/unordered_flat_map.hpp>
#include <cstdint>
#include <dolfinx/common/IndexMap.h>
#include <dolfinx/common/log.h>
#include <dolfinx/common/sort.h>
#include <dolfinx/common/threading.h>
#include <dolfinx/graph/AdjacencyList.h>
#include <dolfinx/graph/partition.h>
#include <format>
#include <iterator>
#include <limits>
#include <numeric>
#include <optional>
#include <random>
#include <set>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

using namespace dolfinx;
using namespace dolfinx::mesh;

namespace
{
/// @brief Determine owner and sharing ranks sharing an index.
///
/// Indices are sent to a 'post office' rank, which uses a
/// (deterministic) random number generator to determine which rank is
/// the 'owner'. This information is sent back to the ranks who sent the
/// index to the post office.
///
/// @note Collective
///
/// @param[in] comm MPI communicator
/// @param[in] indices Global indices to determine the owning MPI rank
/// for.
/// @param[in] num_threads Number of threads to use for the local sort.
/// @return Map from global index to sharing ranks for each index in
/// indices. The owner rank is first in the list of ranks.
graph::AdjacencyList<int>
determine_sharing_ranks(MPI_Comm comm, std::span<const std::int64_t> indices,
                        int num_threads)
{
  common::Timer timer("Topology: determine shared index ownership");

  // FIXME: use sensible name
  std::int64_t global_range = 0;
  {
    std::int64_t max_index
        = indices.empty() ? 0 : *std::ranges::max_element(indices);
    MPI_Allreduce(&max_index, &global_range, 1,
                  dolfinx::MPI::mpi_t<std::int64_t>, MPI_MAX, comm);
    global_range += 1;
  }

  // Build {dest, pos} list, stably grouped by dest, the list of
  // neighbour dest ranks and the number of indices to send to each post
  // office
  std::vector<std::array<int, 2>> dest_to_index(indices.size());
  std::vector<int> dest;
  std::vector<std::int32_t> num_items_per_dest0;
  if (const int size = dolfinx::MPI::size(comm);
      static_cast<std::size_t>(size) <= indices.size())
  {
    // Counting sort by rank. Each sub-range needs a table of `size`
    // counts, so threads are used only if the tables are no larger than
    // the index list.
    const int nt
        = static_cast<std::size_t>(num_threads) * size <= indices.size()
              ? num_threads
              : 1;
    const std::vector<std::int32_t> count = common::counting_scatter(
        indices.size(), size, nt,
        [indices, size, global_range](std::int64_t i0, std::int64_t i1,
                                      std::span<std::int32_t> c)
        {
          for (std::int64_t i = i0; i < i1; ++i)
            ++c[dolfinx::MPI::index_owner(size, indices[i], global_range)];
        },
        [indices, size, global_range, &dest_to_index](
            std::int64_t i0, std::int64_t i1, std::span<std::int32_t> pos)
        {
          for (std::int64_t i = i0; i < i1; ++i)
          {
            const int r
                = dolfinx::MPI::index_owner(size, indices[i], global_range);
            dest_to_index[pos[r]++] = {r, static_cast<int>(i)};
          }
        });
    for (int r = 0; r < size; ++r)
    {
      if (count[r] > 0)
      {
        dest.push_back(r);
        num_items_per_dest0.push_back(count[r]);
      }
    }
  }
  else
  {
    for (std::size_t i = 0; i < indices.size(); ++i)
    {
      dest_to_index[i]
          = {dolfinx::MPI::index_owner(size, indices[i], global_range),
             static_cast<int>(i)};
    }
    dolfinx::radix_sort(dest_to_index,
                        [](const std::array<int, 2>& e) { return e[0]; });

    auto it = dest_to_index.begin();
    while (it != dest_to_index.end())
    {
      // Store global rank and find iterator to next global rank
      dest.push_back(it->front());
      auto it1 = std::ranges::find_if(it, dest_to_index.end(),
                                      [r = dest.back()](auto& idx)
                                      { return idx[0] != r; });
      num_items_per_dest0.push_back(std::ranges::distance(it, it1));
      it = it1;
    }
  }

  // Determine src ranks. Sort ranks so that ownership determination is
  // deterministic for a given number of ranks.
  std::vector<int> src = dolfinx::MPI::compute_graph_edges_nbx(comm, dest);
  std::ranges::sort(src);

  // Create neighbourhood communicator for sending data to post offices
  MPI_Comm neigh_comm0;
  src.reserve(1);
  dest.reserve(1);
  MPI_Dist_graph_create_adjacent(comm, src.size(), src.data(), MPI_UNWEIGHTED,
                                 dest.size(), dest.data(), MPI_UNWEIGHTED,
                                 MPI_INFO_NULL, false, &neigh_comm0);

  // Compute send displacements
  std::vector<std::int32_t> send_disp0(num_items_per_dest0.size() + 1, 0);
  std::partial_sum(num_items_per_dest0.begin(), num_items_per_dest0.end(),
                   std::next(send_disp0.begin()));

  // Send number of items to post offices (destination) that I will be
  // sending
  std::vector<int> num_items_recv0(src.size());
  num_items_per_dest0.reserve(1);
  num_items_recv0.reserve(1);
  MPI_Neighbor_alltoall(num_items_per_dest0.data(), 1, MPI_INT,
                        num_items_recv0.data(), 1, MPI_INT, neigh_comm0);

  // Prepare receive displacement and buffers
  std::vector<std::int32_t> recv_disp0(num_items_recv0.size() + 1, 0);
  std::partial_sum(num_items_recv0.begin(), num_items_recv0.end(),
                   std::next(recv_disp0.begin()));

  // Pack send buffer
  std::vector<int> send_buffer0;
  send_buffer0.reserve(send_disp0.back());
  for (auto idx : dest_to_index)
    send_buffer0.push_back(static_cast<int>(indices[idx[1]]));

  // Send/receive global indices
  std::vector<int> recv_buffer0(recv_disp0.back());
  MPI_Neighbor_alltoallv(send_buffer0.data(), num_items_per_dest0.data(),
                         send_disp0.data(), MPI_INT, recv_buffer0.data(),
                         num_items_recv0.data(), recv_disp0.data(), MPI_INT,
                         neigh_comm0);
  MPI_Comm_free(&neigh_comm0);

  // -- Transpose

  // Build {global index, pos, src} list
  std::vector<std::array<std::int64_t, 3>> indices_list;
  {
    common::Timer timer_transpose(
        "Topology: build and sort transposed index list");
    for (std::size_t p = 0; p < recv_disp0.size() - 1; ++p)
      for (std::int32_t i = recv_disp0[p]; i < recv_disp0[p + 1]; ++i)
        indices_list.push_back({recv_buffer0[i], i, static_cast<int>(p)});
    std::ranges::sort(indices_list);
  }

  // Find which ranks have each index
  std::vector<std::int32_t> num_items_per_dest1(recv_disp0.size() - 1, 0);
  std::vector<std::int32_t> num_items_per_pos1(recv_disp0.back(), 0);
  std::vector<int> owner;
  std::vector<int> disp1{0};
  {
    std::mt19937 rng(dolfinx::MPI::rank(comm));
    auto it = indices_list.begin();
    while (it != indices_list.end())
    {
      // Find iterator to next different global index
      auto it1 = std::ranges::find_if(it, indices_list.end(),
                                      [idx0 = it->front()](auto& idx)
                                      { return idx[0] != idx0; });

      // Number of times index is repeated
      std::size_t num = std::ranges::distance(it, it1);

      // Pick an owner
      auto it_owner = it;
      if (num > 1)
      {
        std::uniform_int_distribution<int> distrib(0, num - 1);
        it_owner = std::next(it, distrib(rng));
      }
      owner.push_back(it_owner->at(2));

      // Update number of items to be sent to each rank and record owner
      for (auto itx = it; itx != it1; ++itx)
      {
        const std::array<std::int64_t, 3>& data = *itx;
        num_items_per_pos1[data[1]] = num + 1;
        num_items_per_dest1[data[2]] += num + 1;
      }

      disp1.push_back(disp1.back() + num);

      // Advance iterator
      it = it1;
    }
  }

  // Compute send displacement
  std::vector<std::int32_t> send_disp1(num_items_per_dest1.size() + 1, 0);
  std::partial_sum(num_items_per_dest1.begin(), num_items_per_dest1.end(),
                   std::next(send_disp1.begin()));

  // Build send buffer
  std::vector<int> send_buffer1(send_disp1.back());
  {
    // Compute buffer  displacement
    std::vector<std::int32_t> bdisp1(num_items_per_pos1.size() + 1, 0);
    std::partial_sum(num_items_per_pos1.begin(), num_items_per_pos1.end(),
                     std::next(bdisp1.begin()));

    for (std::size_t i = 0; i < disp1.size() - 1; ++i)
    {
      // Get data for first occurrence of global index
      std::int32_t owner_rank = owner[i];
      std::int32_t num_sharing_ranks = disp1[i + 1] - disp1[i];

      // For each appearance of the global index the sharing ranks
      auto indices_it0 = std::next(indices_list.begin(), disp1[i]);
      auto indices_it1 = std::next(indices_it0, num_sharing_ranks);
      for (std::int32_t j = disp1[i]; j < disp1[i + 1]; ++j)
      {
        std::size_t pos = indices_list[j][1];
        std::int32_t bufferpos = bdisp1[pos];
        send_buffer1[bufferpos] = num_sharing_ranks;

        // Store indices (global)
        auto it0 = std::next(send_buffer1.begin(), bufferpos + 1);
        std::ranges::transform(indices_it0, indices_it1, it0,
                               [&src](auto& x) { return src[x[2]]; });

        auto it1 = std::next(it0, num_sharing_ranks);
        auto it_owner = std::ranges::find(it0, it1, src[owner_rank]);
        assert(it_owner != it1);
        std::iter_swap(it0, it_owner);
      }
    }
  }

  // Send back
  MPI_Comm neigh_comm1;
  MPI_Dist_graph_create_adjacent(comm, dest.size(), dest.data(), MPI_UNWEIGHTED,
                                 src.size(), src.data(), MPI_UNWEIGHTED,
                                 MPI_INFO_NULL, false, &neigh_comm1);

  // Send number of values to receive
  std::vector<int> num_items_recv1(dest.size());
  num_items_per_dest1.reserve(1);
  num_items_recv1.reserve(1);
  MPI_Neighbor_alltoall(num_items_per_dest1.data(), 1, MPI_INT,
                        num_items_recv1.data(), 1, MPI_INT, neigh_comm1);

  // Prepare receive displacements
  std::vector<std::int32_t> recv_disp1(num_items_recv1.size() + 1, 0);
  std::partial_sum(num_items_recv1.begin(), num_items_recv1.end(),
                   std::next(recv_disp1.begin()));

  // Send data
  std::vector<int> recv_buffer1(recv_disp1.back());
  MPI_Neighbor_alltoallv(send_buffer1.data(), num_items_per_dest1.data(),
                         send_disp1.data(), MPI_INT, recv_buffer1.data(),
                         num_items_recv1.data(), recv_disp1.data(), MPI_INT,
                         neigh_comm1);
  MPI_Comm_free(&neigh_comm1);

  // Build adjacency list
  std::vector<int> data;
  std::vector<std::int32_t> graph_offsets{0};
  {
    auto it = recv_buffer1.begin();
    while (it != recv_buffer1.end())
    {
      std::size_t d = std::ranges::distance(recv_buffer1.begin(), it);
      std::int64_t num_ranks = *it;

      std::span ranks(recv_buffer1.data() + d + 1, num_ranks);
      data.insert(data.end(), ranks.begin(), ranks.end());
      graph_offsets.push_back(graph_offsets.back() + num_ranks);

      std::advance(it, num_ranks + 1);
    }
  }

  return graph::AdjacencyList(std::move(data), std::move(graph_offsets));
}

/// @brief Sorted unique values of the concatenated `lists`.
///
/// If the values span a range no wider than their number, each value
/// is marked in a byte array over the range, which is then read in
/// order. This avoids copying and sorting the values, and needs less
/// memory than the copy. Otherwise the values are copied and sorted.
///
/// @param[in] lists Lists of values.
/// @param[in] num_threads Number of threads.
/// @return Sorted unique values.
std::vector<std::int64_t>
sorted_unique(const std::vector<std::span<const std::int64_t>>& lists,
              int num_threads)
{
  std::size_t size = 0;
  for (std::span<const std::int64_t> l : lists)
    size += l.size();
  if (size == 0)
    return {};

  // Range of the values
  std::int64_t vmin = std::numeric_limits<std::int64_t>::max();
  std::int64_t vmax = std::numeric_limits<std::int64_t>::lowest();
  for (std::span<const std::int64_t> l : lists)
  {
    auto [lmin, lmax] = common::parallel_minmax(l, num_threads);
    vmin = std::min(vmin, lmin);
    vmax = std::max(vmax, lmax);
  }

  // Unsigned, so a wide range cannot overflow
  if (std::uint64_t width
      = static_cast<std::uint64_t>(vmax) - static_cast<std::uint64_t>(vmin);
      width < size)
  {
    // Mark values. Threads may mark the same value, so stores are
    // atomic.
    std::vector<std::uint8_t> marked(width + 1, 0);
    for (std::span<const std::int64_t> l : lists)
    {
      common::for_each_range(l.size(), num_threads,
                             [l, &marked, vmin](std::size_t i0, std::size_t i1)
                             {
                               for (std::int64_t v : l.subspan(i0, i1 - i0))
                               {
                                 std::atomic_ref<std::uint8_t>(marked[v - vmin])
                                     .store(1, std::memory_order_relaxed);
                               }
                             });
    }

    // Read marked values in order
    std::vector<std::vector<std::int64_t>> values_t(num_threads);
    common::for_each_range(
        marked.size(), num_threads,
        [&marked, &values_t, vmin](int t, std::int64_t i0, std::int64_t i1)
        {
          for (std::int64_t i = i0; i < i1; ++i)
          {
            if (marked[i])
              values_t[t].push_back(vmin + i);
          }
        });
    return common::concatenate(std::move(values_t));
  }
  else
  {
    std::vector<std::int64_t> values;
    values.reserve(size);
    for (std::span<const std::int64_t> l : lists)
      values.insert(values.end(), l.begin(), l.end());

    if (num_threads > 1)
    {
      boost::sort::block_indirect_sort(values.begin(), values.end(),
                                       num_threads);
    }
    else
      dolfinx::radix_sort(values);

    auto [unique_end, range_end] = std::ranges::unique(values);
    values.erase(unique_end, range_end);
    return values;
  }
}
//-----------------------------------------------------------------------------
/// @brief Build ownership groups (owned/unowned) of vertices, excluding
/// vertices of undetermined ownership.
///
/// Owned vertices are attached only to owned cells and 'unowned'
/// vertices are attached only to ghost cells. Vertices with
/// undetermined ownership (attached to both owned and ghost cells) are
/// given by `boundary_vertices` and are excluded from both returned
/// groups; their ownership is resolved separately.
///
/// @param[in] cells_owned Vertices of owned cells.
/// @param[in] cells_ghost Vertices of ghost cells.
/// @param[in] boundary_vertices Vertices of undetermined ownership, to
/// exclude from the returned groups.
/// @param[in] num_threads Number of threads to use for local sorts.
/// @return Sorted lists of vertex indices that are:
/// 1. Owned by the caller
/// 2. Not owned by the caller
std::array<std::vector<std::int64_t>, 2> vertex_ownership_groups(
    const std::vector<std::span<const std::int64_t>>& cells_owned,
    const std::vector<std::span<const std::int64_t>>& cells_ghost,
    std::span<const std::int64_t> boundary_vertices, int num_threads)
{
  common::Timer timer("Topology: determine vertex ownership groups (owned, "
                      "undetermined, unowned)");

  // Sorted vertices attached to an owned cell, and to a ghost cell
  const std::vector<std::int64_t> local_vertex_set
      = sorted_unique(cells_owned, num_threads);
  const std::vector<std::int64_t> ghost_vertex_set
      = sorted_unique(cells_ghost, num_threads);

  // Build difference 1: Vertices attached only to owned cells, and
  // therefore owned by this rank
  std::vector<std::int64_t> owned_vertices;
  std::ranges::set_difference(local_vertex_set, boundary_vertices,
                              std::back_inserter(owned_vertices));

  // Build difference 2: Vertices attached only to ghost cells, and
  // therefore not owned by this rank
  std::vector<std::int64_t> unowned_vertices;
  std::ranges::set_difference(ghost_vertex_set, local_vertex_set,
                              std::back_inserter(unowned_vertices));

  return {std::move(owned_vertices), std::move(unowned_vertices)};
}
/// @brief Send entity indices for owned entities to processes that
/// share but do not own the entities, and receive index data for
/// entities caller shares but does not own (ghosts).
///
/// @param[in] comm MPI communicator
/// @param[in] indices Vertices on the process boundary and which are
/// numbered by other ranks
/// @param[in] index_to_ranks The sharing ranks for each index in
/// `indices`
/// @param[in] offset The indexing offset for this process, i.e. the
/// global index of local index `idx` is `idx + offset_v`.
/// @param[in] global_indices The input global indices owned by this
/// process
/// @param[in] local_indices The new local index, i.e. for input global
/// index `global_indices[i]` the new local index is `local_indices[i]`.
/// @return Triplets of data for entries in `indices`, with
/// 1. Old global index
/// 2. New global index
/// 3. MPI rank of the owner
std::vector<std::int64_t>
exchange_indexing(MPI_Comm comm, std::span<const std::int64_t> indices,
                  const graph::AdjacencyList<int>& index_to_ranks,
                  std::int64_t offset,
                  std::span<const std::int64_t> global_indices,
                  std::span<const std::int32_t> local_indices)
{
  const int mpi_rank = dolfinx::MPI::rank(comm);

  // Build src and destination ranks
  std::vector<int> src, dest;
  for (std::int32_t i = 0; i < index_to_ranks.num_nodes(); ++i)
  {
    if (auto ranks = index_to_ranks.links(i); ranks.front() == mpi_rank)
      dest.insert(dest.end(), std::next(ranks.begin()), ranks.end());
    else
      src.push_back(ranks.front());
  }

  {
    std::ranges::sort(src);
    auto [unique_end, range_end] = std::ranges::unique(src);
    src.erase(unique_end, range_end);
  }

  {
    std::ranges::sort(dest);
    auto [unique_end, range_end] = std::ranges::unique(dest);
    dest.erase(unique_end, range_end);
  }

  // Pack send data. Use std::vector<std::vector>> since size will be
  // modest (equal to number of neighbour ranks)
  std::vector<std::vector<std::int64_t>> send_buffer(dest.size());
  for (std::int32_t i = 0; i < index_to_ranks.num_nodes(); ++i)
  {
    // Get (global) ranks that share this vertex. Note that first rank
    // is the owner.
    if (auto ranks = index_to_ranks.links(i); ranks.front() == mpi_rank)
    {
      // Get local vertex index
      std::int64_t idx_old = indices[i];
      auto local_it = std::ranges::lower_bound(global_indices, idx_old);
      assert(local_it != global_indices.end() and *local_it == idx_old);
      std::size_t pos = std::ranges::distance(global_indices.begin(), local_it);
      std::int64_t idx_new = local_indices[pos] + offset;

      // Owned and shared with these processes (starting from 1, 0 is
      // self)
      for (std::size_t j = 1; j < ranks.size(); ++j)
      {
        // Find rank on the neighborhood comm
        auto it = std::ranges::lower_bound(dest, ranks[j]);
        assert(it != dest.end() and *it == ranks[j]);
        int neighbor = std::ranges::distance(dest.begin(), it);

        // Add (old global vertex index, new  global vertex index, owner
        // rank (global))
        send_buffer[neighbor].insert(send_buffer[neighbor].end(),
                                     {idx_old, idx_new, mpi_rank});
      }
    }
  }

  // Send/receive data
  std::vector<std::int64_t> recv_data;
  {
    MPI_Comm comm0;
    src.reserve(1);
    dest.reserve(1);
    MPI_Dist_graph_create_adjacent(comm, src.size(), src.data(), MPI_UNWEIGHTED,
                                   dest.size(), dest.data(), MPI_UNWEIGHTED,
                                   MPI_INFO_NULL, false, &comm0);

    // Prepare send sizes and send displacements
    std::vector<int> send_sizes;
    send_sizes.reserve(dest.size());
    std::ranges::transform(send_buffer, std::back_inserter(send_sizes),
                           [](auto& x) { return x.size(); });
    std::vector<int> send_disp(dest.size() + 1, 0);
    std::partial_sum(send_sizes.begin(), send_sizes.end(),
                     std::next(send_disp.begin()));

    std::vector<std::int64_t> sbuffer;
    sbuffer.reserve(send_disp.back());
    for (const std::vector<std::int64_t>& data : send_buffer)
      sbuffer.insert(sbuffer.end(), data.begin(), data.end());

    // Get receive sizes
    std::vector<int> recv_sizes(src.size());
    send_sizes.reserve(1);
    recv_sizes.reserve(1);
    MPI_Neighbor_alltoall(send_sizes.data(), 1, MPI_INT, recv_sizes.data(), 1,
                          MPI_INT, comm0);

    std::vector<int> recv_disp(src.size() + 1, 0);
    std::partial_sum(recv_sizes.begin(), recv_sizes.end(),
                     std::next(recv_disp.begin()));
    recv_data = std::vector<std::int64_t>(recv_disp.back());
    MPI_Neighbor_alltoallv(sbuffer.data(), send_sizes.data(), send_disp.data(),
                           dolfinx::MPI::mpi_t<std::int64_t>, recv_data.data(),
                           recv_sizes.data(), recv_disp.data(),
                           dolfinx::MPI::mpi_t<std::int64_t>, comm0);

    MPI_Comm_free(&comm0);
  }

  return recv_data;
}

/// @brief Send and receive vertex indices and owning ranks for
/// vertices that lie in the ghost cell region.
///
/// Vertices that are attached to ghost cells but which are not attached
/// to the 'true' boundary between processes may be owned (and therefore
/// numbered) by a rank that does not share any (ghost) cells with the
/// caller. The function is called after all vertices on the true
/// boundary have been numbered, with the vertex indices that still need
/// to be exchanged communicated by the ghost cells.
///
/// @param[in] map0 Map for the entity that has access to all required
/// indices, typically the index map for cells.
/// @param[in] entities0 Vertices of the entities that have access to
/// all required new indices. Indices are 'old' global indices.
/// @param[in] num_entity_vertices Number of vertices per entity.
/// @param[in] nlocal1 Number of owned entities of type '1'.
/// @param[in] offset1 The indexing offset for this process for entities
/// of type '1'. I.e., the global index of local index `idx` is `idx +
/// offset1`.
/// @param[in] global_local_entities1 List of (old global index, new
/// local index) pairs for entities of type '1' that have been numbered.
/// The 'new' global index is `global_local_entities1[i].first +
/// offset1`. For entities that have not yet been assigned a new index,
/// the second entry in the pair is `-1`.
/// @param[in] ghost_entities1 New global index for ghost entities of
/// type '1', indexed by (local index - `nlocal1`).
/// @param[in] ghost_owners1 Owning rank for ghost entities of type '1',
/// indexed by (local index - `nlocal1`).
/// @return List of arrays for each entity, where the entity array contains:
/// 1. Old entity index
/// 2. New global index
/// 3. Rank of the process that owns the entity
std::vector<std::array<std::int64_t, 3>> exchange_ghost_indexing(
    const common::IndexMap& map0, std::span<const std::int64_t> entities0,
    int num_entity_vertices, std::int32_t nlocal1, std::int64_t offset1,
    std::span<const std::pair<std::int64_t, std::int32_t>>
        global_local_entities1,
    std::span<const std::int64_t> ghost_entities1,
    std::span<const int> ghost_owners1)
{
  // Receive index of ghost vertices that are not on the process
  // ('true') boundary from the owner of ghost cells.
  //
  // Note: the ghost cell owner might not be the same as the vertex
  // owner.

  MPI_Comm comm;
  std::span src = map0.src();
  std::span dest = map0.dest();
  MPI_Dist_graph_create_adjacent(map0.comm(), src.size(), src.data(),
                                 MPI_UNWEIGHTED, dest.size(), dest.data(),
                                 MPI_UNWEIGHTED, MPI_INFO_NULL, false, &comm);

  // --

  // For each rank, list of owned vertices that are ghosted by other
  // ranks
  std::vector<std::vector<std::int64_t>> shared_vertices_fwd(dest.size());
  {
    // -- Send cell ghost indices to owner
    MPI_Comm comm1;
    MPI_Dist_graph_create_adjacent(
        map0.comm(), dest.size(), dest.data(), MPI_UNWEIGHTED, src.size(),
        src.data(), MPI_UNWEIGHTED, MPI_INFO_NULL, false, &comm1);

    // Build list of (owner rank, index) pairs for each ghost index, and
    // sort
    std::vector<std::pair<int, std::int64_t>> owner_to_ghost;
    std::ranges::transform(map0.ghosts(), map0.owners(),
                           std::back_inserter(owner_to_ghost),
                           [](auto idx, auto r) -> std::pair<int, std::int64_t>
                           { return {r, idx}; });
    std::ranges::sort(owner_to_ghost);

    // Build send buffer (the second component of each pair in
    // owner_to_ghost) to send to rank that owns the index
    std::vector<std::int64_t> send_buffer;
    send_buffer.reserve(owner_to_ghost.size());
    std::ranges::transform(owner_to_ghost, std::back_inserter(send_buffer),
                           [](auto x) { return x.second; });

    // Compute send sizes and displacements
    std::vector<int> send_sizes, send_disp{0};
    {
      auto it = owner_to_ghost.begin();
      while (it != owner_to_ghost.end())
      {
        auto it1 = std::ranges::find_if(it, owner_to_ghost.end(),
                                        [r = it->first](auto x)
                                        { return x.first != r; });
        send_sizes.push_back(std::ranges::distance(it, it1));
        send_disp.push_back(send_disp.back() + send_sizes.back());
        it = it1;
      }
    }

    // Exchange number of indices to send/receive from each rank
    std::vector<int> recv_sizes(dest.size(), 0);
    send_sizes.reserve(1);
    recv_sizes.reserve(1);
    MPI_Neighbor_alltoall(send_sizes.data(), 1, MPI_INT, recv_sizes.data(), 1,
                          MPI_INT, comm1);

    // Prepare receive displacement array
    std::vector<int> recv_disp(dest.size() + 1, 0);
    std::partial_sum(recv_sizes.begin(), recv_sizes.end(),
                     std::next(recv_disp.begin()));

    // Send ghost indices to owner, and receive owned indices
    std::vector<std::int64_t> recv_buffer(recv_disp.back());
    MPI_Neighbor_alltoallv(send_buffer.data(), send_sizes.data(),
                           send_disp.data(), dolfinx::MPI::mpi_t<std::int64_t>,
                           recv_buffer.data(), recv_sizes.data(),
                           recv_disp.data(), dolfinx::MPI::mpi_t<std::int64_t>,
                           comm1);
    MPI_Comm_free(&comm1);

    // Iterate over ranks that ghost cells owned by this rank
    std::array<std::int64_t, 2> local_range = map0.local_range();
    for (std::size_t r = 0; r < recv_disp.size() - 1; ++r)
    {
      assert(r < shared_vertices_fwd.size());
      std::vector<std::int64_t>& shared_vertices = shared_vertices_fwd[r];
      for (int i = recv_disp[r]; i < recv_disp[r + 1]; ++i)
      {
        assert(recv_buffer[i] >= local_range[0]);
        assert(recv_buffer[i] < local_range[1]);
        std::int32_t cell_idx = recv_buffer[i] - local_range[0];
        auto vertices = entities0.subspan(cell_idx * num_entity_vertices,
                                          num_entity_vertices);
        shared_vertices.insert(shared_vertices.end(), vertices.begin(),
                               vertices.end());
      }

      std::ranges::sort(shared_vertices);
      auto [unique_end, range_end] = std::ranges::unique(shared_vertices);
      shared_vertices.erase(unique_end, range_end);
    }
  }

  // Compute send sizes and offsets
  std::vector<int> send_sizes(dest.size());
  std::ranges::transform(shared_vertices_fwd, send_sizes.begin(),
                         [](auto& x) { return 3 * x.size(); });
  std::vector<int> send_disp(dest.size() + 1);
  std::partial_sum(send_sizes.begin(), send_sizes.end(),
                   std::next(send_disp.begin()));

  // Get receive sizes
  std::vector<int> recv_sizes(src.size());
  send_sizes.reserve(1);
  recv_sizes.reserve(1);
  MPI_Neighbor_alltoall(send_sizes.data(), 1, MPI_INT, recv_sizes.data(), 1,
                        MPI_INT, comm);

  // Pack send buffer
  std::vector<std::int64_t> send_buffer;
  send_buffer.reserve(send_disp.back());
  {
    const int mpi_rank = dolfinx::MPI::rank(comm);

    // Iterate over each rank to send vertex data to
    for (const std::vector<std::int64_t>& vertices_old : shared_vertices_fwd)
    {
      // Iterate over vertex indices (old) for current destination rank
      for (std::int64_t vertex_old : vertices_old)
      {
        // Find new vertex index and determine owning rank
        auto it = std::ranges::lower_bound(
            global_local_entities1,
            std::pair<std::int64_t, std::int32_t>(vertex_old, 0),
            [](auto& a, auto& b) { return a.first < b.first; });
        assert(it != global_local_entities1.end());
        assert(it->first == vertex_old);
        assert(it->second != -1);
        std::int64_t global_idx = it->second < nlocal1
                                      ? it->second + offset1
                                      : ghost_entities1[it->second - nlocal1];
        int owner_rank = it->second < nlocal1
                             ? mpi_rank
                             : ghost_owners1[it->second - nlocal1];

        send_buffer.insert(send_buffer.end(),
                           {vertex_old, global_idx, owner_rank});
      }
    }
  }
  assert(send_buffer.size() == static_cast<std::size_t>(send_disp.back()));

  std::vector<int> recv_disp(src.size() + 1, 0);
  std::partial_sum(recv_sizes.begin(), recv_sizes.end(),
                   std::next(recv_disp.begin()));
  std::vector<std::int64_t> recv_buffer(recv_disp.back());
  MPI_Neighbor_alltoallv(
      send_buffer.data(), send_sizes.data(), send_disp.data(),
      dolfinx::MPI::mpi_t<std::int64_t>, recv_buffer.data(), recv_sizes.data(),
      recv_disp.data(), dolfinx::MPI::mpi_t<std::int64_t>, comm);

  std::vector<std::array<std::int64_t, 3>> data;
  data.reserve(recv_buffer.size() / 3);
  for (std::size_t i = 0; i < recv_buffer.size(); i += 3)
    data.push_back({recv_buffer[i], recv_buffer[i + 1], recv_buffer[i + 2]});
  std::ranges::sort(data);
  auto [unique_end, range_end] = std::ranges::unique(data);
  data.erase(unique_end, range_end);

  MPI_Comm_free(&comm);

  return data;
}

/// @brief Convert adjacency list edges from global indexing to local
/// indexing.
///
/// @param[in] g Graph with global edge indices
/// @param[in] global_to_local Sorted array of (global, local) indices.
/// @param[in] global_to_local_map Hash map holding the same
/// (global, local) pairs as `global_to_local`, for O(1)-average
/// lookups in the non-identity case (built by the caller once and
/// reused for every cell type / thread, rather than rebuilt here).
/// Unused, and may be empty, when `global_to_local` is identity (the
/// common single-rank case).
/// @param[in] num_threads Number of threads to use.
std::vector<std::int32_t> convert_to_local_indexing(
    std::span<const std::int64_t> g,
    std::span<const std::pair<std::int64_t, std::int32_t>> global_to_local,
    const boost::unordered_flat_map<std::int64_t, std::int32_t>&
        global_to_local_map,
    int num_threads)
{
  // global_to_local is sorted with unique .first values (one entry per
  // vertex). If it is also contiguous starting at 0 (always true with a
  // single MPI rank), then position == .first, so .second can be read
  // directly instead of via a hash-map lookup in this hot loop over
  // every cell-vertex incidence.
  const bool is_identity
      = !global_to_local.empty() and global_to_local.front().first == 0
        and global_to_local.back().first
                == static_cast<std::int64_t>(global_to_local.size()) - 1;

  auto transform
      = [is_identity, &global_to_local_map](
            std::span<std::int32_t> data, std::span<const std::int64_t> g_chunk,
            std::span<const std::pair<std::int64_t, std::int32_t>> g2l)
  {
    if (is_identity)
    {
      // Every value in g_chunk is guaranteed present in g2l by this
      // function's precondition, so - given is_identity - always
      // within bounds; the check is a defensive no-op fallback rather
      // than something expected to trigger.
      std::ranges::transform(g_chunk, data.begin(),
                             [&g2l](auto i) -> std::int32_t
                             {
                               if (static_cast<std::size_t>(i) < g2l.size())
                                 return g2l[i].second;
                               auto it = std::ranges::lower_bound(
                                   g2l, i, std::ranges::less(),
                                   [](auto& e) { return e.first; });
                               assert(it != g2l.end());
                               assert(it->first == i);
                               return it->second;
                             });
    }
    else
    {
      std::ranges::transform(g_chunk, data.begin(),
                             [&global_to_local_map](auto i)
                             {
                               auto it = global_to_local_map.find(i);
                               assert(it != global_to_local_map.end());
                               return it->second;
                             });
    }
  };

  std::vector<std::int32_t> data(g.size());
  common::for_each_range(
      g.size(), num_threads,
      [&transform, &data, &global_to_local, g](std::int64_t c0, std::int64_t c1)
      {
        transform(std::span(data.data() + c0, c1 - c0), g.subspan(c0, c1 - c0),
                  global_to_local);
      });

  return data;
}

/// @brief Determines the types of entities in mesh give an list of
/// cell types in the mesh.
/// @param cell_types A list of cell types in the mesh
/// @return A list whose dth entry is a list of entity types in the mesh of
/// topological dimension d.
std::vector<std::vector<CellType>>
build_entity_types(const std::vector<CellType>& cell_types)
{
  if (cell_types.empty())
    throw std::invalid_argument("cell_types must not be empty.");
  const int tdim = cell_dim(cell_types.front());
  std::vector<std::vector<CellType>> entity_types(tdim + 1);

  // Determine types of entities in the mesh
  entity_types[0] = {CellType::point};
  entity_types[tdim] = cell_types;
  if (tdim > 1)
    entity_types[1] = {CellType::interval};
  if (tdim > 2)
  {
    //  Find all facet types
    std::set<CellType> e_types;
    for (auto c : entity_types[tdim])
      for (int i = 0; i < cell_num_entities(c, 2); ++i)
        e_types.insert(cell_facet_type(c, i));
    entity_types[2] = std::vector(e_types.begin(), e_types.end());
  }
  return entity_types;
}

/// Throw unless `tdim` is that of a surface, which facet signs
/// need
void check_surface_dim(int tdim)
{
  if (tdim != 2)
  {
    throw std::invalid_argument(
        std::format("Facet signs need a surface mesh (topological "
                    "dimension 2), not dimension {}.",
                    tdim));
  }
}
} // namespace

//-----------------------------------------------------------------------------
Topology::Topology(
    std::vector<CellType> cell_types,
    std::shared_ptr<const common::IndexMap> vertex_map,
    std::vector<std::shared_ptr<const common::IndexMap>> cell_maps,
    std::vector<std::shared_ptr<graph::AdjacencyList<std::int32_t>>> cells,
    std::optional<std::vector<std::vector<std::int64_t>>> original_index,
    int num_threads)
    : original_cell_index(original_index
                              ? std::move(*original_index)
                              : std::vector<std::vector<std::int64_t>>()),
      _entity_types(build_entity_types(cell_types))
{
  int tdim = cell_dim(cell_types.front());
#ifndef NDEBUG
  for (auto ct : cell_types)
    assert(cell_dim(ct) == tdim);
#endif

  // Set data
  _index_maps.insert({{0, 0}, vertex_map});
  _connectivity.insert(
      {{{0, 0}, {0, 0}},
       std::make_shared<graph::AdjacencyList<std::int32_t>>(
           vertex_map->size_local() + vertex_map->num_ghosts())});
  if (tdim > 0)
  {
    for (std::size_t i = 0; i < cell_types.size(); ++i)
    {
      _index_maps.insert({{tdim, (int)i}, cell_maps[i]});
      _connectivity.insert({{{tdim, int(i)}, {0, 0}}, cells[i]});
    }
  }

  // FIXME: This is a hack for setting _interprocess_facets when
  // tdim==1, i.e. the 'facets' are vertices
  if (tdim == 1)
  {
    auto [cell_entity, entity_vertex, index_map, interprocess_entities]
        = compute_entities(*this, 0, CellType::point, num_threads);
    std::ranges::sort(interprocess_entities);
    _interprocess_facets.push_back(std::move(interprocess_entities));
  }
}
//-----------------------------------------------------------------------------
int Topology::dim() const { return cell_dim(_entity_types.back().front()); }
//-----------------------------------------------------------------------------
const std::vector<CellType>& Topology::entity_types(int dim) const
{
  return _entity_types.at(dim);
}
//-----------------------------------------------------------------------------
CellType Topology::cell_type() const
{
  std::vector<CellType> cell_types = entity_types(this->dim());
  if (cell_types.size() > 1)
  {
    throw std::runtime_error(
        "Multiple cell types of this dimension. Call cell_types "
        "instead.");
  }
  return cell_types.front();
}
//-----------------------------------------------------------------------------
std::vector<CellType> Topology::cell_types() const
{
  return entity_types(dim());
}
//-----------------------------------------------------------------------------
std::vector<std::shared_ptr<const common::IndexMap>>
Topology::index_maps(int dim) const
{
  std::vector<std::shared_ptr<const common::IndexMap>> maps;
  for (std::size_t i = 0; i < _entity_types.at(dim).size(); ++i)
  {
    auto it = _index_maps.find({dim, int(i)});
    if (it != _index_maps.end())
      maps.push_back(it->second);
  }
  return maps;
}
//-----------------------------------------------------------------------------
std::shared_ptr<const common::IndexMap> Topology::index_map(int dim) const
{
  if (_entity_types.at(dim).size() > 1)
  {
    throw std::out_of_range(
        "Multiple index maps of this dimension. Call index_maps instead.");
  }

  auto it = _index_maps.find({dim, 0});
  if (it == _index_maps.end())
  {
    throw std::out_of_range(
        std::format("Missing IndexMap in Topology. Maybe you need to "
                    "create_entities({}).",
                    dim));
  }

  return it->second;
}
//-----------------------------------------------------------------------------
std::shared_ptr<const graph::AdjacencyList<std::int32_t>>
Topology::connectivity(std::array<int, 2> d0, std::array<int, 2> d1) const
{
  if (auto it = _connectivity.find({d0, d1}); it == _connectivity.end())
    return nullptr;
  else
    return it->second;
}
//-----------------------------------------------------------------------------
std::shared_ptr<const graph::AdjacencyList<std::int32_t>>
Topology::connectivity(int d0, int d1) const
{
  if (this->entity_types(d0).size() > 1 or this->entity_types(d1).size() > 1)
  {
    throw std::runtime_error(
        "Multiple entity types in mesh. Call connectivity specifying entity "
        "type");
  }
  return this->connectivity({d0, 0}, {d1, 0});
}
//-----------------------------------------------------------------------------
const std::vector<std::uint32_t>& Topology::get_cell_permutation_info() const
{
  if (!_cell_permutations.has_value())
  {
    throw std::runtime_error(
        "create_cell_permutations must be called before using this data.");
  }

  return *_cell_permutations;
}
//-----------------------------------------------------------------------------
void Topology::create_facet_orientations()
{
  // Check before the collective calls below
  check_surface_dim(dim());
  std::shared_ptr<const common::IndexMap> cell_map = index_map(2);
  const std::int32_t num_cells
      = cell_map->size_local() + cell_map->num_ghosts();

  create_cell_permutations();

  // The signs are reconciled across edges, which the permutations do
  // not create
  create_connectivity(2, 1);
  create_entity_permutations(1);
  const std::vector<std::uint32_t> facets = compute_facet_orientations(*this);

  // Replace any signs from an earlier call
  const std::uint32_t mask = orientation_mask(dim());
  for (std::int32_t c = 0; c < num_cells; ++c)
    (*_cell_permutations)[c] = ((*_cell_permutations)[c] & ~mask) | facets[c];
  _has_facet_orientations = true;
}
//-----------------------------------------------------------------------------
bool Topology::has_facet_orientations() const noexcept
{
  return _has_facet_orientations;
}
//-----------------------------------------------------------------------------
std::vector<std::int8_t> Topology::facet_orientations() const
{
  check_surface_dim(dim());
  const std::vector<std::uint32_t>& info = get_cell_permutation_info();
  const int facets_per_cell = cell_num_entities(cell_type(), 1);
  std::vector<std::int8_t> signs(info.size() * facets_per_cell);
  for (std::size_t c = 0; c < info.size(); ++c)
  {
    for (int f = 0; f < facets_per_cell; ++f)
    {
      signs[c * facets_per_cell + f]
          = (info[c] & reversed_facet_bit(f)) ? -1 : 1;
    }
  }
  return signs;
}
//-----------------------------------------------------------------------------
const std::vector<std::uint8_t>&
Topology::get_entity_permutations(int dim) const
{
  if (dim < 0 or dim >= int(_entity_permutations.size()))
  {
    throw std::invalid_argument(std::format(
        "Dimension {} entities are not sub-entities of a cell.", dim));
  }

  const std::optional<std::vector<std::uint8_t>>& p = _entity_permutations[dim];
  if (!p.has_value())
  {
    throw std::runtime_error(
        std::format("create_entity_permutations({}) must be called before "
                    "using this data.",
                    dim));
  }

  return *p;
}
//-----------------------------------------------------------------------------
const std::vector<std::int32_t>& Topology::interprocess_facets(int index) const
{
  if (_interprocess_facets.empty())
    throw std::runtime_error("Interprocess facets have not been computed.");
  return _interprocess_facets.at(index);
}
//-----------------------------------------------------------------------------
const std::vector<std::int32_t>& Topology::interprocess_facets() const
{
  return this->interprocess_facets(0);
}
//-----------------------------------------------------------------------------
bool Topology::create_entities(int dim, int num_threads)
{
  // TODO: is this check sufficient/correct? Does not catch the
  // cell_entity entity case. Should there also be a check for
  // connectivity(this->dim(), dim)?

  // Skip if already computed (vertices (dim=0) should always exist)
  bool entities_created = true;
  for (int ent_type_idx = 0, num_ent_types = this->entity_types(dim).size();
       ent_type_idx < num_ent_types; ++ent_type_idx)
  {
    if (!this->connectivity({dim, ent_type_idx}, {0, 0}))
    {
      entities_created = false;
      break;
    }
  }
  if (entities_created)
    return false;

  const std::vector<CellType>& entity_types_dim = this->entity_types(dim);
  for (int index = 0, num = entity_types_dim.size(); index < num; ++index)
  {
    // Create local entities
    auto [cell_entity, entity_vertex, index_map, interprocess_entities]
        = compute_entities(*this, dim, entity_types_dim[index], num_threads);
    for (std::size_t k = 0; k < cell_entity.size(); ++k)
    {
      if (cell_entity[k])
      {
        _connectivity.insert(
            {{{this->dim(), int(k)}, {dim, index}}, cell_entity[k]});
      }
    }

    // TODO: is this check necessary? Seems redundant after the "skip
    // check"
    if (entity_vertex)
      _connectivity.insert({{{dim, index}, {0, 0}}, entity_vertex});

    _index_maps.insert({{dim, index}, index_map});

    // Store interprocess facets
    if (dim == this->dim() - 1)
    {
      std::ranges::sort(interprocess_entities);
      _interprocess_facets.push_back(std::move(interprocess_entities));
    }
  }

  return true;
}
//-----------------------------------------------------------------------------
void Topology::create_connectivity(int d0, int d1, int num_threads)
{
  // Make sure entities exist
  this->create_entities(d0, num_threads);
  this->create_entities(d1, num_threads);

  // Get the number of different entity types in each dimension
  int num_d0 = this->entity_types(d0).size();
  int num_d1 = this->entity_types(d1).size();

  // Create all connectivities between the two entity dimensions
  for (int i0 = 0; i0 < num_d0; ++i0)
  {
    for (int i1 = 0; i1 < num_d1; ++i1)
    {
      // Compute connectivity
      auto [c_d0_d1, c_d1_d0]
          = compute_connectivity(*this, {d0, i0}, {d1, i1}, num_threads);

      // NOTE: that to compute the (d0, d1) connections is it sometimes
      // necessary to compute the (d1, d0) connections. We store the
      // (d1, d0) for possible later use, but there is a memory overhead
      // if they are not required. It may be better to not automatically
      // store connectivity that was not requested, but advise in a
      // docstring the most efficient order in which to call this
      // function if several connectivities are needed.

      // TODO: Caching policy/strategy.
      // Concerning the note above: Provide an overload
      // create_connectivity(std::vector<std::pair<int, int>>)?

      // Attach connectivities
      if (c_d0_d1)
        _connectivity.insert({{{d0, i0}, {d1, i1}}, c_d0_d1});

      if (c_d1_d0)
        _connectivity.insert({{{d1, i1}, {d0, i0}}, c_d1_d0});
    }
  }
}
//-----------------------------------------------------------------------------
void Topology::create_entity_permutations(int dim, int num_threads)
{
  const int tdim = this->dim();
  if (dim < 0 or dim >= tdim)
  {
    throw std::invalid_argument(
        std::format("Cannot compute permutations for dimension {} entities of "
                    "a topology of dimension {}.",
                    dim, tdim));
  }

  if (_entity_permutations[dim].has_value())
    return;

  if (num_threads < 1)
    throw std::invalid_argument("num_threads must be >= 1.");

  // Vertices have no orientation, including in mixed topologies.
  if (dim == 0)
  {
    _entity_permutations[dim].emplace();
    return;
  }

  // Unpack from the packed cell info (3 bits per face, then 1 per
  // edge), which needs only the cell vertices
  create_cell_permutations(num_threads);

  CellType cell_type = this->cell_type();
  const std::int32_t num_cells = _cell_permutations->size();
  const int num_entities = cell_num_entities(cell_type, dim);
  const int bits = dim == 2 ? 3 : 1;
  const int offset
      = (dim == 1 and tdim > 2) ? 3 * cell_num_entities(cell_type, 2) : 0;
  std::vector<std::uint8_t> perms(num_cells * num_entities);
  for (std::int32_t c = 0; c < num_cells; ++c)
  {
    const std::uint32_t info = (*_cell_permutations)[c] >> offset;
    for (int i = 0; i < num_entities; ++i)
      perms[c * num_entities + i] = (info >> (bits * i)) & ((1 << bits) - 1);
  }
  _entity_permutations[dim] = std::move(perms);
}
//-----------------------------------------------------------------------------
void Topology::create_cell_permutations(int num_threads)
{
  if (_cell_permutations.has_value())
    return;

  _cell_permutations = compute_cell_permutations(*this, num_threads);
}
//-----------------------------------------------------------------------------
MPI_Comm Topology::comm() const
{
  auto it = _index_maps.find({this->dim(), 0});
  assert(it != _index_maps.end());
  return it->second->comm();
}
//-----------------------------------------------------------------------------
/// @cond
std::pair<Topology, std::vector<std::int64_t>> mesh::impl::create_topology(
    MPI_Comm comm, const std::vector<CellType>& cell_types,
    std::vector<std::span<const std::int64_t>> cells,
    std::vector<std::vector<std::int64_t>> original_cell_index,
    std::vector<std::span<const int>> ghost_owners,
    std::span<const std::int64_t> boundary_vertices, int num_threads)
{
  if (num_threads < 1)
    throw std::invalid_argument("num_threads must be >= 1.");

  common::Timer timer("Topology: create");

  assert(cell_types.size() == cells.size());
  assert(ghost_owners.size() == cells.size());
  assert(original_cell_index.size() == cells.size());

  // Check cell data consistency and compile spans of owned and ghost
  // cells
  common::Timer timer0("Topology: 0");
  logger().info("Create topology (generalised)");
  std::vector<std::int32_t> num_local_cells(cell_types.size());
  std::vector<std::span<const std::int64_t>> owned_cells;
  std::vector<std::span<const std::int64_t>> ghost_cells;
  for (std::size_t i = 0; i < cell_types.size(); i++)
  {
    int num_vertices = num_cell_vertices(cell_types[i]);
    if (cells[i].size() % num_vertices != 0)
    {
      throw std::invalid_argument(
          std::format("Inconsistent number of cell vertices. Got {}, expected "
                      "multiple of {}.",
                      cells[i].size(), num_vertices));
    }
    num_local_cells[i] = cells[i].size() / num_vertices;
    num_local_cells[i] -= ghost_owners[i].size();
    owned_cells.push_back(cells[i].first(num_local_cells[i] * num_vertices));
    ghost_cells.push_back(cells[i].last(ghost_owners[i].size() * num_vertices));
  }

  timer0.stop();
  timer0.flush();

  common::Timer timer1("Topology: 1");

  // Create sets of owned and unowned vertices from the cell ownership
  // and the list of boundary vertices
  auto [owned_vertices, unowned_vertices] = vertex_ownership_groups(
      owned_cells, ghost_cells, boundary_vertices, num_threads);

#ifndef NDEBUG
  // Sanity check: no vertex should be in both unowned_vertices and
  // boundary_vertices. O(N) and collective, guarded.
  {
    std::vector<std::int64_t> unowned_vertices_in_error;
    std::ranges::set_intersection(
        unowned_vertices, boundary_vertices,
        std::back_inserter(unowned_vertices_in_error));
    int failed = !unowned_vertices_in_error.empty();
    int failed_any;
    int ierr = MPI_Allreduce(&failed, &failed_any, 1, MPI_INT, MPI_LOR, comm);
    dolfinx::MPI::check_error(comm, ierr);
    if (failed_any)
    {
      throw std::invalid_argument(
          "Adding boundary vertices in ghost cells not allowed.");
    }
  }
#endif

  timer1.stop();
  timer1.flush();

  // For each vertex whose ownership needs determining, find the sharing
  // ranks. The first index in the list of ranks for a vertex is the
  // owner (as determined by determine_sharing_ranks).
  const graph::AdjacencyList<int> global_vertex_to_ranks
      = determine_sharing_ranks(comm, boundary_vertices, num_threads);

  // Iterate over vertices that have 'unknown' ownership, and if flagged
  // as owned by determine_sharing_ranks update ownership status
  {
    common::Timer timer2("Topology: 2");

    int mpi_rank = dolfinx::MPI::rank(comm);
    std::vector<std::int64_t> owned_shared_vertices;
    for (std::size_t i = 0; i < boundary_vertices.size(); ++i)
    {
      // Vertex is shared and owned by this rank if the first sharing
      // rank is my rank
      auto ranks = global_vertex_to_ranks.links(i);
      assert(!ranks.empty());
      if (std::int64_t global_index = boundary_vertices[i];
          ranks.front() == mpi_rank)
      {
        owned_shared_vertices.push_back(global_index);
      }
      else
        unowned_vertices.push_back(global_index);
    }
    dolfinx::radix_sort(unowned_vertices);

    // Add owned but shared vertices to owned_vertices, and sort
    owned_vertices.insert(owned_vertices.end(), owned_shared_vertices.begin(),
                          owned_shared_vertices.end());
    dolfinx::radix_sort(owned_vertices);
  }

  // NOTE: This block is relatively expensive
  // Number all owned vertices, iterating over vertices cell-wise
  std::vector<std::int32_t> local_vertex_indices(owned_vertices.size(), -1);
  {
    common::Timer timer3("Topology: number owned vertices");

    // `owned_vertices` is sorted and unique. If it is also contiguous
    // starting at 0 (always true with a single MPI rank, since every
    // vertex is then owned and unshared, and possible with more ranks
    // too), its position for a given value is the value itself -
    // avoiding a binary-search lookup in this hot loop over every
    // cell-vertex incidence.
    bool is_identity
        = !owned_vertices.empty() and owned_vertices.front() == 0
          and owned_vertices.back()
                  == static_cast<std::int64_t>(owned_vertices.size()) - 1;

    std::int32_t v = 0;
    if (is_identity)
    {
      // `cells` includes ghost cells, whose vertices may lie outside
      // the (contiguous) owned range - membership in `owned_vertices`
      // is then exactly the bounds check below, since `owned_vertices`
      // is provably {0, ..., owned_vertices.size() - 1}.
      const std::int64_t n = owned_vertices.size();
      for (std::span<const std::int64_t> cells_t : cells)
      {
        for (auto vtx : cells_t)
        {
          if (vtx < n)
          {
            if (std::int32_t pos = vtx; local_vertex_indices[pos] < 0)
              local_vertex_indices[pos] = v++;
          }
        }
      }
    }
    else
    {
      // Non-contiguous case (the common one for num_ranks > 1): a
      // hash map from global vertex index to its position in
      // `owned_vertices` turns each of the many millions of
      // cell-vertex incidence lookups below into an O(1) average
      // lookup, versus an O(log(owned_vertices.size())) binary search
      // repeated for every incidence (most vertices are touched by
      // several cells, so the same key is looked up many times).
      boost::unordered_flat_map<std::int64_t, std::int32_t> vertex_to_pos;
      vertex_to_pos.reserve(owned_vertices.size());
      for (std::size_t i = 0; i < owned_vertices.size(); ++i)
        vertex_to_pos.emplace(owned_vertices[i], static_cast<std::int32_t>(i));

      for (std::span<const std::int64_t> cells_t : cells)
      {
        for (auto vtx : cells_t)
        {
          if (auto it = vertex_to_pos.find(vtx); it != vertex_to_pos.end())
          {
            std::int32_t pos = it->second;
            if (local_vertex_indices[pos] < 0)
              local_vertex_indices[pos] = v++;
          }
        }
      }
    }
  }

  common::Timer timer4("Topology: 4");

  // Compute the global offset for owned (local) vertex indices.
  // global_offset_v is pre-initialized to 0 since MPI_Exscan leaves
  // rank 0's receive buffer undefined.
  std::int64_t global_offset_v = 0;
  {
    std::int64_t nlocal = owned_vertices.size();
    int ierr = MPI_Exscan(&nlocal, &global_offset_v, 1,
                          dolfinx::MPI::mpi_t<std::int64_t>, MPI_SUM, comm);
    dolfinx::MPI::check_error(comm, ierr);
  }

  // Get global indices of ghost cells
  std::vector<std::vector<std::int64_t>> cell_ghost_indices;
  std::vector<std::shared_ptr<const common::IndexMap>> index_map_c;
  for (std::size_t i = 0; i < cell_types.size(); ++i)
  {
    std::span cell_idx(original_cell_index[i]);
    cell_ghost_indices.push_back(graph::build::compute_ghost_indices(
        comm, cell_idx.first(num_local_cells[i]),
        cell_idx.last(ghost_owners[i].size()), ghost_owners[i], num_threads));

    // Create index maps for each cell type
    index_map_c.push_back(std::make_shared<common::IndexMap>(
        comm, num_local_cells[i], cell_ghost_indices[i], ghost_owners[i],
        static_cast<int>(dolfinx::MPI::tag::consensus_nbx) + i));
  }

  timer4.stop();
  timer4.flush();

  // Send and receive  ((input vertex index) -> (new global index, owner
  // rank)) data with neighbours (for vertices on 'true domain
  // boundary')
  common::Timer timer5("Topology: 5");

  const std::vector<std::int64_t> unowned_vertex_data = exchange_indexing(
      comm, boundary_vertices, global_vertex_to_ranks, global_offset_v,
      owned_vertices, local_vertex_indices);
  assert(unowned_vertex_data.size() % 3 == 0);

  timer5.stop();
  timer5.flush();

  // Unpack received data and build array of ghost vertices and owners
  // of the ghost vertices
  std::vector<std::int64_t> ghost_vertices;
  std::vector<int> ghost_vertex_owners;
  std::vector<std::int32_t> local_vertex_indices_unowned(
      unowned_vertices.size(), -1);

  // Built once and patched in place below, rather than rebuilt and
  // re-sorted after every round of unowned-vertex numbering: `.first`
  // never changes once a vertex is placed here, so a local-index
  // update only needs a lower_bound into the already-sorted array, not
  // a full rebuild.
  std::vector<std::pair<std::int64_t, std::int32_t>> global_to_local_vertices;
  global_to_local_vertices.reserve(owned_vertices.size()
                                   + unowned_vertices.size());
  std::ranges::transform(
      owned_vertices, local_vertex_indices,
      std::back_inserter(global_to_local_vertices),
      [](auto idx0, auto idx1) -> std::pair<std::int64_t, std::int32_t>
      { return {idx0, idx1}; });
  std::ranges::transform(
      unowned_vertices, local_vertex_indices_unowned,
      std::back_inserter(global_to_local_vertices),
      [](auto idx0, auto idx1) -> std::pair<std::int64_t, std::int32_t>
      { return {idx0, idx1}; });
  std::ranges::sort(global_to_local_vertices);

  auto patch_global_to_local
      = [&global_to_local_vertices](std::int64_t idx_global,
                                    std::int32_t idx_local)
  {
    auto it = std::ranges::lower_bound(global_to_local_vertices, idx_global,
                                       std::ranges::less(),
                                       [](auto& e) { return e.first; });
    assert(it != global_to_local_vertices.end() and it->first == idx_global);
    it->second = idx_local;
  };

  {
    common::Timer timer6("Topology: 6");

    std::int32_t v = owned_vertices.size();
    for (std::size_t i = 0; i < unowned_vertex_data.size(); i += 3)
    {
      std::int64_t idx_global = unowned_vertex_data[i];
      auto it = std::ranges::lower_bound(unowned_vertices, idx_global);
      assert(it != unowned_vertices.end() and *it == idx_global);
      std::size_t pos = std::ranges::distance(unowned_vertices.begin(), it);
      assert(local_vertex_indices_unowned[pos] < 0);
      local_vertex_indices_unowned[pos] = v;
      patch_global_to_local(idx_global, v);
      ++v;
      ghost_vertices.push_back(unowned_vertex_data[i + 1]); // New global index
      ghost_vertex_owners.push_back(unowned_vertex_data[i + 2]); // Owning rank
    }

    {
      // Send (from the ghost cell owner) and receive global indices for
      // ghost vertices that are not on the process boundary. Data is
      // communicated via ghost cells. Note that the ghost cell owner
      // (who we get the vertex index from) is not necessarily the
      // vertex owner. Repeat for each cell type,
      std::vector<std::array<std::int64_t, 3>> recv_data;
      for (std::size_t i = 0; i < cell_types.size(); ++i)
      {
        int num_cell_vertices = mesh::num_cell_vertices(cell_types[i]);
        std::vector<std::array<std::int64_t, 3>> recv_data_i
            = exchange_ghost_indexing(*index_map_c[i], cells[i],
                                      num_cell_vertices, owned_vertices.size(),
                                      global_offset_v, global_to_local_vertices,
                                      ghost_vertices, ghost_vertex_owners);
        recv_data.insert(recv_data.end(), recv_data_i.begin(),
                         recv_data_i.end());
      }

      // Unpack received data and add to arrays of ghost indices and ghost
      // owners
      for (std::array<std::int64_t, 3>& data : recv_data)
      {
        std::int64_t global_idx_old = data[0];
        auto it0 = std::ranges::lower_bound(unowned_vertices, global_idx_old);
        if (it0 != unowned_vertices.end() and *it0 == global_idx_old)
        {
          if (std::size_t pos
              = std::ranges::distance(unowned_vertices.begin(), it0);
              local_vertex_indices_unowned[pos] < 0)
          {
            local_vertex_indices_unowned[pos] = v;
            patch_global_to_local(global_idx_old, v);
            ++v;
            ghost_vertices.push_back(data[1]);
            ghost_vertex_owners.push_back(data[2]);
          }
        }
      }
    }
  }

  common::Timer timer7("Topology: 7");

  // Built once and shared across cell types/threads below. Skipped for
  // the identity case (single rank): there, convert_to_local_indexing
  // never consults the map, so building it would be pure overhead.
  boost::unordered_flat_map<std::int64_t, std::int32_t> global_to_local_map;
  if (!global_to_local_vertices.empty()
      and (global_to_local_vertices.front().first != 0
           or global_to_local_vertices.back().first
                  != static_cast<std::int64_t>(global_to_local_vertices.size())
                         - 1))
  {
    global_to_local_map.reserve(global_to_local_vertices.size());
    for (auto& [idx_global, idx_local] : global_to_local_vertices)
      global_to_local_map.emplace(idx_global, idx_local);
  }

  std::vector<std::vector<std::int32_t>> _cells_local_idx;
  _cells_local_idx.reserve(cells.size());
  for (std::span<const std::int64_t> c : cells)
  {
    _cells_local_idx.push_back(convert_to_local_indexing(
        c, global_to_local_vertices, global_to_local_map, num_threads));
  }

  timer7.stop();
  timer7.flush();

  // -- Create Topology object

  // Determine which ranks ghost vertices that are owned by this rank.
  //
  // Note: Other ranks can ghost vertices that lie inside the 'true'
  // boundary on this process. When we got vertex owner indices via
  // exchange_ghost_indexing, we received data from the ghost cell owner
  // and not necessarily from the vertex owner; therefore, we cannot
  // simply 'transpose' the communication graph to find out who ghosts
  // vertices owned by this rank.
  //
  // TODO: Find a away to get the 'dest' without using
  // compute_graph_edges_nbx. Maybe transpose the
  // exchange_ghost_indexing step, followed by another communication
  // round to the owner?
  //
  // Note: This step is required only for meshes with ghost cells and
  // could be skipped when the mesh is not ghosted.
  // Build list of ranks that own vertices that are ghosted by this
  // rank (in edges), and the ranks that ghost vertices owned by this
  // rank (out edges).
  std::vector<int> src = ghost_vertex_owners;
  dolfinx::radix_sort(src);
  auto [unique_end, range_end] = std::ranges::unique(src);
  src.erase(unique_end, range_end);
  std::vector<int> dest = dolfinx::MPI::compute_graph_edges_nbx(comm, src);
  dolfinx::radix_sort(dest);

  // Create index map for vertices. Passing the already-computed
  // src/dest avoids the tag-based constructor's own NBX consensus
  // round to rediscover the same information.
  auto index_map_v = std::make_shared<common::IndexMap>(
      comm, owned_vertices.size(), std::array{std::move(src), std::move(dest)},
      ghost_vertices, ghost_vertex_owners);

  // Set cell index map and connectivity
  std::vector<std::shared_ptr<graph::AdjacencyList<std::int32_t>>> cells_c;
  cells_c.reserve(cell_types.size());
  for (std::size_t i = 0; i < cell_types.size(); ++i)
  {
    cells_c.push_back(std::make_shared<graph::AdjacencyList<std::int32_t>>(
        graph::regular_adjacency_list(std::move(_cells_local_idx[i]),
                                      num_cell_vertices(cell_types[i]))));
  }

  // Input global vertex indices, sorted (`global_to_local_vertices` is
  // sorted on its first entry)
  std::vector<std::int64_t> input_vertex_index(global_to_local_vertices.size());
  std::ranges::transform(global_to_local_vertices, input_vertex_index.begin(),
                         [](auto& e) { return e.first; });

  return {Topology(cell_types, index_map_v, index_map_c, cells_c,
                   std::move(original_cell_index)),
          std::move(input_vertex_index)};
}
/// @endcond
//-----------------------------------------------------------------------------
Topology mesh::create_topology(
    MPI_Comm comm, const std::vector<CellType>& cell_types,
    std::vector<std::span<const std::int64_t>> cells,
    std::vector<std::span<const std::int64_t>> original_cell_index,
    std::vector<std::span<const int>> ghost_owners,
    std::span<const std::int64_t> boundary_vertices, int num_threads)
{
  std::vector<std::vector<std::int64_t>> original_cell_index_v;
  original_cell_index_v.reserve(original_cell_index.size());
  for (std::span<const std::int64_t> idx : original_cell_index)
    original_cell_index_v.emplace_back(idx.begin(), idx.end());
  return impl::create_topology(comm, cell_types, std::move(cells),
                               std::move(original_cell_index_v),
                               std::move(ghost_owners), boundary_vertices,
                               num_threads)
      .first;
}
//-----------------------------------------------------------------------------
Topology
mesh::create_topology(MPI_Comm comm, std::span<const std::int64_t> cells,
                      std::span<const std::int64_t> original_cell_index,
                      std::span<const int> ghost_owners, CellType cell_type,
                      std::span<const std::int64_t> boundary_vertices,
                      int num_threads)
{
  logger().info("Create topology (single cell type)");
  return create_topology(comm, {cell_type}, {cells}, {original_cell_index},
                         {ghost_owners}, boundary_vertices, num_threads);
}
//-----------------------------------------------------------------------------
std::tuple<Topology, std::vector<std::int32_t>, std::vector<std::int32_t>>
mesh::create_subtopology(const Topology& topology, int dim,
                         std::span<const std::int32_t> entities)
{
  // TODO Call common::get_owned_indices here? Do we want to
  // support `entities` possibly having a ghost on one process that is
  // not in `entities` on the owning process?

  // Create a map from an entity in the sub-topology to the
  // corresponding entity in the topology, and create an index map
  std::shared_ptr<common::IndexMap> submap;
  std::vector<std::int32_t> subentities;
  {
    // FIXME Make this an input requirement?
    std::vector<std::int32_t> _entities(entities.begin(), entities.end());
    std::ranges::sort(_entities);
    auto [unique_end, range_end] = std::ranges::unique(_entities);
    _entities.erase(unique_end, range_end);

    auto [_submap, _subentities, owners_changed]
        = common::create_sub_index_map(*topology.index_map(dim), _entities);
#ifndef NDEBUG
    // `owners_changed` is rank-local, so reduce before throwing:
    // throwing on only some ranks would leave the others in a later
    // collective. Developer builds only, as the check needs MPI.
    {
      int changed = owners_changed;
      int changed_any;
      const MPI_Comm comm = topology.index_map(dim)->comm();
      const int ierr
          = MPI_Allreduce(&changed, &changed_any, 1, MPI_INT, MPI_LOR, comm);
      dolfinx::MPI::check_error(comm, ierr);
      if (changed_any)
        throw std::runtime_error("Index owner change detected.");
    }
#endif
    submap = std::make_shared<common::IndexMap>(std::move(_submap));
    subentities = std::move(_subentities);
  }

  // Get the vertices in the sub-topology. Use subentities (instead of
  // entities) to ensure vertices for ghost entities are included.

  // Get the vertices in the sub-topology owned by this process
  auto map0 = topology.index_map(0);
  assert(map0);

  // Create map from the vertices in the sub-topology to the vertices in
  // the parent topology, and an index map
  std::shared_ptr<common::IndexMap> submap0;
  std::vector<std::int32_t> subvertices0;
  {
    // An owner change is permitted here: a vertex may be incident to a
    // sub-topology entity on a ghosting rank but not on its owner.
    std::tuple<common::IndexMap, std::vector<std::int32_t>, bool> map_data
        = common::create_sub_index_map(
            *map0, compute_incident_entities(topology, subentities, dim, 0),
            common::IndexMapOrder::any);
    submap0
        = std::make_shared<common::IndexMap>(std::move(std::get<0>(map_data)));
    subvertices0 = std::move(std::get<1>(map_data));
  }

  // Sub-topology entity to vertex connectivity
  CellType entity_type = cell_entity_type(topology.cell_type(), dim, 0);
  int num_vertices_per_entity = cell_num_entities(entity_type, 0);
  auto e_to_v = topology.connectivity(dim, 0);
  assert(e_to_v);
  std::vector<std::int32_t> sub_e_to_v_vec;
  sub_e_to_v_vec.reserve(subentities.size() * num_vertices_per_entity);
  std::vector<std::int32_t> sub_e_to_v_offsets(1, 0);
  sub_e_to_v_offsets.reserve(subentities.size() + 1);

  // Create vertex-to-subvertex vertex map (i.e. the inverse of
  // subvertex_to_vertex)
  // NOTE: Depending on the sub-topology, this may be densely or
  // sparsely populated. Is a different data structure more appropriate?
  std::vector<std::int32_t> vertex_to_subvertex(
      map0->size_local() + map0->num_ghosts(), -1);
  for (std::size_t i = 0; i < subvertices0.size(); ++i)
    vertex_to_subvertex[subvertices0[i]] = i;

  for (std::int32_t e : subentities)
  {
    for (std::int32_t v : e_to_v->links(e))
    {
      std::int32_t v_sub = vertex_to_subvertex[v];
      assert(v_sub != -1);
      sub_e_to_v_vec.push_back(v_sub);
    }
    sub_e_to_v_offsets.push_back(sub_e_to_v_vec.size());
  }

  auto sub_e_to_v = std::make_shared<graph::AdjacencyList<std::int32_t>>(
      std::move(sub_e_to_v_vec), std::move(sub_e_to_v_offsets));

  return {Topology({entity_type}, submap0, {submap}, {sub_e_to_v}),
          std::move(subentities), std::move(subvertices0)};
}
//-----------------------------------------------------------------------------
std::vector<std::int32_t>
mesh::entities_to_index(const Topology& topology, int dim,
                        std::span<const std::int32_t> entities)
{
  logger().info("Build list of mesh entity indices from the entity vertices.");

  // Tagged entity topological dimension
  auto map_e = topology.index_map(dim);
  auto e_to_v = topology.connectivity(dim, 0);
  assert(e_to_v);

  const int num_vertices_per_entity
      = cell_num_entities(cell_entity_type(topology.cell_type(), dim, 0), 0);

  // Fixed-size, padded key for entities with up to eight vertices.
  constexpr int max_vertices_per_entity = 8;
  assert(num_vertices_per_entity <= max_vertices_per_entity);
  using Key = std::array<std::int32_t, max_vertices_per_entity>;

  // Build map from ordered local vertex indices (key) to entity index
  // (value)
  boost::unordered_flat_map<Key, std::int32_t> entity_key_to_index;
  entity_key_to_index.reserve(map_e->size_local() + map_e->num_ghosts());
  Key key;
  for (std::int32_t e = 0; e < map_e->size_local() + map_e->num_ghosts(); ++e)
  {
    // Padding makes the fixed-size key canonical.
    key.fill(-1);
    auto vertices = e_to_v->links(e);
    std::ranges::copy(vertices, key.begin());
    std::ranges::sort(key);
    auto ins = entity_key_to_index.insert({key, e});
    if (!ins.second)
      throw std::runtime_error("Duplicate mesh entity detected.");
  }

  if (entities.size() % num_vertices_per_entity != 0)
  {
    throw std::invalid_argument(
        "Size of entities array is not a multiple of the number of "
        "vertices per entity.");
  }

  // Iterate over all entities and find index
  std::vector<std::int32_t> indices;
  indices.reserve(entities.size() / num_vertices_per_entity);
  Key vertices;
  for (std::size_t e = 0; e < entities.size(); e += num_vertices_per_entity)
  {
    vertices.fill(-1);
    auto v = entities.subspan(e, num_vertices_per_entity);
    std::ranges::copy(v, vertices.begin());
    std::ranges::sort(vertices);
    if (auto it = entity_key_to_index.find(vertices);
        it != entity_key_to_index.end())
    {
      indices.push_back(it->second);
    }
    else
      indices.push_back(-1);
  }

  return indices;
}
//-----------------------------------------------------------------------------
std::vector<std::vector<std::int32_t>>
mesh::compute_mixed_cell_pairs(const Topology& topology, CellType facet_type)
{
  int tdim = topology.dim();
  const std::vector<CellType>& cell_types = topology.entity_types(tdim);
  const std::vector<CellType>& facet_types = topology.entity_types(tdim - 1);

  int facet_index = -1;
  for (std::size_t i = 0; i < facet_types.size(); ++i)
  {
    if (facet_types[i] == facet_type)
    {
      facet_index = i;
      break;
    }
  }
  if (facet_index == -1)
    throw std::invalid_argument("Cannot find facet type in topology");

  std::vector<std::vector<std::int32_t>> facet_pair_lists;
  for (std::size_t i = 0; i < cell_types.size(); ++i)
  {
    for (std::size_t j = 0; j < cell_types.size(); ++j)
    {
      std::vector<std::int32_t> facet_pairs_ij;
      auto fci = topology.connectivity({tdim - 1, facet_index},
                                       {tdim, static_cast<int>(i)});
      auto cfi = topology.connectivity({tdim, static_cast<int>(i)},
                                       {tdim - 1, facet_index});

      auto local_facet = [](const auto& cf, std::int32_t c, std::int32_t f)
      {
        std::span facets = cf->links(c);
        auto it = std::ranges::find(facets, f);
        assert(it != facets.end()
               && "Facet-cell and cell-facet connectivity are inconsistent.");
        return std::ranges::distance(facets.begin(), it);
      };

      if (i == j)
      {
        if (fci)
        {
          for (std::int32_t k = 0; k < fci->num_nodes(); ++k)
          {
            if (fci->num_links(k) == 2)
            {
              std::int32_t c0 = fci->links(k)[0], c1 = fci->links(k)[1];
              facet_pairs_ij.insert(
                  facet_pairs_ij.end(),
                  {c0, static_cast<std::int32_t>(local_facet(cfi, c0, k)), c1,
                   static_cast<std::int32_t>(local_facet(cfi, c1, k))});
            }
          }
        }
      }
      else
      {
        auto fcj = topology.connectivity({tdim - 1, facet_index},
                                         {tdim, static_cast<int>(j)});
        auto cfj = topology.connectivity({tdim, static_cast<int>(j)},
                                         {tdim - 1, facet_index});
        if (fci and fcj)
        {
          assert(fci->num_nodes() == fcj->num_nodes());
          for (std::int32_t k = 0; k < fci->num_nodes(); ++k)
          {
            if (fci->num_links(k) == 1 and fcj->num_links(k) == 1)
            {
              std::int32_t ci = fci->links(k)[0];
              std::int32_t cj = fcj->links(k)[0];
              facet_pairs_ij.insert(
                  facet_pairs_ij.end(),
                  {ci, static_cast<std::int32_t>(local_facet(cfi, ci, k)), cj,
                   static_cast<std::int32_t>(local_facet(cfj, cj, k))});
            }
          }
        }
      }
      facet_pair_lists.push_back(facet_pairs_ij);
    }
  }

  return facet_pair_lists;
}
//-----------------------------------------------------------------------------
md::mdspan<const std::uint8_t, md::dextents<std::size_t, 2>>
mesh::entity_permutations(Topology& topology, int dim, int cell_type_idx)
{
  if (dim == topology.dim())
    return {};

  std::vector<CellType> cell_types = topology.cell_types();
  if (cell_type_idx < 0 or cell_type_idx >= std::ssize(cell_types))
  {
    throw std::out_of_range(std::format(
        "Cell type index {} out of range for a topology with {} cell types.",
        cell_type_idx, cell_types.size()));
  }

  topology.create_entity_permutations(dim);
  const std::vector<std::uint8_t>& p = topology.get_entity_permutations(dim);
  const int num_entities_per_cell
      = cell_num_entities(cell_types[cell_type_idx], dim);
  return md::mdspan(p.data(), p.size() / num_entities_per_cell,
                    num_entities_per_cell);
}
//-----------------------------------------------------------------------------
