// Copyright (C) 2006-2026 Anders Logg, Garth N. Wells and Chris Richardson
//
// This file is part of DOLFINx (https://www.fenicsproject.org)
//
// SPDX-License-Identifier:    LGPL-3.0-or-later

#include "topologycomputation.h"
#include "Topology.h"
#include "cell_types.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <cstdint>
#include <dolfinx/common/IndexMap.h>
#include <dolfinx/common/MPI.h>
#include <dolfinx/common/Timer.h>
#include <dolfinx/common/log.h>
#include <dolfinx/common/sort.h>
#include <dolfinx/common/threading.h>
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
#include <tuple>
#include <utility>
#include <vector>

using namespace dolfinx;

namespace
{
/// @brief Sort four values in place with a sorting network.
/// @param[in,out] a Values to sort.
/// @param[in] less Strict weak ordering.
template <typename T, typename Compare>
void sort4(std::array<T, 4>& a, Compare less)
{
  auto cmpswap = [&a, &less](std::size_t i, std::size_t j)
  {
    if (less(a[j], a[i]))
      std::swap(a[i], a[j]);
  };
  cmpswap(0, 1);
  cmpswap(2, 3);
  cmpswap(0, 2);
  cmpswap(1, 3);
  cmpswap(1, 2);
}

/// @brief Build the oriented vertex list and sorted vertex key of each
/// quadrilateral entity of a block of cells.
///
/// Edges and triangles are oriented after matching, see
/// ::build_simplex_keys. This code is thread-safe.
///
/// @param[out] entity_list Oriented entity vertices, flattened, one row
/// per entity instance.
/// @param[in] entity_offset First row of `entity_list_sorted` written.
/// @param[out] entity_list_sorted Sorted vertex keys, stored
/// column-major (one span per vertex).
/// @param[in] cells Cell-to-vertex connectivity, flattened.
/// @param[in] num_cell_vertices Number of vertices per cell.
/// @param[in] e_vertices Reference entity-to-vertex connectivity.
/// @param[in] cell_type_entities Reference quadrilaterals to extract
/// from each cell.
/// @param[in] vertex_index_map Index map for the vertices.
void build_quadrilateral_list(
    std::span<std::int32_t> entity_list, std::size_t entity_offset,
    std::span<const std::span<std::int32_t>> entity_list_sorted,
    std::span<const std::int32_t> cells, std::size_t num_cell_vertices,
    const graph::AdjacencyList<std::int32_t>& e_vertices,
    std::span<const std::int32_t> cell_type_entities,
    const common::IndexMap& vertex_index_map)
{
  assert(entity_list_sorted.size() == 4);
  std::array<std::int32_t, 4> entity_vertices;
  std::array<std::int64_t, 4> global_vertices;
  std::array<std::size_t, 4> perm;
  std::array<std::int32_t, 4> key;

  auto it_e = entity_list.begin();
  std::size_t entity_idx = entity_offset;
  for (std::size_t c = 0; c < cells.size(); c += num_cell_vertices)
  {
    auto vertices = cells.subspan(c, num_cell_vertices);
    for (std::int32_t e : cell_type_entities)
    {
      auto ev = e_vertices.links(e);
      assert(ev.size() == 4);
      for (std::size_t j = 0; j < 4; ++j)
        entity_vertices[j] = vertices[ev[j]];

      // Orient by global vertex index: lowest vertex first, and the
      // vertex opposite it last
      vertex_index_map.local_to_global(entity_vertices, global_vertices);
      perm = {0, 1, 2, 3};
      sort4(perm, [&global_vertices](std::size_t i0, std::size_t i1)
            { return global_vertices[i0] < global_vertices[i1]; });
      auto it = std::ranges::find(perm, 3 - perm[0]);
      assert(it != perm.end());
      std::ranges::rotate(it, std::next(it), perm.end());

      for (std::size_t j = 0; j < 4; ++j)
      {
        *it_e++ = entity_vertices[perm[j]];
        key[j] = entity_vertices[j];
      }

      sort4(key, std::ranges::less{});
      for (std::size_t k = 0; k < 4; ++k)
        entity_list_sorted[k][entity_idx] = key[k];
      ++entity_idx;
    }
  }
}

/// @brief Build the sorted local vertex keys of edges and triangles.
/// @param[in] entity_offset First output row.
/// @param[out] keys Vertex keys, stored column-major.
/// @param[in] cells Cell-to-vertex connectivity, flattened.
/// @param[in] vertices_per_cell Number of vertices per cell.
/// @param[in] entity_vertices Reference entity-to-vertex connectivity.
/// @param[in] cell_entities Reference entities to extract from each cell.
void build_simplex_keys(
    std::size_t entity_offset, std::span<const std::span<std::int32_t>> keys,
    std::span<const std::int32_t> cells, std::size_t vertices_per_cell,
    const graph::AdjacencyList<std::int32_t>& entity_vertices,
    std::span<const std::int32_t> cell_entities)
{
  for (std::size_t c = 0; c < cells.size(); c += vertices_per_cell)
  {
    auto vertices = cells.subspan(c, vertices_per_cell);
    for (std::int32_t e : cell_entities)
    {
      auto ev = entity_vertices.links(e);
      std::int32_t a = vertices[ev[0]], b = vertices[ev[1]];
      if (a > b)
        std::swap(a, b);
      if (keys.size() == 3)
      {
        std::int32_t d = vertices[ev[2]];
        if (b > d)
          std::swap(b, d);
        if (a > b)
          std::swap(a, b);
        keys[2][entity_offset] = d;
      }
      keys[0][entity_offset] = a;
      keys[1][entity_offset] = b;
      ++entity_offset;
    }
  }
}

/// @brief Orient each unique edge or triangle by global vertex index.
/// @param[in] keys Sorted local vertex keys, stored column-major.
/// @param[in] first_instance Key row of the first instance of each entity.
/// @param[in] vertex_map Index map for vertices.
/// @param[out] oriented Oriented local vertices, one row per entity.
void orient_simplex_entities(std::span<const std::span<std::int32_t>> keys,
                             std::span<const std::int32_t> first_instance,
                             const common::IndexMap& vertex_map,
                             std::span<std::int32_t> oriented)
{
  const std::size_t width = keys.size();
  const std::int32_t num_owned = vertex_map.size_local();
  for (std::size_t e = 0; e < first_instance.size(); ++e)
  {
    std::int32_t instance = first_instance[e];
    auto row = oriented.subspan(e * width, width);
    for (std::size_t j = 0; j < width; ++j)
      row[j] = keys[j][instance];

    // Owned vertices are numbered in increasing global order.
    if (row.back() < num_owned)
      continue;

    std::array<std::int64_t, 3> global;
    vertex_map.local_to_global(row, global);
    auto cmpswap = [row, &global](std::size_t a, std::size_t b)
    {
      if (global[a] > global[b])
      {
        std::swap(global[a], global[b]);
        std::swap(row[a], row[b]);
      }
    };
    cmpswap(0, 1);
    if (width == 3)
    {
      cmpswap(1, 2);
      cmpswap(0, 1);
    }
  }
}

/// @brief Get the ownership of an entity shared over several processes.
///
/// @param processes Set of sharing processes.
/// @param vertices Sorted, distinct global vertex indices of entity.
/// @return Owning rank (process) index.
int get_ownership(std::span<const int> processes,
                  std::span<const std::int64_t> vertices)
{
  // FNV-1a hash of the global vertices, so all ranks agree
  std::uint64_t h = 0xcbf29ce484222325ULL; // FNV-1a offset basis
  for (std::int64_t v : vertices)
  {
    // Truncated to int, as in earlier releases, to keep ownership
    h ^= static_cast<std::uint64_t>(static_cast<int>(v));
    h *= 0x100000001b3ULL; // FNV-1a prime
  }
  return processes[h % processes.size()];
}
//-----------------------------------------------------------------------------

/// @brief Find, for the entities `[e0, e1)`, the neighbourhood ranks
/// that share all of an entity's vertices and so may hold the entity
/// too.
///
/// This code is thread-safe: calls write only their own output
/// buffers. Entities are visited in increasing index, so appending
/// the buffers of consecutive ranges gives what one serial call over
/// all entities gives.
///
/// @param[in] e0 First entity to consider.
/// @param[in] e1 One past the last entity to consider.
/// @param[in] first_instance Row of each entity in `entity_list`, or
/// empty if rows are already in entity index order.
/// @param[in] entity_list Vertices of each instance, flattened.
/// @param[in] num_vertices_per_e Number of vertices per entity.
/// @param[in] vertex_ranks Neighbourhood ranks sharing each vertex.
/// @param[in] vertex_map Index map for the vertex distribution.
/// @param[in] ghost_status Ghost status of each entity.
/// @param[in,out] send_entities Global vertices of the candidates to
/// send to each neighbourhood rank. Appended to.
/// @param[in,out] send_index Entity index of each entry of
/// `send_entities`. Appended to.
/// @return Rows of `[global vertices..., entity index]`, one per
/// candidate entity.
std::vector<std::int64_t>
build_candidates(std::int32_t e0, std::int32_t e1,
                 std::span<const std::int32_t> first_instance,
                 std::span<const std::int32_t> entity_list,
                 int num_vertices_per_e,
                 const graph::AdjacencyList<int>& vertex_ranks,
                 const common::IndexMap& vertex_map,
                 std::span<const std::int8_t> ghost_status,
                 std::vector<std::vector<std::int64_t>>& send_entities,
                 std::vector<std::vector<std::int32_t>>& send_index)
{
  std::vector<std::int64_t> entity_to_local_idx;

  std::vector<std::int64_t> vglobal(num_vertices_per_e);
  std::vector<int> entity_ranks;
  for (std::int32_t id = e0; id < e1; ++id)
  {
    // Get entity vertices (any instance of this entity has the same,
    // globally-oriented, vertex list)
    std::size_t pos = first_instance.empty() ? id : first_instance[id];
    std::span entity
        = entity_list.subspan(pos * num_vertices_per_e, num_vertices_per_e);

    // Build list of neighbourhood ranks that share vertices of the
    // entity, and sort
    entity_ranks.clear();
    for (std::int32_t v : entity)
    {
      std::span<const int> v_ranks = vertex_ranks.links(v);
      entity_ranks.insert(entity_ranks.end(), v_ranks.begin(), v_ranks.end());
    }
    std::ranges::sort(entity_ranks);

    // If the number of vertices shared with a rank is
    // 'num_vertices_per_e', then add entity data to the send buffer.
    // `vglobal` depends only on the entity, so it is built at most once
    // per entity however many ranks share it
    bool have_vglobal = false;
    auto it = entity_ranks.begin();
    while (it != entity_ranks.end())
    {
      auto it1 = std::ranges::upper_bound(it, entity_ranks.end(), *it);
      if (std::ranges::distance(it, it1) == num_vertices_per_e)
      {
        if (!have_vglobal)
        {
          vertex_map.local_to_global(entity, vglobal);
          std::ranges::sort(vglobal);
          entity_to_local_idx.insert(entity_to_local_idx.end(), vglobal.begin(),
                                     vglobal.end());
          entity_to_local_idx.push_back(id);
          have_vglobal = true;
        }

        // Only send entities that are not known to be ghosts
        if (ghost_status[id] != 1)
        {
          // Entity id may be shared with neighbourhood rank r
          const std::size_t r = *it;
          send_entities[r].insert(send_entities[r].end(), vglobal.begin(),
                                  vglobal.end());
          send_index[r].push_back(id);
        }
      }

      it = it1;
    }
  }

  return entity_to_local_idx;
}
//-----------------------------------------------------------------------------

/// Communicate with sharing processes to find out which entities are
/// ghosts and return a map (vector) to move these local indices to the
/// end of the local range. Also returns the index map, and shared
/// entities, i.e. the set of all processes which share each shared
/// entity.
///
/// @param[in] comm MPI Communicator
/// @param[in] vertex_map Index map for vertex distribution
/// @param[in] entity_list List of entities, each entity represented by
/// its local vertex indices
/// @param[in] num_vertices_per_e Number of vertices per entity
/// @param[in] ghost_status Ownership/ghost status of each entity.
/// @param[in] first_instance Row of each entity in `entity_list`, or
/// empty if rows are already in entity index order.
/// @param[in] num_threads Number of threads to use.
/// @returns Entity index remap, index map and shared entities.
std::tuple<std::vector<std::int32_t>, common::IndexMap,
           std::vector<std::int32_t>>
get_local_indexing(MPI_Comm comm, const common::IndexMap& vertex_map,
                   std::span<const std::int32_t> entity_list,
                   int num_vertices_per_e,
                   std::span<const std::int8_t> ghost_status,
                   std::span<const std::int32_t> first_instance,
                   int num_threads)
{
  const std::int32_t entity_count = ghost_status.size();

  common::Timer timer_li("Entity local indexing");

  //---------
  // Create a symmetric neighbor_comm from vertex_ranks
  common::Timer timer_li_nc("Entity local indexing: neighbourhood setup");

  // Ranks sharing an owned or ghost vertex with this rank, and for each
  // vertex the sharing ranks as positions in all_ranks
  auto [all_ranks, data, offsets]
      = common::compute_sharing_neighbourhood(vertex_map);
  graph::AdjacencyList<int> vertex_ranks(std::move(data), std::move(offsets));

  MPI_Comm neighbor_comm;
  MPI_Dist_graph_create_adjacent(comm, all_ranks.size(), all_ranks.data(),
                                 MPI_UNWEIGHTED, all_ranks.size(),
                                 all_ranks.data(), MPI_UNWEIGHTED,
                                 MPI_INFO_NULL, false, &neighbor_comm);

  timer_li_nc.stop();
  timer_li_nc.flush();

  // Candidate global vertices and their entity indices, grouped by
  // destination rank
  std::vector<std::int64_t> send_buffer;
  std::vector<std::int32_t> send_index;
  std::vector<int> send_sizes(all_ranks.size(), 0);

  // Get all "possibly shared" entities, based on vertex sharing. Send
  // to other processes, and see if we get the same back.
  common::Timer timer_li_cand("Entity local indexing: build candidates");

  // Map from entity (defined by global vertex indices) to local entity
  // index
  std::vector<std::int64_t> entity_to_local_idx;
  std::vector<std::int32_t> perm;
  if (!all_ranks.empty())
  {
    // Each thread takes a range of entities and appends to its own
    // buffers; concatenating those in range order gives the same
    // result as one serial pass.
    const int num_ranges = common::num_sub_ranges(entity_count, num_threads);
    std::vector<std::vector<std::int64_t>> e2l_t(num_ranges);
    std::vector<std::vector<std::vector<std::int64_t>>> send_entities_t(
        num_ranges, std::vector<std::vector<std::int64_t>>(all_ranks.size()));
    std::vector<std::vector<std::vector<std::int32_t>>> send_index_t(
        num_ranges, std::vector<std::vector<std::int32_t>>(all_ranks.size()));
    common::for_each_range(
        entity_count, num_threads,
        [&first_instance, &entity_list, num_vertices_per_e, &vertex_ranks,
         &vertex_map, ghost_status, &e2l_t, &send_entities_t,
         &send_index_t](int i, std::size_t e0, std::size_t e1)
        {
          e2l_t[i] = build_candidates(e0, e1, first_instance, entity_list,
                                      num_vertices_per_e, vertex_ranks,
                                      vertex_map, ghost_status,
                                      send_entities_t[i], send_index_t[i]);
        });

    entity_to_local_idx = common::concatenate(std::move(e2l_t));

    // Pack rank-major, then in range (entity) order
    for (std::size_t r = 0; r < all_ranks.size(); ++r)
    {
      const std::size_t size0 = send_buffer.size();
      for (int i = 0; i < num_ranges; ++i)
      {
        send_buffer.insert(send_buffer.end(), send_entities_t[i][r].begin(),
                           send_entities_t[i][r].end());
        send_index.insert(send_index.end(), send_index_t[i][r].begin(),
                          send_index_t[i][r].end());
      }
      send_sizes[r] = send_buffer.size() - size0;
    }

    // Rows are [vglobal..., id] and unique by vglobal, so sort by the
    // vertex columns only
    perm = dolfinx::sort_by_perm<std::int64_t>(
        std::span<const std::int64_t>(entity_to_local_idx),
        num_vertices_per_e + 1, num_vertices_per_e);
  }

  timer_li_cand.stop();
  timer_li_cand.flush();

  // Get shared entities of this dimension, and also match up an index
  // for the received entities (from other processes) with the indices
  // of the sent entities (to other processes)
  common::Timer timer_li_ex("Entity local indexing: candidate exchange");

  // Send/receive entities
  std::vector<std::int64_t> recv_data;
  std::vector<int> send_disp, recv_disp, recv_sizes;
  {
    // Build send displacements
    send_disp = {0};
    std::partial_sum(send_sizes.begin(), send_sizes.end(),
                     std::back_inserter(send_disp));

    recv_sizes.resize(all_ranks.size());
    send_sizes.reserve(1);
    recv_sizes.reserve(1);
    MPI_Neighbor_alltoall(send_sizes.data(), 1, MPI_INT, recv_sizes.data(), 1,
                          MPI_INT, neighbor_comm);

    // Build recv displacements
    recv_disp = {0};
    std::partial_sum(recv_sizes.begin(), recv_sizes.end(),
                     std::back_inserter(recv_disp));

    recv_data.resize(recv_disp.back());
    MPI_Neighbor_alltoallv(send_buffer.data(), send_sizes.data(),
                           send_disp.data(), MPI_INT64_T, recv_data.data(),
                           recv_sizes.data(), recv_disp.data(), MPI_INT64_T,
                           neighbor_comm);
  }

  // List of (local entity index, global MPI ranks)
  std::vector<std::pair<std::int32_t, int>> shared_entities_data;

  // Compare received and sent entity keys. Any received entities not
  // found in entity_to_local_idx will have recv_index set to -1.
  const int mpi_rank = dolfinx::MPI::rank(comm);
  std::vector<std::int32_t> recv_index;
  recv_index.reserve(recv_disp.back() / num_vertices_per_e);
  for (std::size_t r = 0; r < recv_disp.size() - 1; ++r)
  {
    // Loop over received entities (defined by array of entity vertices)
    for (int j = recv_disp[r]; j < recv_disp[r + 1]; j += num_vertices_per_e)
    {
      std::span<const std::int64_t> entity(recv_data.data() + j,
                                           num_vertices_per_e);
      auto it = std::lower_bound(
          perm.begin(), perm.end(), entity,
          [&entities = entity_to_local_idx,
           shape = num_vertices_per_e](auto& e0, auto& e1)
          {
            auto it0 = std::next(entities.begin(), e0 * (shape + 1));
            return std::lexicographical_compare(it0, std::next(it0, shape),
                                                e1.begin(), e1.end());
          });

      if (it != perm.end())
      {
        auto offset = (*it) * (num_vertices_per_e + 1);
        std::span<const std::int64_t> e(entity_to_local_idx.data() + offset,
                                        num_vertices_per_e + 1);
        if (std::equal(e.begin(), std::prev(e.end()), entity.begin()))
        {
          auto idx = e.back();
          shared_entities_data.push_back({idx, all_ranks[r]});
          shared_entities_data.push_back({idx, mpi_rank});
          recv_index.push_back(idx);
        }
        else
          recv_index.push_back(-1);
      }
      else
        recv_index.push_back(-1);
    }
  }

  // Sharing ranks of each shared entity, consecutive by entity
  std::ranges::sort(shared_entities_data);
  {
    auto [unique_end, range_end] = std::ranges::unique(shared_entities_data);
    shared_entities_data.erase(unique_end, range_end);
  }

  timer_li_ex.stop();
  timer_li_ex.flush();

  //---------
  // Determine ownership of shared entities
  common::Timer timer_li_own("Entity local indexing: ownership");

  // Number owned entities first, then the others, each in entity
  // order. Each range marks and counts its owned entities, then numbers
  // its entities from the counts of the ranges before it.
  std::vector<std::int32_t> local_index(entity_count);
  std::vector<std::vector<std::int32_t>> interprocess_t(
      common::num_sub_ranges(entity_count, num_threads));
  std::vector<std::int32_t> owned_offsets;
  {
    // Candidate rows are [vglobal..., id], in entity (id) order
    const std::size_t width = num_vertices_per_e + 1;
    const std::size_t num_candidates = entity_to_local_idx.size() / width;
    owned_offsets = common::for_each_range_offsets(
        entity_count, num_threads,
        [&shared_entities_data, &entity_to_local_idx, width, num_candidates,
         ghost_status, mpi_rank, &local_index,
         &interprocess_t](int t, std::int32_t e0, std::int32_t e1)
        {
          auto shared = std::ranges::lower_bound(
              shared_entities_data, e0, std::less<>(),
              [](const std::pair<std::int32_t, int>& p) { return p.first; });
          std::size_t row = *std::ranges::partition_point(
              std::views::iota(std::size_t(0), num_candidates),
              [&entity_to_local_idx, width, e0](std::size_t r)
              { return entity_to_local_idx[r * width + width - 1] < e0; });

          std::vector<int> ranks;
          std::int32_t num_owned = 0;
          for (std::int32_t e = e0; e < e1; ++e)
          {
            bool owned = ghost_status[e] != 1;
            if (shared != shared_entities_data.end() and shared->first == e)
            {
              ranks.clear();
              for (;
                   shared != shared_entities_data.end() and shared->first == e;
                   ++shared)
              {
                ranks.push_back(shared->second);
              }

              if (owned)
              {
                interprocess_t[t].push_back(e);
                while (entity_to_local_idx[row * width + width - 1] < e)
                  ++row;
                assert(entity_to_local_idx[row * width + width - 1] == e);
                owned
                    = get_ownership(ranks, std::span(entity_to_local_idx.data()
                                                         + row * width,
                                                     width - 1))
                      == mpi_rank;
              }
            }
            local_index[e] = owned;
            num_owned += owned;
          }
          return num_owned;
        });
  }
  const std::int32_t num_local = owned_offsets.back();

  common::for_each_range(entity_count, num_threads,
                         [&local_index, &owned_offsets,
                          num_local](int t, std::int32_t e0, std::int32_t e1)
                         {
                           std::int32_t owned = owned_offsets[t];
                           std::int32_t other = num_local + e0 - owned;
                           for (std::int32_t e = e0; e < e1; ++e)
                             local_index[e]
                                 = local_index[e] ? owned++ : other++;
                         });

  std::vector<std::int32_t> interprocess_entities
      = common::concatenate(std::move(interprocess_t));
  std::ranges::transform(interprocess_entities, interprocess_entities.begin(),
                         [&local_index](std::int32_t e)
                         { return local_index[e]; });

  timer_li_own.stop();
  timer_li_own.flush();

  //---------
  // Communicate global indices to other processes
  common::Timer timer_li_gi("Entity local indexing: global index exchange");
  std::vector<int> ghost_owners(entity_count - num_local, -1);
  std::vector<std::int64_t> ghost_indices(entity_count - num_local, -1);
  {
    const std::int64_t _num_local = num_local;
    std::int64_t local_offset = 0;
    MPI_Exscan(&_num_local, &local_offset, 1, MPI_INT64_T, MPI_SUM, comm);

    // Send global indices for same entities that we sent before. This
    // uses the same pattern as before, so we can match up the received
    // data to the indices in recv_index
    std::vector<std::int64_t> send_global_index_data(send_index.size());
    std::ranges::transform(
        send_index, send_global_index_data.begin(),
        [&local_index, size = num_local,
         offset = local_offset](std::int32_t idx) -> std::int64_t
        {
          // If not in our local range, send -1.
          return local_index[idx] < size ? offset + local_index[idx] : -1;
        });

    // Transform send/receive sizes and displacements for scalar send
    for (auto x : {&send_sizes, &send_disp, &recv_sizes, &recv_disp})
    {
      std::ranges::transform(*x, x->begin(), [num_vertices_per_e](auto a)
                             { return a / num_vertices_per_e; });
    }

    recv_data.resize(recv_disp.back());
    MPI_Neighbor_alltoallv(send_global_index_data.data(), send_sizes.data(),
                           send_disp.data(), MPI_INT64_T, recv_data.data(),
                           recv_sizes.data(), recv_disp.data(), MPI_INT64_T,
                           neighbor_comm);
    MPI_Comm_free(&neighbor_comm);

    // Map back received indices
    for (std::size_t r = 0; r < recv_disp.size() - 1; ++r)
    {
      for (int i = recv_disp[r]; i < recv_disp[r + 1]; ++i)
      {
        const std::int64_t gi = recv_data[i];
        const std::int32_t idx = recv_index[i];
        if (gi != -1 and idx != -1)
        {
          assert(local_index[idx] >= num_local);
          std::int32_t p = local_index[idx] - num_local;
          ghost_indices[p] = gi;
          ghost_owners[p] = all_ranks[r];
        }
      }
    }
    assert(std::find(ghost_indices.begin(), ghost_indices.end(), -1)
           == ghost_indices.end());
  }

  timer_li_gi.stop();
  timer_li_gi.flush();

  common::IndexMap index_map(comm, num_local, ghost_indices, ghost_owners);
  return {std::move(local_index), std::move(index_map),
          std::move(interprocess_entities)};
}
//-----------------------------------------------------------------------------

/// @brief Label the entities whose instances start at positions
/// `[p0, p1)` of `sort_order`, numbering them from zero.
///
/// Instances of one entity share a key and are therefore consecutive
/// in `sort_order`. Only runs of instances that start in `[p0, p1)` are
/// labelled (see dolfinx::for_each_run), so consecutive ranges label
/// disjoint positions.
///
/// This code is thread-safe. `sort_order` is a permutation, so a call
/// writes only the `entity_index` entries its own runs point at.
///
/// @param[in] sort_order Entity instances, ordered by vertex key.
/// @param[in] p0 First position in `sort_order` to label.
/// @param[in] p1 One past the last position in `sort_order` to label.
/// @param[in] keys Sorted vertex key of each instance, stored
/// column-major (one span per vertex).
/// @param[out] entity_index Entity label of each instance.
/// @return First instance of each entity labelled, in label order, and
/// the positions `[begin, end)` of `sort_order` labelled.
std::pair<std::vector<std::int32_t>, std::array<std::size_t, 2>>
label_entities(std::span<const std::int32_t> sort_order, std::size_t p0,
               std::size_t p1, std::span<const std::span<std::int32_t>> keys,
               std::span<std::int32_t> entity_index)
{
  // At most one entity per instance. Reserving avoids regrowth; only
  // the pages written are touched.
  std::vector<std::int32_t> first_instance;
  first_instance.reserve(p1 - p0);
  const std::array<std::size_t, 2> labelled = dolfinx::for_each_run(
      sort_order, p0, p1, [keys](std::int32_t a, std::int32_t b)
      { return dolfinx::rows_equal(keys, a, b); },
      [sort_order, entity_index, &first_instance](std::size_t first,
                                                  std::size_t last)
      {
        const std::int32_t label = first_instance.size();
        first_instance.push_back(sort_order[first]);
        for (std::size_t p = first; p < last; ++p)
          entity_index[sort_order[p]] = label;
      });

  return {std::move(first_instance), labelled};
}
//-----------------------------------------------------------------------------

/// @brief Place the oriented vertex rows of entities `[e0, e1)` in
/// final local entity order.
/// @param[in] e0 First entity to place.
/// @param[in] e1 One past the last entity to place.
/// @param[in] first_instance Row of each entity in `entity_list`, or
/// empty if rows are already in initial entity index order.
/// @param[in] local_index Remap from initial to final entity indices.
/// @param[in] entity_list Oriented entity vertices, flattened.
/// @param[in] num_vertices_per_entity Number of vertices per entity.
/// @param[out] ev Entity-vertex connectivity, flattened, indexed by
/// local entity index.
void build_entity_vertices(std::size_t e0, std::size_t e1,
                           std::span<const std::int32_t> first_instance,
                           std::span<const std::int32_t> local_index,
                           std::span<const std::int32_t> entity_list,
                           int num_vertices_per_entity,
                           std::span<std::int32_t> ev)
{
  for (std::size_t e = e0; e < e1; ++e)
  {
    const std::size_t idx = first_instance.empty() ? e : first_instance[e];
    const std::size_t output = local_index[e];
    std::ranges::copy_n(
        std::next(entity_list.begin(), idx * num_vertices_per_entity),
        num_vertices_per_entity,
        std::next(ev.begin(), output * num_vertices_per_entity));
  }
}
//-----------------------------------------------------------------------------

/// Compute entities of dimension d
///
/// @param[in] comm Full topology communicator.
/// @param[in] cell_lists For each cell type: cell-vertex connectivity
/// (flattened), and the index map for the cell distribution.
/// @param[in] vertex_index_map Index map for the vertex distribution.
/// @param[in] entity_type Type of entity to compute.
/// @param[in] dim Topological dimension of the entities to be computed
/// @param[in] num_threads Number of threads to use.
/// @return Returns the (cell-entity connectivity, entity-vertex
/// connectivity, index map for the entity distribution across
/// processes, shared entities)
std::tuple<std::vector<std::shared_ptr<graph::AdjacencyList<std::int32_t>>>,
           graph::AdjacencyList<std::int32_t>, common::IndexMap,
           std::vector<std::int32_t>>
compute_entities_by_key_matching(
    MPI_Comm comm,
    std::vector<std::tuple<mesh::CellType, std::span<const std::int32_t>,
                           std::reference_wrapper<const common::IndexMap>>>
        cell_lists,
    const common::IndexMap& vertex_index_map, mesh::CellType entity_type,
    int dim, int num_threads)
{
  if (dim == 0)
  {
    throw std::runtime_error("Cannot create vertices for "
                             "topology. Should already exist.");
  }

  assert(cell_dim(entity_type) == dim);
  assert(num_threads > 0);

  // Start timer
  common::Timer timer(std::format("Compute entities of dim = {}", dim));

  std::vector<std::vector<std::int32_t>> cell_type_entities(cell_lists.size());
  std::vector<std::int32_t> cell_type_offsets{0};
  for (std::size_t k = 0; k < cell_lists.size(); ++k)
  {
    mesh::CellType cell_type = std::get<0>(cell_lists[k]);
    for (int e = 0; e < cell_num_entities(cell_type, dim); ++e)
    {
      if (cell_entity_type(cell_type, dim, e) == entity_type)
        cell_type_entities[k].push_back(e);
    }

    std::span<const std::int32_t> cells = std::get<1>(cell_lists[k]);
    std::size_t num_cells = cells.size() / mesh::num_cell_vertices(cell_type);
    cell_type_offsets.push_back(cell_type_offsets.back()
                                + num_cells * cell_type_entities[k].size());
  }

  int num_vertices_per_entity = num_cell_vertices(entity_type);

  // Uninitialised scratch: every entry is written before it is read,
  // with first touch on the thread that uses the page.
  const std::size_t entity_list_size
      = static_cast<std::size_t>(cell_type_offsets.back())
        * num_vertices_per_entity;
  const bool defer_orientation = entity_type == mesh::CellType::interval
                                 or entity_type == mesh::CellType::triangle;
  std::unique_ptr<std::int32_t[]> entity_list_storage;
  std::span<std::int32_t> entity_list;
  if (!defer_orientation)
  {
    entity_list_storage
        = std::make_unique_for_overwrite<std::int32_t[]>(entity_list_size);
    entity_list = {entity_list_storage.get(), entity_list_size};
  }

  // Entity label of each instance (uninitialised, as above)
  std::unique_ptr<std::int32_t[]> entity_index_storage
      = std::make_unique_for_overwrite<std::int32_t[]>(
          cell_type_offsets.back());
  std::span<std::int32_t> entity_index(entity_index_storage.get(),
                                       cell_type_offsets.back());

  // An instance of each entity, in entity index order. All instances of
  // an entity hold the same (globally oriented) vertex list, so any one
  // of them describes the entity (see ::label_entities)
  std::vector<std::int32_t> first_instance;
  {
    // Sorted vertex keys, column-major (one span per vertex)
    std::unique_ptr<std::int32_t[]> entity_list_sorted_storage
        = std::make_unique_for_overwrite<std::int32_t[]>(entity_list_size);
    std::vector<std::span<std::int32_t>> entity_list_sorted(
        num_vertices_per_entity);
    for (int col = 0; col < num_vertices_per_entity; ++col)
    {
      entity_list_sorted[col] = std::span<std::int32_t>(
          entity_list_sorted_storage.get()
              + static_cast<std::size_t>(col) * cell_type_offsets.back(),
          cell_type_offsets.back());
    }

    for (std::size_t k = 0; k < cell_lists.size(); ++k)
    {
      // Get indices of desired entities within cell. Usually this will be
      // all entities, but for prism or pyramid facets, we will just pick
      // out triangle or quad facets.

      // Create map from cell vertices to entity vertices
      mesh::CellType cell_type = std::get<0>(cell_lists[k]);
      std::size_t num_vertices_per_cell = num_cell_vertices(cell_type);
      auto e_vertices = get_entity_vertices(cell_type, dim);

      common::Timer t_thread("Threaded part");

      std::span<const std::int32_t> cells = std::get<1>(cell_lists[k]);
      int num_entities_per_cell = cell_type_entities[k].size();
      std::size_t num_cells = cells.size() / num_vertices_per_cell;

      const std::int32_t offset_k = cell_type_offsets[k];
      std::span<const std::int32_t> entities_k = cell_type_entities[k];
      if (defer_orientation)
      {
        common::for_each_range(
            num_cells, num_threads,
            [offset_k, num_entities_per_cell, &entity_list_sorted, cells,
             num_vertices_per_cell, &e_vertices,
             entities_k](std::size_t c0, std::size_t c1)
            {
              build_simplex_keys(
                  offset_k + c0 * num_entities_per_cell, entity_list_sorted,
                  cells.subspan(c0 * num_vertices_per_cell,
                                (c1 - c0) * num_vertices_per_cell),
                  num_vertices_per_cell, e_vertices, entities_k);
            });
      }
      else
      {
        common::for_each_range(
            num_cells, num_threads,
            [offset_k, num_vertices_per_entity, num_entities_per_cell,
             entity_list, &entity_list_sorted, cells, num_vertices_per_cell,
             &e_vertices, entities_k,
             &vertex_index_map](std::size_t c0, std::size_t c1)
            {
              std::size_t entity_offset = offset_k + c0 * num_entities_per_cell;
              build_quadrilateral_list(
                  entity_list.subspan(entity_offset * num_vertices_per_entity,
                                      (c1 - c0) * num_entities_per_cell
                                          * num_vertices_per_entity),
                  entity_offset, entity_list_sorted,
                  cells.subspan(c0 * num_vertices_per_cell,
                                (c1 - c0) * num_vertices_per_cell),
                  num_vertices_per_cell, e_vertices, entities_k,
                  vertex_index_map);
            });
      }
    }

    common::Timer timer_number(
        "Compute entities by key matching: number entities");

    // Sort the list, so that instances of an entity are consecutive
    const std::vector<std::int32_t> sort_order
        = dolfinx::sort_by_perm(entity_list_sorted, num_threads);

    // Label uniquely. Each range labels its entities from zero; a
    // second pass adds the counts of the preceding ranges. The first
    // instance of each entity is grouped by the range that labelled it.
    const int num_ranges
        = common::num_sub_ranges(sort_order.size(), num_threads);
    std::vector<std::vector<std::int32_t>> first_instance_t(num_ranges);
    std::vector<std::array<std::size_t, 2>> labelled_t(num_ranges);
    const std::vector<std::int32_t> label_offsets
        = common::for_each_range_offsets(
            sort_order.size(), num_threads,
            [&sort_order, &entity_list_sorted, entity_index, &first_instance_t,
             &labelled_t](int i, std::size_t p0, std::size_t p1)
            {
              std::tie(first_instance_t[i], labelled_t[i]) = label_entities(
                  sort_order, p0, p1, entity_list_sorted, entity_index);
              return first_instance_t[i].size();
            });

    // Range 0 is already numbered from zero, so needs no shift
    common::for_each_range(
        label_offsets.size() - 1, num_threads,
        [&sort_order, &label_offsets, &labelled_t, entity_index](std::size_t i0,
                                                                 std::size_t i1)
        {
          for (std::size_t i = i0; i < i1; ++i)
          {
            const std::int32_t offset = label_offsets[i];
            if (offset == 0)
              continue;
            for (std::size_t p = labelled_t[i][0]; p < labelled_t[i][1]; ++p)
              entity_index[sort_order[p]] += offset;
          }
        },
        1);

    first_instance = common::concatenate(std::move(first_instance_t));
    if (defer_orientation)
    {
      const std::size_t width = num_vertices_per_entity;
      const std::size_t size = width * first_instance.size();
      entity_list_storage
          = std::make_unique_for_overwrite<std::int32_t[]>(size);
      entity_list = {entity_list_storage.get(), size};
      common::for_each_range(
          first_instance.size(), num_threads,
          [&entity_list_sorted, &first_instance, &vertex_index_map, entity_list,
           width](std::size_t e0, std::size_t e1)
          {
            orient_simplex_entities(
                entity_list_sorted,
                std::span<const std::int32_t>(first_instance)
                    .subspan(e0, e1 - e0),
                vertex_index_map,
                entity_list.subspan(e0 * width, (e1 - e0) * width));
          });
    }
  }

  const std::int32_t entity_count = first_instance.size();

  //---------
  // Set ghost status array values
  // 0 = entities with local ownership or ownership that needs deciding
  // 1 = entities that are only in ghost cells (i.e. definitely not
  // owned)
  //
  // Serial: a threaded split must walk `sort_order`, and its random
  // reads make it slower than this loop.
  const bool has_ghost_cells = std::ranges::any_of(
      cell_lists | std::views::elements<2>,
      [](const common::IndexMap& map) { return map.num_ghosts() > 0; });
  std::vector<std::int8_t> ghost_status(entity_count, has_ghost_cells ? 1 : 0);
  if (has_ghost_cells)
  {
    for (std::size_t k = 0; k < cell_lists.size(); ++k)
    {
      // Tag all entities in local cells with 0, leaving entities which
      // only appear in ghost cells tagged.
      const common::IndexMap& cell_map = std::get<2>(cell_lists[k]);
      assert(std::size_t(cell_map.size_local() + cell_map.num_ghosts())
             == std::get<1>(cell_lists[k]).size()
                    / mesh::num_cell_vertices(std::get<0>(cell_lists[k])));
      std::int32_t ghost_offset = cell_map.size_local();
      int num_entities_per_cell = cell_type_entities[k].size();
      std::size_t offset = cell_type_offsets[k];
      for (std::int32_t i = 0; i < ghost_offset * num_entities_per_cell; ++i)
      {
        std::int32_t idx = entity_index[i + offset];
        ghost_status[idx] = 0;
      }
    }
  }

  // Communicate with other processes to find out which entities are
  // ghosted and shared. Remap the numbering so that ghosts are at the
  // end.
  // Row of each entity in `entity_list`; empty when `entity_list`
  // already has one row per entity
  std::span<const std::int32_t> first_instance_rows;
  if (!defer_orientation)
    first_instance_rows = first_instance;
  auto [local_index, index_map, interprocess_entities] = get_local_indexing(
      comm, vertex_index_map, entity_list, num_vertices_per_entity,
      ghost_status, first_instance_rows, num_threads);

  // Place each oriented vertex row at its final local entity index.
  std::vector<std::int32_t> ev_array(entity_count * num_vertices_per_entity);
  common::for_each_range(
      entity_count, num_threads,
      [first_instance_rows, &local_index, entity_list, num_vertices_per_entity,
       &ev_array](std::size_t e0, std::size_t e1)
      {
        build_entity_vertices(e0, e1, first_instance_rows, local_index,
                              entity_list, num_vertices_per_entity, ev_array);
      });
  graph::AdjacencyList ev = graph::regular_adjacency_list(
      std::move(ev_array), num_vertices_per_entity);

  std::vector<std::shared_ptr<graph::AdjacencyList<std::int32_t>>> ce(
      cell_lists.size());
  for (std::size_t k = 0; k < cell_lists.size(); ++k)
  {
    if (!cell_type_entities[k].empty())
    {
      std::span<const std::int32_t> instances = entity_index.subspan(
          cell_type_offsets[k],
          cell_type_offsets[k + 1] - cell_type_offsets[k]);
      std::vector<std::int32_t> cell_entities(instances.size());
      common::for_each_range(instances.size(), num_threads,
                             [instances, &local_index,
                              &cell_entities](std::size_t i0, std::size_t i1)
                             {
                               std::ranges::transform(
                                   instances.subspan(i0, i1 - i0),
                                   std::next(cell_entities.begin(), i0),
                                   [&local_index](std::int32_t e)
                                   { return local_index[e]; });
                             });
      ce[k] = std::make_shared<graph::AdjacencyList<std::int32_t>>(
          graph::regular_adjacency_list(std::move(cell_entities),
                                        cell_type_entities[k].size()));
    }
  }

  return {ce, std::move(ev), std::move(index_map),
          std::move(interprocess_entities)};
}
//-----------------------------------------------------------------------------

/// Compute connectivity from entities of dimension d0 to entities of
/// dimension d1 using the transpose connectivity (d1 -> d0)
///
/// The links of each d0 entity are in increasing order, whatever the
/// number of threads.
///
/// @param[in] c_d1_d0 The connectivity from entities of dimension d1 to
/// entities of dimension d0.
/// @param[in] num_entities_d0 The number of entities of dimension d0.
/// @param[in] num_threads Number of threads to use.
/// @return The connectivity from entities of dimension d0 to entities
/// of dimension d1.
graph::AdjacencyList<std::int32_t>
compute_from_transpose(const graph::AdjacencyList<std::int32_t>& c_d1_d0,
                       std::int32_t num_entities_d0, int num_threads)
{
  const std::int32_t num_entities_d1 = c_d1_d0.num_nodes();
  const std::size_t num_links = c_d1_d0.array().size();
  const int num_groups = common::num_sub_ranges(num_links, num_threads);
  std::vector<std::int32_t> offsets(num_entities_d0 + 1, 0);
  if (num_groups == 1)
  {
    for (std::int32_t e0 : c_d1_d0.array())
      ++offsets[e0];
    std::partial_sum(offsets.begin(), offsets.end(), offsets.begin());

    // Fill each row from its end, which turns the end offsets into start
    // offsets
    std::vector<std::int32_t> connections(offsets.back());
    for (std::int32_t e1 = num_entities_d1 - 1; e1 >= 0; --e1)
      for (std::int32_t e0 : c_d1_d0.links(e1))
        connections[--offsets[e0]] = e1;
    return graph::AdjacencyList(std::move(connections), std::move(offsets));
  }

  // A per-thread count table over the d0 entities would be too large, so
  // (d0, d1) pairs are first scattered stably into coarse bands of 2^shift
  // consecutive d0 entities. Each thread then owns whole bands, and the
  // pairs of a band are in increasing d1 order.
  const int shift = common::band_shift(num_entities_d0 - 1, num_threads);
  const std::size_t num_bands = ((num_entities_d0 - 1) >> shift) + 1;

  std::unique_ptr<std::array<std::int32_t, 2>[]> pairs
      = std::make_unique_for_overwrite<std::array<std::int32_t, 2>[]>(
          num_links);
  const std::vector<std::int32_t> band_size = common::counting_scatter(
      num_entities_d1, num_bands, num_threads,
      [&c_d1_d0, shift](std::int64_t e1_0, std::int64_t e1_1,
                        std::span<std::int32_t> count)
      {
        for (std::int64_t e1 = e1_0; e1 < e1_1; ++e1)
          for (std::int32_t e0 : c_d1_d0.links(e1))
            ++count[e0 >> shift];
      },
      [&c_d1_d0, shift, &pairs](std::int64_t e1_0, std::int64_t e1_1,
                                std::span<std::int32_t> pos)
      {
        for (std::int64_t e1 = e1_0; e1 < e1_1; ++e1)
        {
          for (std::int32_t e0 : c_d1_d0.links(e1))
            pairs[pos[e0 >> shift]++] = {e0, static_cast<std::int32_t>(e1)};
        }
      });
  std::vector<std::int32_t> band_start(num_bands + 1, 0);
  std::partial_sum(band_size.begin(), band_size.end(),
                   std::next(band_start.begin()));

  // The links of a band start at its first pair, so each band is counted
  // and filled independently
  const std::vector<std::size_t> group_band
      = common::balanced_groups(band_start, num_groups);
  std::vector<std::int32_t> connections(num_links);
  common::for_each_range(
      num_groups, num_groups,
      [&group_band, &band_start, &pairs, &offsets, &connections, shift,
       num_entities_d0](std::int64_t g0, std::int64_t g1)
      {
        for (std::size_t b = group_band[g0]; b < group_band[g1]; ++b)
        {
          // As in the serial case, within the band's entities
          const std::span<const std::array<std::int32_t, 2>> band(
              pairs.get() + band_start[b], pairs.get() + band_start[b + 1]);
          const std::int64_t e_begin = std::int64_t(b) << shift;
          const std::int64_t e_end = std::min<std::int64_t>(
              e_begin + (std::int64_t(1) << shift), num_entities_d0);
          for (const std::array<std::int32_t, 2>& p : band)
            ++offsets[p[0]];
          std::int32_t offset = band_start[b];
          for (std::int64_t e = e_begin; e < e_end; ++e)
          {
            offset += offsets[e];
            offsets[e] = offset;
          }
          for (auto [e0, e1] : std::views::reverse(band))
            connections[--offsets[e0]] = e1;
        }
      },
      1);
  offsets.back() = num_links;

  return graph::AdjacencyList(std::move(connections), std::move(offsets));
}
//-----------------------------------------------------------------------------

/// Compute the d0 -> d1 connectivity, where d0 > d1
///
/// Edges are grouped by their lower vertex, so finding an edge of a
/// facet scans the few edges that share its lower vertex. Large groups
/// are sorted and binary searched, so a high-valence vertex is not
/// scanned once per incident facet.
///
/// @param[in] c_d0_0 The d0 -> 0 (entity (d0) to vertex) connectivity
/// @param[in] c_d1_0 The d1 -> 0 (entity (d1) to vertex) connectivity
/// @param[in] num_vertices Number of vertices.
/// @param[in] num_threads Number of threads to use.
/// @return The d0 -> d1 connectivity
graph::AdjacencyList<std::int32_t>
compute_from_map(const graph::AdjacencyList<std::int32_t>& c_d0_0,
                 const graph::AdjacencyList<std::int32_t>& c_d1_0,
                 std::int32_t num_vertices, int num_threads)
{
  const std::int32_t num_edges = c_d1_0.num_nodes();

  // Vertices of an edge, lowest first
  auto edge_vertices
      = [&c_d1_0](std::int32_t e) -> std::pair<std::int32_t, std::int32_t>
  {
    std::span<const std::int32_t> v = c_d1_0.links(e);
    assert(v.size() == 2);
    return std::minmax(v[0], v[1]);
  };

  // Add to a counter and return its new value, atomic if threaded
  auto add = [num_threads](std::int32_t& c, std::int32_t a) -> std::int32_t
  {
    return num_threads == 1 ? c += a
                            : std::atomic_ref<std::int32_t>(c).fetch_add(
                                  a, std::memory_order_relaxed)
                                  + a;
  };

  // (upper vertex, edge) of each edge, grouped by lower vertex. Each
  // group is filled from its end, which turns the end offsets into start
  // offsets. The order within a group is arbitrary.
  std::vector<std::int32_t> offsets(num_vertices + 1, 0);
  common::for_each_range(
      num_edges, num_threads,
      [&edge_vertices, &add, &offsets](std::int32_t e0, std::int32_t e1)
      {
        for (std::int32_t e = e0; e < e1; ++e)
          add(offsets[edge_vertices(e).first], 1);
      });
  std::partial_sum(offsets.begin(), offsets.end(), offsets.begin());

  std::unique_ptr<std::array<std::int32_t, 2>[]> edge_buffer
      = std::make_unique_for_overwrite<std::array<std::int32_t, 2>[]>(
          num_edges);
  std::span<std::array<std::int32_t, 2>> edges(edge_buffer.get(), num_edges);
  common::for_each_range(
      num_edges, num_threads,
      [&edge_vertices, &add, &offsets, &edges](std::int32_t e0, std::int32_t e1)
      {
        for (std::int32_t e = e0; e < e1; ++e)
        {
          const auto [v0, v1] = edge_vertices(e);
          edges[add(offsets[v0], -1)] = {v1, e};
        }
      });

  // Groups larger than this are sorted by upper vertex and binary
  // searched
  constexpr std::size_t max_scan = 16;
  auto group = [&offsets, &edges](std::int32_t v)
  { return edges.subspan(offsets[v], offsets[v + 1] - offsets[v]); };
  common::for_each_range(num_vertices, num_threads,
                         [&group](std::int32_t v0, std::int32_t v1)
                         {
                           for (std::int32_t v = v0; v < v1; ++v)
                             if (group(v).size() > max_scan)
                               std::ranges::sort(group(v));
                         });

  // Number of edges for a tri/quad is the same as number of vertices so
  // AdjacencyList will have same offset pattern
  std::vector<std::int32_t> connections(c_d0_0.array().size());
  const graph::AdjacencyList<int> tri_vertices_ref
      = get_entity_vertices(mesh::CellType::triangle, 1);
  const graph::AdjacencyList<int> quad_vertices_ref
      = get_entity_vertices(mesh::CellType::quadrilateral, 1);
  common::for_each_range(
      c_d0_0.num_nodes(), num_threads,
      [&c_d0_0, &tri_vertices_ref, &quad_vertices_ref, &group,
       &connections](std::int32_t f0, std::int32_t f1)
      {
        auto upper = [](const std::array<std::int32_t, 2>& e) -> std::int32_t
        { return e[0]; };
        for (std::int32_t f = f0; f < f1; ++f)
        {
          std::span<const std::int32_t> fv = c_d0_0.links(f);
          const graph::AdjacencyList<int>& vref
              = fv.size() == 3 ? tri_vertices_ref : quad_vertices_ref;
          const std::size_t offset = c_d0_0.offsets()[f];
          for (std::size_t i = 0; i < fv.size(); ++i)
          {
            std::span<const int> v = vref.links(i);
            const auto [v0, v1] = std::minmax(fv[v[0]], fv[v[1]]);
            std::span<const std::array<std::int32_t, 2>> g = group(v0);
            auto it = g.size() > max_scan
                          ? std::ranges::lower_bound(g, v1, {}, upper)
                          : std::ranges::find(g, v1, upper);
            assert(it != g.end() and (*it)[0] == v1);
            connections[offset + i] = (*it)[1];
          }
        }
      });

  return graph::AdjacencyList(std::move(connections),
                              std::vector<std::int32_t>(c_d0_0.offsets()));
}
//-----------------------------------------------------------------------------
} // namespace

//-----------------------------------------------------------------------------
std::tuple<std::vector<std::shared_ptr<graph::AdjacencyList<std::int32_t>>>,
           std::shared_ptr<graph::AdjacencyList<std::int32_t>>,
           std::shared_ptr<common::IndexMap>, std::vector<std::int32_t>>
mesh::compute_entities(const Topology& topology, int dim, CellType entity_type,
                       int num_threads)
{
  if (num_threads < 1)
    throw std::invalid_argument("num_threads must be >= 1.");

  logger().info("Computing mesh entities of dimension {}", dim);

  // Vertices must always exist
  if (dim == 0)
  {
    return {std::vector<std::shared_ptr<graph::AdjacencyList<std::int32_t>>>(),
            nullptr, nullptr, std::vector<std::int32_t>()};
  }

  {
    auto idx = std::ranges::find(topology.entity_types(dim), entity_type);
    if (idx == topology.entity_types(dim).end())
    {
      throw std::invalid_argument(std::format(
          "entity_type is not an entity type of the topology at dim={}.", dim));
    }
    int index = std::ranges::distance(topology.entity_types(dim).begin(), idx);
    if (topology.connectivity({dim, index}, {0, 0}))
    {
      return {
          std::vector<std::shared_ptr<graph::AdjacencyList<std::int32_t>>>(),
          nullptr, nullptr, std::vector<std::int32_t>()};
    }
  }

  const int tdim = topology.dim();

  // Lists of all cells by cell type
  std::vector<CellType> cell_types = topology.entity_types(tdim);
  std::vector<std::tuple<mesh::CellType, std::span<const std::int32_t>,
                         std::reference_wrapper<const common::IndexMap>>>
      cell_lists;

  auto cell_index_maps = topology.index_maps(tdim);
  for (std::size_t i = 0; i < cell_types.size(); ++i)
  {
    auto cell_map = cell_index_maps[i];
    assert(cell_map);
    auto cells = topology.connectivity({tdim, int(i)}, {0, 0});
    if (!cells)
      throw std::runtime_error("Cell connectivity missing.");
    cell_lists.push_back({cell_types[i], cells->array(), *cell_map});
  }

  auto vertex_map = topology.index_map(0);
  assert(vertex_map);

  // c->e, e->v
  auto [d0, d1, im, interprocess_entities] = compute_entities_by_key_matching(
      topology.comm(), cell_lists, *vertex_map, entity_type, dim, num_threads);

  return {d0,
          std::make_shared<graph::AdjacencyList<std::int32_t>>(std::move(d1)),
          std::make_shared<common::IndexMap>(std::move(im)),
          std::move(interprocess_entities)};
}
//-----------------------------------------------------------------------------
std::array<std::shared_ptr<graph::AdjacencyList<std::int32_t>>, 2>
mesh::compute_connectivity(const Topology& topology, std::array<int, 2> d0,
                           std::array<int, 2> d1, int num_threads)
{
  if (num_threads < 1)
    throw std::invalid_argument("num_threads must be >= 1.");

  logger().info("Requesting connectivity ({}, {}) - ({}, {})",
                std::to_string(d0[0]), std::to_string(d0[1]),
                std::to_string(d1[0]), std::to_string(d1[1]));

  // Return if connectivity has already been computed
  if (topology.connectivity(d0, d1))
    return {nullptr, nullptr};

  // Return if no connectivity is possible
  if (d0[0] == d1[0] and d0[1] != d1[1])
    return {nullptr, nullptr};

  // No connectivity between these cell types
  CellType c0 = topology.entity_types(d0[0])[d0[1]];
  CellType c1 = topology.entity_types(d1[0])[d1[1]];
  if ((c0 == CellType::hexahedron and c1 == CellType::triangle)
      or (c0 == CellType::triangle and c1 == CellType::hexahedron))
  {
    return {nullptr, nullptr};
  }
  if ((c0 == CellType::tetrahedron and c1 == CellType::quadrilateral)
      or (c0 == CellType::quadrilateral and c1 == CellType::tetrahedron))
  {
    return {nullptr, nullptr};
  }

  // Get entities if they exist
  std::shared_ptr<const graph::AdjacencyList<std::int32_t>> c_d0_0
      = topology.connectivity(d0, {0, 0});
  if (d0[0] > 0 and !topology.connectivity(d0, {0, 0}))
  {
    throw std::runtime_error(
        std::format("Missing entities of dimension {}.", d0[0]));
  }

  std::shared_ptr<const graph::AdjacencyList<std::int32_t>> c_d1_0
      = topology.connectivity(d1, {0, 0});
  if (d1[0] > 0 and !topology.connectivity(d1, {0, 0}))
  {
    throw std::runtime_error(
        std::format("Missing entities of dimension {}.", d1[0]));
  }

  // Start timer
  common::Timer timer(std::format("Compute connectivity {}-{}", d0[0], d1[0]));

  std::shared_ptr<const common::IndexMap> vertex_map = topology.index_map(0);
  assert(vertex_map);
  const std::int32_t num_vertices
      = vertex_map->size_local() + vertex_map->num_ghosts();

  // Decide how to compute the connectivity
  if (d0 == d1)
  {
    return {std::make_shared<graph::AdjacencyList<std::int32_t>>(
                c_d0_0->num_nodes()),
            nullptr};
  }
  else if (d0[0] < d1[0])
  {
    // Compute connectivity d1 - d0 (if needed), and take
    // transpose
    if (!topology.connectivity(d1, d0))
    {
      // Only possible case is edge->facet
      if (d0[0] != 1 or d1[0] != 2)
      {
        throw std::invalid_argument(
            std::format("Cannot compute connectivity ({}, {})-({}, {}): only "
                        "edge-to-facet connectivity can be computed this way.",
                        d0[0], d0[1], d1[0], d1[1]));
      }
      auto c_d1_d0 = std::make_shared<graph::AdjacencyList<std::int32_t>>(
          compute_from_map(*c_d1_0, *c_d0_0, num_vertices, num_threads));

      logger().info("Computing mesh connectivity {}-{} from transpose.", d0[0],
                    d1[0]);
      auto c_d0_d1 = std::make_shared<graph::AdjacencyList<std::int32_t>>(
          compute_from_transpose(*c_d1_d0, c_d0_0->num_nodes(), num_threads));
      return {c_d0_d1, c_d1_d0};
    }
    else
    {
      assert(c_d0_0);
      assert(topology.connectivity(d1, d0));

      logger().info("Computing mesh connectivity {}-{} from transpose.",
                    std::to_string(d0[0]), std::to_string(d1[0]));
      auto c_d0_d1 = std::make_shared<graph::AdjacencyList<std::int32_t>>(
          compute_from_transpose(*topology.connectivity(d1, d0),
                                 c_d0_0->num_nodes(), num_threads));
      return {c_d0_d1, nullptr};
    }
  }
  else if (d0[0] > d1[0])
  {
    // Compute by mapping vertices from a lower dimension entity to
    // those of a higher dimension entity

    // Only possible case is facet->edge
    if (d0[0] != 2 or d1[0] != 1)
    {
      throw std::invalid_argument(
          std::format("Cannot compute connectivity ({}, {})-({}, {}): only "
                      "facet-to-edge connectivity can be computed this way.",
                      d0[0], d0[1], d1[0], d1[1]));
    }
    auto c_d0_d1 = std::make_shared<graph::AdjacencyList<std::int32_t>>(
        compute_from_map(*c_d0_0, *c_d1_0, num_vertices, num_threads));
    return {c_d0_d1, nullptr};
  }
  else
    throw std::invalid_argument(
        "Entity dimension error when computing topology.");
}
//--------------------------------------------------------------------------
