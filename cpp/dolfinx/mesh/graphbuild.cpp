// Copyright (C) 2010-2026 Garth N. Wells and Paul T. Kühner
//
// This file is part of DOLFINx (https://www.fenicsproject.org)
//
// SPDX-License-Identifier:    LGPL-3.0-or-later

#include "graphbuild.h"
#include "cell_types.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <cstdint>
#include <dolfinx/common/MPI.h>
#include <dolfinx/common/Timer.h>
#include <dolfinx/common/log.h>
#include <dolfinx/common/sort.h>
#include <dolfinx/common/threading.h>
#include <dolfinx/graph/AdjacencyList.h>
#include <functional>
#include <iterator>
#include <limits>
#include <memory>
#include <mpi.h>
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
//-----------------------------------------------------------------------------
/// @brief Build nonlocal part of dual graph for mesh and return number
/// of non-local edges.
///
/// @note Scalable version.
///
/// @note graphbuild::compute_local_dual_graph should be called
/// before this function is called.
///
/// @param[in] comm MPI communicator
/// @param[in] facets Facets on this rank that are shared by only one
/// cell on this rank, i.e. candidates for possibly residing on other
/// processes. Each row in `facets` corresponds to a facet, and the row
/// data has the form `[v0, ..., v_{n-1}, -1, -1]`, where `v_i` are the
/// sorted vertex global indices of the facets and `-1` is a padding
/// value for the mixed topology case where facets can have differing
/// number of vertices.
/// @param[in] local_max_vertices_per_facet Number of columns for `facets`.
/// @param[in] cells Attached cell (local index) for each facet in
/// `facet`.
/// @param[in] local_dual_graph The dual graph for cells on this MPI rank
/// @param[in] num_threads Number of threads to use for local work.
///
/// @return Global dual graph, including ghost edges (edges to
/// off-procss cells)
graph::AdjacencyList<std::int64_t> compute_nonlocal_dual_graph(
    const MPI_Comm comm, std::span<const std::int64_t> facets,
    std::size_t local_max_vertices_per_facet,
    std::span<const std::int32_t> cells,
    const graph::AdjacencyList<std::int32_t>& local_dual_graph, int num_threads)
{
  logger().info("Build nonlocal part of mesh dual graph");
  common::Timer timer("Compute non-local part of mesh dual graph");

  // TODO: Two possible straightforward optimisations:
  // 1. Do not send owned data to self via MPI.
  // 2. Modify MPI::index_owner to use a subset of ranks as post offices.
  // 3. Find the max buffer row size for the neighbourhood rather than
  //    globally.
  //
  // Less straightforward optimisations:
  // 4. After matching, send back matches only, (and only to ranks with
  //    a match) (Note: this would complicate the communication and
  //    handling of buffers)

  const int comm_size = dolfinx::MPI::size(comm);

  // Return empty data if mesh is not distributed
  if (comm_size == 1)
  {
    // Convert graph to std::int64_t and return
    return graph::AdjacencyList(
        std::vector<std::int64_t>(local_dual_graph.array().begin(),
                                  local_dual_graph.array().end()),
        local_dual_graph.offsets());
  }

  // Postoffice (PO) setup:
  //  a) facets need to globally decide on a consistent ownership model (without
  //     communication).
  //    - first (global) vertex index of a facet is used
  //    - dolfinx::MPI::index_owner deduces ownership
  //  b) every unmatched facet is send to owning PO
  //    - data for every facet: list of vertices + associated global cell idx
  //  c) PO identifies ghost edges
  //    - PO checks if a facet has been received from multiple processes
  //    - If so, found matched facet across process boundary -> introduce edge
  //      to dual graph.
  //    - store for each received cell a list of (remote) matches.
  //  d) PO communicates matched cells back to senders
  //    - adjacencylist of facet to cell connectivity is communicated.
  //    - first the number of matched facets (link count)
  //    - the unrolled matched cells (data)
  //  e) combine local dual graph and remote edges into parallel aware dual
  //     graph.

  assert(local_max_vertices_per_facet == 0
         or facets.size() % local_max_vertices_per_facet == 0);
#ifndef NDEBUG
  {
    // assert facets sorted
    if (local_max_vertices_per_facet > 0)
    {
      for (std::size_t f = 0; f < facets.size() / local_max_vertices_per_facet;
           ++f)
      {
        std::span facet = facets.subspan(f * local_max_vertices_per_facet,
                                         local_max_vertices_per_facet);
        assert(std::is_sorted(facet.begin(), std::ranges::find(facet, -1)));
      }
    }
  }
#endif

  // Start (non-blocking) communication for cell offset
  std::int64_t cell_offset = 0;
  MPI_Request request_cell_offset;
  {
    const std::int64_t num_local = local_dual_graph.num_nodes();
    MPI_Iexscan(&num_local, &cell_offset, 1, MPI_INT64_T, MPI_SUM, comm,
                &request_cell_offset);
  }

  // Compute max_vertices_per_facet and vertex_range =
  // [min_vertex_index, max_vertex_index] across all processes. Use
  // first facet vertex for min/max index.
  std::int32_t max_vertices_per_facet = -1;
  std::array<std::int64_t, 2> vertex_range;
  {
    // Compute local quantities, per thread range
    const std::size_t num_facets = cells.size();
    std::vector<std::array<std::int64_t, 2>> range_t(
        common::num_sub_ranges(num_facets, num_threads),
        {std::numeric_limits<std::int64_t>::max(), 0});
    common::for_each_range(num_facets, num_threads,
                           [facets, local_max_vertices_per_facet,
                            &range_t](int t, std::size_t f0, std::size_t f1)
                           {
                             for (std::size_t f = f0; f < f1; ++f)
                             {
                               const std::int64_t v0
                                   = facets[f * local_max_vertices_per_facet];
                               range_t[t] = {std::min(range_t[t][0], v0),
                                             std::max(range_t[t][1], v0)};
                             }
                           });
    vertex_range
        = {num_facets > 0 ? std::numeric_limits<std::int64_t>::max() : 0, 0};
    if (num_facets > 0)
    {
      for (const std::array<std::int64_t, 2>& r : range_t)
      {
        vertex_range = {std::min(vertex_range[0], r[0]),
                        std::max(vertex_range[1], r[1])};
      }
    }

    // Exchange.
    // Note: to allow for single reduction we store -min_vertex_index,
    // i.e. max -x_i = min x_i.
    std::array<std::int64_t, 3> send
        = {static_cast<std::int64_t>(local_max_vertices_per_facet),
           -vertex_range[0], vertex_range[1]};
    std::array<std::int64_t, 3> recv;
    MPI_Allreduce(send.data(), recv.data(), 3, MPI_INT64_T, MPI_MAX, comm);

    // Unpack.
    max_vertices_per_facet = recv[0];
    assert(max_vertices_per_facet >= 0);
    vertex_range = {-recv[1], recv[2] + 1};
    assert(0 <= vertex_range[0]);
    assert(vertex_range[0] <= vertex_range[1]);
  }
  logger().debug("Max. vertices per facet={}", max_vertices_per_facet);
  const std::int32_t buffer_shape1 = max_vertices_per_facet + 1;

  common::Timer timer_dest(
      "Compute non-local part of mesh dual graph: destination ranks");

  // Post office (destination rank) of each facet, from its first
  // vertex
  const std::size_t facet_count = cells.size();
  std::vector<std::int32_t> facet_dest(facet_count);
  {
    const std::int64_t range = vertex_range[1] - vertex_range[0];
    const std::int64_t v_min = vertex_range[0];
    common::for_each_range(
        facet_count, num_threads,
        [facets, local_max_vertices_per_facet, v_min, range, comm_size,
         &facet_dest](std::size_t f0, std::size_t f1)
        {
          for (std::size_t f = f0; f < f1; ++f)
          {
            const std::int64_t v0
                = facets[f * local_max_vertices_per_facet] - v_min;
            facet_dest[f] = dolfinx::MPI::index_owner(comm_size, v0, range);
          }
        });
  }

  // Facets grouped by destination rank, in facet order within a rank
  // (stable sort). This is the send buffer order.
  const std::vector<std::int32_t> send_indx_to_pos = dolfinx::sort_by_perm(
      std::array{std::span<const std::int32_t>(facet_dest)}, num_threads);

  // Destination ranks and the number of facets sent to each
  std::vector<int> dest;
  std::vector<std::int32_t> num_items_per_dest;
  for (std::int32_t f : send_indx_to_pos)
  {
    if (dest.empty() or dest.back() != facet_dest[f])
    {
      dest.push_back(facet_dest[f]);
      num_items_per_dest.push_back(0);
    }
    ++num_items_per_dest.back();
  }

  assert(num_items_per_dest.size() == dest.size());
  timer_dest.stop();
  timer_dest.flush();

  // Determine source ranks
  const std::vector<int> src
      = dolfinx::MPI::compute_graph_edges_nbx(comm, dest);
  logger().info(
      "Number of destination and source ranks in non-local dual graph "
      "construction, and ratio to total number of ranks: {}, {}, "
      "{}, {}",
      dest.size(), src.size(), static_cast<double>(dest.size()) / comm_size,
      static_cast<double>(src.size()) / comm_size);

  // Create neighbourhood communicator for sending data to post offices
  MPI_Comm comm_po_post;
  dest.reserve(1);
  MPI_Dist_graph_create_adjacent(comm, src.size(), src.data(), MPI_UNWEIGHTED,
                                 dest.size(), dest.data(), MPI_UNWEIGHTED,
                                 MPI_INFO_NULL, false, &comm_po_post);

  // Compute send displacements
  std::vector<std::int32_t> send_disp(num_items_per_dest.size() + 1, 0);
  std::partial_sum(num_items_per_dest.begin(), num_items_per_dest.end(),
                   std::next(send_disp.begin()));

  // Wait for the MPI_Iexscan to complete (before using cell_offset)
  MPI_Wait(&request_cell_offset, MPI_STATUS_IGNORE);

  // Pack send buffer: each row is the facet vertices, padded with -1,
  // and the attached cell's global index
  common::Timer timer_pack(
      "Compute non-local part of mesh dual graph: pack facets");
  std::unique_ptr<std::int64_t[]> send_buffer
      = std::make_unique_for_overwrite<std::int64_t[]>(buffer_shape1
                                                       * facet_count);
  common::for_each_range(
      facet_count, num_threads,
      [&send_indx_to_pos, facets, local_max_vertices_per_facet, buffer_shape1,
       &cells, cell_offset, &send_buffer](std::size_t p0, std::size_t p1)
      {
        for (std::size_t pos = p0; pos < p1; ++pos)
        {
          const std::int32_t f = send_indx_to_pos[pos];
          std::span<const std::int64_t> fdata = facets.subspan(
              f * local_max_vertices_per_facet, local_max_vertices_per_facet);
          std::span<std::int64_t> row(send_buffer.get() + buffer_shape1 * pos,
                                      buffer_shape1);
          std::ranges::fill(std::ranges::copy(fdata, row.begin()).out,
                            std::prev(row.end()), -1);
          row.back() = cells[f] + cell_offset;
        }
      });
  timer_pack.stop();
  timer_pack.flush();

  // Send number of send items to post offices
  std::vector<int> num_items_recv(src.size());
  num_items_per_dest.reserve(1);
  num_items_recv.reserve(1);
  MPI_Neighbor_alltoall(num_items_per_dest.data(), 1, MPI_INT,
                        num_items_recv.data(), 1, MPI_INT, comm_po_post);

  // Prepare receive displacement and buffers
  std::vector<std::int32_t> recv_disp(num_items_recv.size() + 1, 0);
  std::partial_sum(num_items_recv.begin(), num_items_recv.end(),
                   std::next(recv_disp.begin()));

  // Send/receive data facet
  MPI_Datatype compound_type;
  MPI_Type_contiguous(buffer_shape1, MPI_INT64_T, &compound_type);
  MPI_Type_commit(&compound_type);
  std::vector<std::int64_t> recv_buffer(buffer_shape1 * recv_disp.back());
  MPI_Neighbor_alltoallv(send_buffer.get(), num_items_per_dest.data(),
                         send_disp.data(), compound_type, recv_buffer.data(),
                         num_items_recv.data(), recv_disp.data(), compound_type,
                         comm_po_post);

  MPI_Type_free(&compound_type);
  MPI_Comm_free(&comm_po_post);
  send_buffer.reset();

  // Search for consecutive facets (-> dual graph edge between cells)
  // and pack into send buffer. We store for every cell the number of
  // matches, the offsets of each cell and the continuous data. Note:
  // 'dedges' is short for dual edges.
  std::vector<int> dedge_send_count(recv_disp.back());
  std::vector<std::int32_t> dedge_send_displs(dedge_send_count.size() + 1, 0);
  std::vector<std::int64_t> dedge_send_data;
  {
    common::Timer timer0(
        "Compute non-local part of mesh dual graph: sort received facets");

    // Compute sort permutation for received data. The leading
    // max_vertices_per_facet entries of each row are the key, copied
    // into columns for the column-major sort.
    const std::size_t num_recv_facets = recv_buffer.size() / buffer_shape1;
    std::unique_ptr<std::int64_t[]> key_storage
        = std::make_unique_for_overwrite<std::int64_t[]>(
            num_recv_facets * max_vertices_per_facet);
    std::vector<std::span<const std::int64_t>> keys;
    for (std::int32_t k = 0; k < max_vertices_per_facet; ++k)
      keys.emplace_back(key_storage.get() + k * num_recv_facets,
                        num_recv_facets);
    common::for_each_range(
        num_recv_facets, num_threads,
        [&recv_buffer, &key_storage, num_recv_facets, max_vertices_per_facet,
         buffer_shape1](std::size_t f0, std::size_t f1)
        {
          for (std::int32_t k = 0; k < max_vertices_per_facet; ++k)
          {
            std::int64_t* key = key_storage.get() + k * num_recv_facets;
            for (std::size_t f = f0; f < f1; ++f)
              key[f] = recv_buffer[f * buffer_shape1 + k];
          }
        });
    const std::vector<std::int32_t> sort_order
        = dolfinx::sort_by_perm(keys, num_threads);
    timer0.stop();
    timer0.flush();
    common::Timer timer_match(
        "Compute non-local part of mesh dual graph: match received facets");

    // Equal facets are consecutive in `sort_order`. Each facet of a run
    // is matched with every other facet of the run, i.e. its cell gets a
    // dual edge to each other cell of the run, in run order. Runs are
    // disjoint, so thread ranges of runs write disjoint entries.
    auto same_facet = [&keys](std::int32_t a, std::int32_t b)
    {
      return dolfinx::rows_equal(
          std::span<const std::span<const std::int64_t>>(keys), a, b);
    };
    common::for_each_range(num_recv_facets, num_threads,
                           [&sort_order, &same_facet,
                            &dedge_send_count](std::size_t p0, std::size_t p1)
                           {
                             dolfinx::for_each_run(
                                 sort_order, p0, p1, same_facet,
                                 [&sort_order, &dedge_send_count](
                                     std::size_t first, std::size_t last)
                                 {
                                   for (std::size_t p = first; p < last; ++p)
                                     dedge_send_count[sort_order[p]]
                                         = last - first - 1;
                                 });
                           });

    std::partial_sum(dedge_send_count.begin(), dedge_send_count.end(),
                     std::next(dedge_send_displs.begin()));
    dedge_send_data.resize(dedge_send_displs.back());

    common::for_each_range(
        num_recv_facets, num_threads,
        [&sort_order, &same_facet, &dedge_send_displs, &dedge_send_data,
         &recv_buffer, buffer_shape1,
         max_vertices_per_facet](std::size_t p0, std::size_t p1)
        {
          dolfinx::for_each_run(
              sort_order, p0, p1, same_facet,
              [&sort_order, &dedge_send_displs, &dedge_send_data, &recv_buffer,
               buffer_shape1,
               max_vertices_per_facet](std::size_t first, std::size_t last)
              {
                for (std::size_t a = first; a < last; ++a)
                {
                  std::int32_t pos = dedge_send_displs[sort_order[a]];
                  for (std::size_t b = first; b < last; ++b)
                  {
                    if (b != a)
                    {
                      dedge_send_data[pos++]
                          = recv_buffer[static_cast<std::size_t>(sort_order[b])
                                            * buffer_shape1
                                        + max_vertices_per_facet];
                    }
                  }
                }
              });
        });
  }

  // Create neighbourhood communicator for sending data from post
  // offices
  MPI_Comm comm_po_receive;
  MPI_Dist_graph_create_adjacent(comm, dest.size(), dest.data(), MPI_UNWEIGHTED,
                                 src.size(), src.data(), MPI_UNWEIGHTED,
                                 MPI_INFO_NULL, false, &comm_po_receive);

  // Send PO->recipient: matched cell counts (non-blocking)
  std::vector<int> dedge_recv_count(send_disp.back());
  MPI_Request dedge_recv_count_request;
  MPI_Ineighbor_alltoallv(dedge_send_count.data(), num_items_recv.data(),
                          recv_disp.data(), MPI_INT, dedge_recv_count.data(),
                          num_items_per_dest.data(), send_disp.data(), MPI_INT,
                          comm_po_receive, &dedge_recv_count_request);

  // Collapse per-facet-slot counts into per-neighbour-rank totals and
  // the corresponding displacements. `counts` is indexed by facet
  // slot (flat across all neighbours' facets); `group_sizes[i]` is
  // the number of facet slots sent to/received from neighbour `i`.
  // Note: pp in variable names is short for per-process.
  auto collapse_counts_to_pp
      = [](std::span<const int> counts, const auto& group_sizes)
      -> std::pair<std::vector<int>, std::vector<std::int32_t>>
  {
    std::vector<int> pp_count(group_sizes.size(), 0);
    std::vector<std::int32_t> pp_displs(pp_count.size() + 1, 0);
    int index = 0;
    for (std::size_t i = 0; i < group_sizes.size(); i++)
    {
      for (int j = 0; j < group_sizes[i]; j++)
        pp_count[i] += counts[index++];
    }

    std::partial_sum(pp_count.begin(), pp_count.end(),
                     std::next(pp_displs.begin()));
    return {std::move(pp_count), std::move(pp_displs)};
  };

  // Prepare send data for matched facets. Note, we have prepared
  // adjacency information for all cells. Here we retrieve the offset
  // and displacement data corresponding to the per process adjacency
  // lists.
  auto [dedge_send_count_pp, dedge_send_displs_pp]
      = collapse_counts_to_pp(dedge_send_count, num_items_recv);

  // Compute matched facet receive counts and displacements.
  MPI_Wait(&dedge_recv_count_request, MPI_STATUS_IGNORE);
  auto [dedge_recv_count_pp, dedge_recv_displs_pp]
      = collapse_counts_to_pp(dedge_recv_count, num_items_per_dest);
  // Exchange flattened list of matched facets
  std::vector<std::int64_t> recv_dual_edges(dedge_recv_displs_pp.back());
  MPI_Neighbor_alltoallv(dedge_send_data.data(), dedge_send_count_pp.data(),
                         dedge_send_displs_pp.data(),
                         dolfinx::MPI::mpi_t<std::int64_t>,
                         recv_dual_edges.data(), dedge_recv_count_pp.data(),
                         dedge_recv_displs_pp.data(),
                         dolfinx::MPI::mpi_t<std::int64_t>, comm_po_receive);

  MPI_Comm_free(&comm_po_receive);

  // --- Build global dual graph

  common::Timer timer_build(
      "Compute non-local part of mesh dual graph: build graph");

  const std::int32_t num_nodes = local_dual_graph.num_nodes();

  // Offset of each received facet's dual edges in recv_dual_edges
  std::vector<std::int32_t> recv_offset(dedge_recv_count.size() + 1, 0);
  std::partial_sum(dedge_recv_count.begin(), dedge_recv_count.end(),
                   std::next(recv_offset.begin()));

  // Count adjacency list edges per node: local edges, then non-local
  // edges. A cell can own several sent facets, so non-local counts are
  // added atomically.
  std::vector<std::int32_t> num_edges(num_nodes);
  common::for_each_range(
      num_nodes, num_threads,
      [&local_dual_graph, &num_edges](std::int32_t n0, std::int32_t n1)
      {
        for (std::int32_t n = n0; n < n1; ++n)
          num_edges[n] = local_dual_graph.num_links(n);
      });
  common::for_each_range(
      dedge_recv_count.size(), num_threads,
      [&dedge_recv_count, &send_indx_to_pos, cells, &num_edges](std::size_t i0,
                                                                std::size_t i1)
      {
        for (std::size_t i = i0; i < i1; ++i)
        {
          if (dedge_recv_count[i] > 0)
          {
            std::atomic_ref<std::int32_t>(num_edges[cells[send_indx_to_pos[i]]])
                .fetch_add(dedge_recv_count[i], std::memory_order_relaxed);
          }
        }
      });
  std::vector<std::int32_t> offsets(num_nodes + 1, 0);
  std::partial_sum(num_edges.begin(), num_edges.end(),
                   std::next(offsets.begin()));

  // Fill: local edges with the cell offset added, then non-local edges
  // after them. Non-local edges are placed in arbitrary order within a
  // node, as each node is sorted below. `num_edges` becomes the next
  // free position of each node.
  std::vector<std::int64_t> edges(offsets.back());
  common::for_each_range(
      num_nodes, num_threads,
      [&local_dual_graph, &offsets, &num_edges, &edges,
       cell_offset](std::int32_t n0, std::int32_t n1)
      {
        for (std::int32_t n = n0; n < n1; ++n)
        {
          std::span<const std::int32_t> e = local_dual_graph.links(n);
          std::ranges::transform(e, edges.data() + offsets[n],
                                 [cell_offset](std::int32_t x)
                                 { return x + cell_offset; });
          num_edges[n] = offsets[n] + e.size();
        }
      });
  common::for_each_range(
      dedge_recv_count.size(), num_threads,
      [&dedge_recv_count, &send_indx_to_pos, cells, &num_edges, &edges,
       &recv_offset, &recv_dual_edges](std::size_t i0, std::size_t i1)
      {
        for (std::size_t i = i0; i < i1; ++i)
        {
          if (dedge_recv_count[i] > 0)
          {
            const std::int32_t pos = std::atomic_ref<std::int32_t>(
                                         num_edges[cells[send_indx_to_pos[i]]])
                                         .fetch_add(dedge_recv_count[i],
                                                    std::memory_order_relaxed);
            std::copy_n(std::next(recv_dual_edges.begin(), recv_offset[i]),
                        dedge_recv_count[i], edges.data() + pos);
          }
        }
      });

  // Local connections are possibly introduced again by remote ->
  // remove duplicates. Sort and make unique each node's links, then
  // compact.
  std::vector<std::int32_t> unique_count(num_nodes);
  common::for_each_range(
      num_nodes, num_threads,
      [&offsets, &edges, &unique_count](std::int32_t n0, std::int32_t n1)
      {
        for (std::int32_t n = n0; n < n1; ++n)
        {
          std::span<std::int64_t> links(edges.data() + offsets[n],
                                        offsets[n + 1] - offsets[n]);
          std::ranges::sort(links);
          unique_count[n] = std::ranges::distance(
              links.begin(), std::ranges::unique(links).begin());
        }
      });
  std::vector<std::int32_t> compact_offsets(num_nodes + 1, 0);
  std::partial_sum(unique_count.begin(), unique_count.end(),
                   std::next(compact_offsets.begin()));

  // Nodes rarely gain duplicate links, in which case the edges are
  // already compact
  if (compact_offsets.back() == offsets.back())
  {
    timer_build.stop();
    timer_build.flush();
    return graph::AdjacencyList(std::move(edges), std::move(offsets));
  }

  std::vector<std::int64_t> data(compact_offsets.back());
  common::for_each_range(num_nodes, num_threads,
                         [&offsets, &edges, &compact_offsets, &unique_count,
                          &data](std::int32_t n0, std::int32_t n1)
                         {
                           for (std::int32_t n = n0; n < n1; ++n)
                           {
                             std::copy_n(
                                 edges.data() + offsets[n], unique_count[n],
                                 std::next(data.begin(), compact_offsets[n]));
                           }
                         });
  offsets = std::move(compact_offsets);
  timer_build.stop();
  timer_build.flush();

  return graph::AdjacencyList(std::move(data), std::move(offsets));
}
//-----------------------------------------------------------------------------

/// @brief Match the facets at positions `[p0, p1)` of `perm`, adding a
/// dual graph edge for each pair of cells that share a facet, and
/// recording facets that may yet be matched by another process.
///
/// Only runs of equal facets that start in `[p0, p1)` are matched (see
/// dolfinx::for_each_run), so appending the output of consecutive
/// ranges reproduces one call over the whole of `perm`.
///
/// @param[in] perm Facets, ordered by vertex key.
/// @param[in] p0 First position in `perm` to match.
/// @param[in] p1 One past the last position in `perm` to match.
/// @param[in] facets Facet vertices, column-major.
/// @param[in] facet_cells Attached cell index for each facet instance.
/// @param[in] max_facet_to_cell_links Number of attached cells at
/// which a facet counts as matched, as for ::build_local_dual_graph.
/// @return Tuple of (vertices of each unmatched facet, flattened; cell
/// attached to each unmatched facet; dual graph edges, one direction
/// only).
std::tuple<std::vector<std::int64_t>, std::vector<std::int32_t>,
           std::vector<std::array<std::int32_t, 2>>>
match_facets(std::span<const std::int32_t> perm, std::size_t p0, std::size_t p1,
             std::span<const std::span<std::int64_t>> facets,
             std::span<const std::int32_t> facet_cells,
             std::optional<std::int32_t> max_facet_to_cell_links)
{
  std::vector<std::int64_t> unmatched_facets;
  std::vector<std::int32_t> local_cells;
  std::vector<std::array<std::int32_t, 2>> edges;
  edges.reserve((p1 - p0) / 2); // One per two facets, typically

  dolfinx::for_each_run(
      perm, p0, p1, [facets](std::int32_t a, std::int32_t b)
      { return dolfinx::rows_equal(facets, a, b); },
      [perm, facets, facet_cells, max_facet_to_cell_links, &unmatched_facets,
       &local_cells, &edges](std::size_t first, std::size_t last)
      {
        // All facets in [first, last) are the same facet
        const std::size_t cell_count = last - first;
        if (!max_facet_to_cell_links
            or cell_count < static_cast<std::size_t>(*max_facet_to_cell_links))
        {
          // Store unmatched facets and the attached cell
          for (std::size_t i = first; i < last; ++i)
          {
            std::int32_t idx = perm[i];
            for (std::span<const std::int64_t> col : facets)
              unmatched_facets.push_back(col[idx]);
            local_cells.push_back(facet_cells[idx]);
          }
        }

        // Add dual graph edges (one direction only, the other is added
        // later). All combinations within [first, last) are added.
        for (std::size_t a = first; a < last; ++a)
        {
          std::int32_t cell_a = facet_cells[perm[a]];
          for (std::size_t b = a + 1; b < last; ++b)
            edges.push_back({cell_a, facet_cells[perm[b]]});
        }
      });

  return {std::move(unmatched_facets), std::move(local_cells),
          std::move(edges)};
}
//-----------------------------------------------------------------------------
} // namespace
//-----------------------------------------------------------------------------
std::tuple<graph::AdjacencyList<std::int32_t>, std::vector<std::int64_t>, int,
           std::vector<std::int32_t>>
mesh::build_local_dual_graph(
    std::span<const CellType> celltypes,
    const std::vector<std::span<const std::int64_t>>& cells,
    std::optional<std::int32_t> max_facet_to_cell_links, int num_threads)
{
  if (num_threads < 1)
    throw std::invalid_argument("num_threads must be >= 1.");

  logger().info("Build local part of mesh dual graph");
  common::Timer timer("Compute local part of mesh dual graph");

  if (cells.size() != celltypes.size())
  {
    throw std::invalid_argument(
        "Number of cell types must match number of cell arrays.");
  }

  if (std::size_t ncells_local
      = std::accumulate(cells.begin(), cells.end(), 0,
                        [](std::size_t s, std::span<const std::int64_t> c)
                        { return s + c.size(); });
      ncells_local == 0)
  {
    // Empty mesh on this process
    return {graph::AdjacencyList<std::int32_t>(0), std::vector<std::int64_t>(),
            0, std::vector<std::int32_t>()};
  }

  int tdim = mesh::cell_dim(celltypes.front());

  // 1) Create indexing offset for each cell type and determine max
  //    number of vertices per facet -> size computations for later on
  //    used data structures

  common::Timer timer0("Compute local part of mesh dual graph: 0");

  // TODO: cell_offsets can be removed?
  std::vector<std::int32_t> cell_offsets{0};
  cell_offsets.reserve(cells.size() + 1);

  int max_vertices_per_facet = 0;
  std::size_t facet_count = 0;
  for (std::size_t j = 0; j < cells.size(); ++j)
  {
    CellType cell_type = celltypes[j];
    if (tdim != mesh::cell_dim(cell_type))
    {
      throw std::invalid_argument(
          "All cell types must have the same topological dimension.");
    }
    int num_cell_vertices = mesh::cell_num_entities(cell_type, 0);
    int num_cell_facets = mesh::cell_num_entities(cell_type, tdim - 1);

    if (cells[j].size() % num_cell_vertices != 0)
    {
      throw std::invalid_argument("Cell array size is not a multiple of the "
                                  "number of vertices per cell.");
    }
    std::int32_t num_cells = cells[j].size() / num_cell_vertices;
    cell_offsets.push_back(cell_offsets.back() + num_cells);
    facet_count += num_cell_facets * num_cells;

    graph::AdjacencyList<std::int32_t> cell_facets
        = mesh::get_entity_vertices(cell_type, tdim - 1);

    // Determine/update maximum number of vertices for facet
    std::ranges::for_each(
        std::views::iota(0, cell_facets.num_nodes()),
        [&max = max_vertices_per_facet, &cell_facets](auto node)
        { max = std::max(max, cell_facets.num_links(node)); });
  }

  timer0.stop();
  timer0.flush();

  // 2) Build facet keys (sorted vertex indices with padding for mixed
  // topology) in columns for sorting. Store attached cells separately.
  common::Timer timer1("Compute local part of mesh dual graph: 1");

  auto build_facets_fn
      = [](int num_vertices_per_facet_max, int num_cell_vertices,
           std::size_t cell_offset, std::size_t facet_offset,
           const graph::AdjacencyList<int>& cell_facets,
           std::span<const std::int64_t> cells,
           std::span<const std::span<std::int64_t>> facets,
           std::span<std::int32_t> facet_cells)
  {
    constexpr std::int32_t padding_value = -1;
    std::vector<std::int64_t> row(num_vertices_per_facet_max);
    for (std::size_t c = 0; c < cells.size() / num_cell_vertices; ++c)
    {
      // Loop over cell facets
      auto v = cells.subspan(num_cell_vertices * c, num_cell_vertices);
      for (int f = 0; f < cell_facets.num_nodes(); ++f)
      {
        std::span facet_vertices = cell_facets.links(f);
        std::ranges::transform(facet_vertices, row.begin(),
                               [v](auto idx) { return v[idx]; });

        // Sort the facet's vertices (a hot loop over all cell facets, so
        // the common sizes are hand-unrolled rather than calling the
        // general-purpose std::sort for what is almost always a 2- or
        // 3-element array).
        auto it = std::next(row.begin(), facet_vertices.size());
        if (facet_vertices.size() == 2)
        {
          if (row[0] > row[1])
            std::swap(row[0], row[1]);
        }
        else if (facet_vertices.size() == 3)
        {
          if (row[0] > row[1])
            std::swap(row[0], row[1]);
          if (row[1] > row[2])
            std::swap(row[1], row[2]);
          if (row[0] > row[1])
            std::swap(row[0], row[1]);
        }
        else if (facet_vertices.size() == 4)
        {
          // 5-compare-exchange sorting network (quadrilateral facets,
          // e.g. hexahedron/prism cells).
          if (row[0] > row[1])
            std::swap(row[0], row[1]);
          if (row[2] > row[3])
            std::swap(row[2], row[3]);
          if (row[0] > row[2])
            std::swap(row[0], row[2]);
          if (row[1] > row[3])
            std::swap(row[1], row[3]);
          if (row[1] > row[2])
            std::swap(row[1], row[2]);
        }
        else
          std::sort(row.begin(), it);
        // Pad unused vertex columns.
        std::fill(it, row.end(), padding_value);

        // Scatter the facet's row out to its column-major positions.
        std::size_t idx = facet_offset + c * cell_facets.num_nodes() + f;
        for (int k = 0; k < num_vertices_per_facet_max; ++k)
          facets[k][idx] = row[k];
        facet_cells[idx] = c + cell_offset;
      }
    }
  };

  // Every entry is set by build_facets_fn.
  auto facets_storage = std::make_unique_for_overwrite<std::int64_t[]>(
      facet_count * max_vertices_per_facet);
  auto cell_storage
      = std::make_unique_for_overwrite<std::int32_t[]>(facet_count);
  std::span<std::int32_t> facet_cells(cell_storage.get(), facet_count);
  std::vector<std::span<std::int64_t>> facets(max_vertices_per_facet);
  for (int col = 0; col < max_vertices_per_facet; ++col)
  {
    facets[col] = std::span<std::int64_t>(
        facets_storage.get() + col * facet_count, facet_count);
  }

  std::size_t facet_offset = 0;
  for (std::size_t j = 0; j < cells.size(); ++j)
  {
    CellType cell_type = celltypes[j];
    int num_cell_vertices = mesh::cell_num_entities(cell_type, 0);
    graph::AdjacencyList<int> cell_facets
        = mesh::get_entity_vertices(cell_type, tdim - 1);
    std::span _cells = cells[j];
    std::size_t num_cells_j = _cells.size() / num_cell_vertices;
    common::for_each_range(
        num_cells_j, num_threads,
        [&build_facets_fn, max_vertices_per_facet, num_cell_vertices, j,
         &cell_offsets, facet_offset, &cell_facets, _cells, &facets,
         facet_cells](std::size_t c0, std::size_t c1)
        {
          build_facets_fn(
              max_vertices_per_facet, num_cell_vertices, cell_offsets[j] + c0,
              facet_offset + c0 * cell_facets.num_nodes(), cell_facets,
              _cells.subspan(c0 * num_cell_vertices,
                             (c1 - c0) * num_cell_vertices),
              facets, facet_cells);
        });

    facet_offset += num_cells_j * cell_facets.num_nodes();
  }

  timer1.stop();
  timer1.flush();

  // 3) Sort facets by vertex key
  common::Timer timer3("Compute local part of mesh dual graph: 3");

  std::vector<std::int32_t> perm = dolfinx::sort_by_perm(facets, num_threads);

  timer3.stop();
  timer3.flush();

  // 4) Iterate over sorted list of facets. Facets shared by more than
  //    one cell lead to a graph edge to be added. Facets that are not
  //    shared are stored as these might be shared by a cell on another
  //    process.
  common::Timer timer4("Compute local part of mesh dual graph: 4");

  // Each thread matches the runs of equal facets that start in its own
  // range of `perm` and appends to its own buffers; concatenating
  // those in range order gives the same result as one serial pass.
  const int num_facet_ranges = common::num_sub_ranges(perm.size(), num_threads);
  std::vector<std::vector<std::int64_t>> unmatched_facets_t(num_facet_ranges);
  std::vector<std::vector<std::int32_t>> local_cells_t(num_facet_ranges);
  std::vector<std::vector<std::array<std::int32_t, 2>>> edges_t(
      num_facet_ranges);
  common::for_each_range(perm.size(), num_threads,
                         [&perm, &facets, facet_cells, max_facet_to_cell_links,
                          &unmatched_facets_t, &local_cells_t,
                          &edges_t](int i, std::size_t p0, std::size_t p1)
                         {
                           std::tie(unmatched_facets_t[i], local_cells_t[i],
                                    edges_t[i])
                               = match_facets(perm, p0, p1, facets, facet_cells,
                                              max_facet_to_cell_links);
                         });

  facets_storage.reset();
  cell_storage.reset();

  // Concatenate the unmatched facets. Edges are consumed per range
  // below, not joined.
  std::vector<std::int64_t> unmatched_facets
      = common::concatenate(std::move(unmatched_facets_t));
  std::vector<std::int32_t> local_cells
      = common::concatenate(std::move(local_cells_t));

  timer4.stop();
  timer4.flush();

  // 5) Build adjacency list data. Prepare data structure and assemble
  //    into. Important: we have only computed one direction of the dual
  //    edges, we add both forward and backward to the final data
  //    structure.

  common::Timer timer5("Compute local part of mesh dual graph: 5");

  // Bucket the edges of each chunk by the cell ranges of
  // common::for_each_range, then let each range read its buckets in
  // chunk order, so each row keeps the order a serial pass over the
  // edges gives. A single range reads the edges directly.
  const std::int32_t num_cells = cell_offsets.back();
  const int num_ranges = common::num_sub_ranges(num_cells, num_threads);
  std::vector<std::vector<std::vector<std::int32_t>>> buckets;
  if (num_ranges > 1)
  {
    buckets.resize(edges_t.size(),
                   std::vector<std::vector<std::int32_t>>(num_ranges));
    common::for_each_range(
        edges_t.size(), num_threads,
        [&edges_t, &buckets, num_ranges, num_cells](std::size_t k0,
                                                    std::size_t k1)
        {
          for (std::size_t k = k0; k < k1; ++k)
          {
            for (std::size_t e = 0; e < edges_t[k].size(); ++e)
            {
              auto [a, b] = edges_t[k][e];
              int ra = dolfinx::MPI::index_owner(num_ranges, a, num_cells);
              int rb = dolfinx::MPI::index_owner(num_ranges, b, num_cells);
              buckets[k][ra].push_back(e);
              if (rb != ra)
                buckets[k][rb].push_back(e);
            }
          }
        });
  }

  // Apply f(a, b) to the edges with a cell in range r, in serial order
  auto for_each_edge = [&edges_t, &buckets](int r, auto&& f)
  {
    for (std::size_t k = 0; k < edges_t.size(); ++k)
    {
      if (buckets.empty())
      {
        for (auto [a, b] : edges_t[k])
          f(a, b);
      }
      else
      {
        for (std::int32_t e : buckets[k][r])
          f(edges_t[k][e][0], edges_t[k][e][1]);
      }
    }
  };

  std::vector<std::int32_t> offsets(num_cells + 1, 0);
  common::for_each_range(
      num_cells, num_ranges,
      [&for_each_edge, &offsets](int r, std::int64_t n0, std::int64_t n1)
      {
        // Unsigned difference is out of range for cells below n0 too
        const std::uint32_t n = n1 - n0;
        std::span<std::int32_t> count(offsets.data() + n0 + 1, n);
        for_each_edge(r,
                      [count, n0, n](std::int32_t a, std::int32_t b)
                      {
                        if (std::uint32_t i = a - n0; i < n)
                          ++count[i];
                        if (std::uint32_t i = b - n0; i < n)
                          ++count[i];
                      });
      });
  std::partial_sum(std::next(offsets.begin()), offsets.end(),
                   std::next(offsets.begin()));

  std::vector<std::int32_t> data(offsets.back());
  common::for_each_range(
      num_cells, num_ranges,
      [&for_each_edge, &offsets, &data](int r, std::int64_t n0, std::int64_t n1)
      {
        const std::uint32_t n = n1 - n0;
        std::vector<std::int32_t> pos(std::next(offsets.begin(), n0),
                                      std::next(offsets.begin(), n1));
        for_each_edge(r,
                      [&data, &pos, n0, n](std::int32_t a, std::int32_t b)
                      {
                        if (std::uint32_t i = a - n0; i < n)
                          data[pos[i]++] = b;
                        if (std::uint32_t i = b - n0; i < n)
                          data[pos[i]++] = a;
                      });
      });

  timer5.stop();
  timer5.flush();

  return {graph::AdjacencyList(std::move(data), std::move(offsets)),
          std::move(unmatched_facets), max_vertices_per_facet,
          std::move(local_cells)};
}
//-----------------------------------------------------------------------------
graph::AdjacencyList<std::int64_t>
mesh::build_dual_graph(MPI_Comm comm, std::span<const CellType> celltypes,
                       const std::vector<std::span<const std::int64_t>>& cells,
                       std::optional<std::int32_t> max_facet_to_cell_links,
                       int num_threads)
{
  return impl::build_dual_graph_with_local(comm, celltypes, cells,
                                           max_facet_to_cell_links, num_threads)
      .first;
}
//-----------------------------------------------------------------------------
std::pair<graph::AdjacencyList<std::int64_t>, mesh::impl::LocalDualGraph>
mesh::impl::build_dual_graph_with_local(
    MPI_Comm comm, std::span<const CellType> celltypes,
    const std::vector<std::span<const std::int64_t>>& cells,
    std::optional<std::int32_t> max_facet_to_cell_links, int num_threads)
{
  logger().info("Building mesh dual graph");

  // Compute local part of dual graph (cells are graph nodes, and edges
  // are connections by facet)
  auto [local_graph, facets, shape1, fcells] = mesh::build_local_dual_graph(
      celltypes, cells, max_facet_to_cell_links, num_threads);

  // Extend with nonlocal edges and convert to global indices
  graph::AdjacencyList graph = compute_nonlocal_dual_graph(
      comm, facets, shape1, fcells, local_graph, num_threads);

  logger().info("Graph edges (local: {}, non-local: {})",
                local_graph.offsets().back(),
                graph.offsets().back() - local_graph.offsets().back());

  return {std::move(graph),
          LocalDualGraph{std::move(local_graph), std::move(facets), shape1}};
}
//-----------------------------------------------------------------------------
