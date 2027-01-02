// Copyright (C) 2010-2026 Garth N. Wells and Paul T. Kühner
//
// This file is part of DOLFINx (https://www.fenicsproject.org)
//
// SPDX-License-Identifier:    LGPL-3.0-or-later

#include "graphbuild.h"
#include "cell_types.h"
#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <dolfinx/common/MPI.h>
#include <dolfinx/common/Timer.h>
#include <dolfinx/common/local_range.h>
#include <dolfinx/common/log.h>
#include <dolfinx/common/sort.h>
#include <dolfinx/common/threading.h>
#include <dolfinx/graph/AdjacencyList.h>
#include <iterator>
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
/// @brief Merge edges to cells matched by a post office into the local
/// dual graph.
///
/// @param[in] local_dual_graph Dual graph of the cells on this rank,
/// with local cell indices.
/// @param[in] cells Local cell attached to each facet sent to a post
/// office. A cell can appear more than once.
/// @param[in] nonlocal_offsets Offsets into `nonlocal_edges` of the
/// edges for each facet. Size is `cells.size() + 1`.
/// @param[in] nonlocal_edges Global indices of the matched cells.
/// @param[in] cell_offset Global index of local cell 0.
/// @param[in] num_threads Number of threads to use.
/// @return Dual graph with global cell indices. The links of each node
/// are sorted and unique.
graph::AdjacencyList<std::int64_t>
merge_dual_graph(const graph::AdjacencyList<std::int32_t>& local_dual_graph,
                 std::span<const std::int32_t> cells,
                 std::span<const std::int32_t> nonlocal_offsets,
                 std::span<const std::int64_t> nonlocal_edges,
                 std::int64_t cell_offset, int num_threads)
{
  common::Timer timer("Compute non-local part of mesh dual graph: build graph");

  // Atomic updates are needed only if the loops over facets are split, as
  // facets on different threads can share a cell
  const bool atomic = common::num_sub_ranges(cells.size(), num_threads) > 1;

  // Count edges per node: local, then non-local
  const std::int32_t num_nodes = local_dual_graph.num_nodes();
  std::vector<std::int32_t> offsets(num_nodes + 1);
  std::adjacent_difference(local_dual_graph.offsets().begin(),
                           local_dual_graph.offsets().end(), offsets.begin());
  common::for_each_range(cells.size(), num_threads,
                         [cells, nonlocal_offsets, atomic,
                          &offsets](std::size_t f0, std::size_t f1)
                         {
                           for (std::size_t f = f0; f < f1; ++f)
                           {
                             const std::int32_t count = nonlocal_offsets[f + 1]
                                                        - nonlocal_offsets[f];
                             if (count > 0)
                             {
                               common::fetch_add(offsets[cells[f] + 1], count,
                                                 atomic);
                             }
                           }
                         });
  std::partial_sum(offsets.begin(), offsets.end(), offsets.begin());

  // Fill: local edges, then non-local edges in arbitrary order (each
  // node is sorted below). `pos` is the next free position of each node.
  std::vector<std::int64_t> edges(offsets.back());
  std::vector<std::int32_t> pos(num_nodes);
  common::for_each_range(
      num_nodes, num_threads,
      [&local_dual_graph, &offsets, &pos, &edges, cell_offset](std::int32_t n0,
                                                               std::int32_t n1)
      {
        for (std::int32_t n = n0; n < n1; ++n)
        {
          std::span<const std::int32_t> e = local_dual_graph.links(n);
          std::ranges::transform(e, edges.data() + offsets[n],
                                 [cell_offset](std::int32_t x)
                                 { return x + cell_offset; });
          pos[n] = offsets[n] + e.size();
        }
      });
  common::for_each_range(
      cells.size(), num_threads,
      [cells, nonlocal_offsets, nonlocal_edges, &pos, atomic,
       &edges](std::size_t f0, std::size_t f1)
      {
        for (std::size_t f = f0; f < f1; ++f)
        {
          const std::int32_t count
              = nonlocal_offsets[f + 1] - nonlocal_offsets[f];
          if (count > 0)
          {
            std::ranges::copy(
                nonlocal_edges.subspan(nonlocal_offsets[f], count),
                edges.data() + common::fetch_add(pos[cells[f]], count, atomic));
          }
        }
      });

  // Local connections are possibly introduced again by remote -> sort
  // and remove duplicates
  std::vector<std::int32_t> unique_offsets(num_nodes + 1, 0);
  common::for_each_range(
      num_nodes, num_threads,
      [&offsets, &edges, &unique_offsets](std::int32_t n0, std::int32_t n1)
      {
        for (std::int32_t n = n0; n < n1; ++n)
        {
          std::span<std::int64_t> links(edges.data() + offsets[n],
                                        offsets[n + 1] - offsets[n]);
          std::ranges::sort(links);
          unique_offsets[n + 1]
              = links.size() - std::ranges::unique(links).size();
        }
      });
  std::partial_sum(unique_offsets.begin(), unique_offsets.end(),
                   unique_offsets.begin());

  // No duplicates, so there are no gaps to close
  if (unique_offsets.back() == offsets.back())
    return graph::AdjacencyList(std::move(edges), std::move(offsets));

  // Copy the unique links of each node
  std::vector<std::int64_t> unique_edges(unique_offsets.back());
  common::for_each_range(num_nodes, num_threads,
                         [&offsets, &edges, &unique_offsets,
                          &unique_edges](std::int32_t n0, std::int32_t n1)
                         {
                           for (std::int32_t n = n0; n < n1; ++n)
                           {
                             std::copy_n(
                                 edges.data() + offsets[n],
                                 unique_offsets[n + 1] - unique_offsets[n],
                                 unique_edges.data() + unique_offsets[n]);
                           }
                         });

  return graph::AdjacencyList(std::move(unique_edges),
                              std::move(unique_offsets));
}
//-----------------------------------------------------------------------------
/// @brief Add edges to cells on other processes to the local dual graph.
///
/// @note Scalable version.
///
/// @param[in] comm MPI communicator
/// @param[in] facets Unmatched facets on this rank, as returned by
/// mesh::build_local_dual_graph, i.e. candidates for possibly residing
/// on other processes. A facet has one row for each attached cell. The
/// row data has the form `[v0, ..., v_{n-1}, -1, -1]`, where `v_i` are
/// the sorted vertex global indices of the facet and `-1` is a padding
/// value for the mixed topology case where facets can have differing
/// number of vertices. Rows must be ordered by first vertex.
/// @param[in] local_max_vertices_per_facet Number of columns for `facets`.
/// @param[in] cells Attached cell (local index) for each facet in
/// `facets`.
/// @param[in] local_dual_graph The dual graph for cells on this MPI rank
/// @param[in] num_threads Number of threads to use for local work.
///
/// @return Global dual graph, including ghost edges (edges to
/// off-process cells)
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

  // Facets are ordered by first vertex, so they are also ordered by
  // post office
  const std::int32_t num_facets = cells.size();
  auto first_vertex = [facets, local_max_vertices_per_facet](std::size_t f)
  { return facets[f * local_max_vertices_per_facet]; };
  assert(std::ranges::is_sorted(std::views::iota(0, num_facets), {},
                                first_vertex));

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
    // Compute local quantities
    vertex_range = {0, 0};
    if (num_facets > 0)
      vertex_range = {first_vertex(0), first_vertex(num_facets - 1)};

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
  // 64-bit, as the buffer sizes (facets * columns) can exceed 2^31
  const std::size_t buffer_shape1 = max_vertices_per_facet + 1;

  // Build list of dest ranks (post offices), and the number and
  // displacement of the facets to send to each
  auto facet_dest = [first_vertex, vertex_range, comm_size](std::size_t f)
  {
    return dolfinx::MPI::index_owner(comm_size,
                                     first_vertex(f) - vertex_range[0],
                                     vertex_range[1] - vertex_range[0]);
  };
  std::vector<int> dest;
  std::vector<std::int32_t> num_items_per_dest;
  std::vector<std::int32_t> send_disp{0};
  while (send_disp.back() < num_facets)
  {
    dest.push_back(facet_dest(send_disp.back()));
    auto remaining = std::views::iota(send_disp.back(), num_facets);
    num_items_per_dest.push_back(std::ranges::distance(
        remaining.begin(),
        std::ranges::upper_bound(remaining, dest.back(), {}, facet_dest)));
    send_disp.push_back(send_disp.back() + num_items_per_dest.back());
  }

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

  // Wait for the MPI_Iexscan to complete (before using cell_offset)
  MPI_Wait(&request_cell_offset, MPI_STATUS_IGNORE);

  // Pack send buffer: each row is the facet vertices, padded with -1,
  // and the attached cell's global index
  common::Timer timer_pack(
      "Compute non-local part of mesh dual graph: pack facets");
  std::unique_ptr<std::int64_t[]> send_buffer
      = std::make_unique_for_overwrite<std::int64_t[]>(buffer_shape1
                                                       * num_facets);
  common::for_each_range(
      num_facets, num_threads,
      [facets, local_max_vertices_per_facet, buffer_shape1, cells, cell_offset,
       &send_buffer](std::size_t f0, std::size_t f1)
      {
        for (std::size_t f = f0; f < f1; ++f)
        {
          std::span<const std::int64_t> fdata = facets.subspan(
              f * local_max_vertices_per_facet, local_max_vertices_per_facet);
          std::span<std::int64_t> row(send_buffer.get() + buffer_shape1 * f,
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
  const dolfinx::MPI::Datatype<std::int64_t> row_type(buffer_shape1);
  std::unique_ptr<std::int64_t[]> recv_buffer
      = std::make_unique_for_overwrite<std::int64_t[]>(buffer_shape1
                                                       * recv_disp.back());
  MPI_Neighbor_alltoallv(send_buffer.get(), num_items_per_dest.data(),
                         send_disp.data(), row_type.type(), recv_buffer.get(),
                         num_items_recv.data(), recv_disp.data(),
                         row_type.type(), comm_po_post);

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
    const std::size_t num_recv_facets = recv_disp.back();
    std::unique_ptr<std::int64_t[]> key_storage
        = std::make_unique_for_overwrite<std::int64_t[]>(
            num_recv_facets * max_vertices_per_facet);
    std::vector<std::span<const std::int64_t>> keys;
    for (std::int32_t k = 0; k < max_vertices_per_facet; ++k)
    {
      keys.emplace_back(key_storage.get() + k * num_recv_facets,
                        num_recv_facets);
    }
    common::for_each_range(
        num_recv_facets, num_threads,
        [&recv_buffer, &key_storage, num_recv_facets, max_vertices_per_facet,
         buffer_shape1](std::size_t f0, std::size_t f1)
        {
          for (std::size_t f = f0; f < f1; ++f)
          {
            for (std::int32_t k = 0; k < max_vertices_per_facet; ++k)
            {
              key_storage[k * num_recv_facets + f]
                  = recv_buffer[f * buffer_shape1 + k];
            }
          }
        });
    const std::vector<std::int32_t> sort_order
        = dolfinx::sort_by_perm(keys, num_threads);
    timer0.stop();
    timer0.flush();
    common::Timer timer_match(
        "Compute non-local part of mesh dual graph: match received facets");

    // Equal facets are consecutive in `sort_order`. Apply f(first, last)
    // to the positions of each run of equal facets. Runs are disjoint,
    // so calls for different runs write disjoint entries.
    auto for_each_facet_run = [&sort_order, &keys, num_threads](const auto& f)
    {
      common::for_each_range(
          sort_order.size(), num_threads,
          [&sort_order, &keys, &f](std::size_t p0, std::size_t p1)
          {
            dolfinx::for_each_run(
                sort_order, p0, p1, [&keys](std::int32_t a, std::int32_t b)
                { return dolfinx::rows_equal(keys, a, b); }, f);
          });
    };

    // Each facet of a run is matched with every other facet of the run,
    // i.e. its cell gets a dual edge to each other cell of the run, in
    // run order
    for_each_facet_run(
        [&sort_order, &dedge_send_count](std::size_t first, std::size_t last)
        {
          for (std::size_t p = first; p < last; ++p)
            dedge_send_count[sort_order[p]] = last - first - 1;
        });

    std::partial_sum(dedge_send_count.begin(), dedge_send_count.end(),
                     std::next(dedge_send_displs.begin()));
    dedge_send_data.resize(dedge_send_displs.back());

    for_each_facet_run(
        [&sort_order, &dedge_send_displs, &dedge_send_data, &recv_buffer,
         buffer_shape1](std::size_t first, std::size_t last)
        {
          for (std::size_t a = first; a < last; ++a)
          {
            std::int32_t pos = dedge_send_displs[sort_order[a]];
            for (std::size_t b = first; b < last; ++b)
            {
              // Attached cell is the last entry of a row
              const std::size_t row = sort_order[b];
              if (b != a)
              {
                dedge_send_data[pos++]
                    = recv_buffer[(row + 1) * buffer_shape1 - 1];
              }
            }
          }
        });
  }

  recv_buffer.reset();

  // Create neighbourhood communicator for sending data from post
  // offices
  MPI_Comm comm_po_receive;
  MPI_Dist_graph_create_adjacent(comm, dest.size(), dest.data(), MPI_UNWEIGHTED,
                                 src.size(), src.data(), MPI_UNWEIGHTED,
                                 MPI_INFO_NULL, false, &comm_po_receive);

  // Send PO->recipient: matched cell counts (non-blocking)
  std::vector<int> dedge_recv_count(num_facets);
  MPI_Request dedge_recv_count_request;
  MPI_Ineighbor_alltoallv(dedge_send_count.data(), num_items_recv.data(),
                          recv_disp.data(), MPI_INT, dedge_recv_count.data(),
                          num_items_per_dest.data(), send_disp.data(), MPI_INT,
                          comm_po_receive, &dedge_recv_count_request);

  // Per-neighbour counts and displacements of the dual edges, from the
  // edge offsets of each facet and the first facet of each neighbour.
  // Note: pp in variable names is short for per-process.
  auto edges_per_process = [](std::span<const std::int32_t> edge_offsets,
                              std::span<const std::int32_t> facet_disp)
      -> std::pair<std::vector<int>, std::vector<std::int32_t>>
  {
    std::vector<std::int32_t> displs(facet_disp.size());
    std::ranges::transform(facet_disp, displs.begin(),
                           [edge_offsets](std::int32_t f)
                           { return edge_offsets[f]; });
    std::vector<int> count(displs.size() - 1);
    std::adjacent_difference(std::next(displs.begin()), displs.end(),
                             count.begin());
    return {std::move(count), std::move(displs)};
  };

  auto [dedge_send_count_pp, dedge_send_displs_pp]
      = edges_per_process(dedge_send_displs, recv_disp);

  // Compute matched facet receive counts and displacements
  MPI_Wait(&dedge_recv_count_request, MPI_STATUS_IGNORE);
  std::vector<std::int32_t> dedge_recv_displs(dedge_recv_count.size() + 1, 0);
  std::partial_sum(dedge_recv_count.begin(), dedge_recv_count.end(),
                   std::next(dedge_recv_displs.begin()));
  auto [dedge_recv_count_pp, dedge_recv_displs_pp]
      = edges_per_process(dedge_recv_displs, send_disp);

  // Exchange flattened list of matched facets
  std::vector<std::int64_t> recv_dual_edges(dedge_recv_displs_pp.back());
  MPI_Neighbor_alltoallv(dedge_send_data.data(), dedge_send_count_pp.data(),
                         dedge_send_displs_pp.data(),
                         dolfinx::MPI::mpi_t<std::int64_t>,
                         recv_dual_edges.data(), dedge_recv_count_pp.data(),
                         dedge_recv_displs_pp.data(),
                         dolfinx::MPI::mpi_t<std::int64_t>, comm_po_receive);

  MPI_Comm_free(&comm_po_receive);

  return merge_dual_graph(local_dual_graph, cells, dedge_recv_displs,
                          recv_dual_edges, cell_offset, num_threads);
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
/// @param[in] perm Rows of `facets` and `facet_cells`, sorted by vertex
/// key.
/// @param[in] p0 First position in `perm` to match.
/// @param[in] p1 One past the last position in `perm` to match.
/// @param[in] facets Facet vertices, column-major.
/// @param[in] facet_cells Attached cell index for each facet instance.
/// @param[in] max_facet_to_cell_links Number of attached cells at
/// which a facet counts as matched, as for ::build_local_dual_graph.
/// @param[in] cell_range_starts First cell of each cell sub-range
/// (common::for_each_range) after the first, to group the edges by.
/// @return Tuple of (vertices of each unmatched facet, flattened; cell
/// attached to each unmatched facet; dual graph edges, one direction
/// only, for each cell sub-range the edges with a cell in it).
std::tuple<std::vector<std::int64_t>, std::vector<std::int32_t>,
           std::vector<std::vector<std::array<std::int32_t, 2>>>>
match_facets(std::span<const std::int32_t> perm, std::size_t p0, std::size_t p1,
             std::span<const std::span<std::int64_t>> facets,
             std::span<const std::int32_t> facet_cells,
             std::optional<std::int32_t> max_facet_to_cell_links,
             std::span<const std::int32_t> cell_range_starts)
{
  // Cell sub-range of a cell
  auto cell_range = [cell_range_starts](std::int32_t c) -> int
  {
    return std::ranges::distance(
        cell_range_starts.begin(),
        std::ranges::upper_bound(cell_range_starts, c));
  };

  std::vector<std::int64_t> unmatched_facets;
  std::vector<std::int32_t> local_cells;
  std::vector<std::vector<std::array<std::int32_t, 2>>> edges(
      cell_range_starts.size() + 1);
  for (std::vector<std::array<std::int32_t, 2>>& e : edges)
    e.reserve((p1 - p0) / (2 * edges.size())); // One per two facets

  std::vector<std::int32_t> attached; // Cells attached to a facet
  dolfinx::for_each_run(
      perm, p0, p1, [facets](std::int32_t a, std::int32_t b)
      { return dolfinx::rows_equal(facets, a, b); },
      [perm, facets, facet_cells, max_facet_to_cell_links, &cell_range,
       &unmatched_facets, &local_cells, &edges,
       &attached](std::size_t first, std::size_t last)
      {
        // All facets in [first, last) are the same facet
        const std::size_t cell_count = last - first;
        const bool unmatched = !max_facet_to_cell_links
                               or cell_count < static_cast<std::size_t>(
                                      *max_facet_to_cell_links);

        // Sort the attached cells, so that the result does not depend on
        // the order in which the facets were built. The order of the two
        // cells of a matched facet has no effect.
        attached.clear();
        for (std::size_t i = first; i < last; ++i)
          attached.push_back(facet_cells[perm[i]]);
        if (cell_count > 2 or (unmatched and cell_count == 2))
          std::ranges::sort(attached);

        if (unmatched)
        {
          // Store unmatched facets and the attached cell
          for (std::int32_t cell : attached)
          {
            for (std::span<const std::int64_t> col : facets)
              unmatched_facets.push_back(col[perm[first]]);
            local_cells.push_back(cell);
          }
        }

        // Add dual graph edges (one direction only, the other is added
        // later). All pairs of attached cells are added, to the cell
        // sub-ranges of both cells.
        for (std::size_t a = 0; a < cell_count; ++a)
        {
          std::int32_t cell_a = attached[a];
          int ra = cell_range(cell_a);
          for (std::size_t b = a + 1; b < cell_count; ++b)
          {
            std::int32_t cell_b = attached[b];
            int rb = cell_range(cell_b);
            edges[ra].push_back({cell_a, cell_b});
            if (rb != ra)
              edges[rb].push_back({cell_a, cell_b});
          }
        }
      });

  return {std::move(unmatched_facets), std::move(local_cells),
          std::move(edges)};
}
//-----------------------------------------------------------------------------

/// Lowest vertex index of cell `c`
std::int64_t lowest_vertex(std::span<const std::int64_t> cells,
                           int num_vertices_per_cell, std::size_t c)
{
  return std::ranges::min(
      cells.subspan(c * num_vertices_per_cell, num_vertices_per_cell));
}
//-----------------------------------------------------------------------------
} // namespace
//-----------------------------------------------------------------------------
std::array<std::int64_t, 2>
mesh::impl::count_distant_cells(std::span<const std::int64_t> cells,
                                int num_vertices_per_cell)
{
  // Data for vertices closer than `max_gap` fits in cache
  constexpr std::int64_t max_gap = 4096;
  const std::size_t num_cells = cells.size() / num_vertices_per_cell;
  const std::size_t stride = (num_cells / 10000) | 1;
  std::array<std::int64_t, 2> count = {0, 0};
  for (std::size_t c = 1; c < num_cells; c += stride)
  {
    count[0] += std::abs(lowest_vertex(cells, num_vertices_per_cell, c)
                         - lowest_vertex(cells, num_vertices_per_cell, c - 1))
                > max_gap;
    ++count[1];
  }
  return count;
}
//-----------------------------------------------------------------------------
std::vector<std::int32_t>
mesh::impl::vertex_order(std::span<const std::int64_t> cells,
                         int num_vertices_per_cell, int num_threads)
{
  common::Timer timer("Compute cell order by lowest vertex");

  if (!is_badly_ordered(count_distant_cells(cells, num_vertices_per_cell)))
    return {};

  const std::size_t num_cells = cells.size() / num_vertices_per_cell;
  auto vmin = std::make_unique_for_overwrite<std::int64_t[]>(num_cells);
  common::for_each_range(
      num_cells, num_threads,
      [cells, num_vertices_per_cell, &vmin](std::size_t c0, std::size_t c1)
      {
        for (std::size_t c = c0; c < c1; ++c)
          vmin[c] = lowest_vertex(cells, num_vertices_per_cell, c);
      });

  return dolfinx::sort_by_perm(
      std::array{std::span<const std::int64_t>(vmin.get(), num_cells)},
      num_threads);
}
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
           std::span<const std::int32_t> order, std::size_t c0, std::size_t c1,
           std::span<const std::span<std::int64_t>> facets,
           std::span<std::int32_t> facet_cells)
  {
    constexpr std::int32_t padding_value = -1;
    std::vector<std::int64_t> row(num_vertices_per_facet_max);
    for (std::size_t i = c0; i < c1; ++i)
    {
      const std::size_t c = order.empty() ? i : order[i];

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
        std::size_t idx = facet_offset + i * cell_facets.num_nodes() + f;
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

    // Visit cells in an order that places facets with nearby vertices
    // close in memory. `facet_cells` holds the original cell indices, so
    // the order has no effect on the computed graph.
    const std::vector<std::int32_t> order
        = impl::vertex_order(_cells, num_cell_vertices, num_threads);
    common::for_each_range(
        num_cells_j, num_threads,
        [&build_facets_fn, max_vertices_per_facet, num_cell_vertices, j,
         &cell_offsets, facet_offset, &cell_facets, _cells, &order, &facets,
         facet_cells](std::size_t c0, std::size_t c1)
        {
          build_facets_fn(max_vertices_per_facet, num_cell_vertices,
                          cell_offsets[j], facet_offset, cell_facets, _cells,
                          order, c0, c1, facets, facet_cells);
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
  // Edges are grouped by the cell sub-ranges of step 5.
  const std::int32_t num_cells = cell_offsets.back();
  const int num_cell_ranges = common::num_sub_ranges(num_cells, num_threads);
  std::vector<std::int32_t> cell_range_starts(num_cell_ranges - 1);
  for (int r = 1; r < num_cell_ranges; ++r)
    cell_range_starts[r - 1]
        = common::local_range(r, num_cells, num_cell_ranges)[0];
  const int num_facet_ranges = common::num_sub_ranges(perm.size(), num_threads);
  std::vector<std::vector<std::int64_t>> unmatched_facets_t(num_facet_ranges);
  std::vector<std::vector<std::int32_t>> local_cells_t(num_facet_ranges);
  std::vector<std::vector<std::vector<std::array<std::int32_t, 2>>>> edges_t(
      num_facet_ranges);
  common::for_each_range(
      perm.size(), num_threads,
      [&perm, &facets, facet_cells, max_facet_to_cell_links, &cell_range_starts,
       &unmatched_facets_t, &local_cells_t,
       &edges_t](int i, std::size_t p0, std::size_t p1)
      {
        std::tie(unmatched_facets_t[i], local_cells_t[i], edges_t[i])
            = match_facets(perm, p0, p1, facets, facet_cells,
                           max_facet_to_cell_links, cell_range_starts);
      });

  facets_storage.reset();
  cell_storage.reset();
  perm = std::vector<std::int32_t>();

  // Concatenate the unmatched facets. Edges are consumed per range
  // below, not joined.
  std::vector<std::int64_t> unmatched_facets
      = common::concatenate(std::move(unmatched_facets_t), num_threads);
  std::vector<std::int32_t> local_cells
      = common::concatenate(std::move(local_cells_t), num_threads);

  timer4.stop();
  timer4.flush();

  // 5) Build adjacency list data. Prepare data structure and assemble
  //    into. Important: we have only computed one direction of the dual
  //    edges, we add both forward and backward to the final data
  //    structure.

  common::Timer timer5("Compute local part of mesh dual graph: 5");

  // Each cell sub-range reads its edges in facet sub-range order, so
  // each row keeps the order of a serial pass.
  auto for_each_edge = [&edges_t](int r, auto&& f)
  {
    for (const std::vector<std::vector<std::array<std::int32_t, 2>>>& edges_k :
         edges_t)
    {
      for (auto [a, b] : edges_k[r])
        f(a, b);
    }
  };

  std::vector<std::int32_t> offsets(num_cells + 1, 0);
  common::for_each_range(
      num_cells, num_cell_ranges,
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
      num_cells, num_cell_ranges,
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
