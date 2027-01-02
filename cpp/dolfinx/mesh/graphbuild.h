// Copyright (C) 2010-2025 Garth N. Wells and Paul T. Kühner
//
// This file is part of DOLFINx (https://www.fenicsproject.org)
//
// SPDX-License-Identifier:    LGPL-3.0-or-later

#pragma once

#include <array>
#include <cstdint>
#include <dolfinx/graph/AdjacencyList.h>
#include <mpi.h>
#include <optional>
#include <span>
#include <tuple>
#include <utility>
#include <vector>

namespace dolfinx::mesh
{
enum class CellType : std::int8_t;

/// @brief Compute the local part of the dual graph (cell-cell
/// connections via facets) and facets with only one attached cell.
///
/// @param[in] celltypes List of cell types.
/// @param[in] cells Lists of cell vertices (stored as flattened lists,
/// one for each cell type).
/// @param[in] max_facet_to_cell_links Bound on the number of cells a
/// facet needs to be connected to be considered *matched*, i.e. a
/// matched facet is not connected any cells on other processes. All
/// facets connected to less than `max_facet_to_cell_links` cells are
/// considered *unmatched* and parallel communication will check for
/// further connections. Equal to `2` for non-branching manifold meshes.
/// Passing std::nullopt (no upper bound) corresponds
/// to `max_facet_to_cell_links`=∞, i.e. every facet is considered
/// unmatched.
/// @param[in] num_threads Number of threads to use. Must be greater
/// than 0.
///
/// @return
/// 1. Local dual graph
/// 2. Facets, defined by their sorted vertices, that are shared by fewer
///   than `max_facet_to_cell_links` cells on this rank. The logically
///   2D array is flattened (row-major).
/// 3. Facet data array (2) number of columns
/// 4. Attached cell (local index) to each returned facet in (2).
///
/// Each row of the returned data (2) contains `[v0, ... v_(n-1), x, ..,
/// x]`, where `v_i` is a vertex global index, `x` is a negative value
/// (all padding values will be equal). The vertex global indices are
/// sorted for each facet, and the rows are in lexicographical order.
///
/// @note The cells of each cell type are numbered locally
/// consecutively, i.e. if there are `n` cells of type `0` and `m` cells
/// of type `1`, then cells of type `0` are numbered `0..(n-1)` and
/// cells of type `1` are numbered `n..(n+m-1)` respectively, in the
/// returned dual graph.
///
/// @note Facet (2) and cell (4) data will contain multiple entries for
/// the same facet for branching meshes with `max_facet_to_cell_links>2`
/// to account for all facet cell connectivies.
std::tuple<graph::AdjacencyList<std::int32_t>, std::vector<std::int64_t>, int,
           std::vector<std::int32_t>>
build_local_dual_graph(std::span<const CellType> celltypes,
                       const std::vector<std::span<const std::int64_t>>& cells,
                       std::optional<std::int32_t> max_facet_to_cell_links,
                       int num_threads);

/// @brief Build distributed mesh dual graph (cell-cell connections via
/// facets) from minimal mesh data.
///
/// The computed dual graph is typically passed to a graph partitioner.
///
/// @note Collective function.
///
/// @param[in] comm The MPI communicator
/// @param[in] celltypes List of cell types
/// @param[in] cells Collections of cells, defined by the cell vertices
/// from which to build the dual graph, as flattened arrays for each
/// cell type in `celltypes`.
/// @param[in] max_facet_to_cell_links Bound on the number of cells a
/// facet needs to be connected to be considered *matched*, i.e. a
/// matched facet is not connected any cells on other processes. All
/// facets connected to less than `max_facet_to_cell_links` cells are
/// considered *unmatched* and parallel communication will check for
/// further connections. Defaults to `2`, which covers non-branching
/// manifold meshes. Passing std::nullopt (no upper bound) corresponds
/// to `max_facet_to_cell_links`=∞, i.e. every facet is considered
/// unmatched.
/// @param[in] num_threads Number of threads to use. Must be greater
/// than 0.
///
/// @return The dual graph.
///
/// @note `cells` and `celltypes` must have the same size.
///
/// @note The assumption in `build_local_dual_graph` on how unmatched
/// facets are identified will not allow for T-joints (or any other
/// higher branching) across process boundaries to be picked up by the
/// dual graph. If the joints do not live on the process boundary this
/// is not a problem.
graph::AdjacencyList<std::int64_t>
build_dual_graph(MPI_Comm comm, std::span<const CellType> celltypes,
                 const std::vector<std::span<const std::int64_t>>& cells,
                 std::optional<std::int32_t> max_facet_to_cell_links,
                 int num_threads = 1);

namespace impl
{
/// @brief Count consecutive cells that are far apart in the mesh, using
/// a sample of the cells.
///
/// Cells are far apart if their lowest vertex indices differ by more
/// than a fixed number. Cells are badly ordered if at least a quarter of
/// the sampled pairs are far apart, see is_badly_ordered().
///
/// @param[in] cells Cell vertices, row-major.
/// @param[in] num_vertices_per_cell Number of vertices per cell.
/// @return Number of sampled pairs of consecutive cells that are far
/// apart, and the number of sampled pairs.
std::array<std::int64_t, 2>
count_distant_cells(std::span<const std::int64_t> cells,
                    int num_vertices_per_cell);

/// @brief Check if cells are badly ordered.
/// @param[in] count Result of count_distant_cells(), which can be summed
/// over cell types and over ranks.
/// @return `true` if the cells are badly ordered.
constexpr bool is_badly_ordered(std::array<std::int64_t, 2> count)
{
  return count[1] > 0 and 4 * count[0] >= count[1];
}

/// @brief Compute an order of cells that improves memory locality, if
/// the given order is poor.
///
/// Mesh generators can number cells such that consecutive cells are far
/// apart in the mesh. Work on facets, which are ordered by vertex, then
/// has cache misses for nearly every facet. This function returns the
/// cells ordered by their lowest vertex index, which is a cheap (linear)
/// sort and requires no geometry.
///
/// @param[in] cells Cell vertices, row-major.
/// @param[in] num_vertices_per_cell Number of vertices per cell.
/// @param[in] num_threads Number of threads to use. Must be >= 1.
/// @return Cell indices ordered by lowest vertex. Empty if consecutive
/// cells already have nearby vertices and there is no need to sort.
std::vector<std::int32_t> vertex_order(std::span<const std::int64_t> cells,
                                       int num_vertices_per_cell,
                                       int num_threads);

/// Local graph and unmatched facets, as in build_local_dual_graph().
struct LocalDualGraph
{
  /// Cell adjacency in local numbering.
  graph::AdjacencyList<std::int32_t> graph;

  /// Sorted vertex indices for each unmatched facet, flattened row-major.
  std::vector<std::int64_t> facets;

  /// Number of columns in the unmatched facet data.
  int facet_width;
};

/// @brief Build the distributed dual graph and retain its local part.
/// @param[in] comm MPI communicator.
/// @param[in] celltypes Cell types, in the order of `cells`.
/// @param[in] cells Flattened cell-to-vertex arrays.
/// @param[in] max_facet_to_cell_links Facet matching bound.
/// @param[in] num_threads Maximum number of threads.
/// @return Distributed graph and its local graph and unmatched facets.
std::pair<graph::AdjacencyList<std::int64_t>, LocalDualGraph>
build_dual_graph_with_local(
    MPI_Comm comm, std::span<const CellType> celltypes,
    const std::vector<std::span<const std::int64_t>>& cells,
    std::optional<std::int32_t> max_facet_to_cell_links, int num_threads);
} // namespace impl

} // namespace dolfinx::mesh
