// Copyright (C) 2010-2026 Garth N. Wells and Paul T. Kühner
//
// This file is part of DOLFINx (https://www.fenicsproject.org)
//
// SPDX-License-Identifier:    LGPL-3.0-or-later

#pragma once

#include "dolfinx/common/IndexMap.h"
#include "dolfinx/common/MPI.h"
#include "dolfinx/graph/AdjacencyList.h"
#include "dolfinx/graph/partitioners.h"
#include "dolfinx/mesh/Mesh.h"
#include "dolfinx/mesh/Topology.h"
#include "dolfinx/mesh/cell_types.h"
#include "dolfinx/mesh/utils.h"
#include "interval.h"
#include "plaza.h"
#include "utils.h"
#include <cassert>
#include <concepts>
#include <cstdint>
#include <dolfinx/common/log.h>
#include <mpi.h>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

namespace dolfinx::refinement
{

/**
 * @brief Create a cell partitioner which maintains the partition of a coarse
 * mesh.
 *
 * @note The returned function refers to `parent_mesh` and to the data
 * viewed by `parent_cell`. Both must outlive it.
 *
 * @tparam T floating point type of mesh geometry.
 * @param[in] parent_mesh mesh indicating the partition scheme to use, i.e. the
 * coarse mesh.
 * @param[in] parent_cell list of cell indices mapping cells of the new refined
 * mesh into the coarse mesh, usually output of `refinement::refine`.
 * @return The created cell partition function.
 */
template <std::floating_point T>
graph::partition_fn
create_identity_partitioner(const mesh::Mesh<T>& parent_mesh,
                            std::span<const std::int32_t> parent_cell)
{
  // TODO: optimize for non ghosted mesh?

  return [&parent_mesh, parent_cell](
             MPI_Comm comm, int /*nparts*/,
             const graph::AdjacencyList<std::int64_t>& dual_graph,
             std::optional<std::span<const std::int32_t>> /* cell_weights */,
             std::optional<std::span<const std::int32_t>> /* edge_weights */,
             bool /* ghosting */) -> graph::AdjacencyList<std::int32_t>
  {
    auto parent_cell_im
        = parent_mesh.topology()->index_map(parent_mesh.topology()->dim());
    std::int32_t parent_num_cells = parent_cell_im->size_local();
    std::span parent_cell_owners = parent_cell_im->owners();

    std::int32_t num_cells = dual_graph.num_nodes();
    std::vector<std::int32_t> destinations(num_cells);

    // Owners are ranks on the parent mesh communicator. `comm` may be
    // MPI_COMM_NULL.
    const int rank = dolfinx::MPI::rank(parent_mesh.comm());
    for (std::size_t i = 0; i < destinations.size(); i++)
    {
      bool parent_is_ghost_cell = parent_cell[i] >= parent_num_cells;
      if (parent_is_ghost_cell)
        destinations[i] = parent_cell_owners[parent_cell[i] - parent_num_cells];
      else
        destinations[i] = rank;
    }

    if (comm == MPI_COMM_NULL)
      return graph::regular_adjacency_list(std::move(destinations), 1);

    std::vector<std::int32_t> node_disp(MPI::size(comm) + 1, 0);
    std::int32_t local_size = dual_graph.num_nodes();
    MPI_Allgather(&local_size, 1, dolfinx::MPI::mpi_t<std::int32_t>,
                  node_disp.data() + 1, 1, dolfinx::MPI::mpi_t<std::int32_t>,
                  comm);
    std::partial_sum(node_disp.begin(), node_disp.end(), node_disp.begin());
    return compute_destination_ranks(comm, dual_graph, node_disp, destinations);
  };
}

/// @brief Placeholder for the creation of an identity partitioner in refine.
struct IdentityPartitionerPlaceholder
{
};

/// @brief Refine a mesh with markers.
///
/// The refined mesh can be optionally re-partitioned across processes.
/// Passing `nullptr` for `partitioner`, refined cells will be on the
/// same process as the parent cell.
///
/// Parent-child relationships can be optionally computed. They are
/// returned in the cell order of the refined mesh, owned cells followed
/// by ghost cells, with parent cells as global indices of the input
/// mesh, so they are valid for any partitioner and ghost mode. They can
/// be used to create MeshTags on the refined mesh from MeshTags on the
/// parent mesh, see transfer_cell_meshtag and transfer_facet_meshtag.
///
/// @warning If `partitioner` is not callable, the refined mesh will
/// **not** include ghost cells (cells connected by facet to an owned
/// cell) even if the parent mesh is ghosted. With the default (identity)
/// partitioner the refined mesh always includes ghost cells, regardless
/// of `ghost_mode`.
///
/// @param[in] mesh Input mesh to be refined.
/// @param[in] edges Indices of the edges that should be split in the
/// refinement. If not provided (`std::nullopt`), uniform refinement is
/// performed.
/// @param[in] partitioner (Optional) partitioner to be used to distribute the
/// refined mesh. If not provided (`std::nullopt`) the partition of the coarse
/// mesh will be maintained. If not callable, refined cells will be on the same
/// process as the parent cell.
/// @param[in] option Control the computation of parent facets, parent
/// cells.
/// @param[in] ghost_mode Ghost mode of the refined mesh, passed to
/// `partitioner` when it is a graph::partition_fn; has no effect for
/// the identity partitioner (see warning above).
/// @return New mesh, and optionally (1) the global parent cell of each
/// cell of the new mesh and (2) the local parent facet of each facet of
/// each cell of the new mesh (row-major, `-1` for a facet interior to
/// the parent cell), both in the cell order of the new mesh.
template <std::floating_point T>
std::tuple<mesh::Mesh<T>, std::optional<std::vector<std::int64_t>>,
           std::optional<std::vector<std::int8_t>>>
refine(const mesh::Mesh<T>& mesh,
       std::optional<std::span<const std::int32_t>> edges,
       std::variant<IdentityPartitionerPlaceholder, graph::partition_fn>
           partitioner = IdentityPartitionerPlaceholder(),
       Option option = Option::parent_cell,
       mesh::GhostMode ghost_mode = mesh::GhostMode::none)
{
  auto topology = mesh.topology();
  assert(topology);
  if (!mesh::is_simplex(topology->cell_type()))
    throw std::invalid_argument("Refinement only defined for simplices");

  auto [cell_adj, new_vertex_coords, xshape, parent_cell, parent_facet]
      = (topology->cell_type() == mesh::CellType::interval)
            ? interval::compute_refinement_data(mesh, edges, option)
            : plaza::compute_refinement_data(mesh, edges, option);

  if (std::holds_alternative<IdentityPartitionerPlaceholder>(partitioner))
  {
    if (!parent_cell)
    {
      throw std::invalid_argument(
          "Identity partitioner relies on parent cell computation");
    }
    assert(parent_cell);
    partitioner = create_identity_partitioner(mesh, parent_cell.value());
  }

  assert(std::holds_alternative<graph::partition_fn>(partitioner));

  mesh::Mesh<T> mesh1 = mesh::create_mesh(
      mesh.comm(), mesh.comm(), cell_adj.array(),
      mesh.geometry().cmaps().front(), mesh.comm(), new_vertex_coords, xshape,
      graph::Partitioner{.fn = std::get<graph::partition_fn>(partitioner)},
      ghost_mode, 2, 1);

  // Report the number of refined cells
  const int D = topology->dim();
  const std::int64_t n0 = topology->index_map(D)->size_global();
  const std::int64_t n1 = mesh1.topology()->index_map(D)->size_global();
  logger().info(
      "Number of cells increased from {} to {} ({}% increase).", n0, n1,
      100.0 * (static_cast<double>(n1) / static_cast<double>(n0) - 1.0));

  // Parent data is in the input order of the refined cells. Map it to
  // the cell order of mesh1, with parent cells as global indices.
  std::optional<std::span<const std::int32_t>> parent_cell_view;
  if (parent_cell)
    parent_cell_view.emplace(*parent_cell);
  std::optional<std::span<const std::int8_t>> parent_facet_view;
  if (parent_facet)
    parent_facet_view.emplace(*parent_facet);
  auto [parent_cell1, parent_facet1]
      = distribute_parent_data(*topology->index_map(D), *mesh1.topology(),
                               parent_cell_view, parent_facet_view);

  return {std::move(mesh1), std::move(parent_cell1), std::move(parent_facet1)};
}

} // namespace dolfinx::refinement
