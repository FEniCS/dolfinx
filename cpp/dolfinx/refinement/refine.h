// Copyright (C) 2010-2026 Garth N. Wells and Paul T. Kühner
//
// This file is part of DOLFINx (https://www.fenicsproject.org)
//
// SPDX-License-Identifier:    LGPL-3.0-or-later

#pragma once

#include "dolfinx/common/IndexMap.h"
#include "dolfinx/common/MPI.h"
#include "dolfinx/graph/AdjacencyList.h"
#include "dolfinx/graph/partition.h"
#include "dolfinx/graph/partitioners.h"
#include "dolfinx/mesh/Mesh.h"
#include "dolfinx/mesh/Topology.h"
#include "dolfinx/mesh/cell_types.h"
#include "dolfinx/mesh/types.h"
#include "dolfinx/mesh/utils.h"
#include "interval.h"
#include "option.h"
#include "plaza.h"
#include <algorithm>
#include <cassert>
#include <concepts>
#include <cstdint>
#include <dolfinx/common/log.h>
#include <iterator>
#include <memory>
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

/// @brief Create a cell partitioner that maintains the partition of a
/// parent (coarse) mesh.
///
/// Each cell is sent to the rank that owns its parent cell, and to the
/// ranks that require it as a ghost. Ghosts are always computed; the
/// `ghosting` argument of the returned function has no effect.
///
/// Destinations are ranks in the communicator of `parent_mesh`, so the
/// new mesh must be created on a communicator with the same rank order.
/// The returned function is collective on the communicator it is called
/// with. For MPI_COMM_NULL or a single rank it returns the owner ranks only.
///
/// @note The returned function may outlive `parent_mesh` and
/// `parent_cell`.
///
/// @tparam T Floating point type of mesh geometry.
/// @param[in] parent_mesh Mesh indicating the partition to maintain,
/// i.e. the coarse mesh.
/// @param[in] parent_cell Local index (owned or ghost) of the cell in
/// `parent_mesh` that is the parent of each cell to be partitioned, e.g.
/// from plaza::compute_refinement_data or
/// interval::compute_refinement_data. Must have one entry per node of
/// the graph passed to the returned function, in the same order.
/// @return The created cell partition function.
template <std::floating_point T>
graph::partition_fn
create_identity_partitioner(const mesh::Mesh<T>& parent_mesh,
                            std::span<const std::int32_t> parent_cell)
{
  auto topology = parent_mesh.topology();
  assert(topology);
  std::shared_ptr<const common::IndexMap> cell_map
      = topology->index_map(topology->dim());
  assert(cell_map);

  const std::int32_t num_owned = cell_map->size_local();

#ifndef NDEBUG
  const std::int32_t num_local = num_owned + cell_map->num_ghosts();
  if (std::ranges::any_of(parent_cell, [&num_local](std::int32_t c)
                          { return c < 0 or c >= num_local; }))
  {
    throw std::out_of_range("Parent cell index out of range.");
  }
#endif

  // Destination of each cell is the owner of its parent
  const int rank = dolfinx::MPI::rank(cell_map->comm());
  const std::span<const int> owners = cell_map->owners();
  std::vector<int> destinations(parent_cell.size());
  std::ranges::transform(
      parent_cell, destinations.begin(),
      [&rank, &num_owned, &owners](std::int32_t c)
      { return c < num_owned ? rank : owners[c - num_owned]; });

  return [destinations = std::move(destinations)](
             MPI_Comm comm, int /*nparts*/,
             const graph::AdjacencyList<std::int64_t>& dual_graph,
             std::optional<std::span<const std::int32_t>> /* cell_weights */,
             std::optional<std::span<const std::int32_t>> /* edge_weights */,
             bool /* ghosting */) -> graph::AdjacencyList<std::int32_t>
  {
    const std::int64_t num_cells = dual_graph.num_nodes();
    if (num_cells != std::ssize(destinations))
    {
      throw std::invalid_argument(
          "Number of cells to partition does not match number of parent "
          "cells.");
    }

    if (comm == MPI_COMM_NULL or dolfinx::MPI::size(comm) == 1)
      return graph::regular_adjacency_list(destinations, 1);

    // Global offsets, which can exceed the 32-bit range
    std::vector<std::int64_t> node_disp(dolfinx::MPI::size(comm) + 1, 0);
    MPI_Allgather(&num_cells, 1, dolfinx::MPI::mpi_t<std::int64_t>,
                  node_disp.data() + 1, 1, dolfinx::MPI::mpi_t<std::int64_t>,
                  comm);
    std::partial_sum(node_disp.begin(), node_disp.end(), node_disp.begin());
    return graph::compute_destination_ranks(comm, dual_graph, node_disp,
                                            destinations);
  };
}

/// @brief Placeholder for the creation of an identity partitioner in refine.
struct IdentityPartitionerPlaceholder
{
};

/// @brief Refine a mesh with markers.
///
/// The refined mesh can be optionally re-partitioned across processes.
/// With the default `partitioner`, refined cells will be on the same
/// process as the parent cell and the refined mesh always includes
/// ghost cells.
///
/// Parent-child relationships can be optionally computed. Parent-child
/// relationships can be used to create MeshTags on the refined mesh
/// from MeshTags on the parent mesh.
///
/// @warning If `partitioner` is a null graph::partition_fn, refined cells
/// stay on the same process as their parent cell and the refined mesh
/// has no ghost cells, even if the parent mesh is ghosted.
///
/// @param[in] mesh Input mesh to be refined.
/// @param[in] edges Indices of the edges that should be split in the
/// refinement. If not provided (`std::nullopt`), uniform refinement is
/// performed.
/// @param[in] partitioner Partitioner used to distribute the refined
/// mesh. If not provided, create_identity_partitioner is used, which
/// requires `option` to include the computation of parent cells.
/// @param[in] option Control the computation of parent facets, parent
/// cells.
/// @param[in] ghost_mode Ghost mode of the refined mesh, passed to
/// `partitioner` when it is a graph::partition_fn. Has no effect for
/// the default partitioner.
/// @param[in] num_threads Number of threads to use for the refinement
/// and for creating the refined mesh. Interval meshes are refined using
/// one thread. Must be >= 1.
/// @return New mesh, and optional parent cell indices and parent facet
/// indices. The parent data is in the order of the refined cells before
/// distribution, not the order of the cells in the new mesh. The two
/// are related by mesh::Topology::original_cell_index.
template <std::floating_point T>
std::tuple<mesh::Mesh<T>, std::optional<std::vector<std::int32_t>>,
           std::optional<std::vector<std::int8_t>>>
refine(const mesh::Mesh<T>& mesh,
       std::optional<std::span<const std::int32_t>> edges,
       std::variant<IdentityPartitionerPlaceholder, graph::partition_fn>
           partitioner = IdentityPartitionerPlaceholder(),
       Option option = Option::parent_cell,
       mesh::GhostMode ghost_mode = mesh::GhostMode::none, int num_threads = 1)
{
  if (num_threads < 1)
    throw std::invalid_argument("num_threads must be >= 1.");

  auto topology = mesh.topology();
  assert(topology);
  if (!mesh::is_simplex(topology->cell_type()))
    throw std::invalid_argument("Refinement only defined for simplices");

  auto [cell_adj, new_vertex_coords, xshape, parent_cell, parent_facet]
      = (topology->cell_type() == mesh::CellType::interval)
            ? interval::compute_refinement_data(mesh, edges, option)
            : plaza::compute_refinement_data(mesh, edges, option, num_threads);

  if (std::holds_alternative<IdentityPartitionerPlaceholder>(partitioner))
  {
    if (!parent_cell)
    {
      throw std::invalid_argument(
          "Identity partitioner relies on parent cell computation");
    }
    partitioner = create_identity_partitioner(mesh, parent_cell.value());
  }

  assert(std::holds_alternative<graph::partition_fn>(partitioner));

  mesh::Mesh<T> mesh1 = mesh::create_mesh(
      mesh.comm(), mesh.comm(), cell_adj.array(),
      mesh.geometry().cmaps().front(), mesh.comm(), new_vertex_coords, xshape,
      graph::Partitioner{
          .fn = std::move(std::get<graph::partition_fn>(partitioner))},
      ghost_mode, 2, num_threads);

  // Report the number of refined cells
  const int D = topology->dim();
  const std::int64_t n0 = topology->index_map(D)->size_global();
  const std::int64_t n1 = mesh1.topology()->index_map(D)->size_global();
  logger().info(
      "Number of cells increased from {} to {} ({}% increase).", n0, n1,
      100.0 * (static_cast<double>(n1) / static_cast<double>(n0) - 1.0));

  return {std::move(mesh1), std::move(parent_cell), std::move(parent_facet)};
}

} // namespace dolfinx::refinement
