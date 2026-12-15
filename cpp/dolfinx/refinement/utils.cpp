// Copyright (C) 2013-2022 Chris Richardson
// Copyright (C) 2026 Garth N. Wells
//
// This file is part of DOLFINx (https://www.fenicsproject.org)
//
// SPDX-License-Identifier:    LGPL-3.0-or-later

#include "utils.h"
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <dolfinx/common/IndexMap.h>
#include <dolfinx/common/MPI.h>
#include <dolfinx/common/sort.h>
#include <dolfinx/mesh/Geometry.h>
#include <dolfinx/mesh/Mesh.h>
#include <dolfinx/mesh/MeshTags.h>
#include <dolfinx/mesh/Topology.h>
#include <dolfinx/mesh/cell_types.h>
#include <dolfinx/mesh/graphbuild.h>
#include <dolfinx/mesh/topologycomputation.h>
#include <dolfinx/mesh/utils.h>
#include <map>
#include <memory>
#include <mpi.h>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

using namespace dolfinx;

//-----------------------------------------------------------------------------
std::int64_t refinement::impl::local_to_global(std::int32_t local_index,
                                               const common::IndexMap& map)
{
  assert(local_index >= 0);
  const std::array local_range = map.local_range();
  const std::int32_t local_size = local_range[1] - local_range[0];
  if (local_index < local_size)
  {
    const std::int64_t global_offset = local_range[0];
    return global_offset + local_index;
  }
  else
  {
    std::span ghosts = map.ghosts();
    assert((local_index - local_size) < (int)ghosts.size());
    return ghosts[local_index - local_size];
  }
}
//---------------------------------------------------------------------------------
void refinement::update_logical_edgefunction(
    MPI_Comm comm,
    const std::vector<std::vector<std::int32_t>>& marked_for_update,
    std::span<std::int8_t> marked_edges, const common::IndexMap& map)
{
  std::vector<int> send_sizes;
  std::vector<std::int64_t> data_to_send;
  for (std::size_t i = 0; i < marked_for_update.size(); ++i)
  {
    for (std::int32_t q : marked_for_update[i])
      data_to_send.push_back(impl::local_to_global(q, map));

    send_sizes.push_back(marked_for_update[i].size());
  }

  // Send all shared edges marked for update and receive from other
  // processes
  std::vector<std::int64_t> data_to_recv;
  {
    int indegree(-1), outdegree(-2), weighted(-1);
    MPI_Dist_graph_neighbors_count(comm, &indegree, &outdegree, &weighted);
    assert(indegree == (int)marked_for_update.size());
    assert(indegree == outdegree);

    std::vector<int> recv_sizes(outdegree);
    send_sizes.reserve(1);
    recv_sizes.reserve(1);
    MPI_Neighbor_alltoall(send_sizes.data(), 1, MPI_INT, recv_sizes.data(), 1,
                          MPI_INT, comm);

    // Build displacements
    std::vector<int> send_disp{0};
    std::partial_sum(send_sizes.begin(), send_sizes.end(),
                     std::back_inserter(send_disp));
    std::vector<int> recv_disp{0};
    std::partial_sum(recv_sizes.begin(), recv_sizes.end(),
                     std::back_inserter(recv_disp));

    data_to_recv.resize(recv_disp.back());
    MPI_Neighbor_alltoallv(data_to_send.data(), send_sizes.data(),
                           send_disp.data(), MPI_INT64_T, data_to_recv.data(),
                           recv_sizes.data(), recv_disp.data(), MPI_INT64_T,
                           comm);
  }

  // Flatten received values and set marked_edges at each index received
  std::vector<std::int32_t> local_indices(data_to_recv.size());
  map.global_to_local(data_to_recv, local_indices);
  for (std::int32_t local_index : local_indices)
  {
    assert(local_index != -1);
    marked_edges[local_index] = true;
  }
}
//-----------------------------------------------------------------------------
std::vector<std::int64_t>
refinement::adjust_indices(const common::IndexMap& map, std::int32_t n)
{
  // NOTE: Is this effectively concatenating index maps?

  // Get offset for 'n' for this process
  const std::int64_t num_local = n;
  std::int64_t global_offset = 0;
  MPI_Exscan(&num_local, &global_offset, 1, MPI_INT64_T, MPI_SUM, map.comm());

  std::span owners = map.owners();
  std::span src = map.src();
  std::span dest = map.dest();

  MPI_Comm comm;
  MPI_Dist_graph_create_adjacent(map.comm(), src.size(), src.data(),
                                 MPI_UNWEIGHTED, dest.size(), dest.data(),
                                 MPI_UNWEIGHTED, MPI_INFO_NULL, false, &comm);

  // Communicate offset to neighbors
  std::vector<std::int64_t> offsets(src.size(), 0);
  offsets.reserve(1);
  MPI_Neighbor_allgather(&global_offset, 1, MPI_INT64_T, offsets.data(), 1,
                         MPI_INT64_T, comm);

  MPI_Comm_free(&comm);

  int local_size = map.size_local();
  std::vector<std::int64_t> global_indices = map.global_indices();

  // Add new offset to owned indices
  std::transform(global_indices.begin(),
                 std::next(global_indices.begin(), local_size),
                 global_indices.begin(),
                 [global_offset](auto x) { return x + global_offset; });

  // Add offsets to ghost indices
  std::transform(std::next(global_indices.begin(), local_size),
                 global_indices.end(), owners.begin(),
                 std::next(global_indices.begin(), local_size),
                 [&src, &offsets](auto idx, auto r)
                 {
                   auto it = std::ranges::lower_bound(src, r);
                   assert(it != src.end() and *it == r);
                   int rank = std::ranges::distance(src.begin(), it);
                   return idx + offsets[rank];
                 });

  return global_indices;
}
//-----------------------------------------------------------------------------
std::pair<std::optional<std::vector<std::int64_t>>,
          std::optional<std::vector<std::int8_t>>>
refinement::distribute_parent_data(
    const common::IndexMap& parent_map, const mesh::Topology& topology1,
    std::optional<std::span<const std::int32_t>> parent_cell,
    std::optional<std::span<const std::int8_t>> parent_facet)
{
  if (!parent_cell and !parent_facet)
    return {std::nullopt, std::nullopt};

  if (topology1.original_cell_index.size() != 1)
  {
    throw std::invalid_argument(
        "Refined topology must have a single cell type.");
  }
  std::span<const std::int64_t> original_index
      = topology1.original_cell_index.front();

  const int tdim = topology1.dim();
  const int num_cell_facets
      = mesh::cell_num_entities(topology1.cell_type(), tdim - 1);
  const std::size_t num_input_cells
      = parent_cell ? parent_cell->size()
                    : parent_facet->size() / num_cell_facets;
  if (parent_facet
      and parent_facet->size() != num_input_cells * num_cell_facets)
  {
    throw std::invalid_argument("parent_facet size must be the number of "
                                "cells times the number of facets per cell.");
  }

  // Pack one row per input cell: [global parent cell], [parent facets]
  const int ncols
      = (parent_cell ? 1 : 0) + (parent_facet ? num_cell_facets : 0);
  const int facet_offset = parent_cell ? 1 : 0;
  std::vector<std::int64_t> rows(num_input_cells * ncols);
  if (parent_cell)
  {
    std::vector<std::int64_t> parent_global(num_input_cells);
    parent_map.local_to_global(*parent_cell, parent_global);
    for (std::size_t c = 0; c < num_input_cells; ++c)
      rows[c * ncols] = parent_global[c];
  }
  if (parent_facet)
  {
    for (std::size_t c = 0; c < num_input_cells; ++c)
      for (int j = 0; j < num_cell_facets; ++j)
        rows[c * ncols + facet_offset + j]
            = (*parent_facet)[c * num_cell_facets + j];
  }

  // Pull the row of each cell of topology1 by its original index
  MPI_Comm comm = topology1.comm();
  std::vector<std::int64_t> rows1
      = dolfinx::MPI::distribute_data(comm, original_index, comm, rows, ncols);
  assert(rows1.size() == original_index.size() * ncols);

  const std::size_t num_cells1 = original_index.size();
  std::optional<std::vector<std::int64_t>> parent_cell1;
  if (parent_cell)
  {
    parent_cell1.emplace(num_cells1);
    for (std::size_t c = 0; c < num_cells1; ++c)
      (*parent_cell1)[c] = rows1[c * ncols];
  }
  std::optional<std::vector<std::int8_t>> parent_facet1;
  if (parent_facet)
  {
    parent_facet1.emplace(num_cells1 * num_cell_facets);
    for (std::size_t c = 0; c < num_cells1; ++c)
      for (int j = 0; j < num_cell_facets; ++j)
        (*parent_facet1)[c * num_cell_facets + j]
            = rows1[c * ncols + facet_offset + j];
  }

  return {std::move(parent_cell1), std::move(parent_facet1)};
}
//-----------------------------------------------------------------------------
std::array<std::vector<std::int32_t>, 2>
refinement::transfer_facet_meshtag(const mesh::MeshTags<std::int32_t>& tags0,
                                   const mesh::Topology& topology1,
                                   std::span<const std::int64_t> parent_cell,
                                   std::span<const std::int8_t> parent_facet)
{
  auto topology0 = tags0.topology();
  assert(topology0);
  const int tdim = topology0->dim();
  if (tags0.dim() != tdim - 1)
    throw std::invalid_argument("Input meshtag is not facet-based");

  auto c_to_f0 = topology0->connectivity(tdim, tdim - 1);
  if (!c_to_f0)
    throw std::runtime_error("Parent mesh is missing cell-facet connectivity.");
  auto c_to_f1 = topology1.connectivity(tdim, tdim - 1);
  if (!c_to_f1)
  {
    throw std::runtime_error(
        "Refined mesh is missing cell-facet connectivity.");
  }

  const int num_cell_facets
      = mesh::cell_num_entities(topology0->cell_type(), tdim - 1);
  const std::size_t num_cells1 = c_to_f1->num_nodes();
  if (parent_cell.size() != num_cells1)
  {
    throw std::invalid_argument(
        "parent_cell must have one entry per cell of the refined topology.");
  }
  if (parent_facet.size() != num_cells1 * num_cell_facets)
  {
    throw std::invalid_argument("parent_facet size must be the number of "
                                "cells times the number of facets per cell.");
  }

  // Tag value and presence flag of each parent facet (owned and ghost)
  auto map_f0 = topology0->index_map(tdim - 1);
  assert(map_f0);
  const std::int32_t num_facets0 = map_f0->size_local() + map_f0->num_ghosts();
  std::vector<std::int32_t> facet_value(num_facets0, 0);
  std::vector<std::int8_t> facet_tagged(num_facets0, 0);
  std::span<const std::int32_t> indices0 = tags0.indices();
  std::span<const std::int32_t> values0 = tags0.values();
  for (std::size_t i = 0; i < indices0.size(); ++i)
  {
    facet_value[indices0[i]] = values0[i];
    facet_tagged[indices0[i]] = 1;
  }

  // (value, flag) of each facet of each owned parent cell
  const std::int32_t num_owned0 = topology0->index_map(tdim)->size_local();
  const int ncols = 2 * num_cell_facets;
  std::vector<std::int32_t> data0(num_owned0 * ncols, 0);
  for (std::int32_t c = 0; c < num_owned0; ++c)
  {
    auto facets = c_to_f0->links(c);
    for (int j = 0; j < num_cell_facets; ++j)
    {
      if (facet_tagged[facets[j]])
      {
        data0[c * ncols + 2 * j] = facet_value[facets[j]];
        data0[c * ncols + 2 * j + 1] = 1;
      }
    }
  }

  // Pull the parent cell row of each refined cell (owned and ghost)
  std::vector<std::int32_t> data1 = dolfinx::MPI::distribute_data(
      topology1.comm(), parent_cell, topology0->comm(), data0, ncols);

  // Facet j of refined cell c lies on local facet p of its parent
  std::vector<std::int32_t> facets1, values1;
  for (std::size_t c = 0; c < num_cells1; ++c)
  {
    auto facets = c_to_f1->links(c);
    for (int j = 0; j < num_cell_facets; ++j)
    {
      std::int8_t p = parent_facet[c * num_cell_facets + j];
      if (p >= 0 and data1[c * ncols + 2 * p + 1])
      {
        facets1.push_back(facets[j]);
        values1.push_back(data1[c * ncols + 2 * p]);
      }
    }
  }

  // Sort by facet and drop duplicates (a facet is reached from both of
  // its cells)
  std::vector<std::int32_t> perm(facets1.size());
  std::iota(perm.begin(), perm.end(), 0);
  dolfinx::radix_sort(perm, [&facets1](auto i) { return facets1[i]; });
  std::vector<std::int32_t> sorted_facets, sorted_values;
  sorted_facets.reserve(facets1.size());
  sorted_values.reserve(facets1.size());
  for (std::int32_t i : perm)
  {
    if (sorted_facets.empty() or sorted_facets.back() != facets1[i])
    {
      sorted_facets.push_back(facets1[i]);
      sorted_values.push_back(values1[i]);
    }
  }

  return {std::move(sorted_facets), std::move(sorted_values)};
}
//----------------------------------------------------------------------------
std::array<std::vector<std::int32_t>, 2>
refinement::transfer_cell_meshtag(const mesh::MeshTags<std::int32_t>& tags0,
                                  const mesh::Topology& topology1,
                                  std::span<const std::int64_t> parent_cell)
{
  auto topology0 = tags0.topology();
  assert(topology0);
  const int tdim = topology0->dim();
  if (tags0.dim() != tdim)
    throw std::invalid_argument("Input meshtag is not cell-based");

  auto map1 = topology1.index_map(tdim);
  assert(map1);
  const std::size_t num_cells1 = map1->size_local() + map1->num_ghosts();
  if (parent_cell.size() != num_cells1)
  {
    throw std::invalid_argument(
        "parent_cell must have one entry per cell of the refined topology.");
  }

  // Tag value and presence flag of each owned parent cell
  const std::int32_t num_owned0 = topology0->index_map(tdim)->size_local();
  std::vector<std::int32_t> data0(2 * num_owned0, 0);
  std::span<const std::int32_t> indices0 = tags0.indices();
  std::span<const std::int32_t> values0 = tags0.values();
  for (std::size_t i = 0; i < indices0.size(); ++i)
  {
    if (std::int32_t c = indices0[i]; c < num_owned0)
    {
      data0[2 * c] = values0[i];
      data0[2 * c + 1] = 1;
    }
  }

  // Pull the parent cell row of each refined cell (owned and ghost)
  std::vector<std::int32_t> data1 = dolfinx::MPI::distribute_data(
      topology1.comm(), parent_cell, topology0->comm(), data0, 2);

  std::vector<std::int32_t> cells1, values1;
  for (std::size_t c = 0; c < num_cells1; ++c)
  {
    if (data1[2 * c + 1])
    {
      cells1.push_back(c);
      values1.push_back(data1[2 * c]);
    }
  }

  return {std::move(cells1), std::move(values1)};
}
//-----------------------------------------------------------------------------
