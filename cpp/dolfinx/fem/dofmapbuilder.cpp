// Copyright (C) 2008-2026 Anders Logg, Ola Skavhaug, Garth N. Wells and Jørgen
// S. Dokken
//
// This file is part of DOLFINx (https://www.fenicsproject.org)
//
// SPDX-License-Identifier:    LGPL-3.0-or-later

#include "dofmapbuilder.h"
#include "ElementDofLayout.h"
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <dolfinx/common/IndexMap.h>
#include <dolfinx/common/MPI.h>
#include <dolfinx/common/Timer.h>
#include <dolfinx/common/log.h>
#include <dolfinx/common/threading.h>
#include <dolfinx/fem/DofMap.h>
#include <dolfinx/graph/AdjacencyList.h>
#include <dolfinx/mesh/Topology.h>
#include <dolfinx/mesh/cell_types.h>
#include <format>
#include <iterator>
#include <memory>
#include <numeric>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

using namespace dolfinx;

namespace
{
/// @brief dofmap as a flattened 2D array
/// The number of cells is array.size() / width
/// and therefore array.size() must be a multiple of width
struct dofmap_t
{
  std::int32_t width;
  std::vector<std::int32_t> array;
};
//-----------------------------------------------------------------------------

/// Cell-invariant data for an entity type that carries dofs, computed
/// once per cell type to avoid a connectivity lookup per cell
struct required_entity_data
{
  std::int32_t local_offset;
  int num_entity_dofs_expected;
  const std::vector<std::vector<int>>* e_dofs_d;
  const std::vector<mesh::CellType>* e_types;
  mesh::CellType e_type;
  std::shared_ptr<const graph::AdjacencyList<std::int32_t>> connectivity;
};
//-----------------------------------------------------------------------------

/// @brief Build the dofs of cells `[c0, c1)`.
/// @param[out] dofs Cell dofs, row-major with `width` columns.
/// @param[in] width Number of dofs per cell.
/// @param[in] required_entities Entity types that carry dofs.
/// @param[in] c0 First cell.
/// @param[in] c1 One past the last cell.
void build_cell_dofs(std::span<std::int32_t> dofs, std::int32_t width,
                     std::span<const required_entity_data> required_entities,
                     std::int32_t c0, std::int32_t c1)
{
  for (std::int32_t c = c0; c < c1; ++c)
  {
    // Wrap dofs for cell c
    std::span<std::int32_t> dofs_c
        = dofs.subspan(static_cast<std::size_t>(c) * width, width);

    // Iterate over required entities for this element, dimension and type
    for (const required_entity_data& re : required_entities)
    {
      // Iterate over each entity of current dimension d and type et
      std::span<const std::int32_t> c_to_e
          = re.connectivity ? re.connectivity->links(c)
                            : std::span<const std::int32_t>(&c, 1);

      const std::vector<std::vector<int>>& e_dofs_d = *re.e_dofs_d;
      const std::vector<mesh::CellType>& e_types = *re.e_types;
      int w = 0;
      for (std::size_t e = 0; e < e_dofs_d.size(); ++e)
      {
        // Skip entities of wrong type (e.g. for facets of prism)
        // Use separate connectivity index 'w' which only advances for
        // correct entities
        if (re.e_type == e_types[e])
        {
          const std::vector<int>& e_dofs_d_e = e_dofs_d[e];
          std::size_t num_entity_dofs = e_dofs_d_e.size();
          assert(static_cast<int>(num_entity_dofs)
                 == re.num_entity_dofs_expected);
          std::int32_t e_index_local = c_to_e[w];
          ++w;

          // Loop over dofs belonging to entity e of dimension d (d, e)
          // d: topological dimension
          // e: local entity index
          // dof_local: local index of dof at (d, e)
          for (std::size_t j = 0; j < num_entity_dofs; ++j)
          {
            int dof_local = e_dofs_d_e[j];
            dofs_c[dof_local]
                = re.local_offset + num_entity_dofs * e_index_local + j;
          }
        }
      }
    }
  }
}
//-----------------------------------------------------------------------------

/// Build a graph for owned dofs and apply graph reordering function with
/// multiple dofmaps. The dofmaps are 2D arrays, of fixed width, stored in
/// `dofmap_t` format. The dofmaps all refer to dof indices in the same range
/// [0:owned_size).
/// @param[in] dofmaps The local dofmaps (cell -> dofs)
/// @param[in] owned_size Number of dofs owned by this process
/// @param[in] original_to_contiguous Map from dof indices in `dofmap`.
/// to new indices that are ordered such that owned indices are [0,
/// owned_size)
/// @param[in] reorder_fn The graph reordering function to apply
/// @param[in] num_threads Number of threads to use. Must be >= 1.
/// @return Map from original_to_contiguous[i] to new index after
/// reordering
std::vector<int>
reorder_owned(const std::vector<dofmap_t>& dofmaps, std::int32_t owned_size,
              const std::vector<int>& original_to_contiguous,
              const std::function<std::vector<int>(
                  const graph::AdjacencyList<std::int32_t>&)>& reorder_fn,
              int num_threads)
{
  // Build map from owned nodes to cells, for each dofmap
  std::vector<graph::AdjacencyList<std::int32_t>> node_to_cells;
  node_to_cells.reserve(dofmaps.size());
  for (const dofmap_t& dofmap : dofmaps)
  {
    std::span<const std::int32_t> dofs(dofmap.array);

    // Atomic updates are needed only if the loops over dofs are split
    const bool atomic = common::num_sub_ranges(dofs.size(), num_threads) > 1;

    std::vector<std::int32_t> offsets(owned_size + 1, 0);
    common::for_each_range(dofs.size(), num_threads,
                           [dofs, &original_to_contiguous, &offsets, owned_size,
                            atomic](std::int64_t i0, std::int64_t i1)
                           {
                             for (std::int64_t i = i0; i < i1; ++i)
                             {
                               const std::int32_t node
                                   = original_to_contiguous[dofs[i]];
                               if (node < owned_size)
                                 common::fetch_add(offsets[node], 1, atomic);
                             }
                           });
    std::partial_sum(offsets.begin(), offsets.end(), offsets.begin());

    // The cells of each node are filled from the end, which turns the end
    // offsets into start offsets. With more than one thread, the order
    // of the cells is arbitrary.
    std::vector<std::int32_t> cells(offsets.back());
    common::for_each_range(
        dofs.size(), num_threads,
        [dofs, &original_to_contiguous, &offsets, &cells, owned_size, atomic,
         width = dofmap.width](std::int64_t i0, std::int64_t i1)
        {
          for (std::int64_t i = i1 - 1; i >= i0; --i)
          {
            const std::int32_t node = original_to_contiguous[dofs[i]];
            if (node < owned_size)
              cells[common::fetch_add(offsets[node], -1, atomic) - 1]
                  = i / width;
          }
        });
    node_to_cells.emplace_back(std::move(cells), std::move(offsets));
  }

  // Build graph, with sorted edges. Nodes are connected if they share a
  // cell.
  std::vector<std::int32_t> offsets(owned_size + 1, 0);
  std::vector<std::int32_t> edges = common::collect<std::int32_t>(
      owned_size, num_threads,
      [&dofmaps, &node_to_cells, &original_to_contiguous, &offsets, owned_size](
          std::int32_t n0, std::int32_t n1, std::vector<std::int32_t>& values)
      {
        // Mark only nodes in this range. Deduplicate other neighbours
        // after sorting each row.
        std::vector<std::int32_t> marker(n1 - n0, -1);
        for (std::int32_t n = n0; n < n1; ++n)
        {
          const std::size_t start = values.size();
          marker[n - n0] = n;
          for (std::size_t k = 0; k < dofmaps.size(); ++k)
          {
            const std::int32_t width = dofmaps[k].width;
            for (std::int32_t c : node_to_cells[k].links(n))
            {
              std::span<const std::int32_t> dofs(
                  dofmaps[k].array.data() + static_cast<std::size_t>(c) * width,
                  width);
              for (std::int32_t dof : dofs)
              {
                const std::int32_t node = original_to_contiguous[dof];
                if (node >= n0 and node < n1)
                {
                  std::int32_t& stamp = marker[node - n0];
                  if (stamp == n)
                    continue;
                  stamp = n;
                }
                else if (node >= owned_size)
                  continue;
                values.push_back(node);
              }
            }
          }

          auto row
              = std::ranges::subrange(values.begin() + start, values.end());
          std::ranges::sort(row);
          if (!row.empty() and (row.front() < n0 or row.back() >= n1))
            values.erase(std::ranges::unique(row).begin(), values.end());
          offsets[n + 1] = values.size() - start;
        }
      });
  std::partial_sum(offsets.begin(), offsets.end(), offsets.begin());

  // Free memory before reordering
  node_to_cells.clear();

  // Re-order graph and return re-odering
  assert(reorder_fn);
  return reorder_fn(graph::AdjacencyList(std::move(edges), std::move(offsets)));
}

//-----------------------------------------------------------------------------
/// Build a simple dofmap from ElementDofmap based on mesh entity
/// indices (local and global)
///
/// @param [in] mesh The mesh to build the dofmap on
/// @param [in] topology The mesh topology
/// @param [in] element_dof_layout The layout of dofs on each cell type
/// @param [in] num_threads Number of threads. Must be >= 1.
/// @return Returns: * dofmaps for each cell type (local to the process)
///                  * local-to-global map for each local dof
///                  * local-to-entity map for each local dof
///                  * index maps for each entity type in dofmaps
///                  * the global process offset for dofs on this process
/// @note Entities in the local-to-entity map are represented by the pair:
/// [index_map number, mesh entity index].
std::tuple<std::vector<dofmap_t>, std::vector<std::int64_t>,
           std::vector<std::pair<std::int8_t, std::int32_t>>,
           std::vector<std::shared_ptr<const common::IndexMap>>, std::int64_t>
build_basic_dofmaps(
    const mesh::Topology& topology,
    const std::vector<fem::ElementDofLayout>& element_dof_layouts,
    int num_threads)
{
  // Start timer for dofmap initialization
  common::Timer t0("Dofmap builder: init dofmap from element dofmap");

  // Topological dimension
  const std::size_t D = topology.dim();
  const std::size_t num_cell_types = topology.entity_types(D).size();

  logger().info("Checking required entities per dimension");

  // Find which dimensions (d) and entity types (et) are required
  // and the number of dofs which are required for each (d, et) combination.
  // Also store the IndexMaps and local offsets for each.
  std::vector<std::pair<std::int8_t, std::int8_t>> required_dim_et;
  std::vector<std::int32_t> num_entity_dofs_et;
  std::vector<std::shared_ptr<const common::IndexMap>> topo_index_maps;
  std::vector<std::int32_t> local_entity_offsets{0};

  std::vector<std::vector<mesh::CellType>> entity_types(D + 1);
  for (std::size_t d = 0; d <= D; ++d)
    entity_types[d] = topology.entity_types(d);

  for (std::size_t i = 0; i < num_cell_types; ++i)
  {
    mesh::CellType cell_type = entity_types[D][i];
    const std::vector<std::vector<std::vector<int>>>& entity_dofs
        = element_dof_layouts[i].entity_dofs_all();

    for (std::size_t d = 0; d <= D; ++d)
    {
      const std::vector<std::vector<int>>& entity_dofs_d = entity_dofs[d];
      for (std::size_t e = 0; e < entity_dofs_d.size(); ++e)
      {
        if (!entity_dofs_d[e].empty())
        {
          // There is a dof on this entity... find entity type index
          auto et_it = std::find(entity_types[d].begin(), entity_types[d].end(),
                                 mesh::cell_entity_type(cell_type, d, e));
          assert(et_it != entity_types[d].end());
          int et_index = std::ranges::distance(entity_types[d].begin(), et_it);

          auto required_entity_it
              = std::find(required_dim_et.begin(), required_dim_et.end(),
                          std::pair<std::int8_t, std::int8_t>{d, et_index});
          if (required_entity_it == required_dim_et.end())
          {
            // Save information for this (d, et) combination
            required_dim_et.push_back({d, et_index});
            const std::int32_t num_entity_dofs = entity_dofs_d[e].size();
            num_entity_dofs_et.push_back(num_entity_dofs);
            auto im = topology.index_maps(d)[et_index];
            topo_index_maps.push_back(im);
            local_entity_offsets.push_back(
                local_entity_offsets.back()
                + num_entity_dofs * (im->size_local() + im->num_ghosts()));
            if (d < D
                and !topology.connectivity({int(D), int(i)},
                                           {int(d), int(et_index)}))
            {
              throw std::runtime_error(
                  std::format("Missing needed connectivity. Cell type: {} to "
                              "dim: {}, ent: {}",
                              i, d, et_index));
            }
          }
          else
          {
            std::size_t k = std::ranges::distance(required_dim_et.begin(),
                                                  required_entity_it);
            if (num_entity_dofs_et[k]
                != static_cast<std::int32_t>(entity_dofs_d[e].size()))
              throw std::invalid_argument("Incompatible elements detected.");
          }
        }
      }
    }
  }

#ifndef NDEBUG
  {
    // Debug output
    std::string s = "Required entities:";
    for (std::size_t i = 0; i < required_dim_et.size(); ++i)
    {
      std::format_to(std::back_inserter(s), "({}, {})={} ",
                     (int)required_dim_et[i].first,
                     (int)required_dim_et[i].second, num_entity_dofs_et[i]);
    }
    logger().info("{}", s);
  }
#endif

  // Dofmaps on each cell type as (width, [cell_dofs])
  std::vector<dofmap_t> dofs(num_cell_types);
  for (std::size_t i = 0; i < num_cell_types; ++i)
  {
    mesh::CellType cell_type = topology.entity_types(D)[i];
    const std::vector<std::vector<std::vector<int>>>& entity_dofs
        = element_dof_layouts[i].entity_dofs_all();
    assert(entity_dofs.size() == D + 1);

    // Loop over cells of this type, and build dofmap
    std::int32_t num_cells = topology.index_maps(D)[i]->size_local()
                             + topology.index_maps(D)[i]->num_ghosts();
    std::int32_t dofmap_width = element_dof_layouts[i].num_dofs();
    dofs[i].width = dofmap_width;
    dofs[i].array.resize(static_cast<std::size_t>(num_cells) * dofmap_width);
    logger().info("Cell type: {} dofmap: {}x{}", i, num_cells, dofmap_width);

    std::vector<std::vector<mesh::CellType>> cell_entity_types(D + 1);
    for (std::size_t d = 0; d < D + 1; ++d)
    {
      int entities_d = mesh::cell_num_entities(cell_type, d);
      cell_entity_types[d].reserve(entities_d);
      for (int e = 0; e < entities_d; ++e)
        cell_entity_types[d].push_back(mesh::cell_entity_type(cell_type, d, e));
    }

    std::vector<required_entity_data> required_entities;
    required_entities.reserve(required_dim_et.size());
    for (std::size_t k = 0; k < required_dim_et.size(); ++k)
    {
      std::size_t d = required_dim_et[k].first;
      std::size_t et = required_dim_et[k].second;

      // Skip over undefined topology, e.g. quad facets of tetrahedra
      auto c = d < D
                   ? topology.connectivity({int(D), int(i)}, {int(d), int(et)})
                   : nullptr;
      if (d < D and !c)
        continue;

      required_entities.push_back(
          {local_entity_offsets[k], num_entity_dofs_et[k], &entity_dofs[d],
           &cell_entity_types[d], topology.entity_types(d)[et], c});
    }

    // Cells are independent, so are split between threads
    common::for_each_range(
        num_cells, num_threads,
        [dofs_i = std::span(dofs[i].array), dofmap_width,
         &required_entities](std::int32_t c0, std::int32_t c1)
        { build_cell_dofs(dofs_i, dofmap_width, required_entities, c0, c1); });
  }

  logger().info("Global index computation");

  // TODO: Put Global index computations in separate function
  // Global index computations

  // Create local to global map and dof entity map.
  // NOTE: this must be done outside of the above loop as some processes
  // may have vertices that don't belong to a cell on that process.

  // Dof -> (index_map number, entity index) marker
  std::int32_t local_size = local_entity_offsets.back();
  std::vector<std::pair<std::int8_t, std::int32_t>> dof_entity(local_size);

  // Storage for local-to-global map
  std::vector<std::int64_t> local_to_global(local_size);

  std::int64_t global_entity_offsets = 0;
  std::int64_t global_start = 0;
  for (std::size_t k = 0; k < required_dim_et.size(); ++k)
  {
    const int num_entity_dofs = num_entity_dofs_et[k];
    const common::IndexMap& map = *topo_index_maps[k];
    const std::int32_t size_local = map.size_local();
    const std::int64_t global0 = map.local_range()[0];
    std::span<const std::int64_t> ghosts = map.ghosts();
    common::for_each_range(
        size_local + map.num_ghosts(), num_threads,
        [&local_to_global, &dof_entity, num_entity_dofs, k,
         offset = local_entity_offsets[k], global_entity_offsets, size_local,
         global0, ghosts](std::int32_t e0, std::int32_t e1)
        {
          for (std::int32_t e = e0; e < e1; ++e)
          {
            const std::int64_t e_global
                = e < size_local ? global0 + e : ghosts[e - size_local];
            for (std::int32_t count = 0; count < num_entity_dofs; ++count)
            {
              const std::int32_t dof = offset + num_entity_dofs * e + count;
              local_to_global[dof]
                  = global_entity_offsets + num_entity_dofs * e_global + count;
              dof_entity[dof] = {k, e};
            }
          }
        });
    global_entity_offsets += num_entity_dofs * map.size_global();
    global_start += num_entity_dofs * global0;
  }

  return {std::move(dofs), std::move(local_to_global), std::move(dof_entity),
          std::move(topo_index_maps), global_start};
}
//-----------------------------------------------------------------------------

/// @brief Compute re-ordering map from old local index to new local
/// index.
///
/// The M dofs owned by this process are reordered for locality and fill
/// the positions [0, ..., M). Dof owned by another process are placed
/// at the end, i.e. in the positions [M, ..., N), where N is the total
/// number of dofs on this process.
///
/// @param [in] dofmaps The basic dofmap data in multiple dofmaps
/// sharing the same range
/// @param [in] dof_entity Map from dof index to (index_map,
/// entity_index), where entity_index is the local mesh entity index in
/// the given index_map
/// @param [in] index_maps The set of IndexMaps, one for each
/// topological entity type used in the dofmap. The location in this
/// array is referred to by the first item in each entry of
/// `dof_entity`.
/// @param [in] reorder_fn Graph reordering function that is applied for
/// dof re-ordering
/// @param [in] num_threads Number of threads to use. Must be >= 1.
/// @return The pair (old-to-new local index map, M), where M is the
/// number of dofs owned by this process
std::pair<std::vector<std::int32_t>, std::int32_t> compute_reordering_map(
    const std::vector<dofmap_t>& dofmaps,
    const std::vector<std::pair<std::int8_t, std::int32_t>>& dof_entity,
    const std::vector<std::shared_ptr<const common::IndexMap>>& index_maps,
    const std::function<std::vector<int>(
        const graph::AdjacencyList<std::int32_t>&)>& reorder_fn,
    int num_threads)
{
  common::Timer t0("Dofmap builder: compute dof reordering map");

  // Get mesh entity ownership offset for each IndexMap
  std::vector<std::int32_t> offset(index_maps.size(), -1);
  std::ranges::transform(index_maps, offset.begin(),
                         [](auto& map) { return map->size_local(); });

  // Compute the number of dofs 'owned' by this process
  const std::int32_t owned_size = std::accumulate(
      dof_entity.begin(), dof_entity.end(), std::int32_t(0),
      [&offset = std::as_const(offset)](std::int32_t a, auto b)
      { return b.second < offset[b.first] ? a + 1 : a; });

  // Re-order dofs, increasing local dof index by iterating over cells

  // Create map from old index to new contiguous numbering for locally
  // owned dofs. Set to -1 for unowned dofs.
  std::vector<int> original_to_contiguous(dof_entity.size(), -1);
  std::int32_t counter_owned(0), counter_unowned(owned_size);
  for (auto& dofmap : dofmaps)
  {
    for (std::int32_t dof : dofmap.array)
    {
      if (original_to_contiguous[dof] == -1)
      {
        if (auto e = dof_entity[dof]; e.second < offset[e.first])
          original_to_contiguous[dof] = counter_owned++;
        else
          original_to_contiguous[dof] = counter_unowned++;
      }
    }
  }

  // Check for any -1's remaining in `original_to_contiguous` due to
  // vertices on the process that don't belong to a cell. Determine if
  // the dof is owned or a ghost and map to the ends of the owned and
  // ghost "parts" of the contiguous array respectively.
  for (std::size_t dof = 0; dof < original_to_contiguous.size(); ++dof)
  {
    if (original_to_contiguous[dof] == -1)
    {
      if (auto e = dof_entity[dof]; e.second < offset[e.first])
        original_to_contiguous[dof] = counter_owned++;
      else
        original_to_contiguous[dof] = counter_unowned++;
    }
  }

  if (reorder_fn)
  {
    // Re-order using graph ordering

    // Apply graph reordering to owned dofs
    const std::vector<int> node_remap = reorder_owned(
        dofmaps, owned_size, original_to_contiguous, reorder_fn, num_threads);
    std::ranges::transform(
        original_to_contiguous, original_to_contiguous.begin(),
        [&node_remap, owned_size](auto index)
        { return index < owned_size ? node_remap[index] : index; });
  }

  return {std::move(original_to_contiguous), owned_size};
}
//-----------------------------------------------------------------------------

/// @brief Get global indices for unowned dofs
///
/// @param[in] index_maps Set of index maps corresponding to dofs in
/// `dof_entity`, below.
/// @param[in] num_owned The number of nodes owned by this process
/// @param[in] process_offset The node offset for this process, i.e. the
/// global index of owned node i is i + process_offset
/// @param[in] global_indices_old The old global index of the old local
/// node i
/// @param[in] old_to_new The old local index to new local index map
/// @param[in] dof_entity The ith entry gives (index_map, local index)
/// of the mesh entity to which node i (old local index) is associated.
/// @returns The (0) global indices for unowned dofs, (1) owner rank of
/// each unowned dof
std::pair<std::vector<std::int64_t>, std::vector<int>> get_global_indices(
    const std::vector<std::shared_ptr<const common::IndexMap>>& index_maps,
    std::int32_t num_owned, std::int64_t process_offset,
    const std::vector<std::int64_t>& global_indices_old,
    const std::vector<std::int32_t>& old_to_new,
    const std::vector<std::pair<std::int8_t, std::int32_t>>& dof_entity)
{
  common::Timer t0("Dofmap builder: get dofmap global indices");

  assert(dof_entity.size() == global_indices_old.size());

  // Build list of flags for owned mesh entities that are shared, i.e.
  // are a ghost on a neighbor
  std::vector<std::vector<std::int8_t>> shared_entity(index_maps.size());
  for (std::size_t d = 0; d < index_maps.size(); ++d)
  {
    auto& map = index_maps[d];
    assert(map);

    shared_entity[d] = std::vector<std::int8_t>(map->size_local(), false);
    const std::vector<std::int32_t> forward_indices = map->shared_indices();
    std::ranges::for_each(forward_indices,
                          [&entities = shared_entity[d]](auto idx)
                          { entities[idx] = true; });
  }

  // Build list of (global old, global new) index pairs for dofs that
  // are ghosted on other processes

  // Loop over all dofs
  std::vector<std::vector<std::int64_t>> global(index_maps.size());
  for (std::size_t i = 0; i < dof_entity.size(); ++i)
  {
    // Topological dimension of mesh entity that dof is associated with
    const int d = dof_entity[i].first;

    // Index of mesh entity that dof is associated with
    const int entity = dof_entity[i].second;
    if (entity < (int)shared_entity[d].size() and shared_entity[d][entity])
    {
      global[d].push_back(global_indices_old[i]);
      global[d].push_back(old_to_new[i] + process_offset);
    }
  }

  std::vector<int> requests_dim;
  std::vector<MPI_Request> requests(index_maps.size());
  std::vector<MPI_Comm> comm(index_maps.size(), MPI_COMM_NULL);
  std::vector<std::vector<std::int64_t>> all_dofs_received(index_maps.size());
  std::vector<std::vector<int>> size_recv(index_maps.size());
  std::vector<std::vector<int>> disp_recv(index_maps.size());
  for (std::size_t d = 0; d < index_maps.size(); ++d)
  {
    auto& map = index_maps[d];
    assert(map);

    std::span src = map->src();
    std::span dest = map->dest();
    MPI_Dist_graph_create_adjacent(
        map->comm(), src.size(), src.data(), MPI_UNWEIGHTED, dest.size(),
        dest.data(), MPI_UNWEIGHTED, MPI_INFO_NULL, false, &comm[d]);

    // Number and values to send and receive
    const int num_indices = global[d].size();
    size_recv[d].reserve(1); // ensure data is not a nullptr
    size_recv[d].resize(src.size());
    MPI_Neighbor_allgather(&num_indices, 1, MPI_INT, size_recv[d].data(), 1,
                           MPI_INT, comm[d]);

    // Compute displacements for data to receive. Last entry has total
    // number of received items.
    disp_recv[d].resize(src.size() + 1);
    std::partial_sum(size_recv[d].begin(), size_recv[d].begin() + src.size(),
                     disp_recv[d].begin() + 1);

    // TODO: use MPI_Ineighbor_alltoallv
    // Send global index of dofs to neighbors
    all_dofs_received[d].resize(disp_recv[d].back());
    MPI_Ineighbor_allgatherv(global[d].data(), global[d].size(), MPI_INT64_T,
                             all_dofs_received[d].data(), size_recv[d].data(),
                             disp_recv[d].data(), MPI_INT64_T, comm[d],
                             &requests[requests_dim.size()]);
    requests_dim.push_back(d);
  }

  // Build  [local_new - num_owned] -> global old array  broken down by
  // dimension
  std::vector<std::vector<std::int64_t>> local_new_to_global_old(
      index_maps.size());
  for (std::size_t i = 0; i < global_indices_old.size(); ++i)
  {
    const int d = dof_entity[i].first;
    const std::int32_t local_new = old_to_new[i] - num_owned;
    if (local_new >= 0)
    {
      local_new_to_global_old[d].push_back(global_indices_old[i]);
      local_new_to_global_old[d].push_back(local_new);
    }
  }

  std::vector<std::int64_t> local_to_global_new(old_to_new.size() - num_owned);
  std::vector<int> local_to_global_new_owner(old_to_new.size() - num_owned);
  for (std::size_t i = 0; i < requests_dim.size(); ++i)
  {
    int idx, d;
    MPI_Waitany(requests_dim.size(), requests.data(), &idx, MPI_STATUS_IGNORE);
    d = requests_dim[idx];

    std::span src = index_maps[d]->src();

    // Build (global old, global new) map for dofs of dimension d
    std::vector<std::pair<std::int64_t, std::pair<std::int64_t, int>>>
        global_old_new;
    global_old_new.reserve(disp_recv[d].back());
    for (std::size_t j = 0; j < all_dofs_received[d].size(); j += 2)
    {
      const auto pos = std::ranges::upper_bound(disp_recv[d], j);
      const int owner = std::ranges::distance(disp_recv[d].begin(), pos) - 1;
      global_old_new.push_back(
          {all_dofs_received[d][j], {all_dofs_received[d][j + 1], src[owner]}});
    }
    std::ranges::sort(global_old_new);

    // Build the dimension d part of local_to_global_new vector
    for (std::size_t j = 0; j < local_new_to_global_old[d].size(); j += 2)
    {
      std::pair<std::int64_t, std::pair<std::int64_t, int>> idx_old
          = {local_new_to_global_old[d][j], {0, 0}};

      auto it = std::ranges::lower_bound(global_old_new, idx_old,
                                         [](auto& a, auto& b)
                                         { return a.first < b.first; });
      assert(it != global_old_new.end() and it->first == idx_old.first);

      local_to_global_new[local_new_to_global_old[d][j + 1]] = it->second.first;
      local_to_global_new_owner[local_new_to_global_old[d][j + 1]]
          = it->second.second;
    }
  }

  for (MPI_Comm c : comm)
  {
    if (c != MPI_COMM_NULL)
      MPI_Comm_free(&c);
  }

  return {std::move(local_to_global_new), std::move(local_to_global_new_owner)};
}
//-----------------------------------------------------------------------------
} // namespace

//-----------------------------------------------------------------------------
std::tuple<common::IndexMap, int, std::vector<std::vector<std::int32_t>>>
fem::build_dofmap_data(
    MPI_Comm comm, const mesh::Topology& topology,
    const std::vector<ElementDofLayout>& element_dof_layouts,
    const std::function<std::vector<int>(
        const graph::AdjacencyList<std::int32_t>&)>& reorder_fn,
    int num_threads)
{
  if (num_threads < 1)
    throw std::invalid_argument("num_threads must be >= 1.");

  common::Timer t0("Dofmap builder: build dofmap data");

  // Build a simple dofmap based on mesh entity numbering, returning (i)
  // a local dofmap, (ii) local-to-global map for dof indices, and (iii)
  // pair {dimension, mesh entity index} giving the mesh entity that dof
  // i is associated with.
  auto [node_graphs, local_to_global0, dof_entity0, topo_index_maps, offset]
      = build_basic_dofmaps(topology, element_dof_layouts, num_threads);

  logger().info("Got {} index_maps", topo_index_maps.size());

  // Build re-ordering map for data locality and get number of owned
  // nodes
  const auto [old_to_new, num_owned] = compute_reordering_map(
      node_graphs, dof_entity0, topo_index_maps, reorder_fn, num_threads);

  logger().info("Get global indices");

  // Get global indices for unowned dofs
  const auto [local_to_global_unowned, local_to_global_owner]
      = get_global_indices(topo_index_maps, num_owned, offset, local_to_global0,
                           old_to_new, dof_entity0);
  assert(local_to_global_unowned.size() == local_to_global_owner.size());

  // Create IndexMap for dofs range on this process
  common::IndexMap index_map(comm, num_owned, local_to_global_unowned,
                             local_to_global_owner);

  // Build re-ordered dofmaps, in place
  std::vector<std::vector<std::int32_t>> dofmaps;
  dofmaps.reserve(node_graphs.size());
  for (dofmap_t& g : node_graphs)
  {
    std::vector<std::int32_t>& d = dofmaps.emplace_back(std::move(g.array));
    common::for_each_range(d.size(), num_threads,
                           [&old_to_new, &d](std::int64_t j0, std::int64_t j1)
                           {
                             for (std::int64_t j = j0; j < j1; ++j)
                               d[j] = old_to_new[d[j]];
                           });
  }

  return {std::move(index_map), element_dof_layouts.front().block_size(),
          std::move(dofmaps)};
}

//-----------------------------------------------------------------------------
fem::DofMap
fem::build_real_element_dofmap(const mesh::Topology& topology,
                               const fem::ElementDofLayout& dof_layout)
{
  // We select the process that owns cell 0 to have all dofs and all other
  // processes ghost them
  std::shared_ptr<const dolfinx::common::IndexMap> cell_map
      = topology.index_map(topology.dim());
  const int is_owner
      = (cell_map->local_range()[0] == 0) && cell_map->size_local() > 0;

  std::int32_t num_dofs = is_owner ? 1 : 0;
  std::int32_t num_ghosts = is_owner ? 0 : 1;
  std::vector<std::int64_t> ghosts(num_ghosts, 0);
  ghosts.reserve(1);

  // Send owning rank to all processes so that they can set owner of ghost dofs
  int rank = dolfinx::MPI::rank(topology.comm());
  std::array<int, 2> send_owner_pair = {is_owner, rank};
  std::array<int, 2> recv_owner_pair;
  MPI_Allreduce(&send_owner_pair, &recv_owner_pair, 1, MPI_2INT, MPI_MAXLOC,
                topology.comm());
  std::vector<int> owners(num_ghosts, recv_owner_pair[1]);
  owners.reserve(1);

  // Create index map
  auto imap = std::make_shared<const dolfinx::common::IndexMap>(
      topology.comm(), num_dofs, ghosts, owners);

  // Create dofmap array
  std::int32_t num_cells_on_process
      = topology.index_map(topology.dim())->size_local()
        + topology.index_map(topology.dim())->num_ghosts();

  std::vector<std::int32_t> dofmap(num_cells_on_process, 0);
  dofmap.reserve(1);
  return dolfinx::fem::DofMap(dof_layout, imap, dof_layout.block_size(), dofmap,
                              dof_layout.block_size());
};
//-----------------------------------------------------------------------------
