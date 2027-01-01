// Copyright (C) 2006-2026 Anders Logg and Garth N. Wells
//
// This file is part of DOLFINx (https://www.fenicsproject.org)
//
// SPDX-License-Identifier:    LGPL-3.0-or-later

#include "utils.h"
#include "Mesh.h"
#include "Topology.h"
#include "cell_types.h"
#include "graphbuild.h"
#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <dolfinx/common/IndexMap.h>
#include <dolfinx/common/log.h>
#include <dolfinx/common/math.h>
#include <dolfinx/common/sort.h>
#include <dolfinx/common/threading.h>
#include <dolfinx/fem/ElementDofLayout.h>
#include <dolfinx/graph/AdjacencyList.h>
#include <dolfinx/graph/partition.h>
#include <format>
#include <iterator>
#include <memory>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

using namespace dolfinx;

//-----------------------------------------------------------------------------
std::vector<std::int64_t> mesh::impl::reorder_cells(
    const graph::Reorder& reorder_fn, std::span<const double> cell_centroids,
    int gdim, std::optional<std::int32_t> max_facet_to_cell_links,
    const std::vector<CellType>& celltypes,
    const std::vector<fem::ElementDofLayout>& doflayouts,
    const std::vector<std::vector<int>>& ghost_owners,
    std::vector<std::vector<std::int64_t>>& cells,
    std::vector<std::span<std::int64_t>>& cells_v,
    std::vector<std::vector<std::int64_t>>& original_idx,
    std::optional<LocalDualGraph> local_dual_graph, int num_threads)
{
  // Build local dual graph for owned cells to (i) get list of vertices
  // on the process boundary and (ii) apply re-ordering to cells for
  // locality

  logger().info("Build local dual graphs, re-order cells, and compute process "
                "boundary vertices.");

  // Unmatched facets (process boundary candidates) per cell type: the
  // flattened, row-major vertex data and the row width (number of
  // vertices per facet), which can differ between cell types.
  std::vector<std::pair<std::vector<std::int64_t>, int>> facets;

  std::size_t cell_offset = 0;
  for (std::size_t i = 0; i < celltypes.size(); ++i)
  {
    const int num_cell_vertices = mesh::num_cell_vertices(celltypes[i]);
    const std::size_t num_owned_cells
        = cells_v[i].size() / num_cell_vertices - ghost_owners[i].size();
    const std::span<const std::int64_t> cells_v_owned(
        cells_v[i].data(), num_owned_cells * num_cell_vertices);

    // Reorder the owned cells and their 'original' indices, given the new
    // index of each cell
    auto reorder_owned
        = [&, num_cell_vertices, i](std::span<const std::int32_t> remap)
    {
      impl::reorder_list(std::span(original_idx[i].data(), remap.size()), remap,
                         num_threads);

      // `cells_v[i]` aliases `cells[i]` for 'P1 geometry', where the two
      // reorderings are the same operation on the same buffer
      impl::reorder_list(
          std::span(cells_v[i].data(), remap.size() * num_cell_vertices), remap,
          num_threads);
      if (cells_v[i].data() != cells[i].data())
      {
        impl::reorder_list(
            std::span(cells[i].data(), remap.size() * doflayouts[i].num_dofs()),
            remap, num_threads);
      }
    };

    // Sort the owned cells for locality, if they are badly ordered. This
    // speeds up building and re-ordering the dual graph. It is limited to
    // the default re-ordering, since a user-provided function may depend
    // on the order of the cells that it is given.
    if (const graph::reorder_graph_fn* fn
        = std::get_if<graph::reorder_graph_fn>(&reorder_fn);
        fn and !*fn and !local_dual_graph)
    {
      if (const std::vector<std::int32_t> order
          = vertex_order(cells_v_owned, num_cell_vertices, num_threads);
          !order.empty())
      {
        // Invert to get the new index of each cell
        std::vector<std::int32_t> remap(order.size());
        common::for_each_range(order.size(), num_threads,
                               [&order, &remap](std::size_t c0, std::size_t c1)
                               {
                                 for (std::size_t c = c0; c < c1; ++c)
                                   remap[order[c]] = c;
                               });
        reorder_owned(remap);
      }
    }

    // Build local dual graph for cell type, from the owned (non-ghost)
    // cells only
    auto [graph, unmatched_facets, max_v]
        = [&local_dual_graph, &celltypes, i, cells_v_owned,
           max_facet_to_cell_links, num_threads]()
    {
      if (local_dual_graph)
      {
        assert(celltypes.size() == 1);
        return std::move(*local_dual_graph);
      }
      auto [local, unmatched, facet_width, attached_cells]
          = build_local_dual_graph(std::span(celltypes).subspan(i, 1),
                                   {cells_v_owned}, max_facet_to_cell_links,
                                   num_threads);
      return LocalDualGraph{std::move(local), std::move(unmatched),
                            facet_width};
    }();

    // Store unmatched_facets for current cell type
    facets.emplace_back(std::move(unmatched_facets), max_v);

    // Compute graph reordering.
    const std::vector<std::int32_t> remap = std::visit(
        [cell_centroids, gdim, cell_offset, num_owned_cells, &graph,
         num_threads](const auto& fn) -> std::vector<std::int32_t>
        {
          using F = std::decay_t<decltype(fn)>;
          if constexpr (std::is_same_v<F, graph::reorder_graph_fn>)
            return fn ? fn(graph) : graph::reorder_rcm(graph, num_threads);
          else
          {
            if (!fn)
            {
              throw std::invalid_argument(
                  "Geometric cell reordering function is empty.");
            }
            return fn(
                cell_centroids.subspan(cell_offset, gdim * num_owned_cells),
                gdim);
          }
        },
        reorder_fn);
    graph = graph::AdjacencyList<std::int32_t>(0); // Free memory

    // Validate that the reordering function returned a permutation of
    // [0, num_owned_cells), since remap is used as one below (both as a
    // direct index and via reorder_list).
    if (remap.size() != num_owned_cells)
    {
      throw std::invalid_argument(
          "Cell reordering function returned the wrong number of cells.");
    }
#ifndef NDEBUG
    {
      std::vector<std::int8_t> seen(num_owned_cells, 0);
      for (std::int32_t r : remap)
      {
        if (r < 0 or static_cast<std::size_t>(r) >= num_owned_cells or seen[r])
        {
          throw std::invalid_argument(
              "Cell reordering function did not return a permutation.");
        }
        seen[r] = 1;
      }
    }
#endif

    cell_offset += gdim * num_owned_cells;

    reorder_owned(remap);
  }

  // Build list of boundary vertices from unmatched facets across all
  // cell
  if (facets.size() == 1) // Optimisation for single cell type
  {
    std::vector<std::int64_t>& vertices = facets.front().first;

    // Remove duplicated vertex indices
    dolfinx::radix_sort(vertices);
    auto [unique_end, range_end] = std::ranges::unique(vertices);
    vertices.erase(unique_end, range_end);

    // Remove -1 if it appears as first entity. This can happen in
    // mixed topology meshes where '-1' is used to pad facet data when
    // cells facets have differing numbers of vertices.
    if (!vertices.empty() and vertices.front() == -1)
      vertices.erase(vertices.begin());

    return vertices;
  }
  else
  {
    // Pack 'unmatched' facets for all cell types into a single
    // column-major array (facets0): column j holds vertex j across
    // all facets, so the multi-column sort_by_perm() overload can
    // operate directly on contiguous per-column data.
    std::size_t num_facets = std::accumulate(
        facets.begin(), facets.end(), std::size_t(0), [](std::size_t x, auto& y)
        { return x + (y.second > 0 ? y.first.size() / y.second : 0); });
    int max_v = std::ranges::max_element(facets, [](auto& a, auto& b)
                                         { return a.second < b.second; })
                    ->second;

    std::vector<std::int64_t> facets0_b(max_v * num_facets, -1);
    std::vector<std::span<std::int64_t>> facets0(max_v);
    for (int j = 0; j < max_v; ++j)
      facets0[j] = std::span(facets0_b.data() + j * num_facets, num_facets);

    {
      std::size_t row = 0;
      for (const auto& [v_data, num_v] : facets)
      {
        for (auto it = v_data.begin(); it != v_data.end(); it += num_v, ++row)
          for (int j = 0; j < num_v; ++j)
            facets0[j][row] = *std::next(it, j);
      }
    }

    // Compute row permutation
    const std::vector<std::int32_t> perm
        = dolfinx::sort_by_perm(facets0, num_threads);

    // For facets in facets0 that appear only once, store the facet
    // vertices
    std::vector<std::int64_t> vertices;

    // Number of leading valid (non -1 padding) vertices in row
    auto trim_len = [&facets0, max_v](std::int32_t row)
    {
      int n = max_v;
      while (n > 0 and facets0[n - 1][row] < 0)
        --n;
      return n;
    };

    auto it = perm.begin();
    while (it != perm.end())
    {
      std::int32_t row0 = *it;
      int n = trim_len(row0);

      // Find iterator to next facet whose leading n vertices differ
      // from row0
      auto it1 = std::find_if_not(it, perm.end(),
                                  [&facets0, row0, n](std::int32_t row)
                                  {
                                    for (int j = 0; j < n; ++j)
                                      if (facets0[j][row] != facets0[j][row0])
                                        return false;
                                    return true;
                                  });

      // If no repeated facet found, insert row0 vertices
      if (std::ranges::distance(it, it1) == 1)
      {
        for (int j = 0; j < n; ++j)
          vertices.push_back(facets0[j][row0]);
      }
      else if (std::ranges::distance(it, it1) > 2)
        throw std::runtime_error("More than two matching facets found.");

      // Advance iterator
      it = it1;
    }

    // Remove duplicate indices
    dolfinx::radix_sort(vertices);
    auto [unique_end, range_end] = std::ranges::unique(vertices);
    vertices.erase(unique_end, range_end);

    return vertices;
  }
}
//-----------------------------------------------------------------------------
std::vector<std::int64_t>
mesh::extract_topology(CellType cell_type, const fem::ElementDofLayout& layout,
                       std::span<const std::int64_t> cells)
{
  // Use ElementDofLayout to get vertex dof indices (local to a cell)
  const int num_vertices_per_cell = num_cell_vertices(cell_type);
  const int num_node_per_cell = layout.num_dofs();
  std::vector<int> local_vertices(num_vertices_per_cell);
  for (int i = 0; i < num_vertices_per_cell; ++i)
  {
    const std::vector<int>& local_index = layout.entity_dofs(0, i);
    if (local_index.size() != 1)
    {
      throw std::invalid_argument(
          "Coordinate element dof layout must have exactly one dof per "
          "vertex.");
    }
    local_vertices[i] = local_index[0];
  }

  // Extract vertices
  std::vector<std::int64_t> topology((cells.size() / num_node_per_cell)
                                     * num_vertices_per_cell);
  for (std::size_t c = 0; c < cells.size() / num_node_per_cell; ++c)
  {
    auto p = cells.subspan(c * num_node_per_cell, num_node_per_cell);
    std::span t(topology.data() + c * num_vertices_per_cell,
                num_vertices_per_cell);
    for (int j = 0; j < num_vertices_per_cell; ++j)
      t[j] = p[local_vertices[j]];
  }

  return topology;
}
//-----------------------------------------------------------------------------
bool mesh::is_vertex_dof_layout(CellType cell_type,
                                const fem::ElementDofLayout& layout)
{
  const int num_vertices_per_cell = num_cell_vertices(cell_type);
  if (layout.num_dofs() != num_vertices_per_cell)
    return false;

  for (int i = 0; i < num_vertices_per_cell; ++i)
  {
    const std::vector<int>& local_index = layout.entity_dofs(0, i);
    if (local_index.size() != 1 or local_index.front() != i)
      return false;
  }

  return true;
}
//-----------------------------------------------------------------------------
std::vector<std::int32_t> mesh::exterior_facet_indices(const Topology& topology,
                                                       int facet_type_idx,
                                                       int num_threads)
{
  if (num_threads < 1)
    throw std::invalid_argument("num_threads must be >= 1.");

  const int tdim = topology.dim();
  if (facet_type_idx < 0
      or static_cast<std::size_t>(facet_type_idx)
             >= topology.entity_types(tdim - 1).size())
  {
    throw std::out_of_range(
        "facet_type_idx out of range for Topology::entity_types(tdim - 1).");
  }

  // Facet-to-cell connectivity for each cell type that has the facet
  // type, so a facet's cells are the union of its links
  std::vector<std::shared_ptr<const graph::AdjacencyList<std::int32_t>>> f_to_c;
  const int num_cell_types = topology.entity_types(tdim).size();
  for (int j = 0; j < num_cell_types; ++j)
  {
    if (auto c = topology.connectivity({tdim - 1, facet_type_idx}, {tdim, j}))
      f_to_c.push_back(c);
  }
  if (f_to_c.empty())
  {
    throw std::runtime_error(
        "Facet to cell connectivity has not been computed.");
  }

  // Owned facets (not ghost) with only one attached cell, less those on
  // an internal inter-process boundary (sorted)
  auto facet_map = topology.index_maps(tdim - 1).at(facet_type_idx);
  std::span<const std::int32_t> interprocess
      = topology.interprocess_facets(facet_type_idx);
  return common::collect<std::int32_t>(
      facet_map->size_local(), num_threads,
      [&f_to_c, interprocess](std::int32_t f0, std::int32_t f1,
                              std::vector<std::int32_t>& facets)
      {
        for (std::int32_t f = f0; f < f1; ++f)
        {
          std::int32_t num_cells = 0;
          for (const auto& c : f_to_c)
            num_cells += c->num_links(f);
          if (num_cells == 1 and !std::ranges::binary_search(interprocess, f))
          {
            facets.push_back(f);
          }
        }
      });
}
//------------------------------------------------------------------------------
std::vector<std::int32_t> mesh::exterior_facet_indices(const Topology& topology)
{
  if (topology.entity_types(topology.dim() - 1).size() > 1)
  {
    throw std::runtime_error("Multiple facet types in mesh. Call "
                             "exterior_facet_indices with facet type index.");
  }

  return mesh::exterior_facet_indices(topology, 0);
}
//------------------------------------------------------------------------------
std::vector<std::int32_t>
mesh::compute_incident_entities(const Topology& topology,
                                std::span<const std::int32_t> entities, int d0,
                                int d1, int num_threads)
{
  if (num_threads < 1)
    throw std::invalid_argument("num_threads must be >= 1.");

  // index_map(d0)/index_map(d1) throw std::out_of_range if entities of
  // that dimension have not been created; d1's map is otherwise unused
  // here.
  auto map0 = topology.index_map(d0);
  topology.index_map(d1);

  auto e0_to_e1 = topology.connectivity(d0, d1);
  if (!e0_to_e1)
  {
    throw std::runtime_error(
        std::format("Connectivity missing: ({}, {})", d0, d1));
  }

  const std::int32_t num_entities0 = map0->size_local() + map0->num_ghosts();
  if (auto [emin, emax] = common::parallel_minmax(entities, num_threads);
      !entities.empty() and (emin < 0 or emax >= num_entities0))
  {
    throw std::out_of_range("Entity index out of range.");
  }

  const std::vector<std::int32_t> entities1
      = impl::collect_links(*e0_to_e1, entities, num_threads);
  return dolfinx::sorted_union<std::int32_t>({entities1}, num_threads);
}
//-----------------------------------------------------------------------------
