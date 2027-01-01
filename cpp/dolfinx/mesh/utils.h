// Copyright (C) 2019-2026 Garth N. Wells and Jørgen S. Dokken
//
// This file is part of DOLFINx (https://www.fenicsproject.org)
//
// SPDX-License-Identifier:    LGPL-3.0-or-later

#pragma once

#include "EntityMap.h"
#include "Mesh.h"
#include "MeshTags.h"
#include "Topology.h"
#include "graphbuild.h"
#include "types.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <basix/mdspan.h>
#include <boost/unordered/unordered_flat_map.hpp>
#include <cassert>
#include <cmath>
#include <concepts>
#include <cstdint>
#include <dolfinx/common/MPI.h>
#include <dolfinx/common/Timer.h>
#include <dolfinx/common/log.h>
#include <dolfinx/common/math.h>
#include <dolfinx/common/sort.h>
#include <dolfinx/common/threading.h>
#include <dolfinx/graph/AdjacencyList.h>
#include <dolfinx/graph/ordering.h>
#include <dolfinx/graph/partition.h>
#include <dolfinx/graph/sfc.h>
#include <exception>
#include <format>
#include <functional>
#include <iterator>
#include <memory>
#include <mpi.h>
#include <numeric>
#include <optional>
#include <ranges>
#include <span>
#include <stdexcept>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

/// @file utils.h
/// @brief Functions supporting mesh operations

namespace dolfinx::fem
{
class ElementDofLayout;
}

namespace dolfinx::mesh
{
enum class CellType : std::int8_t;

namespace impl
{
/// @brief Re-order the nodes of a fixed-degree adjacency list.
/// @param[in,out] list Fixed-degree adjacency list stored row-major.
/// Degree is equal to `list.size() / nodemap.size()`.
/// @param[in] nodemap Map from old to new index, i.e. for an old index
/// `i` the new index is `nodemap[i]`.
/// @param[in] num_threads Number of threads. Must be >= 1.
/// @throws std::invalid_argument If `num_threads < 1`.
template <typename T>
void reorder_list(std::span<T> list, std::span<const std::int32_t> nodemap,
                  int num_threads)
{
  if (num_threads < 1)
    throw std::invalid_argument("num_threads must be >= 1.");
  if (nodemap.empty())
    return;

  assert(list.size() % nodemap.size() == 0);
  const std::size_t degree = list.size() / nodemap.size();
  std::unique_ptr<T[]> orig = std::make_unique_for_overwrite<T[]>(list.size());
  common::for_each_range(
      list.size(), num_threads, [&list, &orig](std::size_t i0, std::size_t i1)
      { std::ranges::copy(list.subspan(i0, i1 - i0), orig.get() + i0); });
  common::for_each_range(
      nodemap.size(), num_threads,
      [&list, &orig, nodemap, degree](std::size_t n0, std::size_t n1)
      {
        for (std::size_t n = n0; n < n1; ++n)
        {
          std::copy_n(orig.get() + n * degree, degree,
                      list.begin() + nodemap[n] * degree);
        }
      });
}

/// @brief Set `x` to `max(x, v)`.
///
/// The final value does not depend on the order of the calls.
/// @param[in,out] x Value to update.
/// @param[in] v Candidate value.
/// @param[in] atomic Update atomically (relaxed order), for when other
/// threads may update `x` at the same time.
inline void update_max(std::int32_t& x, std::int32_t v, bool atomic)
{
  if (!atomic)
  {
    x = std::max(x, v);
    return;
  }

  std::atomic_ref<std::int32_t> a(x);
  std::int32_t current = a.load(std::memory_order_relaxed);
  while (current < v
         and !a.compare_exchange_weak(current, v, std::memory_order_relaxed))
  {
  }
}

/// @brief Collect the links of a list of nodes.
/// @param[in] graph Graph to read the links from.
/// @param[in] nodes Nodes of `graph` to collect the links of.
/// @param[in] num_threads Number of threads to use. Must be >= 1.
/// @return Links of each node in `nodes`, concatenated in `nodes` order.
/// Repeated links are kept.
inline std::vector<std::int32_t>
collect_links(const graph::AdjacencyList<std::int32_t>& graph,
              std::span<const std::int32_t> nodes, int num_threads)
{
  return common::collect<std::int32_t>(
      nodes.size(), num_threads,
      [&graph, nodes](std::size_t i0, std::size_t i1,
                      std::vector<std::int32_t>& links)
      {
        for (std::int32_t node : nodes.subspan(i0, i1 - i0))
        {
          std::span<const std::int32_t> l = graph.links(node);
          links.insert(links.end(), l.begin(), l.end());
        }
      });
}

/// @brief Compute the coordinates of the vertices of boundary facets,
/// and the entities of a given type attached to the facets.
///
/// Facets of a type that has no entities of the given type are skipped.
/// The coordinates of a vertex are read from a cell of a facet that
/// holds it, so the vertex-to-cell connectivity is not needed.
///
/// @pre The facets must be on the boundary of the mesh.
///
/// @param[in] mesh Mesh to compute the vertex coordinates for.
/// @param[in] dim Topological dimension of the entities.
/// @param[in] entity_type_idx Index of the entity type in
/// `Topology::entity_types(dim)`.
/// @param[in] facets Boundary facets of each facet type, in
/// `Topology::entity_types(tdim - 1)` order. Each list
/// must be sorted and unique.
/// @param[in] num_threads Number of threads to use. Must be >= 1.
/// @return (0) Entities of type `(dim, entity_type_idx)` attached to the
/// boundary facets (sorted), (1) vertex coordinates (shape is `(3,
/// num_vertices)`) and (2) map from vertex in the full mesh to the
/// position in the vertex coordinates array (set to -1 if vertex in
/// full mesh is not in the coordinate array).
template <std::floating_point T>
std::tuple<std::vector<std::int32_t>, std::vector<T>, std::vector<std::int32_t>>
compute_vertex_coords_boundary(
    const mesh::Mesh<T>& mesh, int dim, int entity_type_idx,
    const std::vector<std::vector<std::int32_t>>& facets, int num_threads)
{
  auto topology = mesh.topology();
  assert(topology);
  const int tdim = topology->dim();
  if (dim == tdim)
  {
    throw std::invalid_argument(
        "Cannot use mesh::locate_entities_boundary (boundary) for cells.");
  }
  const int num_facet_types = topology->entity_types(tdim - 1).size();
  assert(std::ssize(facets) == num_facet_types);

  mesh.topology_mutable()->create_connectivity(tdim - 1, 0, num_threads);
  mesh.topology_mutable()->create_connectivity(tdim - 1, tdim, num_threads);

  // Sorted entities attached to the boundary facets
  std::vector<std::int32_t> entities;
  if (dim == tdim - 1)
    entities = facets[entity_type_idx];
  else
  {
    mesh.topology_mutable()->create_connectivity(tdim - 1, dim, num_threads);
    std::vector<std::vector<std::int32_t>> links;
    for (int i = 0; i < num_facet_types; ++i)
    {
      auto f_to_e
          = topology->connectivity({tdim - 1, i}, {dim, entity_type_idx});
      assert(f_to_e);
      links.push_back(collect_links(*f_to_e, facets[i], num_threads));
    }
    entities = dolfinx::sorted_union(
        std::vector<std::span<const std::int32_t>>(links.begin(), links.end()),
        num_threads);
  }

  // Geometry node of each boundary vertex, temporarily held in
  // `vertex_to_pos`. It is read from a cell of a boundary facet that
  // holds the vertex. The cells share the node, unless the geometry is
  // discontinuous. Keep the highest node, so the result does not depend
  // on the number of threads.
  const std::int32_t num_vertices = topology->index_map(0)->size_local()
                                    + topology->index_map(0)->num_ghosts();
  std::vector<std::int32_t> vertex_to_pos(num_vertices, -1);
  const int num_cell_types = topology->entity_types(tdim).size();
  for (int i = 0; i < num_facet_types; ++i)
  {
    // Facets of another type hold none of the entities
    if (dim == tdim - 1 and i != entity_type_idx)
      continue;

    const std::span<const std::int32_t> facets_i(facets[i]);
    auto f_to_v = topology->connectivity({tdim - 1, i}, {0, 0});
    assert(f_to_v);
    // Atomic updates are needed only if the loop over facets is split
    const bool atomic
        = common::num_sub_ranges(facets_i.size(), num_threads) > 1;
    for (int j = 0; j < num_cell_types; ++j)
    {
      // Null when the cell type does not have the facet type
      auto f_to_c = topology->connectivity({tdim - 1, i}, {tdim, j});
      if (!f_to_c)
        continue;

      auto c_to_v = topology->connectivity({tdim, j}, {0, 0});
      assert(c_to_v);
      auto x_dofmap = mesh.geometry().dofmaps().at(j);
      common::for_each_range(
          facets_i.size(), num_threads,
          [facets_i, &f_to_v, &f_to_c, &c_to_v, x_dofmap, &vertex_to_pos,
           atomic](std::size_t i0, std::size_t i1)
          {
            for (std::int32_t f : facets_i.subspan(i0, i1 - i0))
            {
              if (f_to_c->num_links(f) == 0)
                continue;

              const std::int32_t c = f_to_c->links(f).front();
              std::span<const std::int32_t> cell_vertices = c_to_v->links(c);
              for (std::int32_t v : f_to_v->links(f))
              {
                auto it = std::ranges::find(cell_vertices, v);
                assert(it != cell_vertices.end());
                const std::size_t local_pos
                    = std::ranges::distance(cell_vertices.begin(), it);
                update_max(vertex_to_pos[v], x_dofmap(c, local_pos), atomic);
              }
            }
          });
    }
  }

  // Sorted boundary vertices
  const std::vector<std::int32_t> vertices = common::collect<std::int32_t>(
      num_vertices, num_threads,
      [&vertex_to_pos](std::int32_t v0, std::int32_t v1,
                       std::vector<std::int32_t>& marked)
      {
        for (std::int32_t v = v0; v < v1; ++v)
        {
          if (vertex_to_pos[v] >= 0)
            marked.push_back(v);
        }
      });

  // Coordinates of each boundary vertex, read from its geometry node
  std::span<const T> x_nodes = mesh.geometry().x();
  std::vector<T> x_vertices(3 * vertices.size());
  common::for_each_range(vertices.size(), num_threads,
                         [&vertices, &vertex_to_pos, &x_vertices,
                          x_nodes](std::size_t i0, std::size_t i1)
                         {
                           for (std::size_t i = i0; i < i1; ++i)
                           {
                             const std::int32_t v = vertices[i];
                             const std::size_t pos = 3 * vertex_to_pos[v];
                             for (std::size_t j = 0; j < 3; ++j)
                               x_vertices[j * vertices.size() + i]
                                   = x_nodes[pos + j];
                             vertex_to_pos[v] = i;
                           }
                         });

  return {std::move(entities), std::move(x_vertices), std::move(vertex_to_pos)};
}

/// @brief Select the candidate entities all of whose vertices are
/// marked.
///
/// @param[in] entities Candidate entities.
/// @param[in] e_to_v Entity-to-vertex connectivity.
/// @param[in] is_marked `is_marked(v)` is `true` if vertex `v` is
/// marked.
/// @param[in] num_threads Number of threads to use. Must be >= 1.
/// @return Selected entities, in candidate order.
template <std::ranges::random_access_range R, typename M>
std::vector<std::int32_t>
select_marked_entities(const R& entities,
                       const graph::AdjacencyList<std::int32_t>& e_to_v,
                       const M& is_marked, int num_threads)
{
  return common::collect<std::int32_t>(
      std::ranges::size(entities), num_threads,
      [&entities, &e_to_v, &is_marked](std::int64_t i0, std::int64_t i1,
                                       std::vector<std::int32_t>& selected)
      {
        for (std::int64_t i = i0; i < i1; ++i)
        {
          const std::int32_t e = entities[i];
          if (std::ranges::all_of(e_to_v.links(e), is_marked))
            selected.push_back(e);
        }
      });
}

} // namespace impl

/// @brief Compute the indices of all exterior facets that are owned by
/// the caller.
///
/// An exterior facet (co-dimension 1) is one that is connected globally
/// to only one cell of co-dimension 0).
///
/// @note Not collective.
/// @pre `topology.create_connectivity(tdim - 1, tdim)` and
/// `topology.create_entities(tdim - 1)` (which populates the
/// interprocess facets used to distinguish an exterior facet from an
/// inter-process one) must already have been called.
///
/// @param[in] topology Mesh topology.
/// @param[in] facet_type_idx The index of the facet type in
/// Topology::entity_types(facet_dim)
/// @param[in] num_threads Number of threads to use. Must be >= 1.
/// @return Sorted list of owned facet indices that are exterior facets
/// of the mesh.
std::vector<std::int32_t> exterior_facet_indices(const Topology& topology,
                                                 int facet_type_idx,
                                                 int num_threads = 1);

/// @brief Compute the indices of all exterior facets that are owned by
/// the caller.
///
/// An exterior facet (co-dimension 1) is one that is connected globally
/// to only one cell of co-dimension 0).
///
/// @note Not collective.
/// @pre `topology.create_connectivity(tdim - 1, tdim)` and
/// `topology.create_entities(tdim - 1)` (which populates the
/// interprocess facets used to distinguish an exterior facet from an
/// inter-process one) must already have been called.
///
/// @deprecated Use the overload that takes a facet type index.
///
/// @param[in] topology Mesh topology.
/// @return Sorted list of owned facet indices that are exterior facets
/// of the mesh.
[[deprecated("Use exterior_facet_indices(topology, facet_type_idx) instead.")]]
std::vector<std::int32_t> exterior_facet_indices(const Topology& topology);

namespace impl
{
/// @brief Find a mesh's process boundary vertices, reordering cells for
/// locality as a side effect.
///
/// Logically this function only finds the vertices that may be shared
/// with another process (from the facets unmatched by another local
/// cell), which requires building the local dual graph. Since that is
/// the same graph a cell reorder (e.g. for cache locality) is computed
/// from, this function also applies `reorder_fn` to it and reorders
/// `cells`, `cells_v` and `original_idx` **in place**, to avoid
/// building the graph twice. `reorder_fn` is therefore required even
/// though it plays no part in finding boundary vertices -- it is
/// bundled in because the two computations share the same dual graph.
///
/// @param[in] reorder_fn Cell reordering function. A graph reordering
/// function is applied to the local dual graph; a geometric reordering
/// function is applied to cell centroids.
/// @param[in] cell_centroids Centroids of cells, grouped by cell type.
/// @param[in] gdim Number of coordinate components in cell_centroids.
/// @param[in] max_facet_to_cell_links Maximum number of cells a facet can be
/// connected to.
/// @param[in] celltypes List of celltypes in mesh.
/// @param[in] doflayouts List of DOF layouts in mesh.
/// @param[in] ghost_owners List of ghost owner per cell per celltype.
/// @param[in,out] cells List of cells per celltype. Reordered during the
/// call.
/// @param[in,out] cells_v List of vertices (no higher order nodes) of
/// cell per celltype. Reordered during the call. `cells_v[i]` may alias
/// `cells[i]` ('P1 geometry'), in which case it is reordered once only.
/// @param[in,out] original_idx Contains the permutation applied to the
/// cells per celltype.
/// @param[in] local_dual_graph Previously built graph and unmatched facets
/// for a single cell type with unchanged owned cell order, if available.
/// @param[in] num_threads Number of threads to use. Must be >= 1.
/// @return Boundary vertices (for all cell types).
std::vector<std::int64_t>
reorder_cells(const graph::Reorder& reorder_fn,
              std::span<const double> cell_centroids, int gdim,
              std::optional<std::int32_t> max_facet_to_cell_links,
              const std::vector<CellType>& celltypes,
              const std::vector<fem::ElementDofLayout>& doflayouts,
              const std::vector<std::vector<int>>& ghost_owners,
              std::vector<std::vector<std::int64_t>>& cells,
              std::vector<std::span<std::int64_t>>& cells_v,
              std::vector<std::vector<std::int64_t>>& original_idx,
              std::optional<LocalDualGraph> local_dual_graph, int num_threads);
} // namespace impl

/// @brief Extract topology from cell data, i.e. extract cell vertices.
/// @param[in] cell_type Cell shape.
/// @param[in] layout Layout of geometry 'degrees-of-freedom' on the
/// reference cell.
/// @param[in] cells List of 'nodes' for each cell using global indices.
/// The layout must be consistent with `layout`.
/// @return Cell topology. The global indices will, in general, have
/// 'gaps' due to mid-side and other higher-order nodes being removed
/// from the input `cell`.
std::vector<std::int64_t> extract_topology(CellType cell_type,
                                           const fem::ElementDofLayout& layout,
                                           std::span<const std::int64_t> cells);

/// @brief Check if ::extract_topology is the identity operation for a
/// dof layout, i.e. the cell 'nodes' are exactly the cell vertices, in
/// vertex order ('P1 geometry').
///
/// When this holds, cell node data can be used directly as cell
/// topology, without the copy that ::extract_topology performs.
///
/// @param[in] cell_type Cell shape.
/// @param[in] layout Layout of geometry 'degrees-of-freedom' on the
/// reference cell.
/// @return `true` if the cell 'nodes' are the cell vertices.
bool is_vertex_dof_layout(CellType cell_type,
                          const fem::ElementDofLayout& layout);

namespace impl
{
/// @brief Apply a kernel to contiguous chunks of entities, using
/// multiple threads.
///
/// `f(xdofs_chunk, out_chunk)` is called once per thread with
/// non-overlapping chunks. See common::for_each_range.
///
/// @param[in] xdofs Geometry dofs of each entity, shape `(out.size() /
/// bs, num_xdofs)`.
/// @param[in] num_xdofs Number of geometry dofs per entity.
/// @param[in,out] out Output, `bs` values per entity.
/// @param[in] bs Number of output values per entity.
/// @param[in] num_threads Maximum number of threads to use. Must be
/// >= 1.
/// @param[in] f Kernel. Must be safe to call concurrently on
/// non-overlapping chunks.
template <typename T,
          std::invocable<std::span<const std::int32_t>, std::span<T>> F>
void for_each_chunk(std::span<const std::int32_t> xdofs, std::size_t num_xdofs,
                    std::span<T> out, std::size_t bs, int num_threads,
                    const F& f)
{
  common::for_each_range(
      out.size() / bs, num_threads,
      [xdofs, num_xdofs, out, bs, &f](std::int64_t e0, std::int64_t e1)
      {
        f(xdofs.subspan(e0 * num_xdofs, (e1 - e0) * num_xdofs),
          out.subspan(e0 * bs, (e1 - e0) * bs));
      });
}
} // namespace impl

/// @brief Compute greatest distance between any two geometry nodes of
/// the mesh entities (`h`).
///
/// @note For a straight-sided (affine) mesh the geometry nodes of an
/// entity are exactly its vertices. For a curved (higher-order) mesh
/// all geometry nodes of the entity are used, not only its vertices.
///
/// @param[in] mesh Mesh that the entities belong to.
/// @param[in] entities Indices (local to process) of entities to
/// compute `h` for.
/// @param[in] dim Topological dimension of the entities.
/// @param[in] num_threads Number of threads to use. Must be >= 1.
/// @returns Greatest distance between any two geometry nodes, `h[i]`
/// corresponds to the entity `entities[i]`.
template <std::floating_point T>
std::vector<T> h(const Mesh<T>& mesh, std::span<const std::int32_t> entities,
                 int dim, int num_threads = 1)
{
  if (num_threads < 1)
    throw std::invalid_argument("num_threads must be >= 1.");

  if (entities.empty())
    return std::vector<T>();
  if (dim == 0)
    return std::vector<T>(entities.size(), 0);

  // Get the geometry dofs for the vertices of each entity
  const auto [vertex_xdofs, xdof_shape]
      = entities_to_geometry(mesh, dim, entities, false, num_threads);

  // Compute greatest distance between any two nodes of each entity.
  // Takes the sqrt of the greatest squared distance, which is the
  // same value as the greatest sqrt.
  auto compute_h
      = [x = mesh.geometry().x(), num_xdofs = xdof_shape[1]](
            std::span<const std::int32_t> xdofs, std::span<T> h_chunk)
  {
    for (std::size_t e = 0; e < h_chunk.size(); ++e)
    {
      std::span<const std::int32_t> e_xdofs
          = xdofs.subspan(e * num_xdofs, num_xdofs);
      T d2_max = 0;
      for (std::size_t i = 0; i < e_xdofs.size(); ++i)
      {
        std::span<const T, 3> p0(x.data() + 3 * e_xdofs[i], 3);
        for (std::size_t j = i + 1; j < e_xdofs.size(); ++j)
        {
          std::span<const T, 3> p1(x.data() + 3 * e_xdofs[j], 3);
          T d2 = 0;
          for (std::size_t k = 0; k < 3; ++k)
            d2 += (p0[k] - p1[k]) * (p0[k] - p1[k]);
          d2_max = std::max(d2_max, d2);
        }
      }
      h_chunk[e] = std::sqrt(d2_max);
    }
  };

  assert(dim > 0);
  std::vector<T> h(entities.size());
  impl::for_each_chunk(vertex_xdofs, xdof_shape[1], std::span(h), 1,
                       num_threads, compute_h);
  return h;
}

/// @brief Compute normal to given cell (viewed as embedded in 3D).
/// @param[in] mesh Mesh that the entities belong to.
/// @param[in] dim Topological dimension of the entities.
/// @param[in] entities Indices (local to process) of entities to
/// compute normals for.
/// @param[in] num_threads Number of threads to use. Must be >= 1.
/// @returns The entity normals. The shape is `(entities.size(), 3)` and
/// the storage is row-major.
template <std::floating_point T>
std::vector<T> cell_normals(const Mesh<T>& mesh, int dim,
                            std::span<const std::int32_t> entities,
                            int num_threads = 1)
{
  if (num_threads < 1)
    throw std::invalid_argument("num_threads must be >= 1.");

  if (entities.empty())
    return std::vector<T>();

  auto topology = mesh.topology();
  assert(topology);
  if (topology->cell_type() == CellType::prism and dim == 2)
  {
    throw std::invalid_argument(
        "Cell normal computation for prism cells not yet supported.");
  }

  const CellType type = cell_entity_type(topology->cell_type(), dim, 0);
  if (type == CellType::interval and mesh.geometry().dim() > 2)
    throw std::invalid_argument("Interval cell normal undefined in 3D.");
  if (type != CellType::interval and type != CellType::triangle
      and type != CellType::quadrilateral)
  {
    throw std::invalid_argument(
        "cell_normal not supported for this cell type.");
  }

  // Find geometry nodes for topology entities
  const auto [geometry_entities, eshape]
      = entities_to_geometry(mesh, dim, entities, false, num_threads);

  // Compute normal of each entity: the tangent rotated
  // counter-clockwise for intervals, otherwise the cross product of the
  // first two edges.
  // TODO: check the quadrilateral case
  auto compute_normals
      = [x = mesh.geometry().x(), type, num_xdofs = eshape[1]](
            std::span<const std::int32_t> xdofs, std::span<T> n_chunk)
  {
    for (std::size_t i = 0; i < n_chunk.size() / 3; ++i)
    {
      std::span<const std::int32_t> e_xdofs
          = xdofs.subspan(i * num_xdofs, num_xdofs);
      std::span<const T, 3> p0(x.data() + 3 * e_xdofs[0], 3);
      std::span<const T, 3> p1(x.data() + 3 * e_xdofs[1], 3);
      std::array<T, 3> dp1;
      std::ranges::transform(p1, p0, dp1.begin(), std::minus<T>());

      std::span<T, 3> ni(n_chunk.data() + 3 * i, 3);
      if (type == CellType::interval)
      {
        T norm = std::sqrt(dp1[0] * dp1[0] + dp1[1] * dp1[1]);
        ni[0] = -dp1[1] / norm;
        ni[1] = dp1[0] / norm;
        ni[2] = 0;
      }
      else
      {
        std::span<const T, 3> p2(x.data() + 3 * e_xdofs[2], 3);
        std::array<T, 3> dp2;
        std::ranges::transform(p2, p0, dp2.begin(), std::minus<T>());
        std::array<T, 3> c = math::cross(dp1, dp2);
        T norm = std::sqrt(c[0] * c[0] + c[1] * c[1] + c[2] * c[2]);
        std::ranges::transform(c, ni.begin(),
                               [norm](T a) -> T { return a / norm; });
      }
    }
  };

  std::vector<T> n(entities.size() * 3);
  impl::for_each_chunk(geometry_entities, eshape[1], std::span(n), 3,
                       num_threads, compute_normals);
  return n;
}

/// @brief Compute the midpoints for mesh entities of a given dimension.
///
/// The midpoint is the mean of all geometry nodes of the entity. For a
/// straight-sided (affine) mesh this is the mean of its vertices; for a
/// curved (higher-order) mesh it also includes the non-vertex geometry
/// nodes.
///
/// @param[in] mesh Mesh that the entities belong to.
/// @param[in] dim Topological dimension of the entities.
/// @param[in] entities Indices (local to process) of entities to
/// compute midpoints for.
/// @param[in] num_threads Number of threads to use. Must be >= 1.
/// @returns The entity midpoints. The shape is `(entities.size(), 3)`
/// and the storage is row-major.
template <std::floating_point T>
std::vector<T> compute_midpoints(const Mesh<T>& mesh, int dim,
                                 std::span<const std::int32_t> entities,
                                 int num_threads = 1)
{
  if (num_threads < 1)
    throw std::invalid_argument("num_threads must be >= 1.");

  if (entities.empty())
    return std::vector<T>();

  std::span<const T> x = mesh.geometry().x();

  // Build map from entity -> geometry dof
  const auto [e_to_g, eshape]
      = entities_to_geometry(mesh, dim, entities, false, num_threads);

  // Compute midpoints of the entities in xdofs
  auto compute_midpoints_chunk
      = [x, num_xdofs = eshape[1], size = static_cast<T>(eshape[1])](
            std::span<const std::int32_t> xdofs, std::span<T> x_mid_chunk)
  {
    for (std::size_t e = 0; e < x_mid_chunk.size() / 3; ++e)
    {
      std::span<T, 3> p(x_mid_chunk.data() + 3 * e, 3);
      for (std::int32_t row : xdofs.subspan(e * num_xdofs, num_xdofs))
      {
        std::span<const T, 3> xg(x.data() + 3 * row, 3);
        std::ranges::transform(p, xg, p.begin(),
                               [size](T a, T b) -> T { return a + b / size; });
      }
    }
  };

  std::vector<T> x_mid(entities.size() * 3, 0);
  impl::for_each_chunk(e_to_g, eshape[1], std::span(x_mid), 3, num_threads,
                       compute_midpoints_chunk);

  return x_mid;
}

namespace impl
{
/// @brief The coordinates for all 'vertices' in the mesh.
/// @param[in] mesh Mesh to compute the vertex coordinates for.
/// @param[in] num_threads Number of threads to use. Must be >= 1.
/// @return The vertex coordinates. The shape is `(3, num_vertices)` and
/// the `jth` column hold the coordinates of vertex `j`.
template <std::floating_point T>
std::pair<std::vector<T>, std::array<std::size_t, 2>>
compute_vertex_coords(const mesh::Mesh<T>& mesh, int num_threads)
{
  auto topology = mesh.topology();
  assert(topology);
  const int tdim = topology->dim();

  // Get all vertex 'node' indices. Cells sharing a vertex share its
  // node, unless the geometry is discontinuous. Keep the highest node, so
  // the result does not depend on the number of threads.
  const std::int32_t num_vertices = topology->index_map(0)->size_local()
                                    + topology->index_map(0)->num_ghosts();
  std::vector<std::int32_t> vertex_to_node(num_vertices);
  const int num_cell_types = topology->entity_types(tdim).size();
  for (int cell_type_idx = 0; cell_type_idx < num_cell_types; ++cell_type_idx)
  {
    auto x_dofmap = mesh.geometry().dofmaps().at(cell_type_idx);
    auto c_to_v = topology->connectivity({tdim, cell_type_idx}, {0, 0});
    assert(c_to_v);
    // Atomic updates are needed only if the loop over cells is split
    const bool atomic
        = common::num_sub_ranges(c_to_v->num_nodes(), num_threads) > 1;
    common::for_each_range(
        c_to_v->num_nodes(), num_threads,
        [x_dofmap, &c_to_v, &vertex_to_node, atomic](std::int64_t c0,
                                                     std::int64_t c1)
        {
          for (std::int64_t c = c0; c < c1; ++c)
          {
            auto x_dofs = md::submdspan(x_dofmap, c, md::full_extent);
            std::span<const std::int32_t> vertices = c_to_v->links(c);
            for (std::size_t i = 0; i < vertices.size(); ++i)
              update_max(vertex_to_node[vertices[i]], x_dofs[i], atomic);
          }
        });
  }

  // Pack coordinates of vertices
  std::span<const T> x_nodes = mesh.geometry().x();
  std::vector<T> x_vertices(3 * vertex_to_node.size(), 0.0);
  common::for_each_range(
      vertex_to_node.size(), num_threads,
      [&vertex_to_node, &x_vertices, x_nodes](std::size_t i0, std::size_t i1)
      {
        const std::size_t n = vertex_to_node.size();
        for (std::size_t i = i0; i < i1; ++i)
        {
          const std::size_t pos = 3 * vertex_to_node[i];
          for (std::size_t j = 0; j < 3; ++j)
            x_vertices[j * n + i] = x_nodes[pos + j];
        }
      });

  return {std::move(x_vertices), {3, vertex_to_node.size()}};
}

} // namespace impl

/// Requirements on function for geometry marking
template <typename Fn, typename T>
concept MarkerFn = std::is_invocable_r<
    std::vector<std::int8_t>, Fn,
    md::mdspan<const T,
               md::extents<std::size_t, 3, md::dynamic_extent>>>::value;

/// @brief Compute indices of all mesh entities that evaluate to true
/// for the provided geometric marking function.
///
/// An entity is considered marked if the marker function evaluates to true
/// for all of its vertices.
///
/// @note Collective.
///
/// @param[in] mesh Mesh to mark entities on.
/// @param[in] dim Topological dimension of the entities to be
/// considered.
/// @param[in] marker Marking function, returns `true` for a point that
/// is 'marked', and `false` otherwise.
/// @param[in] entity_type_idx The index of the entity type in
/// Topology::entity_types(dim)
/// @param[in] num_threads Number of threads to use, except for
/// `marker`, which is called once. Must be >= 1.
/// @returns List of marked entity indices, including any ghost indices
/// (indices local to the process).
template <std::floating_point T, MarkerFn<T> U>
std::vector<std::int32_t> locate_entities(const Mesh<T>& mesh, int dim,
                                          U marker, int entity_type_idx,
                                          int num_threads = 1)
{
  if (num_threads < 1)
    throw std::invalid_argument("num_threads must be >= 1.");

  using cmdspan3x_t
      = md::mdspan<const T, md::extents<std::size_t, 3, md::dynamic_extent>>;

  // Run marker function on vertex coordinates
  const auto [xdata, xshape] = impl::compute_vertex_coords(mesh, num_threads);

  cmdspan3x_t x(xdata.data(), xshape);
  const std::vector<std::int8_t> marked = marker(x);
  if (marked.size() != x.extent(1))
    throw std::invalid_argument("Length of array of markers is wrong.");

  auto topology = mesh.topology();
  assert(topology);
  const int tdim = topology->dim();

  if (entity_type_idx < 0
      or static_cast<std::size_t>(entity_type_idx)
             >= topology->entity_types(dim).size())
  {
    throw std::out_of_range(
        "entity_type_idx out of range for Topology::entity_types(dim).");
  }

  mesh.topology_mutable()->create_entities(dim, num_threads);
  if (dim < tdim)
    mesh.topology_mutable()->create_connectivity(dim, 0, num_threads);

  // Entities of dimension 'dim' with all vertices marked
  auto e_to_v = topology->connectivity({dim, entity_type_idx}, {0, 0});
  assert(e_to_v);
  return impl::select_marked_entities(
      std::views::iota(std::int32_t(0), e_to_v->num_nodes()), *e_to_v,
      [&marked](std::int32_t v) { return marked[v] != 0; }, num_threads);
}

/// @brief Compute indices of all mesh entities that evaluate to true
/// for the provided geometric marking function.
///
/// An entity is considered marked if the marker function evaluates to true
/// for all of its vertices.
///
/// @note Collective.
///
/// @deprecated Use the overload that takes an entity type index.
///
/// @param[in] mesh Mesh to mark entities on.
/// @param[in] dim Topological dimension of the entities to be
/// considered.
/// @param[in] marker Marking function, returns `true` for a point that
/// is 'marked', and `false` otherwise.
/// @returns List of marked entity indices, including any ghost indices
/// (indices local to the process).
template <std::floating_point T, MarkerFn<T> U>
[[deprecated(
    "Use locate_entities(mesh, dim, marker, entity_type_idx) instead.")]]
std::vector<std::int32_t> locate_entities(const Mesh<T>& mesh, int dim,
                                          U marker)
{
  const int num_entity_types = mesh.topology()->entity_types(dim).size();
  if (num_entity_types > 1)
  {
    throw std::runtime_error(
        "Multiple entity types of this dimension. Specify entity type index");
  }
  return locate_entities(mesh, dim, marker, 0);
}

/// @brief Compute indices of all mesh entities that are attached to an
/// owned boundary facet and evaluate to true for the provided geometric
/// marking function.
///
/// An entity is considered marked if the marker function evaluates to
/// true for all of its vertices.
///
/// @note Collective.
///
/// @note For vertices and edges, in parallel this function will not
/// necessarily mark all entities that are on the exterior boundary. For
/// example, it is possible for a process to have a vertex that lies on
/// the boundary without any of the attached facets being a boundary
/// facet. When used to find degrees-of-freedom, e.g. using
/// fem::locate_dofs_topological, the function that uses the data
/// returned by this function must typically perform some parallel
/// communication.
///
/// @param[in] mesh Mesh to mark entities on.
/// @param[in] dim Topological dimension of the entities to be
/// considered. Must be less than the topological dimension of the mesh.
/// @param[in] marker Marking function, returns `true` for a point that
/// is 'marked', and `false` otherwise.
/// @param[in] entity_type_idx The index of the entity type in
/// Topology::entity_types(dim).
/// @param[in] num_threads Number of threads to use, except for
/// `marker`, which is called once. Must be >= 1.
/// @returns Sorted list of marked entity indices (indices local to the
/// process); may include ghost entities attached to an owned boundary
/// facet.
template <std::floating_point T, MarkerFn<T> U>
std::vector<std::int32_t>
locate_entities_boundary(const Mesh<T>& mesh, int dim, U marker,
                         int entity_type_idx, int num_threads = 1)
{
  if (num_threads < 1)
    throw std::invalid_argument("num_threads must be >= 1.");

  auto topology = mesh.topology();
  assert(topology);
  int tdim = topology->dim();
  if (dim == tdim)
  {
    throw std::invalid_argument(
        "Cannot use mesh::locate_entities_boundary (boundary) for cells.");
  }
  if (entity_type_idx < 0
      or static_cast<std::size_t>(entity_type_idx)
             >= topology->entity_types(dim).size())
  {
    throw std::out_of_range(
        "entity_type_idx out of range for Topology::entity_types(dim).");
  }

  // Compute list of boundary facets of each facet type
  mesh.topology_mutable()->create_entities(tdim - 1, num_threads);
  mesh.topology_mutable()->create_connectivity(tdim - 1, tdim, num_threads);
  std::vector<std::vector<std::int32_t>> boundary_facets;
  for (std::size_t i = 0; i < topology->entity_types(tdim - 1).size(); ++i)
  {
    boundary_facets.push_back(
        exterior_facet_indices(*topology, i, num_threads));
  }
  mesh.topology_mutable()->create_entities(dim, num_threads);

  using cmdspan3x_t
      = md::mdspan<const T, md::extents<std::size_t, 3, md::dynamic_extent>>;

  // Run marker function on the vertex coordinates
  auto [facet_entities, xdata, vertex_to_pos]
      = impl::compute_vertex_coords_boundary(mesh, dim, entity_type_idx,
                                             boundary_facets, num_threads);
  cmdspan3x_t x(xdata.data(), 3, xdata.size() / 3);
  std::vector<std::int8_t> marked = marker(x);
  if (marked.size() != x.extent(1))
    throw std::invalid_argument("Length of array of markers is wrong.");

  // Boundary entities with all vertices marked
  auto e_to_v = topology->connectivity({dim, entity_type_idx}, {0, 0});
  assert(e_to_v);
  return impl::select_marked_entities(
      facet_entities, *e_to_v, [&marked, &vertex_to_pos](std::int32_t v)
      { return marked[vertex_to_pos[v]] != 0; }, num_threads);
}

/// @brief Compute indices of all mesh entities that are attached to an
/// owned boundary facet and evaluate to true for the provided geometric
/// marking function.
///
/// See the overload with `entity_type_idx`. This overload is for
/// dimensions with one entity type only.
///
/// @note Collective.
///
/// @param[in] mesh Mesh to mark entities on.
/// @param[in] dim Topological dimension of the entities to be
/// considered. Must be less than the topological dimension of the mesh.
/// @param[in] marker Marking function, returns `true` for a point that
/// is 'marked', and `false` otherwise.
/// @returns Sorted list of marked entity indices (indices local to the
/// process); may include ghost entities attached to an owned boundary
/// facet.
template <std::floating_point T, MarkerFn<T> U>
std::vector<std::int32_t> locate_entities_boundary(const Mesh<T>& mesh, int dim,
                                                   U marker)
{
  // Cells (dim == tdim) are rejected by the called overload
  auto topology = mesh.topology();
  assert(topology);
  if (dim != topology->dim() and topology->entity_types(dim).size() > 1)
  {
    throw std::runtime_error(
        "Multiple entity types of this dimension. Specify entity type index");
  }
  return locate_entities_boundary(mesh, dim, std::move(marker), 0);
}

/// @brief Compute the geometry degrees of freedom associated with
/// the closure of a given set of cell entities.
///
/// @param[in] mesh The mesh.
/// @param[in] dim Topological dimension of the entities of interest.
/// @param[in] entities Entity indices (local to process).
/// @param[in] permute If `true`, permute the DOFs such that they are
/// consistent with the orientation of `dim`-dimensional mesh entities.
/// @param[in] num_threads Number of threads to use. Must be >= 1.
/// @return Geometry DOFs associated with the closure of each entity in
/// `entities` and the shape. The shape is `(num_entities,
/// num_xdofs_per_entity)` and the storage is row-major. The index
/// `indices[i, j]` is the position in the geometry array of the `j`-th
/// vertex of the `entity[i]`.
///
/// @pre Mesh connectivities `dim -> mesh.topology().dim()` and
/// `mesh.topology().dim() -> dim` must have been computed, and, if
/// `permute` is `true`,
/// `mesh.topology().create_cell_permutations()` must have been called.
/// Otherwise `std::runtime_error` is thrown.
///
/// @note A discontinuous geometry has no coordinate degrees-of-freedom
/// associated with sub-entities of a cell, so only `dim ==
/// mesh.topology().dim()` is supported for such a mesh.
template <std::floating_point T>
std::pair<std::vector<std::int32_t>, std::array<std::size_t, 2>>
entities_to_geometry(const Mesh<T>& mesh, int dim,
                     std::span<const std::int32_t> entities,
                     bool permute = false, int num_threads = 1)
{
  if (num_threads < 1)
    throw std::invalid_argument("num_threads must be >= 1.");

  auto topology = mesh.topology();
  assert(topology);
  CellType cell_type = topology->cell_type();
  if ((cell_type == CellType::prism or cell_type == CellType::pyramid)
      and dim == 2)
  {
    throw std::invalid_argument("mesh::entities_to_geometry for prism/pyramid "
                                "cell facets not yet supported.");
  }

  const int tdim = topology->dim();
  const Geometry<T>& geometry = mesh.geometry();
  auto xdofs = geometry.dofmaps().front();

  // Get the DOF layout and the number of DOFs per entity
  const fem::CoordinateElement<T>& coord_ele = geometry.cmaps().front();
  if (dim < tdim and coord_ele.is_discontinuous())
  {
    throw std::invalid_argument(
        "mesh::entities_to_geometry for sub-entities of a cell is not "
        "supported for a discontinuous geometry, which has no coordinate "
        "degrees-of-freedom associated with sub-entities.");
  }

  const fem::ElementDofLayout layout = coord_ele.create_dof_layout();
  const std::size_t num_entity_dofs = layout.entity_closure_dofs(dim, 0).size();
  std::vector<std::int32_t> entity_xdofs(entities.size() * num_entity_dofs);
  std::array<std::size_t, 2> eshape{entities.size(), num_entity_dofs};

  // Get the element's closure DOFs
  const std::vector<std::vector<std::vector<int>>>& closure_dofs_all
      = layout.entity_closure_dofs_all();

  // Special case when dim == tdim (cells)
  if (dim == tdim)
  {
    std::span<const int> cell_dofs = closure_dofs_all[tdim][0];
    common::for_each_range(
        entities.size(), num_threads,
        [&entity_xdofs, entities, xdofs, cell_dofs](std::int64_t i0,
                                                    std::int64_t i1)
        {
          for (std::int64_t i = i0; i < i1; ++i)
          {
            auto x_c = md::submdspan(xdofs, entities[i], md::full_extent);
            std::span<std::int32_t> e_xdofs(
                entity_xdofs.data() + i * cell_dofs.size(), cell_dofs.size());
            std::ranges::transform(cell_dofs, e_xdofs.begin(),
                                   [&x_c](int d) { return x_c[d]; });
          }
        });

    return {std::move(entity_xdofs), eshape};
  }

  assert(dim != tdim);

  auto e_to_c = topology->connectivity(dim, tdim);
  if (!e_to_c)
  {
    throw std::runtime_error(std::format(
        "Entity-to-cell connectivity has not been computed. Missing dims "
        "{}->{}",
        dim, tdim));
  }

  auto c_to_e = topology->connectivity(tdim, dim);
  if (!c_to_e)
  {
    throw std::runtime_error(std::format(
        "Cell-to-entity connectivity has not been computed. Missing dims "
        "{}->{}",
        tdim, dim));
  }

  // Get the cell info, which is needed to permute the closure dofs
  std::span<const std::uint32_t> cell_info;
  if (permute)
    cell_info = std::span(mesh.topology()->get_cell_permutation_info());

  auto compute_xdofs
      = [&entity_xdofs, &closure_dofs_all, &e_to_c, &c_to_e, &coord_ele,
         entities, xdofs, cell_info, cell_type, dim, permute,
         num_entity_dofs](std::int64_t i0, std::int64_t i1)
  {
    // Closure DOF count is the same for every local entity of dimension
    // `dim` (prism/pyramid facets, where it isn't, are rejected above)
    std::vector<std::int32_t> closure_dofs(num_entity_dofs);
    for (std::int64_t i = i0; i < i1; ++i)
    {
      // Get a cell connected to the entity
      std::int32_t e = entities[i];
      if (e_to_c->links(e).empty())
        throw std::runtime_error("No cell incident to entity.");
      std::int32_t c = e_to_c->links(e).front();

      // Get the local index of the entity
      std::span<const std::int32_t> cell_entities = c_to_e->links(c);
      auto it = std::ranges::find(cell_entities, e);
      assert(it != cell_entities.end());
      std::size_t local_entity
          = std::ranges::distance(cell_entities.begin(), it);

      // Cell sub-entities must be permuted so that their local
      // orientation agrees with their global orientation
      const std::vector<int>& e_closure_dofs
          = closure_dofs_all[dim][local_entity];
      assert(e_closure_dofs.size() == closure_dofs.size());
      std::ranges::copy(e_closure_dofs, closure_dofs.begin());
      if (permute)
      {
        mesh::CellType entity_type
            = mesh::cell_entity_type(cell_type, dim, local_entity);
        coord_ele.permute_subentity_closure(closure_dofs, cell_info[c],
                                            entity_type, local_entity);
      }

      // Extract degrees of freedom
      auto x_c = md::submdspan(xdofs, c, md::full_extent);
      std::span<std::int32_t> e_xdofs(entity_xdofs.data() + i * num_entity_dofs,
                                      num_entity_dofs);
      std::ranges::transform(closure_dofs, e_xdofs.begin(),
                             [&x_c](std::int32_t d) { return x_c[d]; });
    }
  };
  common::for_each_range(entities.size(), num_threads, compute_xdofs);

  return {std::move(entity_xdofs), eshape};
}

/// @brief Compute incident entities.
/// @param[in] topology The topology.
/// @param[in] entities List of indices of topological dimension `d0`.
/// @param[in] d0 Topological dimension.
/// @param[in] d1 Topological dimension.
/// @param[in] num_threads Number of threads to use. Must be >= 1.
/// @return Sorted, unique list of entities of topological dimension
/// `d1` that are incident to entities in `entities` (topological
/// dimension `d0`); may include ghost entities.
std::vector<std::int32_t>
compute_incident_entities(const Topology& topology,
                          std::span<const std::int32_t> entities, int d0,
                          int d1, int num_threads = 1);

namespace impl
{
/// @brief Run `fn` locally, capturing any exception it throws instead
/// of letting it propagate.
///
/// Meant to be used together with ::mpi_check. `fn` may be called
/// conditionally, e.g. depending on which alternative a
/// `graph::Partitioner`/`graph::Reorder` variant holds, and so in
/// general only by a subset of the ranks of some communicator -- unlike
/// ::mpi_check, this call is therefore never itself collective. `error`
/// may be reused across several ::try_locally calls, so that a later
/// call does not need to re-check whether an earlier one on the same
/// rank already failed.
///
/// @param[in] fn Nullary callable to run locally.
/// @param[in,out] error Set to the exception thrown by `fn`; left
/// unmodified otherwise. `fn` is not called if `error` is already set.
template <typename F>
void try_locally(F&& fn, std::exception_ptr& error)
{
  if (error)
    return;

  try
  {
    fn();
  }
  catch (...)
  {
    error = std::current_exception();
  }
}

/// @brief Collectively propagate a local failure captured by
/// ::try_locally to every rank of `comm`, throwing on every rank if any
/// rank failed.
///
/// A rank-local exception cannot simply propagate from a collective
/// operation: some ranks may already be blocked in a later collective
/// by the time another rank throws, which would deadlock rather than
/// fail. Funnelling the failure through an `MPI_Allreduce` first ensures
/// every rank either continues normally or throws together.
///
/// A rank that failed re-throws its own exception, preserving its type
/// and, for a failure inside a Python callback, the Python exception
/// object and its traceback. Ranks that did not fail have no such
/// exception and throw `std::runtime_error` naming `op_name` instead.
///
/// @note Collective.
///
/// @param[in] comm Communicator to propagate the failure across.
/// @param[in] op_name Name of the operation, used in the exception
/// message on ranks that did not themselves fail.
/// @param[in] error Exception captured on this rank, or null if this
/// rank did not fail.
inline void mpi_check(MPI_Comm comm, std::string_view op_name,
                      const std::exception_ptr& error)
{
  int failed = error ? 1 : 0;
  int any_failed = 0;
  MPI_Allreduce(&failed, &any_failed, 1, MPI_INT, MPI_MAX, comm);
  if (error)
    std::rethrow_exception(error);
  else if (any_failed)
  {
    throw std::runtime_error(
        std::format("{} failed on another rank.", op_name));
  }
}

/// @brief Compute the centroid of each cell from vertex coordinates
/// already available locally.
///
/// Performs no communication. Used by ::compute_cell_centroids
/// once the vertex coordinates it needs have been gathered.
///
/// @note The returned centroids are always `double`, regardless of `T`,
/// for the same reason as graph::geom_partition_fn: partition quality
/// is insensitive to position precision.
///
/// @tparam T Scalar type of `coords`.
/// @tparam P Callable type of `node_to_pos`.
/// @param[in] num_vertices_per_cell Number of vertices per cell, one
/// entry per cell type of `cells`.
/// @param[in] cells Cells of each cell type, as global vertex indices.
/// @param[in] node_to_pos `node_to_pos(v)` is the row of `coords` for
/// global vertex `v`.
/// @param[in] coords Vertex coordinates, row-major with `gdim` columns.
/// @param[in] gdim Number of coordinate components per node.
/// @param[in] num_threads Number of threads to use. Must be >= 1.
/// @return Cell centroids, row-major with `gdim` columns, one row per
/// cell, with the cells of each cell type concatenated in the order
/// they appear in `cells`.
template <std::floating_point T, typename P>
std::vector<double>
cell_centroids_local(std::span<const int> num_vertices_per_cell,
                     const std::vector<std::span<const std::int64_t>>& cells,
                     const P& node_to_pos, std::span<const T> coords, int gdim,
                     int num_threads)
{
  std::size_t num_cells = 0;
  for (std::size_t i = 0; i < cells.size(); ++i)
    num_cells += cells[i].size() / num_vertices_per_cell[i];
  std::vector<double> centroid(gdim * num_cells, 0);

  std::size_t c0 = 0;
  for (std::size_t i = 0; i < cells.size(); ++i)
  {
    const int nv = num_vertices_per_cell[i];
    const double w = 1.0 / nv;
    std::span<const std::int64_t> cells_i = cells[i];
    const std::size_t num_cells_i = cells_i.size() / nv;
    std::span<double> centroid_i(centroid.data() + gdim * c0,
                                 gdim * num_cells_i);
    common::for_each_range(num_cells_i, num_threads,
                           [cells_i, centroid_i, &node_to_pos, coords, nv, w,
                            gdim](std::size_t c_0, std::size_t c_1)
                           {
                             for (std::size_t c = c_0; c < c_1; ++c)
                             {
                               for (int v = 0; v < nv; ++v)
                               {
                                 const std::size_t pos
                                     = node_to_pos(cells_i[nv * c + v]);
                                 for (int d = 0; d < gdim; ++d)
                                   centroid_i[gdim * c + d]
                                       += w * coords[gdim * pos + d];
                               }
                             }
                           });

    c0 += num_cells_i;
  }

  return centroid;
}

/// @brief Compute the centroid of each cell from its vertex positions.
///
/// @note Collective. Exceptions raised by the coordinate exchange are
/// propagated to every rank of `comm` before they are thrown.
///
/// @tparam T Scalar type of `x`.
/// @param[in] comm Communicator that `cells` is distributed across.
/// @param[in] num_vertices_per_cell Number of vertices per cell, one
/// entry per cell type of `cells`.
/// @param[in] cells Cells of each cell type, using global vertex
/// indices (no higher-order 'nodes'). `cells[i]` is a flattened
/// row-major array of shape `(num_cells_i, num_vertices_per_cell[i])`
/// for cell type `i`, where `num_cells_i` is however many cells of
/// that type are on this rank.
/// @param[in] commg Communicator that `x` is distributed across.
/// @param[in] x Geometry ('node') coordinates, row-major with `gdim`
/// columns, distributed over `commg`. Rows are addressed by the
/// global vertex indices used in `cells`; only the rows for vertices
/// referenced by `cells` on this rank are gathered from `commg`.
/// @param[in] gdim Number of coordinate components per node.
/// @param[in] num_threads Number of threads to use for the local work.
/// Must be >= 1.
/// @return Cell centroids, row-major with `gdim` columns, one row per
/// cell, with the cells of each cell type concatenated in the order
/// they appear in `cells`.
template <std::floating_point T>
std::vector<double> compute_cell_centroids(
    MPI_Comm comm, std::span<const int> num_vertices_per_cell,
    const std::vector<std::span<const std::int64_t>>& cells, MPI_Comm commg,
    std::span<const T> x, int gdim, int num_threads)
{
  // Vertices of the cells on this rank, sorted and with duplicates
  // removed, and the coordinates for them
  const std::vector<std::int64_t> nodes
      = dolfinx::sorted_union(cells, num_threads);
  const std::vector<T> coords
      = dolfinx::MPI::distribute_data(comm, nodes, commg, x, gdim);

  // Position in `nodes` of each vertex. If the vertices span a range no
  // wider than the number of cell vertices, use a table over the range.
  // Otherwise, e.g. for widely spread vertices, use a hash map.
  std::size_t size = 0;
  for (std::span<const std::int64_t> c : cells)
    size += c.size();
  if (const std::size_t width
      = nodes.empty() ? 0 : nodes.back() - nodes.front() + 1;
      width <= size)
  {
    // Entries for values not in `nodes` are not set, and not read
    auto table = std::make_unique_for_overwrite<std::int32_t[]>(width);
    common::for_each_range(nodes.size(), num_threads,
                           [&nodes, &table](std::size_t i0, std::size_t i1)
                           {
                             for (std::size_t i = i0; i < i1; ++i)
                               table[nodes[i] - nodes.front()] = i;
                           });
    return cell_centroids_local(
        num_vertices_per_cell, cells,
        [&nodes, &table](std::int64_t v) { return table[v - nodes.front()]; },
        std::span<const T>(coords), gdim, num_threads);
  }

  boost::unordered_flat_map<std::int64_t, std::int32_t> node_to_pos;
  node_to_pos.reserve(nodes.size());
  for (std::size_t i = 0; i < nodes.size(); ++i)
    node_to_pos.emplace(nodes[i], i);

  return cell_centroids_local(
      num_vertices_per_cell, cells,
      [&node_to_pos](std::int64_t v)
      {
        auto it = node_to_pos.find(v);
        assert(it != node_to_pos.end());
        return it->second;
      },
      std::span<const T>(coords), gdim, num_threads);
}

/// @brief Move badly ordered cells such that cells on a rank are close
/// to each other in space.
///
/// Building and partitioning the dual graph is slow when neighbouring
/// cells are on different ranks, or when most cells are on one rank.
/// This function distributes the cells evenly, along a space-filling
/// curve. Nothing is moved if the cells are already in a good order.
///
/// @note Collective.
///
/// @tparam T Scalar type of `x`.
/// @param[in] comm Communicator that `cells` is distributed on.
/// @param[in] cells Cells, grouped by cell type, as for ::create_mesh.
/// @param[in] celltypes Cell type, one entry per entry of `cells`.
/// @param[in] doflayouts Element dof layout, one entry per entry of
/// `cells`.
/// @param[in] p1_geometry True if every layout in `doflayouts` is a
/// vertex-only dof layout.
/// @param[in] num_threads Number of threads to use. Must be >= 1.
/// @param[in] commg Communicator that `x` is distributed on.
/// @param[in] x Geometry ('node') coordinates.
/// @param[in] gdim Number of coordinate components per node.
/// @return Cells on this rank and their positions in the distributed
/// input `cells`, both by cell type. `std::nullopt` on all ranks if the
/// cells are not moved.
template <std::floating_point T>
std::optional<std::array<std::vector<std::vector<std::int64_t>>, 2>>
gather_nearby_cells(MPI_Comm comm,
                    std::vector<std::span<const std::int64_t>> cells,
                    const std::vector<CellType>& celltypes,
                    const std::vector<fem::ElementDofLayout>& doflayouts,
                    bool p1_geometry, int num_threads, MPI_Comm commg,
                    std::span<const T> x, int gdim)
{
  common::Timer timer("Move cells along space-filling curve");
  const int size = dolfinx::MPI::size(comm);
  const std::size_t num_cell_types = cells.size();

  std::vector<int> num_vertices;
  std::ranges::transform(celltypes, std::back_inserter(num_vertices),
                         [](CellType c) { return num_cell_vertices(c); });

  // Vertices of the cells. A view of `cells` for 'P1 geometry'.
  std::vector<std::vector<std::int64_t>> topology(num_cell_types);
  auto extract = [&](const std::vector<std::span<const std::int64_t>>& c)
  {
    std::vector<std::span<const std::int64_t>> view(c);
    if (!p1_geometry)
    {
      for (std::size_t i = 0; i < num_cell_types; ++i)
      {
        topology[i] = extract_topology(celltypes[i], doflayouts[i], c[i]);
        view[i] = topology[i];
      }
    }
    return view;
  };
  std::vector<std::span<const std::int64_t>> cells_v = extract(cells);

  // Check order of the cells on all ranks, and count cells
  std::array<std::int64_t, 2> distant = {0, 0};
  std::int64_t num_cells = 0;
  for (std::size_t i = 0; i < num_cell_types; ++i)
  {
    auto [n0, n1] = count_distant_cells(cells_v[i], num_vertices[i]);
    distant[0] += n0;
    distant[1] += n1;
    num_cells += cells_v[i].size() / num_vertices[i];
  }
  const std::array<std::int64_t, 3> send = {distant[0], distant[1], num_cells};
  std::array<std::int64_t, 3> sum;
  int err
      = MPI_Allreduce(send.data(), sum.data(), 3, MPI_INT64_T, MPI_SUM, comm);
  dolfinx::MPI::check_error(comm, err);
  if (!is_badly_ordered({sum[0], sum[1]}))
    return std::nullopt;
  std::int64_t max_cells = 0;
  err = MPI_Allreduce(&num_cells, &max_cells, 1, MPI_INT64_T, MPI_MAX, comm);
  dolfinx::MPI::check_error(comm, err);

  // Send cells to the given ranks, and update the positions in the input
  std::vector<std::vector<std::int64_t>> cells_new(num_cell_types);
  std::vector<std::vector<std::int64_t>> index(num_cell_types);
  auto send_cells = [&](std::size_t i, std::vector<std::int32_t> dest)
  {
    const std::size_t num_nodes = doflayouts[i].num_dofs();
    const std::size_t n = dest.size();
    std::tie(cells_new[i], std::ignore, index[i], std::ignore)
        = graph::build::distribute(
            comm, cells[i], {n, num_nodes},
            graph::regular_adjacency_list(std::move(dest), 1), num_threads,
            index[i]);
    cells[i] = cells_new[i];
  };

  // If a rank has most of the cells, e.g. for a mesh that is read on one
  // rank, first split the cells evenly to share the work below
  if (max_cells * size > 2 * sum[2])
  {
    for (std::size_t i = 0; i < num_cell_types; ++i)
    {
      const std::int64_t n = cells[i].size() / doflayouts[i].num_dofs();
      std::int64_t offset = 0;
      MPI_Exscan(&n, &offset, 1, MPI_INT64_T, MPI_SUM, comm);
      std::int64_t num_global = 0;
      MPI_Allreduce(&n, &num_global, 1, MPI_INT64_T, MPI_SUM, comm);
      std::vector<std::int32_t> dest(n);
      for (std::int64_t c = 0; c < n; ++c)
        dest[c] = dolfinx::MPI::index_owner(size, offset + c, num_global);
      send_cells(i, std::move(dest));
    }
    cells_v = extract(cells);
  }

  // Split along the curve
  const std::vector<double> centroids = compute_cell_centroids(
      comm, num_vertices, cells_v, commg, x, gdim, num_threads);
  const std::vector<int> dest = graph::partition_sfc_hilbert(
      comm, size, std::span<const double>(centroids), gdim);
  auto it = dest.begin();
  for (std::size_t i = 0; i < num_cell_types; ++i)
  {
    auto it1 = std::next(it, cells[i].size() / doflayouts[i].num_dofs());
    send_cells(i, std::vector<std::int32_t>(it, it1));
    it = it1;
  }

  return std::array{std::move(cells_new), std::move(index)};
}

/// @brief Partition cells across ranks of `comm`, or, if `partitioner`
/// does not hold a callable function, assign each cell (which stays on
/// its current rank) a globally unique index.
///
/// @tparam T Scalar type of `x`.
/// @param[in] comm Communicator to distribute cells on.
/// @param[in] commt Communicator that `cells` is distributed on. Must
/// be `MPI_COMM_NULL` on ranks that should not participate in computing
/// the partition.
/// @param[in] cells Cells, grouped by cell type, as for ::create_mesh.
/// @param[in] celltypes Cell type, one entry per entry of `cells`.
/// @param[in] doflayouts Element dof layout, one entry per entry of
/// `cells`.
/// @param[in] p1_geometry True if every layout in `doflayouts` is a
/// vertex-only dof layout, so that a cell's 'nodes' are already exactly
/// its vertices and extracting the topology is unnecessary.
/// @param[in] partitioner Partitioner, as for ::create_mesh, together
/// with the node weights it is called with (one entry per cell in
/// `cells`, flattened across cell types in the same order as `cells`;
/// if `std::nullopt`, cells are treated as having equal weight). Used
/// only if `partitioner.fn` holds a graph::partition_fn or a
/// graph::hybrid_partition_fn.
/// @param[in] ghosting Flag to enable ghosting of the output cell
/// distribution. Passed on to `partitioner` if it holds a
/// graph::partition_fn or a graph::hybrid_partition_fn; has no
/// effect if it holds a graph::geom_partition_fn, which can never
/// ghost.
/// @param[in] max_facet_to_cell_links Bound on the number of cells a
/// facet must be connected to for it to be considered *matched* (not
/// on boundary for non-branching meshes). Used to build the mesh dual
/// graph if `partitioner` holds a graph::partition_fn or a
/// graph::hybrid_partition_fn; has no effect if it holds a
/// graph::geom_partition_fn, which never needs the dual graph.
/// @param[in] num_threads Number of threads to use. Must be >= 1.
/// @param[in] commg Communicator that `x` is distributed on. Used only
/// if `partitioner` holds a graph::geom_partition_fn or a
/// graph::hybrid_partition_fn.
/// @param[in] x Geometry ('node') coordinates. Used only if
/// `partitioner` holds a graph::geom_partition_fn or a
/// graph::hybrid_partition_fn.
/// @param[in] xshape Shape of `x`.
/// @return
/// 1. Cells assigned to this rank, by cell type, with all 'nodes' (not
///    just vertices) and, if ghosted, any ghost cells appended.
/// 2. The original global index of each cell in (1).
/// 3. The owning rank of the ghost cells (the trailing entries) in (1).
/// 4. Local dual graph and unmatched facets, when reusable after
///    redistribution.
template <std::floating_point T>
std::tuple<std::vector<std::vector<std::int64_t>>,
           std::vector<std::vector<std::int64_t>>,
           std::vector<std::vector<int>>, std::optional<LocalDualGraph>>
partition_cells(MPI_Comm comm, MPI_Comm commt,
                std::vector<std::span<const std::int64_t>> cells,
                const std::vector<CellType>& celltypes,
                const std::vector<fem::ElementDofLayout>& doflayouts,
                bool p1_geometry, const graph::Partitioner& partitioner,
                bool ghosting,
                std::optional<std::int32_t> max_facet_to_cell_links,
                int num_threads, MPI_Comm commg, std::span<const T> x,
                std::array<std::size_t, 2> xshape)
{
  const std::int32_t num_cell_types = cells.size();
  std::vector<std::vector<std::int64_t>> cells1(num_cell_types);
  std::vector<std::vector<std::int64_t>> original_idx1(num_cell_types);
  std::vector<std::vector<int>> ghost_owners(num_cell_types);
  std::optional<LocalDualGraph> local_dual_graph;
  if (graph::has_partitioner(partitioner.fn))
  {
    logger().info("Using partitioner with cell data ({} cell types)",
                  num_cell_types);

    // Move badly ordered cells first, to speed up partitioning. This is
    // limited to the default partitioner, since a user-provided function
    // may depend on the order of the cells that it is given.
    std::optional<std::array<std::vector<std::vector<std::int64_t>>, 2>> moved;
    if (dolfinx::MPI::size(comm) > 1
        and graph::is_default_partitioner(partitioner.fn))
    {
      // Weights can be given on a subset of ranks
      const int weighted = partitioner.node_weights.has_value();
      int any_weighted = 0;
      int err
          = MPI_Allreduce(&weighted, &any_weighted, 1, MPI_INT, MPI_MAX, comm);
      dolfinx::MPI::check_error(comm, err);
      if (!any_weighted)
      {
        moved = gather_nearby_cells(comm, cells, celltypes, doflayouts,
                                    p1_geometry, num_threads, commg, x,
                                    xshape[1]);
      }
      if (moved)
      {
        std::ranges::copy(moved->front(), cells.begin());
        commt = comm;
      }
    }

    graph::AdjacencyList<std::int32_t> dest(0);
    std::exception_ptr error;

    // Geometric data can be distributed on ranks that do not participate in
    // topology partitioning. Gather cell centroids collectively over `comm`
    // so that every rank in `commg` participates in the coordinate exchange.
    std::vector<double> centroid;
    const bool needs_centroids
        = std::holds_alternative<graph::geom_partition_fn>(partitioner.fn)
          or std::holds_alternative<graph::hybrid_partition_fn>(partitioner.fn);
    std::vector<std::vector<std::int64_t>> topology(num_cell_types);
    std::vector<std::span<const std::int64_t>> topology_view(num_cell_types);
    if (needs_centroids or commt != MPI_COMM_NULL)
    {
      for (std::int32_t i = 0; i < num_cell_types; ++i)
      {
        if (p1_geometry)
          topology_view[i] = cells[i];
        else
        {
          topology[i] = extract_topology(celltypes[i], doflayouts[i], cells[i]);
          topology_view[i] = topology[i];
        }
      }
    }

    if (needs_centroids)
    {
      std::vector<int> num_vertices_per_cell;
      num_vertices_per_cell.reserve(celltypes.size());
      std::ranges::transform(celltypes,
                             std::back_inserter(num_vertices_per_cell),
                             [](CellType c) { return num_cell_vertices(c); });
      centroid
          = compute_cell_centroids(comm, num_vertices_per_cell, topology_view,
                                   commg, x, xshape[1], num_threads);
    }

    if (std::holds_alternative<graph::geom_partition_fn>(partitioner.fn))
    {
      try_locally(
          [&dest, &comm, &centroid, &partitioner, &xshape]
          {
            int size = dolfinx::MPI::size(comm);
            const auto& p = std::get<graph::geom_partition_fn>(partitioner.fn);
            dest = graph::regular_adjacency_list(
                p(comm, size, std::span<const double>(centroid), xshape[1],
                  partitioner.node_weights),
                1);
          },
          error);
    }

    if (commt != MPI_COMM_NULL)
    {
      // A partitioner such as graph::parmetis::geom_partitioner (which
      // requires nparts to equal the number of ranks calling it) can
      // throw only on the ranks with commt != MPI_COMM_NULL, which may
      // be a strict subset of comm (e.g. cells built on rank 0 only).
      // mpi_check below turns that into a comm-wide decision before any
      // rank reaches the graph::build::distribute collective, or a throw
      // here would leave the rest of comm blocked on it forever.
      try_locally(
          [&dest, &comm, &commt, &celltypes, &topology_view,
           &max_facet_to_cell_links, &num_threads, &partitioner, &centroid,
           &ghosting, &local_dual_graph]
          {
            int size = dolfinx::MPI::size(comm);
            // Shared by the graph::partition_fn and
            // graph::hybrid_partition_fn alternatives below: neither has any
            // other way to obtain the mesh dual graph.
            auto dual_graph
                = [&commt, &celltypes, &topology_view, &max_facet_to_cell_links,
                   &num_threads, size,
                   &local_dual_graph]() -> graph::AdjacencyList<std::int64_t>
            {
              auto [distributed, local] = build_dual_graph_with_local(
                  commt, celltypes, topology_view, max_facet_to_cell_links,
                  num_threads);
              if (size == 1 and celltypes.size() == 1)
                local_dual_graph.emplace(std::move(local));
              return std::move(distributed);
            };

            // `dest` is already correct for graph::geom_partition_fn (set
            // above); skip the visit's dispatch (and the AdjacencyList
            // copy an unconditional assignment would cost) for that case.
            if (!std::holds_alternative<graph::geom_partition_fn>(
                    partitioner.fn))
            {
              dest = std::visit(
                  [&dual_graph, &commt, size, &centroid, &partitioner,
                   &ghosting](
                      const auto& p) -> graph::AdjacencyList<std::int32_t>
                  {
                    using P = std::decay_t<decltype(p)>;
                    if constexpr (std::is_same_v<P, graph::hybrid_partition_fn>)
                    {
                      return p(commt, size, dual_graph(),
                               std::span<const double>(centroid),
                               partitioner.node_weights, std::nullopt,
                               ghosting);
                    }
                    else if constexpr (std::is_same_v<P, graph::partition_fn>)
                    {
                      return p(commt, size, dual_graph(),
                               partitioner.node_weights, std::nullopt,
                               ghosting);
                    }
                    else
                    {
                      // std::visit still requires this branch to
                      // compile for graph::geom_partition_fn.
                      static_assert(
                          std::is_same_v<P, graph::geom_partition_fn>);
                      throw std::logic_error("Unreachable.");
                    }
                  },
                  partitioner.fn);
            }
          },
          error);
    }

    mpi_check(comm, "Cell partitioning", error);

    std::int32_t cell_offset = 0;
    for (std::int32_t i = 0; i < num_cell_types; ++i)
    {
      std::size_t num_cell_nodes = doflayouts[i].num_dofs();
      std::size_t num_cells = cells[i].size() / num_cell_nodes;

      // Extract destination AdjacencyList for this cell type. With one
      // cell type, `dest` is it.
      graph::AdjacencyList<std::int32_t> dest_i(0);
      if (num_cell_types == 1)
        dest_i = std::move(dest);
      else
      {
        std::vector<std::int32_t> offsets_i(
            std::next(dest.offsets().begin(), cell_offset),
            std::next(dest.offsets().begin(), cell_offset + num_cells + 1));
        std::vector<std::int32_t> data_i(
            std::next(dest.array().begin(), offsets_i.front()),
            std::next(dest.array().begin(), offsets_i.back()));
        const std::int32_t offset_0 = offsets_i.front();
        std::ranges::transform(offsets_i, offsets_i.begin(),
                               [offset_0](std::int32_t j)
                               { return j - offset_0; });
        dest_i = graph::AdjacencyList<std::int32_t>(std::move(data_i),
                                                    std::move(offsets_i));
      }
      cell_offset += num_cells;

      // Distribute cells (topology, includes higher-order 'nodes') to
      // destination rank
      std::vector<int> src_ranks;
      std::tie(cells1[i], src_ranks, original_idx1[i], ghost_owners[i])
          = graph::build::distribute(
              comm, cells[i], {num_cells, num_cell_nodes}, dest_i, num_threads,
              moved ? std::span<const std::int64_t>(moved->back()[i])
                    : std::span<const std::int64_t>());
      logger().debug("Got {} cells from distribution", cells1[i].size());
    }

    // A partitioner can drop or duplicate cells. Reuse the graph only
    // when redistribution left the original cell sequence intact.
    if (local_dual_graph)
    {
      const std::int64_t num_cells = local_dual_graph->graph.num_nodes();
      if (!std::ranges::equal(original_idx1.front(),
                              std::views::iota(std::int64_t(0), num_cells)))
      {
        local_dual_graph.reset();
      }
    }
  }
  else // No partitioning: keep cells on their current rank
  {
    // Count cells of each type on this rank. Each cell still needs a
    // globally unique index (assigned below), even though it is not
    // being redistributed, and the counts are needed first to size
    // `original_idx1` and to determine this rank's share via the
    // exclusive scan that follows.
    std::int64_t num_owned = 0;
    for (std::int32_t i = 0; i < num_cell_types; ++i)
    {
      cells1[i] = std::vector<std::int64_t>(cells[i].begin(), cells[i].end());
      std::int32_t num_cell_nodes = doflayouts[i].num_dofs();
      original_idx1[i].resize(cells1[i].size() / num_cell_nodes);
      num_owned += original_idx1[i].size();
    }

    // Assign a globally unique index to each cell. `global_offset`
    // starts as the number of cells owned by lower-ranked processes
    // (from the exclusive scan), and is advanced by each cell type's
    // count in turn so that the numbering is contiguous across cell
    // types too.
    std::int64_t global_offset = 0;
    MPI_Exscan(&num_owned, &global_offset, 1, MPI_INT64_T, MPI_SUM, comm);
    for (std::int32_t i = 0; i < num_cell_types; ++i)
    {
      std::iota(original_idx1[i].begin(), original_idx1[i].end(),
                global_offset);
      global_offset += original_idx1[i].size();
    }
  }

  return {std::move(cells1), std::move(original_idx1), std::move(ghost_owners),
          std::move(local_dual_graph)};
}
} // namespace impl

/// @brief Create a distributed mesh::Mesh from mesh data and using the
/// provided graph partitioning function for determining the parallel
/// distribution of the mesh.
///
/// The input cells and geometry data can be distributed across the
/// calling ranks, but must be not duplicated across ranks.
///
/// The function `partitioner` computes the parallel distribution, i.e.
/// the destination rank for each cell. If it is not callable, no
/// redistribution is performed.
///
/// If the default partitioner is used, without node weights, and the
/// input cells are badly ordered, cells are first moved such that nearby
/// cells are on the same rank. This makes partitioning faster. The
/// original cell indices still refer to the input.
///
/// @note Collective.
///
/// @param[in] comm Communicator to build the mesh on.
/// @param[in] commt Communicator that the topology data (`cells`) is
/// distributed on. This should be `MPI_COMM_NULL` for ranks that should
/// not participate in computing the topology partitioning.
/// @param[in] cells Cells, grouped by cell type with `cells[i]` being
/// the cells of the same type. Cells are defined by their 'nodes'
/// (using global indices) following the Basix ordering, and for each
/// cell type concatenated to form a flattened list. For lowest-order
/// cells this will be just the cell vertices. For higher-order geometry
/// cells, other cell 'nodes' will be included. See io::cells for
/// examples of the Basix ordering.
/// @param[in] elements Coordinate elements for the cells, where
/// `elements[i]` is the coordinate element for the cells in `cells[i]`.
/// **The list of elements must be the same on all calling parallel
/// ranks.**
/// @param[in] commg Communicator for geometry.
/// @param[in] x Geometry data ('node' coordinates). Row-major storage.
/// The global index of the `i`th node (row) in `x` is taken as `i` plus
/// the parallel rank offset (on `comm`), where the offset is the sum of
/// `x` rows on all lower ranks than the caller.
/// @param[in] xshape Shape of the `x` data.
/// @param[in] partitioner Partitioner that computes the owning rank for
/// each cell in `cells`, together with the node weights it is called
/// with (one entry per cell in `cells`, flattened across cell types in
/// the same order as `cells`; if `std::nullopt`, cells are treated as
/// having equal weight). If `partitioner.fn` is not callable, cells are
/// not redistributed. If it holds a graph::geom_partition_fn or a
/// graph::hybrid_partition_fn, this function computes the centroid
/// of each cell in `cells` (from `x`) and supplies them, see
/// graph::AnyPartitionFunction.
/// @param[in] ghost_mode Ghost mode of the created mesh, passed to
/// `partitioner` if it holds a graph::partition_fn or a
/// graph::hybrid_partition_fn. Has no effect if it holds a
/// graph::geom_partition_fn, which can never ghost.
/// @param[in] max_facet_to_cell_links Bound on the number of cells a
/// facet can be connected to.
/// @param[in] num_threads Number threads to use in mesh construction.
/// Must be >= 1.
/// @param[in] reorder_fn Function that reorders (locally) cells that
/// are owned by this process.
/// @return A mesh distributed on the communicator `comm`.
template <typename U>
Mesh<typename std::remove_reference_t<typename U::value_type>> create_mesh(
    MPI_Comm comm, MPI_Comm commt,
    std::vector<std::span<const std::int64_t>> cells,
    const std::vector<fem::CoordinateElement<
        typename std::remove_reference_t<typename U::value_type>>>& elements,
    MPI_Comm commg, const U& x, std::array<std::size_t, 2> xshape,
    const graph::Partitioner& partitioner, GhostMode ghost_mode,
    std::optional<std::int32_t> max_facet_to_cell_links, int num_threads,
    const graph::Reorder& reorder_fn = graph::Reorder{})
{
  using T = typename std::remove_reference_t<typename U::value_type>;

  if (cells.size() != elements.size())
  {
    throw std::invalid_argument(
        "Number of cell arrays and elements must match.");
  }
  std::vector<CellType> celltypes;
  std::ranges::transform(elements, std::back_inserter(celltypes),
                         [](auto& e) { return e.cell_shape(); });
  std::vector<fem::ElementDofLayout> doflayouts;
  std::ranges::transform(elements, std::back_inserter(doflayouts),
                         [](auto& e) { return e.create_dof_layout(); });
  for (std::size_t i = 0; i < cells.size(); ++i)
  {
    if (cells[i].size() % doflayouts[i].num_dofs() != 0)
    {
      throw std::invalid_argument("Cell array size is not a multiple of the "
                                  "number of nodes per cell.");
    }
  }

  // Note: `extract_topology` extracts topology data, i.e. just the
  // vertices. For other elements the filtered lists may have 'gaps',
  // i.e. the indices might not be contiguous.
  //
  // For 'P1 geometry' the extraction is the identity operator, and cell
  // node data is used directly as cell topology. This avoids copies of
  // the (large) cell array, and lets the geometry node indices be taken
  // from the topology vertices rather than re-derived by sorting the
  // cell array (see below).
  const bool p1_geometry = std::ranges::all_of(
      std::views::iota(std::size_t(0), elements.size()),
      [&celltypes, &doflayouts](std::size_t i)
      { return is_vertex_dof_layout(celltypes[i], doflayouts[i]); });

  const std::int32_t num_cell_types = cells.size();

  // Partition cells across ranks of `comm` (or, if `partitioner` is not
  // callable, keep them on their current rank and just assign each a
  // globally unique index)
  const bool ghosting = (ghost_mode != GhostMode::none);
  auto [cells1, original_idx1, ghost_owners, local_dual_graph]
      = impl::partition_cells(comm, commt, cells, celltypes, doflayouts,
                              p1_geometry, partitioner, ghosting,
                              max_facet_to_cell_links, num_threads, commg,
                              std::span<const T>(x), xshape);

  // Extract cell 'topology', i.e. extract the vertices for each cell
  // and discard any 'higher-order' nodes. `cells1_v_storage` is empty
  // for 'P1 geometry', where `cells1_v` views `cells1` directly.
  std::vector<std::vector<std::int64_t>> cells1_v_storage(num_cell_types);
  std::vector<std::span<std::int64_t>> cells1_v(num_cell_types);
  for (std::int32_t i = 0; i < num_cell_types; ++i)
  {
    if (p1_geometry)
      cells1_v[i] = cells1[i];
    else
    {
      cells1_v_storage[i]
          = extract_topology(celltypes[i], doflayouts[i], cells1[i]);
      cells1_v[i] = cells1_v_storage[i];
    }

    logger().info("Extract basic topology: {}->{}", cells1[i].size(),
                  cells1_v[i].size());
  }

  // Re-order cells and get boundary vertices. The re-ordering is done
  // on the cell topology, i.e. the vertex indices, and the higher-order
  // nodes are re-ordered accordingly.
  // Centroids are required only by a callable graph::reorder_geom_fn.
  // As elsewhere, `reorder_fn` is assumed to hold the same alternative
  // on every rank, so an empty function skips the collective exchange
  // everywhere; impl::reorder_cells then throws, and the failure is
  // made comm-wide by try_locally/mpi_check below.
  std::vector<double> cell_centroids;
  if (const graph::reorder_geom_fn* fn
      = std::get_if<graph::reorder_geom_fn>(&reorder_fn);
      fn and *fn)
  {
    std::vector<int> num_cell_vertices;
    num_cell_vertices.reserve(celltypes.size());
    std::ranges::transform(celltypes, std::back_inserter(num_cell_vertices),
                           [](CellType c)
                           { return mesh::num_cell_vertices(c); });

    std::vector<std::span<const std::int64_t>> cells1_v_owned;
    cells1_v_owned.reserve(cells1_v.size());
    for (std::size_t i = 0; i < cells1_v.size(); ++i)
    {
      const int num_cell_vertices_i = num_cell_vertices[i];
      const std::size_t num_owned_cells
          = cells1_v[i].size() / num_cell_vertices_i - ghost_owners[i].size();
      cells1_v_owned.emplace_back(cells1_v[i].data(),
                                  num_owned_cells * num_cell_vertices_i);
    }

    cell_centroids = impl::compute_cell_centroids(
        comm, num_cell_vertices, cells1_v_owned, commg, std::span<const T>(x),
        xshape[1], num_threads);
  }

  std::vector<std::int64_t> boundary_v;
  std::exception_ptr error;
  impl::try_locally(
      [&boundary_v, &reorder_fn, &cell_centroids, &xshape,
       &max_facet_to_cell_links, &celltypes, &doflayouts, &ghost_owners,
       &cells1, &cells1_v, &original_idx1, &local_dual_graph, &num_threads]
      {
        boundary_v = impl::reorder_cells(
            reorder_fn, cell_centroids, xshape[1], max_facet_to_cell_links,
            celltypes, doflayouts, ghost_owners, cells1, cells1_v,
            original_idx1, std::move(local_dual_graph), num_threads);
      },
      error);
  impl::mpi_check(comm, "Cell reordering", error);

  logger().debug("Got {} boundary vertices", boundary_v.size());

  // Create Topology
  std::vector<std::span<const std::int64_t>> cells1_v_span(cells1_v.begin(),
                                                           cells1_v.end());
  std::vector<std::span<const int>> ghost_owners_span;
  std::ranges::transform(ghost_owners, std::back_inserter(ghost_owners_span),
                         [](auto& c) { return std::span(c); });

  // Note: `vertex_index` holds the sorted input global indices of the
  // topology vertices, which for 'P1 geometry' are exactly the geometry
  // node indices required below.
  auto [topology, vertex_index] = mesh::impl::create_topology(
      comm, celltypes, cells1_v_span, std::move(original_idx1),
      ghost_owners_span, boundary_v, num_threads);

  // Create connectivities required higher-order geometries for creating
  // a Geometry object
  for (int i = 0; i < num_cell_types; ++i)
  {
    const auto& entity_dofs = doflayouts[i].entity_dofs_all();
    for (int dim = 1; dim < topology.dim(); ++dim)
    {
      // Accumulate count of all dofs on this dimension
      int dim_sum
          = std::accumulate(entity_dofs[dim].begin(), entity_dofs[dim].end(), 0,
                            [](int c, auto v) { return c + v.size(); });

      logger().debug("Counting entity dofs, dim={}: {}", dim, dim_sum);
      if (dim_sum > 0)
        topology.create_entities(dim, num_threads);
    }

    if (elements[i].needs_dof_permutations())
      topology.create_cell_permutations(num_threads);
  }

  // Cell 'node' indices (global), as a single flat array
  std::vector<std::int64_t> nodes2_storage;
  const std::span<const std::int64_t> nodes2
      = common::view_or_concatenate(cells1, nodes2_storage);

  // Sorted list of unique (global) node indices. For 'P1 geometry' the
  // nodes are the vertices, which `create_topology` has already sorted
  // and made unique, so re-deriving them from the (much larger) cell
  // array is avoided.
  std::vector<std::int64_t> nodes1;
  if (p1_geometry)
    nodes1 = std::move(vertex_index);
  else
    nodes1 = dolfinx::sorted_union(std::vector{nodes2}, num_threads);

  std::vector coords
      = dolfinx::MPI::distribute_data(comm, nodes1, commg, x, xshape[1]);

  // Create geometry object
  Geometry geometry = create_geometry(topology, elements, nodes1, nodes2,
                                      coords, xshape[1], nullptr, num_threads);

#ifndef NDEBUG
  // Nodes in `x` that no cell references are dropped silently.
  {
    std::int64_t num_nodes_local = xshape[0];
    std::int64_t num_nodes = 0;
    int err = MPI_Allreduce(&num_nodes_local, &num_nodes, 1,
                            dolfinx::MPI::mpi_t<std::int64_t>, MPI_SUM, comm);
    dolfinx::MPI::check_error(comm, err);
    if (std::int64_t num_used = geometry.index_map()->size_global();
        num_used != num_nodes and dolfinx::MPI::rank(comm) == 0)
    {
      logger().warn("{} of {} input geometry nodes are not referenced by any "
                    "cell and have been dropped.",
                    num_nodes - num_used, num_nodes);
    }
  }
#endif

  return Mesh(comm, std::make_shared<Topology>(std::move(topology)),
              std::move(geometry));
}

/// @brief Create a distributed mesh with a single cell type from mesh
/// data and using a provided graph partitioning function for
/// determining the parallel distribution of the mesh.
///
/// From mesh input data that is distributed across processes, a
/// distributed mesh::Mesh is created. If the partitioning function is
/// not callable, i.e. it does not store a callable function, no
/// re-distribution of cells is done.
///
/// This constructor provides a simplified interface to the more general
/// ::create_mesh constructor, which supports meshes with more than one
/// cell type.
///
/// @note Collective.
///
/// @param[in] comm Communicator to build the mesh on.
/// @param[in] commt Communicator that the topology data (`cells`) is
/// distributed on. This should be `MPI_COMM_NULL` for ranks that should
/// not participate in computing the topology partitioning.
/// @param[in] cells Cells on the calling process. Each cell (node in
/// the `AdjacencyList`) is defined by its 'nodes' (using global
/// indices) following the Basix ordering. For lowest order cells this
/// will be just the cell vertices. For higher-order cells, other cells
/// 'nodes' will be included. See dolfinx::io::cells for examples of the
/// Basix ordering.
/// @param[in] element Coordinate element for the cells.
/// @param[in] commg Communicator for geometry.
/// @param[in] x Geometry data ('node' coordinates). Row-major storage.
/// The global index of the `i`th node (row) in `x` is taken as `i` plus
/// the process offset on `comm`. The offset is the sum of `x` rows on
/// all processes with a lower rank than the caller.
/// @param[in] xshape Shape of the `x` data.
/// @param[in] partitioner Partitioner that computes the owning rank for
/// each cell, together with the node weights it is called with (one
/// entry per cell in `cells`; if `std::nullopt`, cells are treated as
/// having equal weight). If `partitioner.fn` is not callable, cells are
/// not redistributed. See the more general ::create_mesh for the
/// graph::geom_partition_fn and graph::hybrid_partition_fn
/// alternatives.
/// @param[in] ghost_mode Ghost mode of the created mesh, as for the
/// more general ::create_mesh.
/// @param[in] max_facet_to_cell_links Bound on the number of cells a
/// facet can be connected to.
/// @param[in] num_threads Number threads to use in mesh construction.
/// Must be >= 1.
/// @param[in] reorder_fn Function that reorders (locally) cells that
/// are owned by this process.
/// @return A mesh distributed on the communicator `comm`.
template <typename U>
Mesh<typename std::remove_reference_t<typename U::value_type>> create_mesh(
    MPI_Comm comm, MPI_Comm commt, std::span<const std::int64_t> cells,
    const fem::CoordinateElement<
        typename std::remove_reference_t<typename U::value_type>>& element,
    MPI_Comm commg, const U& x, std::array<std::size_t, 2> xshape,
    const graph::Partitioner& partitioner, GhostMode ghost_mode,
    std::optional<std::int32_t> max_facet_to_cell_links, int num_threads,
    const graph::Reorder& reorder_fn = graph::Reorder{})
{
  return create_mesh(comm, commt, std::vector{cells}, std::vector{element},
                     commg, x, xshape, partitioner, ghost_mode,
                     max_facet_to_cell_links, num_threads, reorder_fn);
}

/// @brief Create a distributed mesh from mesh data using the default
/// graph partitioner to determine the parallel distribution of the
/// mesh.
///
/// This function takes mesh input data that is distributed across
/// processes and creates a mesh::Mesh, with the mesh cell distribution
/// determined by the default cell partitioner. The default partitioner
/// is based on graph partitioning.
///
/// @note Collective.
///
/// @param[in] comm MPI communicator to build the mesh on.
/// @param[in] cells Cells on the calling process. See ::create_mesh for
/// a detailed description.
/// @param[in] element Coordinate element for the cells.
/// @param[in] x Geometry data ('node' coordinates). See ::create_mesh
/// for a detailed description.
/// @param[in] xshape Shape of `x`. It should be `(num_points, gdim)`.
/// @param[in] ghost_mode Required type of cell ghosting/overlap.
/// @param[in] max_facet_to_cell_links Bound on the number of cells a
/// facet can be connected to.
/// @return A mesh distributed on the communicator `comm`.
template <typename U>
Mesh<typename std::remove_reference_t<typename U::value_type>>
create_mesh(MPI_Comm comm, std::span<const std::int64_t> cells,
            const fem::CoordinateElement<
                std::remove_reference_t<typename U::value_type>>& element,
            const U& x, std::array<std::size_t, 2> xshape, GhostMode ghost_mode,
            std::optional<std::int32_t> max_facet_to_cell_links = 2)
{
  // A single rank has nothing to partition, so skip the default
  // partitioner and just assign global indices.
  graph::Partitioner partitioner
      = dolfinx::MPI::size(comm) == 1
            ? graph::Partitioner{.fn = graph::partition_fn(nullptr)}
            : graph::Partitioner{};
  return create_mesh(comm, comm, std::vector{cells}, std::vector{element}, comm,
                     x, xshape, partitioner, ghost_mode,
                     max_facet_to_cell_links, 1);
}

/// @brief Create a sub-geometry from a mesh and a subset of mesh entities to
/// be included.
///
/// A sub-geometry is simply a mesh::Geometry object containing only the
/// geometric information for the subset of entities. The entities may
/// differ in topological dimension from the original mesh.
///
/// @note Collective.
///
/// @param[in] mesh The full mesh.
/// @param[in] dim Topological dimension of the sub-topology.
/// @param[in] subentity_to_entity Map from sub-topology entity to the
/// entity in the parent topology.
/// @return A sub-geometry and a map from sub-geometry coordinate
/// degree-of-freedom to the coordinate degree-of-freedom in `geometry`.
template <std::floating_point T>
std::pair<Geometry<T>, std::vector<std::int32_t>>
create_subgeometry(const Mesh<T>& mesh, int dim,
                   std::span<const std::int32_t> subentity_to_entity)
{
  const Geometry<T>& geometry = mesh.geometry();

  // Get the geometry dofs in the sub-geometry based on the entities in
  // sub-geometry
  const std::vector<std::int32_t> x_indices
      = entities_to_geometry(mesh, dim, subentity_to_entity, true).first;

  std::vector<std::int32_t> sub_x_dofs = x_indices;
  std::ranges::sort(sub_x_dofs);
  auto [unique_end, range_end] = std::ranges::unique(sub_x_dofs);
  sub_x_dofs.erase(unique_end, range_end);

  // Get the sub-geometry dofs owned by this process
  auto x_index_map = geometry.index_map();
  assert(x_index_map);

  std::shared_ptr<common::IndexMap> sub_x_dof_index_map;
  std::vector<std::int32_t> subx_to_x_dofmap;
  {
    // An owner change is permitted here: a coordinate dof may be needed
    // by a sub-mesh cell on a ghosting rank but not on its owner.
    auto [map, new_to_old, owners_changed] = common::create_sub_index_map(
        *x_index_map, sub_x_dofs, common::IndexMapOrder::any);
    sub_x_dof_index_map = std::make_shared<common::IndexMap>(std::move(map));
    subx_to_x_dofmap = std::move(new_to_old);
  }

  // Create sub-geometry coordinates
  std::span<const T> x = geometry.x();
  std::int32_t sub_num_x_dofs = subx_to_x_dofmap.size();
  std::vector<T> sub_x(3 * sub_num_x_dofs);
  for (std::int32_t i = 0; i < sub_num_x_dofs; ++i)
  {
    std::copy_n(std::next(x.begin(), 3 * subx_to_x_dofmap[i]), 3,
                std::next(sub_x.begin(), 3 * i));
  }

  // Create geometry to sub-geometry  map
  std::vector<std::int32_t> x_to_subx_dof_map(
      x_index_map->size_local() + x_index_map->num_ghosts(), -1);
  for (std::size_t i = 0; i < subx_to_x_dofmap.size(); ++i)
    x_to_subx_dof_map[subx_to_x_dofmap[i]] = i;

  // Create sub-geometry dofmap
  std::vector<std::int32_t> sub_x_dofmap;
  sub_x_dofmap.reserve(x_indices.size());
  std::ranges::transform(x_indices, std::back_inserter(sub_x_dofmap),
                         [&x_to_subx_dof_map](auto x_dof)
                         {
                           assert(x_to_subx_dof_map[x_dof] != -1);
                           return x_to_subx_dof_map[x_dof];
                         });

  // Sub-geometry coordinate element
  CellType sub_xcell
      = cell_entity_type(geometry.cmaps().front().cell_shape(), dim, 0);

  // Special handling of point meshes, as they only support constant
  // basis functions
  int degree
      = (sub_xcell == CellType::point) ? 0 : geometry.cmaps().front().degree();
  fem::CoordinateElement<T> sub_cmap(sub_xcell, degree,
                                     geometry.cmaps().front().variant());

  // Sub-geometry input_global_indices
  const std::vector<std::int64_t>& igi = geometry.input_global_indices();
  std::vector<std::int64_t> sub_igi;
  sub_igi.reserve(subx_to_x_dofmap.size());
  std::ranges::transform(subx_to_x_dofmap, std::back_inserter(sub_igi),
                         [&igi](auto sub_x_dof) { return igi[sub_x_dof]; });

  // Create geometry
  std::vector<std::vector<std::int32_t>> dofmaps;
  dofmaps.emplace_back(std::move(sub_x_dofmap));
  return {Geometry(sub_x_dof_index_map, std::move(dofmaps), {sub_cmap},
                   std::move(sub_x), geometry.dim(), std::move(sub_igi)),
          std::move(subx_to_x_dofmap)};
}

/// @brief Create a new mesh consisting of a subset of entities in a
/// mesh.
/// @param[in] mesh The mesh.
/// @param[in] dim Dimension entities in `mesh` that will be cells in
/// the sub-mesh.
/// @param[in] entities Indices of entities in `mesh` to include in the
/// sub-mesh.
/// @return A new mesh, and maps from the new mesh entities, vertices,
/// and geometry to the input mesh entities, vertices, and geometry.
template <std::floating_point T>
std::tuple<Mesh<T>, EntityMap, EntityMap, std::vector<std::int32_t>>
create_submesh(const Mesh<T>& mesh, int dim,
               std::span<const std::int32_t> entities)
{
  if (dim < 0 or dim > mesh.topology()->dim())
    throw std::invalid_argument("dim out of range for mesh topology.");

  // Create sub-topology
  mesh.topology_mutable()->create_connectivity(dim, 0);
  auto [topology, subentity_to_entity, subvertex_to_vertex]
      = mesh::create_subtopology(*mesh.topology(), dim, entities);

  // Create sub-geometry
  const int tdim = mesh.topology()->dim();
  mesh.topology_mutable()->create_entities(dim);
  mesh.topology_mutable()->create_connectivity(dim, tdim);
  mesh.topology_mutable()->create_connectivity(tdim, dim);
  mesh.topology_mutable()->create_cell_permutations();
  auto [geometry, subx_to_x_dofmap]
      = mesh::create_subgeometry(mesh, dim, subentity_to_entity);

  Mesh<T> submesh
      = Mesh(mesh.comm(), std::make_shared<Topology>(std::move(topology)),
             std::move(geometry));
  EntityMap entity_map(mesh.topology(), submesh.topology(), dim,
                       subentity_to_entity);
  EntityMap vertex_map(mesh.topology(), submesh.topology(), 0,
                       subvertex_to_vertex);
  return {std::move(submesh), std::move(entity_map), std::move(vertex_map),
          std::move(subx_to_x_dofmap)};
}

/// @brief Transfer a meshtags object from a parent to a submesh.
///
/// @param[in] tags The meshtags object on the parent mesh.
/// @param[in] submesh_topology The topology of the submesh.
/// @param[in] cell_map Map from submesh cell to parent mesh entity.
/// @param[in] vertex_map Map from submesh vertex to parent mesh vertex.
/// @return A meshtags object on the submesh.
///
/// @note The `cell_map`/`vertex_map` order matches the `(entity_map,
/// vertex_map)` order that ::create_submesh returns, so its result can
/// be unpacked and passed straight through.
template <typename T>
MeshTags<T> transfer_meshtags_to_submesh(
    const MeshTags<T>& tags,
    std::shared_ptr<const dolfinx::mesh::Topology> submesh_topology,
    const EntityMap& cell_map, const EntityMap& vertex_map)
{
  int tag_dim = tags.dim();
  int submesh_tdim = submesh_topology->dim();
  auto topology = tags.topology();
  if (tag_dim > submesh_tdim)
  {
    throw std::invalid_argument("Tag dimension must be less than or equal to "
                                "submesh dimension");
  }

  // Validate that cell_map/vertex_map relate `topology` (the tags'
  // parent topology) to `submesh_topology`, and have the dimension
  // this function assumes.
  if (cell_map.dim() != submesh_tdim)
  {
    throw std::invalid_argument(
        "cell_map dimension must equal the submesh topology dimension.");
  }
  if (cell_map.topology() != topology)
  {
    throw std::invalid_argument(
        "cell_map topology must match tags.topology().");
  }
  if (cell_map.sub_topology() != submesh_topology)
  {
    throw std::invalid_argument(
        "cell_map sub_topology must match submesh_topology.");
  }
  if (vertex_map.dim() != 0)
    throw std::invalid_argument("vertex_map dimension must be 0.");
  if (vertex_map.topology() != topology)
  {
    throw std::invalid_argument(
        "vertex_map topology must match tags.topology().");
  }
  if (vertex_map.sub_topology() != submesh_topology)
  {
    throw std::invalid_argument(
        "vertex_map sub_topology must match submesh_topology.");
  }
  std::shared_ptr<const dolfinx::common::IndexMap> sub_cell_imap
      = submesh_topology->index_map(submesh_tdim);
  if (!sub_cell_imap)
  {
    throw std::runtime_error(
        std::format("Entities of dimension {} does not exist in mesh topology.",
                    submesh_tdim));
  }

  // Create a map from parent entity to submesh cell
  std::int32_t submesh_num_cells
      = sub_cell_imap->size_local() + sub_cell_imap->num_ghosts();
  auto sub_cells = std::ranges::views::iota(0, submesh_num_cells);
  std::vector<std::int32_t> sub_cell_to_parent_entity
      = cell_map.sub_topology_to_topology(sub_cells, false);

  // Create a full lookup for all cells on the parent mesh, as the tag can have
  // entities that are not in the submesh
  auto parent_entity_imap = topology->index_map(submesh_tdim);
  if (!parent_entity_imap)
  {
    throw std::runtime_error(std::format(
        "Entities of dimension {} does not exist in parent mesh topology.",
        submesh_tdim));
  }
  std::size_t num_parent_entities
      = parent_entity_imap->size_local() + parent_entity_imap->num_ghosts();
  std::vector<std::int32_t> parent_entity_to_sub_cell(num_parent_entities, -1);
  for (std::size_t i = 0; i < sub_cell_to_parent_entity.size(); ++i)
  {
    parent_entity_to_sub_cell[sub_cell_to_parent_entity[i]]
        = static_cast<std::int32_t>(i);
  }

  // Get map from submesh vertex to parent vertex
  std::vector<std::int32_t> sub_to_parent_vertex;
  {
    auto sub_vertex_map = submesh_topology->index_map(0);
    std::int32_t num_sub_vertices
        = sub_vertex_map->size_local() + sub_vertex_map->num_ghosts();
    auto sub_vertices = std::ranges::views::iota(0, num_sub_vertices);

    sub_to_parent_vertex
        = vertex_map.sub_topology_to_topology(sub_vertices, false);
  }
  // Access various connectivity maps
  auto sub_e_to_v = submesh_topology->connectivity(tag_dim, 0);
  auto sub_c_to_e = submesh_topology->connectivity(submesh_tdim, tag_dim);
  auto sub_entity_imap = submesh_topology->index_map(tag_dim);
  auto e_to_v = topology->connectivity(tag_dim, 0);
  std::shared_ptr<const dolfinx::graph::AdjacencyList<std::int32_t>>
      e_to_sub_cell = nullptr;
  if (tag_dim != submesh_tdim)
  {
    e_to_sub_cell = topology->connectivity(tag_dim, submesh_tdim);
    if (!e_to_sub_cell)
    {
      throw std::runtime_error(
          std::format("Missing connectivity between {} and {} in parent mesh",
                      tag_dim, submesh_tdim));
    }
  }

  if (!sub_e_to_v)
  {
    throw std::runtime_error(std::format(
        "Missing connectivity between {} and {} in submesh", tag_dim, 0));
  }
  if (!sub_c_to_e)
  {
    throw std::runtime_error(
        std::format("Missing connectivity between {} and {} in submesh",
                    submesh_tdim, tag_dim));
  }
  if (!sub_entity_imap)
  {
    throw std::runtime_error(std::format(
        "Entities of dimension {} does not exist in submesh topology.",
        tag_dim));
  }
  if (!e_to_v)
  {
    throw std::runtime_error(
        std::format("Missing connectivity between {} and 0", tag_dim));
  }

  // Prepare sub entity to parent map
  std::size_t num_sub_entities
      = sub_entity_imap->size_local() + sub_entity_imap->num_ghosts();
  std::vector<T> submesh_values(num_sub_entities);
  std::vector<std::int8_t> submesh_value_found(num_sub_entities, 0);
  std::vector<std::int32_t> submesh_indices(num_sub_entities);
  std::iota(submesh_indices.begin(), submesh_indices.end(), 0);

  std::span<const std::int32_t> tagged_entities = tags.indices();
  std::span<const T> tagged_values = tags.values();
  // For each entity in the tag, find all cells of the submesh connected to this
  // entity
  for (std::size_t i = 0; i < tagged_entities.size(); ++i)
  {
    auto find_and_map_sub_entity
        = [tag_dim, submesh_tdim, &e_to_v, &parent_entity_to_sub_cell,
           &sub_to_parent_vertex, &sub_e_to_v, &sub_c_to_e,
           &e_to_sub_cell](std::int32_t entity)
    {
      // Fast exit if the tag dimension is the same as the submesh dimension,
      // as we can directly map the parent entity to the submesh cell
      if (tag_dim == submesh_tdim)
        return parent_entity_to_sub_cell[entity];

      // Given an entity in the parent meshtag, find all submesh-cells that are
      // entities in parent mesh that contain this entity.
      auto entity_vertices = e_to_v->links(entity);
      auto parent_sub_cells = e_to_sub_cell->links(entity);
      auto submesh_cells
          = parent_sub_cells
            | std::views::transform([&parent_entity_to_sub_cell](auto c)
                                    { return parent_entity_to_sub_cell[c]; })
            | std::views::filter([](auto sub_cell) { return sub_cell != -1; });
      for (auto sub_cell : submesh_cells)
      {
        for (auto sub_entity : sub_c_to_e->links(sub_cell))
        {
          // Convert submesh entity vertices to parent vertices
          auto parent_vertices
              = sub_e_to_v->links(sub_entity)
                | std::views::transform([&sub_to_parent_vertex](auto v)
                                        { return sub_to_parent_vertex[v]; });

          // Check if all parent vertices of the submesh entity are in the
          // parent entity
          bool entity_matches = std::ranges::all_of(
              parent_vertices,
              [&entity_vertices](auto p_v)
              {
                // With C++23 this can use std::ranges::contains
                return std::ranges::find(entity_vertices, p_v)
                       != std::ranges::end(entity_vertices);
              });

          // If a match is found, apply values and exit the lambda immediately
          if (entity_matches)
            return sub_entity;
        }
      }
      return -1;
    };

    // Execute the search for the current entity
    std::int32_t sub_entity = find_and_map_sub_entity(tagged_entities[i]);
    if (sub_entity != -1)
    {
      submesh_values[sub_entity] = tagged_values[i];
      submesh_value_found[sub_entity] = 1;
    }
  }

  // Filter out the entities that were never mapped. Tracked with a
  // separate flag rather than a sentinel value, since any T value
  // (including numeric_limits<T>::max()) is a legitimate tag value.
  std::vector<std::int32_t> filtered_indices;
  std::vector<T> filtered_values;
  filtered_indices.reserve(num_sub_entities);
  filtered_values.reserve(num_sub_entities);
  for (std::size_t i = 0; i < submesh_values.size(); ++i)
  {
    if (submesh_value_found[i])
    {
      filtered_indices.push_back(submesh_indices[i]);
      filtered_values.push_back(submesh_values[i]);
    }
  }
  filtered_indices.shrink_to_fit();
  filtered_values.shrink_to_fit();
  MeshTags<T> new_meshtag(submesh_topology, tag_dim, filtered_indices,
                          filtered_values, tags.name());
  return new_meshtag;
}

} // namespace dolfinx::mesh
