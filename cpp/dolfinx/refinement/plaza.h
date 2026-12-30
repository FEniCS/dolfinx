// Copyright (C) 2014-2018 Chris Richardson
// Copyright (C) 2026 Garth N. Wells
//
// This file is part of DOLFINx (https://www.fenicsproject.org)
//
// SPDX-License-Identifier:    LGPL-3.0-or-later

#include "dolfinx/common/IndexMap.h"
#include "dolfinx/common/Timer.h"
#include "dolfinx/common/threading.h"
#include "dolfinx/graph/AdjacencyList.h"
#include "dolfinx/mesh/Mesh.h"
#include "dolfinx/mesh/Topology.h"
#include "dolfinx/mesh/utils.h"
#include "option.h"
#include "utils.h"
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <functional>
#include <iterator>
#include <limits>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

#pragma once

/// @brief Plaza mesh refinement.
///
/// Functions for the refinement method described in Plaza and Carey
/// "Local refinement of simplicial grids based on the skeleton",
/// Applied Numerical Mathematics 32 (2000), 195-218.
namespace dolfinx::refinement::plaza
{
namespace impl
{
/// Computes the parent-child facet relationship
/// @param simplex_set - index into indices for each child cell
/// @return mapping from child to parent facets, using cell-local index
template <int tdim>
auto compute_parent_facets(std::span<const std::int32_t> simplex_set)
{
  static_assert(tdim == 2 or tdim == 3);
  assert(simplex_set.size() % (tdim + 1) == 0);
  using parent_facet_t
      = std::conditional_t<tdim == 2, std::array<std::int8_t, 12>,
                           std::array<std::int8_t, 32>>;
  parent_facet_t parent_facet;
  parent_facet.fill(-1);
  assert(simplex_set.size() <= parent_facet.size());

  // Index lookups in 'indices' for the child vertices that occur on
  // each parent facet in 2D and 3D. In 2D each edge has 3 child
  // vertices, and in 3D each triangular facet has six child vertices.
  constexpr std::array<std::array<int, 3>, 3> facet_table_2d{
      {{1, 2, 3}, {0, 2, 4}, {0, 1, 5}}};

  constexpr std::array<std::array<int, 6>, 4> facet_table_3d{
      {{1, 2, 3, 4, 5, 6},
       {0, 2, 3, 4, 7, 8},
       {0, 1, 3, 5, 7, 9},
       {0, 1, 2, 6, 8, 9}}};

  const int ncells = simplex_set.size() / (tdim + 1);
  for (int fpi = 0; fpi < (tdim + 1); ++fpi)
  {
    // For each child cell, consider all facets
    for (int cc = 0; cc < ncells; ++cc)
    {
      for (int fci = 0; fci < (tdim + 1); ++fci)
      {
        // Indices of all vertices on child facet, sorted
        std::array<int, tdim> cf, set_output;

        int num_common_vertices;
        if constexpr (tdim == 2)
        {
          for (int j = 0; j < tdim; ++j)
            cf[j] = simplex_set[cc * 3 + facet_table_2d[fci][j]];

          std::ranges::sort(cf);
          auto [last1, last2, it_last] = std::ranges::set_intersection(
              facet_table_2d[fpi], cf, set_output.begin());
          num_common_vertices
              = std::ranges::distance(set_output.begin(), it_last);
        }
        else
        {
          for (int j = 0; j < tdim; ++j)
            cf[j] = simplex_set[cc * 4 + facet_table_3d[fci][j]];

          std::ranges::sort(cf);
          auto [last1, last2, it_last] = std::ranges::set_intersection(
              facet_table_3d[fpi], cf, set_output.begin());
          num_common_vertices
              = std::ranges::distance(set_output.begin(), it_last);
        }

        if (num_common_vertices == tdim)
        {
          assert(parent_facet[cc * (tdim + 1) + fci] == -1);
          // Child facet "fci" of cell cc, lies on parent facet "fpi"
          parent_facet[cc * (tdim + 1) + fci] = fpi;
        }
      }
    }
  }

  return parent_facet;
}

/// @brief Get the subdivision of an original simplex into smaller simplices,
/// for a given set of marked edges, and the longest edge of each facet
/// (cell local indexing).
///
/// A flag indicates if a uniform subdivision is preferable in 2D.
///
/// @param[in] indices Vector containing the global indices for the
/// original vertices and potential new vertices at each edge. Size
/// (num_vertices + num_edges). If an edge is not refined its
/// corresponding entry is -1.
/// @param[in] longest_edge Vector indicating the longest edge for each
/// triangle in the cell. For triangular cells (2D) there is only one
/// value, and for tetrahedra (3D) there are four values, one for each
/// facet. The values give the local edge indices of the cell.
/// @param[in] tdim Topological dimension (2 or 3).
/// @param[in] uniform Make a "uniform" subdivision with all triangles.
/// being similar shape.
/// @return
std::pair<std::array<std::int32_t, 32>, std::size_t>
get_simplices(std::span<const std::int64_t> indices,
              std::span<const std::int32_t> longest_edge, int tdim,
              bool uniform);

/// @brief Propagate edge markers according to rules (longest edge of
/// each face must be marked, if any edge of face is marked).
///
/// The result is the smallest marking that contains `marked_edges` and
/// satisfies the rule, so it does not depend on `num_threads`.
///
/// @note Collective.
///
/// @param[in] comm Neighbourhood communicator over the ranks sharing
/// edges.
/// @param[in] shared_edges For each edge, the sharing ranks as
/// positions in the neighbourhood.
/// @param[in,out] marked_edges Marker for each edge (owned and ghost).
/// @param[in] topology Mesh topology, with face-to-edge connectivity.
/// @param[in] long_edge Longest edge of each face.
/// @param[in] num_threads Number of threads to use. Must be >= 1.
void enforce_rules(MPI_Comm comm, const graph::AdjacencyList<int>& shared_edges,
                   std::span<std::int8_t> marked_edges,
                   const mesh::Topology& topology,
                   std::span<const std::int32_t> long_edge,
                   int num_threads = 1);

/// @brief Get the longest edge of each face (using local mesh index).
///
/// @note Edge ratio ok returns an array in 2D, where it checks if the
/// ratio between the shortest and longest edge of a cell is bigger than
/// sqrt(2)/2. In 3D an empty array is returned.
///
/// @param[in] mesh The mesh
/// @param[in] num_threads Number of threads to use. Must be >= 1.
/// @return A tuple (longest edge, edge ratio ok) where longest edge
/// gives the local index of the longest edge for each face.
template <std::floating_point T>
std::pair<std::vector<std::int32_t>, std::vector<std::int8_t>>
face_long_edge(const mesh::Mesh<T>& mesh, int num_threads = 1)
{
  common::Timer timer("PLAZA: face long edge");
  const int tdim = mesh.topology()->dim();
  // FIXME: cleanup these calls? Some of the happen internally again.
  mesh.topology_mutable()->create_entities(1, num_threads);
  mesh.topology_mutable()->create_entities(2, num_threads);
  mesh.topology_mutable()->create_connectivity(2, 1);
  mesh.topology_mutable()->create_connectivity(1, tdim);
  mesh.topology_mutable()->create_connectivity(tdim, 2);

  std::int64_t num_faces = mesh.topology()->index_map(2)->size_local()
                           + mesh.topology()->index_map(2)->num_ghosts();

  // Storage for face-local index of longest edge
  std::vector<std::int32_t> long_edge(num_faces);
  std::vector<std::int8_t> edge_ratio_ok;

  // Check mesh face quality (may be used in 2D to switch to "uniform"
  // refinement)
  const T min_ratio = std::sqrt(2.0) / 2.0;
  if (tdim == 2)
    edge_ratio_ok.resize(num_faces);

  auto x_dofmap = mesh.geometry().dofmaps().front();
  std::span<const T> x = mesh.geometry().x();

  auto c_to_v = mesh.topology()->connectivity(tdim, 0);
  assert(c_to_v);
  auto e_to_c = mesh.topology()->connectivity(1, tdim);
  assert(e_to_c);
  auto e_to_v = mesh.topology()->connectivity(1, 0);
  assert(e_to_v);

  // Store all edge lengths in Mesh to save recalculating for each Face
  auto map_e = mesh.topology()->index_map(1);
  assert(map_e);
  std::vector<T> edge_length(map_e->size_local() + map_e->num_ghosts());
  common::for_each_range(
      edge_length.size(), num_threads,
      [&e_to_c, &c_to_v, &e_to_v, x_dofmap, x, &edge_length](std::size_t e0,
                                                             std::size_t e1)
      {
        for (std::size_t e = e0; e < e1; ++e)
        {
          // Get first attached cell
          std::span<const std::int32_t> cells = e_to_c->links(e);
          assert(!cells.empty());
          std::span<const std::int32_t> cell_vertices
              = c_to_v->links(cells.front());
          std::span<const std::int32_t> edge_vertices = e_to_v->links(e);

          // Find local index of edge vertices in the cell geometry map
          auto it0 = std::ranges::find(cell_vertices, edge_vertices[0]);
          assert(it0 != cell_vertices.end());
          const std::size_t local0
              = std::ranges::distance(cell_vertices.begin(), it0);
          auto it1 = std::ranges::find(cell_vertices, edge_vertices[1]);
          assert(it1 != cell_vertices.end());
          const std::size_t local1
              = std::ranges::distance(cell_vertices.begin(), it1);

          auto x_dofs = md::submdspan(x_dofmap, cells.front(), md::full_extent);
          std::span<const T, 3> x0(x.data() + 3 * x_dofs[local0], 3);
          std::span<const T, 3> x1(x.data() + 3 * x_dofs[local1], 3);

          // Compute length of edge between vertex x0 and x1
          edge_length[e] = std::sqrt(std::transform_reduce(
              x0.begin(), x0.end(), x1.begin(), 0.0, std::plus<>(),
              [](T a, T b) { return (a - b) * (a - b); }));
        }
      });

  // Get longest edge of each face
  auto f_to_v = mesh.topology()->connectivity(2, 0);
  assert(f_to_v);
  auto f_to_e = mesh.topology()->connectivity(2, 1);
  assert(f_to_e);
  const std::vector global_indices
      = mesh.topology()->index_map(0)->global_indices();
  common::for_each_range(
      f_to_v->num_nodes(), num_threads,
      [&f_to_v, &f_to_e, &edge_length, &global_indices, &long_edge,
       &edge_ratio_ok, tdim, min_ratio](std::int64_t f0, std::int64_t f1)
      {
        for (std::int64_t f = f0; f < f1; ++f)
        {
          std::span<const std::int32_t> face_edges = f_to_e->links(f);

          std::int32_t imax = 0;
          T max_len = 0.0;
          T min_len = std::numeric_limits<T>::max();

          for (int i = 0; i < 3; ++i)
          {
            const T e_len = edge_length[face_edges[i]];
            min_len = std::min(e_len, min_len);
            if (e_len > max_len)
            {
              max_len = e_len;
              imax = i;
            }
            else if (tdim == 3 and e_len == max_len)
            {
              // If edges are the same length, compare global index of
              // opposite vertex.  Only important so that tetrahedral
              // faces have a matching refinement pattern across
              // processes.
              std::span<const std::int32_t> vertices = f_to_v->links(f);
              const int vmax = vertices[imax];
              const int vi = vertices[i];
              if (global_indices[vi] > global_indices[vmax])
                imax = i;
            }
          }

          // Only save edge ratio in 2D
          if (tdim == 2)
            edge_ratio_ok[f] = (min_len / max_len >= min_ratio);

          long_edge[f] = face_edges[imax];
        }
      });

  return std::pair(std::move(long_edge), std::move(edge_ratio_ok));
}

/// @brief Join per-range buffers, in order, using multiple threads.
///
/// @param[in] chunks Buffers to join. A single buffer is moved into the
/// result.
/// @param[in] num_threads Number of threads to use. Must be >= 1.
/// @return The buffers, joined end to end.
template <typename U>
std::vector<U> join(std::vector<std::vector<U>>&& chunks, int num_threads)
{
  if (chunks.size() == 1)
    return std::move(chunks.front());

  std::vector<std::size_t> offsets(chunks.size() + 1, 0);
  for (std::size_t i = 0; i < chunks.size(); ++i)
    offsets[i + 1] = offsets[i] + chunks[i].size();
  std::vector<U> joined(offsets.back());

  // The minimum range size is 1, as each item is a whole buffer
  common::for_each_range(
      chunks.size(), num_threads,
      [&chunks, &offsets, &joined](std::size_t i0, std::size_t i1)
      {
        for (std::size_t i = i0; i < i1; ++i)
        {
          std::ranges::copy(chunks[i], std::next(joined.begin(), offsets[i]));
          chunks[i] = std::vector<U>();
        }
      },
      1);
  return joined;
}

/// @brief Subdivide the cells `[c0, c1)`, appending the child cells
/// and their parent data in cell order.
///
/// @param[in] c0 First cell to subdivide.
/// @param[in] c1 One past the last cell to subdivide.
/// @param[in] topology Mesh topology, with cell-to-vertex, cell-to-edge
/// and cell-to-face connectivity.
/// @param[in] marked_edges Marker for each edge.
/// @param[in] new_vertex_map Global index of the new vertex on each
/// marked edge.
/// @param[in] global_indices Global index in the refined mesh of each
/// vertex.
/// @param[in] long_edge Longest edge of each face.
/// @param[in] edge_ratio_ok For each cell in 2D, whether a uniform
/// subdivision is preferable.
/// @param[in,out] cell_topology Global vertex indices of the child
/// cells. Appended to.
/// @param[in,out] parent_cell Parent cell of each child cell, if not
/// `nullptr`. Appended to.
/// @param[in,out] parent_facet Parent facet of each child facet, if
/// not `nullptr`. Appended to.
inline void
subdivide_cells(std::int32_t c0, std::int32_t c1,
                const mesh::Topology& topology,
                std::span<const std::int8_t> marked_edges,
                const graph::AdjacencyList<std::int64_t>& new_vertex_map,
                std::span<const std::int64_t> global_indices,
                std::span<const std::int32_t> long_edge,
                std::span<const std::int8_t> edge_ratio_ok,
                std::vector<std::int64_t>& cell_topology,
                std::vector<std::int32_t>* parent_cell,
                std::vector<std::int8_t>* parent_facet)
{
  const int tdim = topology.dim();
  const int num_cell_edges = tdim * 3 - 3;
  const int num_cell_vertices = tdim + 1;
  auto c_to_v = topology.connectivity(tdim, 0);
  assert(c_to_v);
  auto c_to_e = topology.connectivity(tdim, 1);
  assert(c_to_e);
  auto c_to_f = topology.connectivity(tdim, 2);
  assert(c_to_f);

  std::vector<std::int64_t> indices(num_cell_vertices + num_cell_edges);

  // Longest edge of each face in cell-local indexing.
  std::vector<std::int32_t> longest_edge;
  for (std::int32_t c = c0; c < c1; ++c)
  {
    // Create vector of indices in the order [vertices][edges], 3+3 in
    // 2D, 4+6 in 3D

    // Copy vertices
    std::span<const std::int32_t> vertices = c_to_v->links(c);
    for (std::size_t v = 0; v < vertices.size(); ++v)
      indices[v] = global_indices[vertices[v]];

    // Get cell-local indices of marked edges
    std::span<const std::int32_t> edges = c_to_e->links(c);
    bool no_edge_marked = true;
    for (std::size_t ei = 0; ei < edges.size(); ++ei)
    {
      if (marked_edges[edges[ei]])
      {
        no_edge_marked = false;
        std::span<const std::int64_t> nv = new_vertex_map.links(edges[ei]);
        assert(nv.size() == 1);
        indices[num_cell_vertices + ei] = nv[0];
      }
      else
        indices[num_cell_vertices + ei] = -1;
    }

    if (no_edge_marked)
    {
      // Copy over existing cell to new topology
      for (std::int32_t v : vertices)
        cell_topology.push_back(global_indices[v]);

      if (parent_cell)
        parent_cell->push_back(c);

      if (parent_facet)
      {
        if (tdim == 3)
          parent_facet->insert(parent_facet->end(), {0, 1, 2, 3});
        else
          parent_facet->insert(parent_facet->end(), {0, 1, 2});
      }
    }
    else
    {
      // Need longest edges of each face in cell local indexing. NB in
      // 2D the face is the cell itself, and there is just one entry.
      longest_edge.clear();
      for (std::int32_t f : c_to_f->links(c))
        longest_edge.push_back(long_edge[f]);

      // Convert to cell local index
      for (std::int32_t& p : longest_edge)
      {
        for (std::size_t ej = 0; ej < edges.size(); ++ej)
        {
          if (p == edges[ej])
          {
            p = ej;
            break;
          }
        }
      }

      const bool uniform = (tdim == 2) ? edge_ratio_ok[c] : false;
      const auto [simplex_set_b, simplex_set_size]
          = get_simplices(indices, longest_edge, tdim, uniform);
      std::span<const std::int32_t> simplex_set(simplex_set_b.data(),
                                                simplex_set_size);

      // Save parent index
      const std::int32_t ncells = simplex_set.size() / num_cell_vertices;
      if (parent_cell)
        parent_cell->insert(parent_cell->end(), ncells, c);

      if (parent_facet)
      {
        if (tdim == 3)
        {
          auto npf = compute_parent_facets<3>(simplex_set);
          parent_facet->insert(parent_facet->end(), npf.begin(),
                               std::next(npf.begin(), simplex_set.size()));
        }
        else
        {
          auto npf = compute_parent_facets<2>(simplex_set);
          parent_facet->insert(parent_facet->end(), npf.begin(),
                               std::next(npf.begin(), simplex_set.size()));
        }
      }

      // Convert from cell local index to mesh index and add to cells
      for (std::int32_t v : simplex_set)
        cell_topology.push_back(indices[v]);
    }
  }
}

/// @brief Convenient interface for both uniform and marker refinement
///
/// @note The parent facet map gives you the map from a cell given by parent
/// cell map to the local index (relative to the cell), e.g. the i-th entry of
/// parent facets relates to the local facet index of the i-th entry parent
/// cell.
///
/// @param[in] neighbor_comm Neighbourhood communciator scattering owned edges
/// to processes with ghosts
/// @param[in] marked_edges A marker for all edges on the process (local +
/// ghosts) indicating if an edge should be refined
/// @param[in] shared_edges For each local edge on a process map to ghost
/// processes
/// @param[in] mesh The mesh
/// @param[in] long_edge A map from each face to its longest edge. Index is
/// local to the process.
/// @param[in] edge_ratio_ok For each face in a 2D mesh this error contains a
/// marker indicating if the ratio between smallest and largest edge is bigger
/// than sqrt(2)/2
/// @param[in] option Option to compute additional information relating refined
/// and original mesh entities
/// @param[in] num_threads Number of threads for subdividing the cells.
/// Must be >= 1.
/// @return (0) The new mesh topology, (1) the new flattened mesh geometry, (3)
/// Shape of the new geometry_shape, (4) Map from new cells to parent cells
/// and (5) map from refined facets to parent facets.
template <std::floating_point T>
std::tuple<graph::AdjacencyList<std::int64_t>, std::vector<T>,
           std::array<std::size_t, 2>, std::optional<std::vector<std::int32_t>>,
           std::optional<std::vector<std::int8_t>>>
compute_refinement(MPI_Comm neighbor_comm,
                   std::span<const std::int8_t> marked_edges,
                   const graph::AdjacencyList<int>& shared_edges,
                   const mesh::Mesh<T>& mesh,
                   std::span<const std::int32_t> long_edge,
                   std::span<const std::int8_t> edge_ratio_ok, Option option,
                   int num_threads = 1)
{
  const int tdim = mesh.topology()->dim();
  const int num_cell_vertices = tdim + 1;

  const bool compute_facets = option_parent_facet(option);
  const bool compute_parent_cell = option_parent_cell(option);

  // Make new vertices in parallel
  common::Timer timer_v("PLAZA: create new vertices");
  const auto [new_vertex_map, new_vertex_coords, xshape]
      = create_new_vertices(neighbor_comm, shared_edges, mesh, marked_edges);
  timer_v.stop();
  timer_v.flush();

  common::Timer timer_c("PLAZA: subdivide cells");

  auto map_c = mesh.topology()->index_map(tdim);
  assert(map_c);

  std::int32_t num_new_vertices_local = std::count(
      marked_edges.begin(),
      marked_edges.begin() + mesh.topology()->index_map(1)->size_local(), true);

  const std::vector<std::int64_t> global_indices
      = adjust_indices(*mesh.topology()->index_map(0), num_new_vertices_local);

  const std::int32_t num_cells = map_c->size_local();

  // Refine cells with marked edges. Each sub-range of cells appends to
  // its own buffers, which are joined in cell order.
  const int num_ranges = common::num_sub_ranges(num_cells, num_threads);
  std::vector<std::vector<std::int64_t>> cell_topology_t(num_ranges);
  std::vector<std::vector<std::int32_t>> parent_cell_t(num_ranges);
  std::vector<std::vector<std::int8_t>> parent_facet_t(num_ranges);
  common::for_each_range(
      num_cells, num_threads,
      [&mesh, marked_edges, &new_vertex_map, &global_indices, long_edge,
       edge_ratio_ok, compute_parent_cell, compute_facets, tdim,
       num_cell_vertices, &cell_topology_t, &parent_cell_t,
       &parent_facet_t](int t, std::int64_t c0, std::int64_t c1)
      {
        const std::size_t max_children = std::size_t(1) << tdim;
        const std::size_t n = c1 - c0;
        cell_topology_t[t].reserve(n * max_children * num_cell_vertices);
        if (compute_parent_cell)
          parent_cell_t[t].reserve(n * max_children);
        if (compute_facets)
          parent_facet_t[t].reserve(n * max_children * num_cell_vertices);
        subdivide_cells(c0, c1, *mesh.topology(), marked_edges, new_vertex_map,
                        global_indices, long_edge, edge_ratio_ok,
                        cell_topology_t[t],
                        compute_parent_cell ? &parent_cell_t[t] : nullptr,
                        compute_facets ? &parent_facet_t[t] : nullptr);
      });

  std::vector<std::int64_t> cell_topology
      = join(std::move(cell_topology_t), num_threads);
  std::optional<std::vector<std::int32_t>> parent_cell(std::nullopt);
  if (compute_parent_cell)
    parent_cell = join(std::move(parent_cell_t), num_threads);
  std::optional<std::vector<std::int8_t>> parent_facet(std::nullopt);
  if (compute_facets)
    parent_facet = join(std::move(parent_facet_t), num_threads);

  assert(cell_topology.size() % num_cell_vertices == 0);
  std::vector<std::int32_t> offsets(
      cell_topology.size() / num_cell_vertices + 1, 0);
  for (std::size_t i = 0; i < offsets.size() - 1; ++i)
    offsets[i + 1] = offsets[i] + num_cell_vertices;
  graph::AdjacencyList cell_adj(std::move(cell_topology), std::move(offsets));

  return {std::move(cell_adj), std::move(new_vertex_coords), xshape,
          std::move(parent_cell), std::move(parent_facet)};
}
} // namespace impl

/// Refine with markers returning new mesh data.
///
/// @param[in] mesh Input mesh to be refined
/// @param[in] edges Indices of the edges that should be split by this
/// refinement
/// @param[in] option Control the computation of parent facets, parent
/// cells. If an option is unselected, an empty list is returned.
/// @param[in] num_threads Number of threads to use. Must be >= 1.
/// @return New mesh data: cell topology, vertex coordinates and parent
/// cell index, and stored parent facet indices (if requested).
template <std::floating_point T>
std::tuple<graph::AdjacencyList<std::int64_t>, std::vector<T>,
           std::array<std::size_t, 2>, std::optional<std::vector<std::int32_t>>,
           std::optional<std::vector<std::int8_t>>>
compute_refinement_data(const mesh::Mesh<T>& mesh,
                        std::optional<std::span<const std::int32_t>> edges,
                        Option option, int num_threads = 1)
{
  if (num_threads < 1)
    throw std::invalid_argument("num_threads must be >= 1.");

  common::Timer t0("PLAZA: refine");
  auto topology = mesh.topology();
  assert(topology);

  if (topology->cell_type() != mesh::CellType::triangle
      and topology->cell_type() != mesh::CellType::tetrahedron)
  {
    throw std::invalid_argument("Cell type not supported");
  }

  auto map_e = topology->index_map(1);
  if (!map_e)
    throw std::runtime_error("Edges must be initialised");

  // Ranks sharing an owned or ghost edge with this rank, and for each
  // edge the sharing ranks as positions in ranks
  auto [ranks, _data, _offsets] = common::compute_sharing_neighbourhood(*map_e);
  graph::AdjacencyList<int> edge_ranks(std::move(_data), std::move(_offsets));

  // Get number of neighbors
  std::vector<std::int8_t> marked_edges(
      map_e->size_local() + map_e->num_ghosts(), !edges.has_value());
  std::vector<std::vector<std::int32_t>> marked_for_update(ranks.size());

  if (edges)
  {
    for (auto edge : edges.value())
    {
      if (!marked_edges[edge])
      {
        marked_edges[edge] = true;

        // If it is a shared edge, add all sharing neighbors to update set
        for (int rank : edge_ranks.links(edge))
          marked_for_update[rank].push_back(edge);
      }
    }
  }

  MPI_Comm comm;
  MPI_Dist_graph_create_adjacent(mesh.comm(), ranks.size(), ranks.data(),
                                 MPI_UNWEIGHTED, ranks.size(), ranks.data(),
                                 MPI_UNWEIGHTED, MPI_INFO_NULL, false, &comm);

  // Communicate any shared edges
  update_logical_edgefunction(comm, marked_for_update, marked_edges, *map_e);

  // Enforce rules about refinement (i.e. if any edge is marked in a
  // triangle, then the longest edge must also be marked).
  const auto [long_edge, edge_ratio_ok]
      = impl::face_long_edge(mesh, num_threads);
  impl::enforce_rules(comm, edge_ranks, marked_edges, *topology, long_edge,
                      num_threads);

  auto [cell_adj, new_vertex_coords, xshape, parent_cell, parent_facet]
      = impl::compute_refinement(comm, marked_edges, edge_ranks, mesh,
                                 long_edge, edge_ratio_ok, option, num_threads);
  MPI_Comm_free(&comm);

  return {std::move(cell_adj), std::move(new_vertex_coords), xshape,
          std::move(parent_cell), std::move(parent_facet)};
}

} // namespace dolfinx::refinement::plaza
