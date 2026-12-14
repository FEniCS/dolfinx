// Copyright (C) 2019-2021 Garth N. Wells and Jørgen S. Dokken
//
// This file is part of DOLFINx (https://www.fenicsproject.org)
//
// SPDX-License-Identifier:    LGPL-3.0-or-later

#pragma once

#include "BoundingBoxTree.h"
#include "gjk.h"
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <concepts>
#include <cstdint>
#include <dolfinx/common/MPI.h>
#include <dolfinx/common/log.h>
#include <dolfinx/fem/CoordinateElement.h>
#include <dolfinx/fem/ElementDofLayout.h>
#include <dolfinx/graph/AdjacencyList.h>
#include <dolfinx/mesh/Mesh.h>
#include <limits>
#include <map>
#include <mpi.h>
#include <numeric>
#include <optional>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

namespace dolfinx::geometry
{
/// @brief Information on the ownership of points distributed across
/// processes.
/// @tparam T Mesh geometry floating type.
template <std::floating_point T>
struct PointOwnershipData
{
  std::vector<int> src_owner; ///<  Ranks owning each point sent into ownership
                              ///<  determination for current process
  std::vector<int>
      dest_owners; ///< Ranks that sent `dest_points` to current process
  std::vector<T> dest_points; ///< Points that are owned by current process
  std::vector<std::int32_t>
      dest_cells; ///< Cell indices (local to process) where each entry of
                  ///< `dest_points` is located
};

/// @brief Compute the shortest vector from a mesh entity to a point.
///
/// @param[in] mesh The mesh
/// @param[in] dim Topological dimension of the mesh entity
/// @param[in] entities List of entities
/// @param[in] points Set of points (`shape=(num_points, 3)`), using
/// row-major storage.
/// @return An array of vectors (shape=(num_points, 3)) where the ith
/// row is the shortest vector between the ith entity and the ith point.
/// Storage is row-major.
template <std::floating_point T>
std::vector<T> shortest_vector(const mesh::Mesh<T>& mesh, int dim,
                               std::span<const std::int32_t> entities,
                               std::type_identity_t<std::span<const T>> points)
{
  const int tdim = mesh.topology()->dim();
  if (dim != tdim)
  {
    // Connectivity creation can be collective, even for empty batches.
    mesh.topology_mutable()->create_connectivity(dim, tdim);
    mesh.topology_mutable()->create_connectivity(tdim, dim);
  }
  if (entities.empty())
    return {};

  const mesh::Geometry<T>& geometry = mesh.geometry();

  std::span<const T> geom_dofs = geometry.x();
  auto x_dofmap = geometry.dofmaps().front();
  std::vector<T> shortest_vectors;
  shortest_vectors.reserve(3 * entities.size());
  std::int32_t num_not_converged = 0;
  // Entity node coordinates, sized for a cell; an entity has no more
  // nodes than a cell
  std::vector<T> nodes(3 * x_dofmap.extent(1));

  // Append the shortest vector from point e to the entity with node
  // coordinates nodes[0, 3 * num_nodes)
  auto append_shortest_vector
      = [&points, &nodes, &entities, &shortest_vectors,
         &num_not_converged](std::size_t e, std::size_t num_nodes)
  {
    auto [d, converged]
        = compute_distance_gjk(points.subspan(3 * e, 3),
                               std::span<const T>(nodes).first(3 * num_nodes));
    if (!converged)
    {
      ++num_not_converged;
      logger().debug("GJK did not converge for entity {}.", entities[e]);
    }
    shortest_vectors.insert(shortest_vectors.end(), d.begin(), d.end());
  };

  if (dim == tdim)
  {
    for (std::size_t e = 0; e < entities.size(); e++)
    {
      // Check that we have sent in valid entities, i.e. that they exist in the
      // local dofmap. One gets a cryptical memory segfault if entities is -1
      assert(entities[e] >= 0);
      auto dofs = md::submdspan(x_dofmap, entities[e], md::full_extent);
      for (std::size_t i = 0; i < dofs.size(); ++i)
      {
        const std::int32_t pos = 3 * dofs[i];
        for (std::size_t j = 0; j < 3; ++j)
          nodes[3 * i + j] = geom_dofs[pos + j];
      }

      append_shortest_vector(e, dofs.size());
    }
  }
  else
  {
    auto e_to_c = mesh.topology()->connectivity(dim, tdim);
    assert(e_to_c);
    auto c_to_e = mesh.topology_mutable()->connectivity(tdim, dim);
    assert(c_to_e);
    const fem::ElementDofLayout cmap_dof_layout
        = geometry.cmaps().front().create_dof_layout();
    for (std::size_t e = 0; e < entities.size(); e++)
    {
      const std::int32_t index = entities[e];

      // Find attached cell
      assert(e_to_c->num_links(index) > 0);
      const std::int32_t c = e_to_c->links(index)[0];

      // Find local number of entity wrt cell
      auto cell_entities = c_to_e->links(c);
      auto it0 = std::find(cell_entities.begin(), cell_entities.end(), index);
      assert(it0 != cell_entities.end());
      const int local_cell_entity
          = std::ranges::distance(cell_entities.begin(), it0);

      // Tabulate geometry dofs for the entity
      auto dofs = md::submdspan(x_dofmap, c, md::full_extent);
      const std::vector<int>& entity_dofs
          = cmap_dof_layout.entity_closure_dofs(dim, local_cell_entity);
      for (std::size_t i = 0; i < entity_dofs.size(); i++)
      {
        const std::int32_t pos = 3 * dofs[entity_dofs[i]];
        for (std::size_t j = 0; j < 3; ++j)
          nodes[3 * i + j] = geom_dofs[pos + j];
      }

      append_shortest_vector(e, entity_dofs.size());
    }
  }

  if (num_not_converged > 0)
  {
    logger().warn("GJK did not converge for {} of {} entities. Using "
                  "estimates.",
                  num_not_converged, entities.size());
  }

  return shortest_vectors;
}

/// @brief Compute squared distance between point and bounding box.
///
/// @param[in] b Bounding box coordinates
/// @param[in] x A point
/// @return The shortest distance between the bounding box `b` and the
/// point `x`. Returns zero if `x` is inside box.
template <std::floating_point T>
T compute_squared_distance_bbox(std::span<const T, 6> b,
                                std::span<const T, 3> x)
{
  auto b0 = b.template subspan<0, 3>();
  auto b1 = b.template subspan<3, 3>();
  return std::transform_reduce(x.begin(), x.end(), b0.begin(), 0.0,
                               std::plus<>{},
                               [](auto x, auto b)
                               {
                                 auto dx = x - b;
                                 return dx > 0 ? 0 : dx * dx;
                               })
         + std::transform_reduce(x.begin(), x.end(), b1.begin(), 0.0,
                                 std::plus<>{},
                                 [](auto x, auto b)
                                 {
                                   auto dx = x - b;
                                   return dx < 0 ? 0 : dx * dx;
                                 });
}

/// @brief Compute the squared distance between a point and a mesh
/// entity.
///
/// The distance is computed between the ith input points and the ith
/// input entity.
///
/// @note Uses the GJK algorithm, see geometry::compute_distance_gjk for
/// details.
/// @note Uses a convex hull approximation of linearized geometry
/// @param[in] mesh Mesh containing the entities
/// @param[in] dim The topological dimension of the mesh entities
/// @param[in] entities The indices of the mesh entities (local to process)
/// @param[in] points The set points from which to computed the shortest
/// (shape=(num_points, 3)). Storage is row-major.
/// @return Squared shortest distance from points[i] to entities[i]
template <std::floating_point T>
std::vector<T> squared_distance(const mesh::Mesh<T>& mesh, int dim,
                                std::span<const std::int32_t> entities,
                                std::type_identity_t<std::span<const T>> points)
{
  std::vector<T> v = shortest_vector(mesh, dim, entities, points);
  std::vector<T> d(v.size() / 3, 0);
  for (std::size_t i = 0; i < d.size(); ++i)
    for (std::size_t j = 0; j < 3; ++j)
      d[i] += v[3 * i + j] * v[3 * i + j];
  return d;
}

namespace impl
{
/// Check whether bounding box is a leaf node
constexpr bool is_leaf(std::array<std::int32_t, 2> bbox)
{
  // Leaf nodes are marked by setting child_0 equal to child_1
  return bbox[0] == bbox[1];
}

/// A point `x` is inside a bounding box `b` if each component of its
/// coordinates lies within the range `[b(0,i), b(1,i)]` that defines
/// the bounds of the bounding box, b(0,i) <= x[i] <= b(1,i) for i = 0,
/// 1, 2
template <std::floating_point T>
constexpr bool point_in_bbox(std::span<const T, 6> b, std::span<const T, 3> x)
{
  constexpr T rtol = 1e-14;
  bool in = true;
  for (std::size_t i = 0; i < 3; i++)
  {
    T eps = rtol * (b[i + 3] - b[i]);
    in &= (x[i] >= (b[i] - eps)) && (x[i] <= (b[i + 3] + eps));
    if (!in)
      break;
  }

  return in;
}

/// A bounding box "a" is contained inside another bounding box "b", if
/// each  of its intervals [a(0,i), a(1,i)] is contained in [b(0,i),
/// b(1,i)], a(0,i) <= b(1, i) and a(1,i) >= b(0, i)
template <std::floating_point T>
constexpr bool bbox_in_bbox(std::span<const T, 6> a, std::span<const T, 6> b)
{
  constexpr T rtol = 1e-14;
  auto a0 = a.template subspan<0, 3>();
  auto a1 = a.template subspan<3, 3>();
  auto b0 = b.template subspan<0, 3>();
  auto b1 = b.template subspan<3, 3>();

  bool in = true;
  for (std::size_t i = 0; i < 3; i++)
  {
    T eps = rtol * (b1[i] - b0[i]);
    in &= a1[i] >= (b0[i] - eps);
    in &= a0[i] <= (b1[i] + eps);
  }

  return in;
}

/// Scratch storage reused across the whole closest-entity search (see
/// squared_distance_entity and _compute_closest_entity).
template <std::floating_point T>
struct ClosestEntityScratch
{
  std::vector<T> nodes; ///< Entity geometry dof coordinates. Sized once to
                        ///< the largest coordinate element in the mesh; only
                        ///< the leading `3 * num_nodes` entries are used for
                        ///< a given entity.
  const fem::ElementDofLayout&
      cmap_dof_layout; ///< Coordinate-element dof layout
  std::int32_t num_not_converged
      = 0; ///< Number of GJK distance computations that did not converge
};

/// @brief Compute the squared distance from a point to a mesh entity.
///
/// Uses scratch storage shared by the closest-entity search.
/// @param[in] mesh Mesh containing the entity.
/// @param[in] dim Topological dimension of the entity.
/// @param[in] entity Index of the entity (local to process).
/// @param[in] point Point to compute the distance from.
/// @param[in, out] scratch Search scratch storage.
/// @return Squared shortest distance from `point` to `entity`.
template <std::floating_point T>
T squared_distance_entity(const mesh::Mesh<T>& mesh, int dim,
                          std::int32_t entity, std::span<const T, 3> point,
                          ClosestEntityScratch<T>& scratch)
{
  const int tdim = mesh.topology()->dim();
  const mesh::Geometry<T>& geometry = mesh.geometry();
  std::span<const T> geom_dofs = geometry.x();
  auto x_dofmap = geometry.dofmaps().front();

  std::size_t num_nodes = 0;
  if (dim == tdim)
  {
    assert(entity >= 0);
    auto dofs = md::submdspan(x_dofmap, entity, md::full_extent);
    assert(3 * dofs.size() <= scratch.nodes.size());
    for (std::size_t i = 0; i < dofs.size(); ++i)
    {
      const std::int32_t pos = 3 * dofs[i];
      for (std::size_t j = 0; j < 3; ++j)
        scratch.nodes[3 * i + j] = geom_dofs[pos + j];
    }
    num_nodes = dofs.size();
  }
  else
  {
    mesh.topology_mutable()->create_connectivity(dim, tdim);
    mesh.topology_mutable()->create_connectivity(tdim, dim);
    auto e_to_c = mesh.topology()->connectivity(dim, tdim);
    assert(e_to_c);
    auto c_to_e = mesh.topology_mutable()->connectivity(tdim, dim);
    assert(c_to_e);

    // Find attached cell
    assert(e_to_c->num_links(entity) > 0);
    const std::int32_t c = e_to_c->links(entity)[0];

    // Find local number of entity wrt cell
    auto cell_entities = c_to_e->links(c);
    auto it0 = std::find(cell_entities.begin(), cell_entities.end(), entity);
    assert(it0 != cell_entities.end());
    const int local_cell_entity
        = std::ranges::distance(cell_entities.begin(), it0);

    // Tabulate geometry dofs for the entity
    auto dofs = md::submdspan(x_dofmap, c, md::full_extent);
    const std::vector<int>& entity_dofs
        = scratch.cmap_dof_layout.entity_closure_dofs(dim, local_cell_entity);
    assert(3 * entity_dofs.size() <= scratch.nodes.size());
    for (std::size_t i = 0; i < entity_dofs.size(); i++)
    {
      const std::int32_t pos = 3 * dofs[entity_dofs[i]];
      for (std::size_t j = 0; j < 3; ++j)
        scratch.nodes[3 * i + j] = geom_dofs[pos + j];
    }
    num_nodes = entity_dofs.size();
  }

  auto [d, converged] = compute_distance_gjk(
      point, std::span<const T>(scratch.nodes).first(3 * num_nodes));
  if (!converged)
  {
    ++scratch.num_not_converged;
    logger().debug("GJK did not converge for entity {}.", entity);
  }
  return d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
}

/// Compute closest entity {closest_entity, R2} (recursive).
template <std::floating_point T>
std::pair<std::int32_t, T>
_compute_closest_entity(const geometry::BoundingBoxTree<T>& tree,
                        std::span<const T, 3> point, std::int32_t node,
                        const mesh::Mesh<T>& mesh, std::int32_t closest_entity,
                        T R2, ClosestEntityScratch<T>& scratch)
{
  // Get children of current bounding box node (child_1 denotes entity
  // index for leaves)
  const std::array<std::int32_t, 2> bbox = tree.bbox(node);
  T r2;
  if (is_leaf(bbox))
  {
    // If point cloud tree the exact distance is easy to compute
    if (tree.tdim() == 0)
    {
      std::array<T, 6> diff = tree.get_bbox(node);
      for (std::size_t k = 0; k < 3; ++k)
        diff[k] -= point[k];
      r2 = diff[0] * diff[0] + diff[1] * diff[1] + diff[2] * diff[2];
    }
    else
    {
      r2 = compute_squared_distance_bbox<T>(tree.get_bbox(node), point);

      // If bounding box closer than previous closest entity, use gjk to
      // obtain exact distance to the convex hull of the entity
      if (r2 <= R2)
      {
        r2 = squared_distance_entity(mesh, tree.tdim(), bbox.back(), point,
                                     scratch);
      }
    }

    // If entity is closer than best result so far, return it
    if (r2 <= R2)
    {
      closest_entity = bbox.back();
      R2 = r2;
    }

    return {closest_entity, R2};
  }
  else
  {
    // If bounding box is outside radius, then don't search further
    r2 = compute_squared_distance_bbox<T>(tree.get_bbox(node), point);
    if (r2 > R2)
      return {closest_entity, R2};

    // Check both children. We use R2 (as opposed to r2), as a bounding
    // box can be closer than the actual entity.
    std::pair<std::int32_t, T> p0 = _compute_closest_entity(
        tree, point, bbox.front(), mesh, closest_entity, R2, scratch);
    std::pair<std::int32_t, T> p1 = _compute_closest_entity(
        tree, point, bbox.back(), mesh, p0.first, p0.second, scratch);
    return p1;
  }
}

/// @brief Compute collisions with a single point.
/// @param[in] tree Bounding box tree.
/// @param[in] points The points (`shape=(num_points, 3)`).
/// @param[in, out] entities List of colliding entities (local to
/// process).
/// @param[in, out] stack Scratch stack of deferred subtrees.
template <std::floating_point T>
void _compute_collisions_point(const geometry::BoundingBoxTree<T>& tree,
                               std::span<const T, 3> p,
                               std::vector<std::int32_t>& entities,
                               std::vector<std::int32_t>& stack)
{
  assert(stack.empty());
  std::int32_t next = tree.num_bboxes() - 1;
  std::span<const T> coords = tree.bbox_coordinates();
  auto view_bbox = [&coords](std::int32_t node)
  { return std::span<const T, 6>(coords.data() + 6 * node, 6); };
  while (next != -1)
  {
    if (std::array bbox = tree.bbox(next);
        is_leaf(bbox) and point_in_bbox(view_bbox(next), p))
    {
      // If box is a leaf node then add it to the list of colliding
      // entities
      entities.push_back(bbox[1]);
      next = -1;
    }
    else
    {
      // Check whether the point collides with child nodes (left and
      // right)
      bool left = point_in_bbox(view_bbox(bbox[0]), p);
      bool right = point_in_bbox(view_bbox(bbox[1]), p);
      if (left and right)
      {
        // If the point collides with both child nodes, add the right
        // node to the stack (for later visiting) and continue the tree
        // traversal with the left subtree
        stack.push_back(bbox[1]);
        next = bbox[0];
      }
      else if (left)
      {
        // Traverse the current node's left subtree
        next = bbox[0];
      }
      else if (right)
      {
        // Traverse the current node's right subtree
        next = bbox[1];
      }
      else
        next = -1;
    }

    // If tree traversal reaches a dead end (box is a leaf node or no
    // collision detected), check the stack for deferred subtrees
    if (next == -1 and !stack.empty())
    {
      next = stack.back();
      stack.pop_back();
    }
  }
}

// Compute collisions with tree (recursive)
template <std::floating_point T>
void _compute_collisions_tree(const geometry::BoundingBoxTree<T>& A,
                              const geometry::BoundingBoxTree<T>& B,
                              std::int32_t node_A, std::int32_t node_B,
                              std::vector<std::int32_t>& entities)
{
  // If bounding boxes don't collide, then don't search further
  if (!bbox_in_bbox<T>(A.get_bbox(node_A), B.get_bbox(node_B)))
    return;

  // Get bounding boxes for current nodes
  const std::array<std::int32_t, 2> bbox_A = A.bbox(node_A);
  const std::array<std::int32_t, 2> bbox_B = B.bbox(node_B);

  // Check whether we've reached a leaf in A or B
  const bool is_leaf_A = is_leaf(bbox_A);
  const bool is_leaf_B = is_leaf(bbox_B);
  if (is_leaf_A and is_leaf_B)
  {
    // If both boxes are leaves (which we know collide), then add them
    // child_1 denotes entity for leaves
    entities.push_back(bbox_A[1]);
    entities.push_back(bbox_B[1]);
  }
  else if (is_leaf_A)
  {
    // If we reached the leaf in A, then descend B
    _compute_collisions_tree(A, B, node_A, bbox_B[0], entities);
    _compute_collisions_tree(A, B, node_A, bbox_B[1], entities);
  }
  else if (is_leaf_B)
  {
    // If we reached the leaf in B, then descend A
    _compute_collisions_tree(A, B, bbox_A[0], node_B, entities);
    _compute_collisions_tree(A, B, bbox_A[1], node_B, entities);
  }
  else if (node_A > node_B)
  {
    // At this point, we know neither is a leaf so descend the largest
    // tree first. Note that nodes are added in reverse order with the
    // top bounding box at the end so the largest tree (the one with the
    // the most boxes left to traverse) has the largest node number.
    _compute_collisions_tree(A, B, bbox_A[0], node_B, entities);
    _compute_collisions_tree(A, B, bbox_A[1], node_B, entities);
  }
  else
  {
    _compute_collisions_tree(A, B, node_A, bbox_B[0], entities);
    _compute_collisions_tree(A, B, node_A, bbox_B[1], entities);
  }

  // Note that cases above can be collected in fewer cases but this way
  // the logic is easier to follow.
}

} // namespace impl

/// @brief Create a bounding box tree for the midpoints of a subset of
/// entities.
/// @param[in] mesh The mesh
/// @param[in] tdim The topological dimension of the entity
/// @param[in] entities List of local entity indices
/// @return Bounding box tree for midpoints of entities
template <std::floating_point T>
BoundingBoxTree<T> create_midpoint_tree(const mesh::Mesh<T>& mesh, int tdim,
                                        std::span<const std::int32_t> entities)
{
  logger().info("Building point search tree to accelerate distance queries for "
                "a given topological dimension and subset of entities.");

  const std::vector<T> midpoints
      = mesh::compute_midpoints(mesh, tdim, entities);
  std::vector<std::pair<std::array<T, 3>, std::int32_t>> points(
      entities.size());
  for (std::size_t i = 0; i < points.size(); ++i)
  {
    for (std::size_t j = 0; j < 3; ++j)
      points[i].first[j] = midpoints[3 * i + j];
    points[i].second = entities[i];
  }

  // Build tree
  return BoundingBoxTree(points);
}

/// @brief Compute all collisions between two bounding box trees.
/// @param[in] tree0 First BoundingBoxTree
/// @param[in] tree1 Second BoundingBoxTree
/// @return List of pairs of intersecting box indices from each tree,
/// flattened as a vector of size num_intersections*2
template <std::floating_point T>
std::vector<std::int32_t> compute_collisions(const BoundingBoxTree<T>& tree0,
                                             const BoundingBoxTree<T>& tree1)
{
  // Call recursive find function
  std::vector<std::int32_t> entities;
  if (tree0.num_bboxes() > 0 and tree1.num_bboxes() > 0)
  {
    impl::_compute_collisions_tree(tree0, tree1, tree0.num_bboxes() - 1,
                                   tree1.num_bboxes() - 1, entities);
  }

  return entities;
}

/// @brief Compute collisions between points and leaf bounding boxes.
///
/// Bounding boxes can overlap, therefore points can collide with more
/// than one box.
///
/// @param[in] tree The bounding box tree
/// @param[in] points The points (`shape=(num_points, 3)`). Storage is
/// row-major.
/// @return For each point, the bounding box leaves that collide with
/// the point.
template <std::floating_point T>
graph::AdjacencyList<std::int32_t>
compute_collisions(const BoundingBoxTree<T>& tree, std::span<const T> points)
{
  if (tree.num_bboxes() > 0)
  {
    std::vector<std::int32_t> entities, offsets(points.size() / 3 + 1, 0);
    entities.reserve(points.size() / 3);

    // Scratch stack reused across points.
    std::vector<std::int32_t> stack;
    for (std::size_t p = 0; p < points.size() / 3; ++p)
    {
      impl::_compute_collisions_point(
          tree, std::span<const T, 3>(points.data() + 3 * p, 3), entities,
          stack);
      offsets[p + 1] = entities.size();
    }

    return graph::AdjacencyList(std::move(entities), std::move(offsets));
  }
  else
  {
    return graph::AdjacencyList(
        std::vector<std::int32_t>(),
        std::vector<std::int32_t>(points.size() / 3 + 1, 0));
  }
}

/// @brief Given a set of cells, find the first one that collides with a
/// point.
///
/// A point can collide with more than one cell. The first cell detected
/// to collide with the point is returned. If no collision is detected,
/// -1 is returned.
///
/// @note `cells` can for instance be found by using
/// geometry::compute_collisions between a bounding box tree for the
/// cells of the mesh and the point.
///
/// @param[in] mesh The mesh.
/// @param[in] cells Candidate cells.
/// @param[in] point The point (`shape=(3,)`).
/// @param[in] tol Tolerance for accepting a collision (in the squared
/// distance).
/// @param[in,out] coordinate_dofs Scratch buffer, sized at least
/// `(number of nodes per cell) * 3`, i.e.
/// `mesh.geometry().dofmaps().front().extent(1) * 3`. A larger buffer is
/// permitted (e.g. sized for the largest cell type in a mixed-topology
/// mesh); only the first `(number of nodes per cell) * 3` entries are
/// used. Callers invoking this function once per point in a loop should
/// hoist a single buffer outside the loop and pass it here to avoid a
/// per-call allocation. Its contents on return are unspecified.
/// @return Local cell index, -1 if not found.
template <std::floating_point T>
std::int32_t
compute_first_colliding_cell(const mesh::Mesh<T>& mesh,
                             std::span<const std::int32_t> cells,
                             std::type_identity_t<std::span<const T, 3>> point,
                             std::type_identity_t<T> tol,
                             std::type_identity_t<std::span<T>> coordinate_dofs)
{
  if (cells.empty())
    return -1;

  const mesh::Geometry<T>& geometry = mesh.geometry();
  std::span<const T> geom_dofs = geometry.x();
  auto x_dofmap = geometry.dofmaps().front();
  const std::size_t num_nodes = x_dofmap.extent(1);
  assert(coordinate_dofs.size() >= num_nodes * 3);
  std::span<T> cell_dofs = coordinate_dofs.first(num_nodes * 3);
  for (auto cell : cells)
  {
    auto dofs = md::submdspan(x_dofmap, cell, md::full_extent);
    for (std::size_t i = 0; i < num_nodes; ++i)
    {
      std::copy_n(std::next(geom_dofs.begin(), 3 * dofs[i]), 3,
                  std::next(cell_dofs.begin(), 3 * i));
    }

    auto [shortest_vector, converged] = compute_distance_gjk(point, cell_dofs);
    T d2 = shortest_vector[0] * shortest_vector[0]
           + shortest_vector[1] * shortest_vector[1]
           + shortest_vector[2] * shortest_vector[2];
    // A non-converged estimate is an upper bound on the distance, so
    // d2 < tol still proves a collision
    if (d2 < tol)
      return cell;
    if (!converged)
    {
      logger().debug("GJK did not converge for cell {}. Treating as not "
                     "colliding.",
                     cell);
    }
  }

  return -1;
}

/// @brief Compute closest mesh entity to a point.
///
/// @note Returns a vector filled with index -1 if the bounding box tree
/// is empty.
///
/// @param[in] tree The bounding box tree for the entities
/// @param[in] midpoint_tree A bounding box tree with the midpoints of
/// all the mesh entities. This is used to accelerate the search.
/// @param[in] mesh The mesh
/// @param[in] points The set of points (`shape=(num_points, 3)`).
/// Storage is row-major.
/// @return For each point, the index of the closest mesh entity.
template <std::floating_point T>
std::vector<std::int32_t> compute_closest_entity(
    const BoundingBoxTree<T>& tree, const BoundingBoxTree<T>& midpoint_tree,
    const mesh::Mesh<T>& mesh, std::type_identity_t<std::span<const T>> points)
{
  if (tree.num_bboxes() == 0)
    return std::vector<std::int32_t>(points.size() / 3, -1);

  std::vector<std::int32_t> entities;
  entities.reserve(points.size() / 3);

  const fem::ElementDofLayout cmap_dof_layout
      = mesh.geometry().cmaps().front().create_dof_layout();

  // Scratch buffer sized for the largest coordinate element, to avoid
  // repeated resizing in the closest-entity search (mixed topology may
  // have more than one coordinate element).
  std::size_t max_nodes = 0;
  for (const fem::CoordinateElement<T>& cmap : mesh.geometry().cmaps())
    max_nodes = std::max(max_nodes, static_cast<std::size_t>(cmap.dim()));
  impl::ClosestEntityScratch<T> scratch{std::vector<T>(3 * max_nodes),
                                        cmap_dof_layout};
  for (std::size_t i = 0; i < points.size() / 3; ++i)
  {
    // Use midpoint tree to find initial closest entity to the point.
    // Start by using a leaf node as the initial guess for the input
    // entity
    std::array<std::int32_t, 2> leaf0 = midpoint_tree.bbox(0);
    assert(impl::is_leaf(leaf0));
    std::array<T, 6> diff = midpoint_tree.get_bbox(0);
    for (std::size_t k = 0; k < 3; ++k)
      diff[k] -= points[3 * i + k];
    T R2 = diff[0] * diff[0] + diff[1] * diff[1] + diff[2] * diff[2];

    // Use a recursive search through the bounding box tree
    // to find determine the entity with the closest midpoint.
    // As the midpoint tree only consist of points, the distance
    // queries are lightweight.
    const auto [m_index, m_distance2] = impl::_compute_closest_entity(
        midpoint_tree, std::span<const T, 3>(points.data() + 3 * i, 3),
        midpoint_tree.num_bboxes() - 1, mesh, leaf0[0], R2, scratch);

    // Use a recursives search through the bounding box tree to
    // determine which entity is actually closest.
    // Uses the entity with the closest midpoint as initial guess, and
    // the distance from the midpoint to the point of interest as the
    // initial search radius.
    const auto [index, distance2] = impl::_compute_closest_entity(
        tree, std::span<const T, 3>(points.data() + 3 * i, 3),
        tree.num_bboxes() - 1, mesh, m_index, m_distance2, scratch);

    entities.push_back(index);
  }

  if (scratch.num_not_converged > 0)
  {
    logger().warn("GJK did not converge for {} entity distance computations. "
                  "Using estimates.",
                  scratch.num_not_converged);
  }

  return entities;
}

/// @brief Compute which cells collide with a point.
///
/// A cell collides with a point if their GJK distance is less than
/// `100 * epsilon<T>` times the largest coordinate magnitude of the point
/// and the cell nodes, i.e. at the rounding level of the coordinates.
///
/// @note Uses the GJK algorithm, see geometry::compute_distance_gjk for
/// details.
///
/// @note `candidate_cells` can for instance be found by using
/// geometry::compute_collisions between a bounding box tree and the set
/// of points.
///
/// @param[in] mesh The mesh
/// @param[in] candidate_cells List of candidate colliding cells for the
/// ith point in `points`
/// @param[in] points Points to check for collision (`shape=(num_points,
/// 3)`). Storage is row-major.
/// @return For each point, the cells that collide with the point.
template <std::floating_point T>
graph::AdjacencyList<std::int32_t> compute_colliding_cells(
    const mesh::Mesh<T>& mesh,
    const graph::AdjacencyList<std::int32_t>& candidate_cells,
    std::type_identity_t<std::span<const T>> points)
{
  const mesh::Geometry<T>& geometry = mesh.geometry();
  std::span<const T> geom_dofs = geometry.x();
  auto x_dofmap = geometry.dofmaps().front();
  std::vector<T> cell_dofs(3 * x_dofmap.extent(1));

  std::vector<std::int32_t> offsets = {0};
  offsets.reserve(candidate_cells.num_nodes() + 1);
  std::vector<std::int32_t> colliding_cells;
  std::int32_t num_not_converged = 0;
  for (std::int32_t i = 0; i < candidate_cells.num_nodes(); i++)
  {
    std::span<const T, 3> point(points.data() + 3 * i, 3);
    const T p_max = std::max(
        {std::abs(point[0]), std::abs(point[1]), std::abs(point[2])});
    for (std::int32_t cell : candidate_cells.links(i))
    {
      auto dofs = md::submdspan(x_dofmap, cell, md::full_extent);
      T x_max = p_max;
      for (std::size_t j = 0; j < dofs.size(); ++j)
      {
        for (std::size_t k = 0; k < 3; ++k)
        {
          cell_dofs[3 * j + k] = geom_dofs[3 * dofs[j] + k];
          x_max = std::max(x_max, std::abs(cell_dofs[3 * j + k]));
        }
      }

      auto [d, converged] = compute_distance_gjk(point, cell_dofs);
      if (!converged)
        ++num_not_converged;

      // A non-converged estimate is an upper bound on the distance, so
      // a collision is still proven
      const T tol = 100 * std::numeric_limits<T>::epsilon() * x_max;
      if (d[0] * d[0] + d[1] * d[1] + d[2] * d[2] < tol * tol)
        colliding_cells.push_back(cell);
    }

    offsets.push_back(colliding_cells.size());
  }

  if (num_not_converged > 0)
  {
    logger().warn("GJK did not converge for {} point-cell distance "
                  "computations. Using estimates.",
                  num_not_converged);
  }

  return graph::AdjacencyList(std::move(colliding_cells), std::move(offsets));
}

/// @brief Determine, for a set of points, the owning process of the
/// cell (if any) that contains each point.
///
/// A cell is a *candidate* for a point if the cell's bounding box,
/// padded by `padding`, contains the point. Each candidate is then
/// tested for actual containment of the point with the GJK algorithm.
/// If no candidate actually contains a point, the point is either left
/// unowned or, if `find_closest_cell` is `true`, assigned to the
/// candidate cell closest to it (by GJK distance).
///
/// @param[in] mesh The mesh
/// @param[in] points Points to check for collision (`shape=(num_points,
/// 3)`). Storage is row-major.
/// @param[in] padding Amount of absolute padding applied to each
/// cell's bounding box before searching for candidate cells/processes.
/// Increasing `padding` increases the number of cells considered as
/// candidates for a point; it does not by itself decide whether a
/// point with no actually-containing cell is assigned an owner, which
/// is controlled by `find_closest_cell`.
/// @param[in] cells Cells to check for ownership
/// @param[in] find_closest_cell If `true` (default), a point not
/// actually contained in any candidate cell is instead assigned to the
/// process owning the candidate cell closest to it. If `false`, such a
/// point is left unowned.
/// @return Point ownership data.
///
/// @note `dest_owner` is sorted
/// @note A point collides with a cell if its distance from the cell is
/// less than `100 * epsilon<T>` times the largest coordinate magnitude of
/// the mesh geometry (over all ranks), i.e. at the rounding level of the
/// mesh.
/// @note An entry of `src_owner` is `-1` if the corresponding point
/// was not contained in any candidate cell and, if `find_closest_cell`
/// is `true`, had no candidate cell to fall back on either (e.g. because
/// `padding` was too small).
/// @note dest_points is flattened row-major, shape `(dest_owner.size(),
/// 3)`
/// @note With `find_closest_cell` set to `true`, a large padding
/// value can increase the runtime of the function by orders of
/// magnitude, since a point not contained in any candidate then
/// requires a GJK distance computation against every candidate cell
/// across all processes with an intersecting bounding box.
/// @note `find_closest_cell` must be the same on every rank of
/// `mesh.comm()`: it gates collective MPI calls, so ranks disagreeing on
/// its value will deadlock.
template <std::floating_point T>
PointOwnershipData<T>
determine_point_ownership(const mesh::Mesh<T>& mesh,
                          std::type_identity_t<std::span<const T>> points,
                          std::type_identity_t<T> padding,
                          std::optional<std::span<const std::int32_t>> cells,
                          bool find_closest_cell = true)
{
  MPI_Comm comm = mesh.comm();

  const int tdim = mesh.topology()->dim();

  std::vector<std::int32_t> local_cells;
  if (not(cells.has_value()))
  {
    auto cell_map = mesh.topology()->index_map(tdim);
    local_cells.resize(cell_map->size_local());
    std::iota(local_cells.begin(), local_cells.end(), 0);
    cells
        = std::span<const std::int32_t>(local_cells.data(), local_cells.size());
  }
  // Create a global bounding-box tree to find candidate processes with
  // cells that could collide with the points
  BoundingBoxTree bb(mesh, tdim, padding, cells.value());
  BoundingBoxTree global_bbtree = bb.create_global_tree(comm);

  // Compute collisions:
  // For each point in `points` get the processes it should be sent to
  graph::AdjacencyList collisions = compute_collisions(global_bbtree, points);

  // Get unique list of outgoing ranks
  std::vector<std::int32_t> out_ranks = collisions.array();
  std::ranges::sort(out_ranks);
  auto [unique_end, range_end] = std::ranges::unique(out_ranks);
  out_ranks.erase(unique_end, range_end);

  // Compute incoming edges (source processes)
  std::vector in_ranks = dolfinx::MPI::compute_graph_edges_nbx(comm, out_ranks);
  std::ranges::sort(in_ranks);

  // Create neighborhood communicator in forward direction
  MPI_Comm forward_comm;
  MPI_Dist_graph_create_adjacent(
      comm, in_ranks.size(), in_ranks.data(), MPI_UNWEIGHTED, out_ranks.size(),
      out_ranks.data(), MPI_UNWEIGHTED, MPI_INFO_NULL, false, &forward_comm);

  // Compute map from global mpi rank to neighbor rank, "collisions"
  // uses global rank
  std::map<std::int32_t, std::int32_t> rank_to_neighbor;
  for (std::size_t i = 0; i < out_ranks.size(); i++)
    rank_to_neighbor[out_ranks[i]] = i;

  // Count the number of points to send per neighbor process
  std::vector<std::int32_t> send_sizes(out_ranks.size());
  for (std::size_t i = 0; i < points.size() / 3; ++i)
    for (std::int32_t p : collisions.links(i))
      send_sizes[rank_to_neighbor[p]] += 3;

  // Compute receive sizes
  std::vector<std::int32_t> recv_sizes(in_ranks.size());
  send_sizes.reserve(1);
  recv_sizes.reserve(1);
  MPI_Request sizes_request;
  MPI_Ineighbor_alltoall(send_sizes.data(), 1, MPI_INT, recv_sizes.data(), 1,
                         MPI_INT, forward_comm, &sizes_request);

  // Largest coordinate magnitude of the mesh, for the collision
  // tolerance. Reduced over ranks so that the tolerance does not depend
  // on the partition, overlapped with the point exchange.
  const mesh::Geometry<T>& geometry = mesh.geometry();
  std::span<const T> geom_dofs = geometry.x();
  T x_max = 0;
  for (T x : geom_dofs)
    x_max = std::max(x_max, std::abs(x));
  MPI_Request x_max_request;
  MPI_Iallreduce(MPI_IN_PLACE, &x_max, 1, dolfinx::MPI::mpi_t<T>, MPI_MAX, comm,
                 &x_max_request);

  // Compute sending offsets
  std::vector<std::int32_t> send_offsets(send_sizes.size() + 1, 0);
  std::partial_sum(send_sizes.begin(), send_sizes.end(),
                   std::next(send_offsets.begin(), 1));

  // Pack data to send and store unpack map
  std::vector<T> send_data(send_offsets.back());
  std::vector<std::int32_t> counter(send_sizes.size(), 0);
  // unpack map: [index in adj list][pos in x]
  std::vector<std::int32_t> unpack_map(send_offsets.back() / 3);
  for (std::size_t i = 0; i < points.size(); i += 3)
  {
    for (std::int32_t p : collisions.links(i / 3))
    {
      std::int32_t neighbor = rank_to_neighbor[p];
      std::int32_t pos = send_offsets[neighbor] + counter[neighbor];
      auto it = std::next(send_data.begin(), pos);
      std::copy_n(std::next(points.begin(), i), 3, it);
      unpack_map[pos / 3] = i / 3;
      counter[neighbor] += 3;
    }
  }

  MPI_Wait(&sizes_request, MPI_STATUS_IGNORE);
  std::vector<std::int32_t> recv_offsets(in_ranks.size() + 1, 0);
  std::partial_sum(recv_sizes.begin(), recv_sizes.end(),
                   std::next(recv_offsets.begin(), 1));

  std::vector<T> received_points((std::size_t)recv_offsets.back());
  MPI_Neighbor_alltoallv(
      send_data.data(), send_sizes.data(), send_offsets.data(),
      dolfinx::MPI::mpi_t<T>, received_points.data(), recv_sizes.data(),
      recv_offsets.data(), dolfinx::MPI::mpi_t<T>, forward_comm);

  // Get mesh geometry for closest entity
  auto x_dofmap = geometry.dofmaps().front();

  // Compute candidate cells for collisions (and extrapolation)
  const graph::AdjacencyList<std::int32_t> candidate_collisions
      = compute_collisions(bb, std::span<const T>(received_points.data(),
                                                  received_points.size()));

  // Scratch buffer reused across points below to avoid a per-point
  // allocation, both for the initial collision check and (further down)
  // for the closest-cell fallback.
  std::vector<T> coordinate_dofs(3 * x_dofmap.extent(1));

  // Collision tolerance: a distance at the rounding level of the mesh
  // coordinates
  MPI_Wait(&x_max_request, MPI_STATUS_IGNORE);
  const T collision_tol = 100 * std::numeric_limits<T>::epsilon() * x_max;

  // Each process checks which points collide with a cell on the process
  const int rank = dolfinx::MPI::rank(comm);
  std::vector<std::int32_t> cell_indicator(received_points.size() / 3);
  std::vector<std::int32_t> closest_cells(received_points.size() / 3);
  for (std::size_t p = 0; p < received_points.size(); p += 3)
  {
    // Find first colliding cell among the cells with colliding bounding boxes
    const std::int32_t colliding_cell = geometry::compute_first_colliding_cell(
        mesh, candidate_collisions.links(p / 3),
        std::span<const T, 3>(std::next(received_points.begin(), p), 3),
        collision_tol * collision_tol, coordinate_dofs);
    // If a collding cell is found, store the rank of the current process
    // which will be sent back to the owner of the point
    cell_indicator[p / 3] = (colliding_cell >= 0) ? rank : -1;
    // Store the cell index for lookup once the owning processes has determined
    // the ownership of the point
    closest_cells[p / 3] = colliding_cell;
  }

  // Create neighborhood communicator in the reverse direction: send
  // back col to requesting processes
  MPI_Comm reverse_comm;
  MPI_Dist_graph_create_adjacent(
      comm, out_ranks.size(), out_ranks.data(), MPI_UNWEIGHTED, in_ranks.size(),
      in_ranks.data(), MPI_UNWEIGHTED, MPI_INFO_NULL, false, &reverse_comm);

  // Reuse sizes and offsets from first communication set
  // but divide by three
  {
    auto rescale = [](auto& x)
    { std::ranges::transform(x, x.begin(), [](auto e) { return (e / 3); }); };
    rescale(recv_sizes);
    rescale(recv_offsets);
    rescale(send_sizes);
    rescale(send_offsets);

    // The communication is reversed, so swap recv to send offsets
    std::swap(recv_sizes, send_sizes);
    std::swap(recv_offsets, send_offsets);
  }

  std::vector<std::int32_t> recv_ranks(recv_offsets.back());
  MPI_Neighbor_alltoallv(cell_indicator.data(), send_sizes.data(),
                         send_offsets.data(), MPI_INT32_T, recv_ranks.data(),
                         recv_sizes.data(), recv_offsets.data(), MPI_INT32_T,
                         reverse_comm);

  std::vector<int> point_owners(points.size() / 3, -1);
  for (std::size_t i = 0; i < unpack_map.size(); i++)
  {
    const std::int32_t pos = unpack_map[i];
    // Only insert new owner if no owner has previously been found
    if (recv_ranks[i] >= 0 && point_owners[pos] == -1)
      point_owners[pos] = recv_ranks[i];
  }

  if (find_closest_cell)
  {
    // Marker for those points already sent to another process that still
    // need a closest-cell fallback (no owner was found above)
    std::vector<std::uint8_t> send_needs_closest_cell(recv_offsets.back());
    for (std::int32_t i = 0; i < recv_offsets.back(); i++)
    {
      const std::int32_t pos = unpack_map[i];
      send_needs_closest_cell[i] = point_owners[pos] == -1;
    }

    // Swap communication direction, to send the marker to other processes
    std::swap(send_sizes, recv_sizes);
    std::swap(send_offsets, recv_offsets);
    std::vector<std::uint8_t> dest_needs_closest_cell(recv_offsets.back());
    MPI_Neighbor_alltoallv(send_needs_closest_cell.data(), send_sizes.data(),
                           send_offsets.data(), MPI_UINT8_T,
                           dest_needs_closest_cell.data(), recv_sizes.data(),
                           recv_offsets.data(), MPI_UINT8_T, forward_comm);

    std::vector<T> squared_distances(received_points.size() / 3, -1);
    std::int32_t num_not_converged = 0;

    for (std::size_t i = 0; i < dest_needs_closest_cell.size(); i++)
    {
      if (dest_needs_closest_cell[i] == 1)
      {
        assert(closest_cells[i] == -1);
        std::span<const T, 3> point(std::next(received_points.begin(), 3 * i),
                                    3);

        // Find shortest distance among cells with colliding bounding box
        T shortest_distance = std::numeric_limits<T>::max();
        std::int32_t closest_cell = -1;
        for (auto cell : candidate_collisions.links(i))
        {
          auto dofs = md::submdspan(x_dofmap, cell, md::full_extent);
          for (std::size_t j = 0; j < dofs.size(); ++j)
          {
            const int pos = 3 * dofs[j];
            for (std::size_t k = 0; k < 3; ++k)
              coordinate_dofs[3 * j + k] = geom_dofs[pos + k];
          }
          const auto [d, converged] = compute_distance_gjk(
              point,
              std::span<const T>(coordinate_dofs.data(), 3 * dofs.size()));
          if (!converged)
          {
            ++num_not_converged;
            logger().debug("GJK did not converge for cell {}.", cell);
          }
          if (T current_distance = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
              current_distance < shortest_distance)
          {
            shortest_distance = current_distance;
            closest_cell = cell;
          }
        }
        closest_cells[i] = closest_cell;
        squared_distances[i] = shortest_distance;
      }
    }

    if (num_not_converged > 0)
    {
      logger().warn("GJK did not converge for {} closest-cell distance "
                    "computations. Using estimates.",
                    num_not_converged);
    }

    std::swap(recv_sizes, send_sizes);
    std::swap(recv_offsets, send_offsets);

    // Get distances from closest entity of points that were on the other
    // process
    std::vector<T> recv_distances(recv_offsets.back());
    MPI_Neighbor_alltoallv(
        squared_distances.data(), send_sizes.data(), send_offsets.data(),
        dolfinx::MPI::mpi_t<T>, recv_distances.data(), recv_sizes.data(),
        recv_offsets.data(), dolfinx::MPI::mpi_t<T>, reverse_comm);

    // Update point ownership with extrapolation information
    std::vector<T> closest_distance(point_owners.size(),
                                    std::numeric_limits<T>::max());
    for (std::size_t i = 0; i < out_ranks.size(); i++)
    {
      for (std::int32_t j = recv_offsets[i]; j < recv_offsets[i + 1]; j++)
      {
        const std::int32_t pos = unpack_map[j];
        T current_dist = recv_distances[j];
        // Update if closer than previous guess and was found (current_dist
        // is -1, not a valid squared distance, if no candidate cell was
        // found on the sending rank)
        if (T d = closest_distance[pos];
            (current_dist >= 0) and (current_dist < d))
        {
          point_owners[pos] = out_ranks[i];
          closest_distance[pos] = current_dist;
        }
      }
    }
  }

  // Communication is reversed again to send dest ranks to all processes
  std::swap(send_sizes, recv_sizes);
  std::swap(send_offsets, recv_offsets);

  // Pack ownership data
  std::vector<std::int32_t> send_owners(send_offsets.back());
  std::ranges::fill(counter, 0);
  for (std::size_t i = 0; i < points.size() / 3; ++i)
  {
    for (std::int32_t p : collisions.links(i))
    {
      std::int32_t neighbor = rank_to_neighbor[p];
      send_owners[send_offsets[neighbor] + counter[neighbor]++]
          = point_owners[i];
    }
  }

  // Send ownership info
  std::vector<std::int32_t> dest_ranks(recv_offsets.back());
  MPI_Neighbor_alltoallv(send_owners.data(), send_sizes.data(),
                         send_offsets.data(), MPI_INT32_T, dest_ranks.data(),
                         recv_sizes.data(), recv_offsets.data(), MPI_INT32_T,
                         forward_comm);

  // Unpack dest ranks if point owner is this rank
  std::vector<int> owned_recv_ranks;
  owned_recv_ranks.reserve(recv_offsets.back());
  std::vector<T> owned_recv_points;
  std::vector<std::int32_t> owned_recv_cells;
  for (std::size_t i = 0; i < in_ranks.size(); i++)
  {
    for (std::int32_t j = recv_offsets[i]; j < recv_offsets[i + 1]; j++)
    {
      if (rank == dest_ranks[j])
      {
        owned_recv_ranks.push_back(in_ranks[i]);
        owned_recv_points.insert(
            owned_recv_points.end(), std::next(received_points.cbegin(), 3 * j),
            std::next(received_points.cbegin(), 3 * (j + 1)));
        owned_recv_cells.push_back(closest_cells[j]);
      }
    }
  }

  MPI_Comm_free(&forward_comm);
  MPI_Comm_free(&reverse_comm);
  return PointOwnershipData<T>{.src_owner = std::move(point_owners),
                               .dest_owners = std::move(owned_recv_ranks),
                               .dest_points = std::move(owned_recv_points),
                               .dest_cells = std::move(owned_recv_cells)};
}

} // namespace dolfinx::geometry
