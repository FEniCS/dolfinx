// Copyright (C) 2013-2026 Chris N. Richardson, Anders Logg, Garth N. Wells,
// Jørgen S. Dokken, Sarah Roggendorf
//
// This file is part of DOLFINx (https://www.fenicsproject.org)
//
// SPDX-License-Identifier:    LGPL-3.0-or-later

#pragma once

#include <algorithm>
#include <array>
#include <cassert>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <dolfinx/common/log.h>
#include <dolfinx/common/threading.h>
#include <dolfinx/mesh/utils.h>
#include <format>
#include <functional>
#include <iterator>
#include <memory>
#include <mpi.h>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace dolfinx::geometry
{
namespace impl_bb
{
/// @brief Allocator that default-initialises elements constructed
/// without a value, so that `resize` does not zero-fill trivial types.
/// The pages are then first touched by the (threaded) writes that fill
/// them.
template <typename V>
struct default_init_allocator : std::allocator<V>
{
  using std::allocator<V>::allocator;

  /// Default-initialise an element.
  template <typename U>
  void construct(U* p) noexcept(std::is_nothrow_default_constructible_v<U>)
  {
    ::new (static_cast<void*>(p)) U;
  }

  /// Construct an element from arguments.
  template <typename U, typename... Args>
  void construct(U* p, Args&&... args)
  {
    ::new (static_cast<void*>(p)) U(std::forward<Args>(args)...);
  }
};

/// Vector whose `resize` does not initialise trivial elements.
template <typename V>
using uninit_vector = std::vector<V, default_init_allocator<V>>;

/// @brief Bounding box of a tree leaf and the index of its entity.
///
/// An aggregate, unlike `std::pair`, so a vector of leaves can be
/// allocated without zero-filling it.
template <std::floating_point T>
struct LeafBox
{
  /// Box: lower left corner, then top right corner.
  std::array<T, 6> box;
  /// Entity index.
  std::int32_t index;
};

//-----------------------------------------------------------------------------
/// @brief Compute the padded bounding box of each mesh entity.
///
/// Boxes are (lower left corner, top right corner), flattened
/// row-major. Geometry dofs are fetched in blocks of entities, so
/// mesh::entities_to_geometry is not called per entity.
///
/// This code is thread-safe: a call writes only its own `leaves`.
///
/// @param[in] mesh Mesh containing the entities.
/// @param[in] dim Topological dimension of the entities.
/// @param[in] entities Entity indices.
/// @param[in] padding Value to pad (extend) each box by.
/// @param[out] leaves Box and entity index of each entity in
/// `entities`.
template <std::floating_point T>
void compute_leaf_bboxes(const mesh::Mesh<T>& mesh, int dim,
                         std::span<const std::int32_t> entities, double padding,
                         std::span<LeafBox<T>> leaves)
{
  assert(leaves.size() == entities.size());
  std::span<const T> xg = mesh.geometry().x();
  constexpr std::size_t block_size = 1024;
  for (std::size_t b0 = 0; b0 < entities.size(); b0 += block_size)
  {
    std::span<const std::int32_t> block
        = entities.subspan(b0, std::min(block_size, entities.size() - b0));
    const auto [xdofs, shape]
        = mesh::entities_to_geometry(mesh, dim, block, false);
    for (std::size_t i = 0; i < block.size(); ++i)
    {
      std::span<const std::int32_t> nodes(xdofs.data() + i * shape[1],
                                          shape[1]);
      std::array<T, 6> b;
      std::copy_n(std::next(xg.begin(), 3 * nodes.front()), 3, b.begin());
      std::copy_n(std::next(xg.begin(), 3 * nodes.front()), 3,
                  std::next(b.begin(), 3));
      for (std::int32_t node : nodes)
      {
        for (std::size_t j = 0; j < 3; ++j)
        {
          b[j] = std::min(b[j], xg[3 * node + j]);
          b[3 + j] = std::max(b[3 + j], xg[3 * node + j]);
        }
      }

      for (std::size_t j = 0; j < 3; ++j)
      {
        b[j] = b[j] - padding;
        b[3 + j] = b[3 + j] + padding;
      }
      leaves[b0 + i] = {b, block[i]};
    }
  }
}
//-----------------------------------------------------------------------------
// Compute bounding box of bounding boxes. Each bounding box is defined as a
// tuple (corners, entity_index). The corners of the bounding box is flattened
// row-major as (lower left corner, top right corner).
template <std::floating_point T>
std::array<T, 6> compute_bbox_of_bboxes(std::span<const LeafBox<T>> leaf_bboxes)
{
  // Compute min and max over remaining boxes
  std::array<T, 6> b = leaf_bboxes.front().box;
  for (const auto& [box, _] : leaf_bboxes)
  {
    std::transform(box.cbegin(), std::next(box.cbegin(), 3), b.cbegin(),
                   b.begin(), [](auto a, auto b) { return std::min(a, b); });
    std::transform(std::next(box.cbegin(), 3), box.cend(),
                   std::next(b.cbegin(), 3), std::next(b.begin(), 3),
                   [](auto a, auto b) { return std::max(a, b); });
  }

  return b;
}
//------------------------------------------------------------------------------
/// @brief Build the subtree over `leaf_bboxes` into nodes `[node0, node0
/// + 2 * leaf_bboxes.size() - 1)`, in post-order: the left subtree,
/// the right subtree, then the root.
///
/// With `num_threads > 1`, the two subtrees of a split are built
/// concurrently, each with half of the threads. Every split is the
/// same as in a serial build, so the tree does not depend on
/// `num_threads`.
///
/// @param[in,out] leaf_bboxes Leaf boxes and entity indices. Reordered.
/// @param[out] bboxes Child node indices of each node, or the entity
/// index twice for a leaf.
/// @param[out] bbox_coordinates Box of each node.
/// @param[in] node0 First node of the subtree.
/// @param[in] num_threads Number of threads to use.
/// @return Index of the root node of the subtree.
template <std::floating_point T>
std::int32_t _build_from_leaf(std::span<LeafBox<T>> leaf_bboxes,
                              std::span<std::int32_t> bboxes,
                              std::span<T> bbox_coordinates, std::int32_t node0,
                              int num_threads)
{
  if (leaf_bboxes.size() == 1)
  {
    // Reached leaf: store entity index and its box
    const auto& [b, entity_index] = leaf_bboxes.front();
    bboxes[2 * node0] = entity_index;
    bboxes[2 * node0 + 1] = entity_index;
    std::ranges::copy(b, std::next(bbox_coordinates.begin(), 6 * node0));
    return node0;
  }

  // Threads are not worth starting for small subtrees
  constexpr std::size_t min_leaves_per_thread = 1 << 14;
  num_threads = std::min<std::size_t>(
      num_threads, leaf_bboxes.size() / min_leaves_per_thread + 1);

  // Compute bounding box of all bounding boxes
  std::array<T, 6> b;
  if (num_threads == 1)
    b = compute_bbox_of_bboxes<T>(leaf_bboxes);
  else
  {
    // Min and max are exact, so combining partial boxes in any order
    // gives the serial box
    std::vector<std::array<T, 6>> b_t(
        common::num_sub_ranges(leaf_bboxes.size(), num_threads));
    common::for_each_range(
        leaf_bboxes.size(), num_threads,
        [leaf_bboxes, &b_t](int t, std::int64_t i0, std::int64_t i1)
        {
          b_t[t] = compute_bbox_of_bboxes<T>(
              std::span<const LeafBox<T>>(leaf_bboxes.subspan(i0, i1 - i0)));
        });
    b = b_t.front();
    for (const std::array<T, 6>& bt : b_t)
    {
      for (std::size_t j = 0; j < 3; ++j)
      {
        b[j] = std::min(b[j], bt[j]);
        b[3 + j] = std::max(b[3 + j], bt[3 + j]);
      }
    }
  }

  // Sort bounding boxes along longest axis
  std::array<T, 3> b_diff;
  std::transform(std::next(b.cbegin(), 3), b.cend(), b.cbegin(), b_diff.begin(),
                 std::minus<T>());
  const std::size_t axis = std::ranges::distance(
      b_diff.begin(), std::max_element(b_diff.begin(), b_diff.end()));

  auto middle = std::next(leaf_bboxes.begin(), leaf_bboxes.size() / 2);
  std::nth_element(leaf_bboxes.begin(), middle, leaf_bboxes.end(),
                   [axis](auto& p0, auto& p1) -> bool
                   {
                     auto x0 = p0.box[axis] + p0.box[3 + axis];
                     auto x1 = p1.box[axis] + p1.box[3 + axis];
                     return x0 < x1;
                   });

  // Split bounding boxes into two groups and build each. A subtree with
  // n leaves has 2n - 1 nodes.
  const std::size_t part = leaf_bboxes.size() / 2;
  const std::array<std::int32_t, 2> child_node0{
      node0, node0 + 2 * static_cast<std::int32_t>(part) - 1};
  const std::array<int, 2> child_threads{num_threads / 2,
                                         num_threads - num_threads / 2};
  std::array<std::int32_t, 2> child;
  auto build_child = [leaf_bboxes, part, bboxes, bbox_coordinates, &child_node0,
                      &child_threads, &child](int c)
  {
    std::span<LeafBox<T>> leaves_c
        = c == 0 ? leaf_bboxes.first(part)
                 : leaf_bboxes.last(leaf_bboxes.size() - part);
    child[c] = _build_from_leaf(leaves_c, bboxes, bbox_coordinates,
                                child_node0[c], std::max(child_threads[c], 1));
  };
  if (num_threads == 1)
  {
    build_child(0);
    build_child(1);
  }
  else
  {
    common::for_each_range(2, 2,
                           [&build_child](std::int64_t c0, std::int64_t c1)
                           {
                             for (std::int64_t c = c0; c < c1; ++c)
                               build_child(c);
                           });
  }

  // Store bounding box data. The root of the subtree is its last node.
  const std::int32_t node = node0 + 2 * leaf_bboxes.size() - 2;
  bboxes[2 * node] = child[0];
  bboxes[2 * node + 1] = child[1];
  std::ranges::copy(b, std::next(bbox_coordinates.begin(), 6 * node));
  return node;
}
//-----------------------------------------------------------------------------
/// @brief Build a bounding box tree from leaf boxes.
/// @param[in,out] leaf_bboxes Leaf boxes and entity indices. Reordered.
/// Must not be empty.
/// @param[in] num_threads Number of threads to use.
/// @return Child node indices (or entity index twice for a leaf) and
/// box of each node.
template <std::floating_point T>
std::pair<uninit_vector<std::int32_t>, uninit_vector<T>>
build_from_leaf(std::span<LeafBox<T>> leaf_bboxes, int num_threads = 1)
{
  assert(!leaf_bboxes.empty());

  // A binary tree with N leaves has 2N - 1 nodes.
  const std::size_t num_nodes = 2 * leaf_bboxes.size() - 1;
  uninit_vector<std::int32_t> bboxes(2 * num_nodes);
  uninit_vector<T> bbox_coordinates(6 * num_nodes);
  impl_bb::_build_from_leaf<T>(leaf_bboxes, bboxes, bbox_coordinates, 0,
                               num_threads);
  return {std::move(bboxes), std::move(bbox_coordinates)};
}
//-----------------------------------------------------------------------------
template <std::floating_point T>
std::int32_t
_build_from_point(std::span<std::pair<std::array<T, 3>, std::int32_t>> points,
                  uninit_vector<std::int32_t>& bboxes,
                  uninit_vector<T>& bbox_coordinates)
{
  // Reached leaf
  if (points.size() == 1)
  {
    // Store bounding box data

    // Index of entity contained in leaf
    const std::int32_t c1 = points[0].second;
    bboxes.push_back(c1);
    bboxes.push_back(c1);
    bbox_coordinates.insert(bbox_coordinates.end(), points[0].first.begin(),
                            points[0].first.end());
    bbox_coordinates.insert(bbox_coordinates.end(), points[0].first.begin(),
                            points[0].first.end());
    return bboxes.size() / 2 - 1;
  }

  // Compute bounding box of all points
  auto [min, max] = std::ranges::minmax_element(points);
  std::array<T, 3> b0 = min->first;
  std::array<T, 3> b1 = max->first;

  // Sort bounding boxes along longest axis
  std::array<T, 3> b_diff;
  std::ranges::transform(b1, b0, b_diff.begin(), std::minus<T>());
  const std::size_t axis
      = std::ranges::distance(b_diff.begin(), std::ranges::max_element(b_diff));

  auto middle = std::next(points.begin(), points.size() / 2);
  std::nth_element(points.begin(), middle, points.end(),
                   [axis](auto& p0, auto&& p1) -> bool
                   { return p0.first[axis] < p1.first[axis]; });

  // Split bounding boxes into two groups and call recursively
  assert(!points.empty());
  std::size_t part = points.size() / 2;
  std::int32_t bbox0
      = _build_from_point(points.first(part), bboxes, bbox_coordinates);
  std::int32_t bbox1 = _build_from_point(points.last(points.size() - part),
                                         bboxes, bbox_coordinates);

  // Store bounding box data. Note that root box will be added last.
  bboxes.push_back(bbox0);
  bboxes.push_back(bbox1);
  bbox_coordinates.insert(bbox_coordinates.end(), b0.begin(), b0.end());
  bbox_coordinates.insert(bbox_coordinates.end(), b1.begin(), b1.end());
  return bboxes.size() / 2 - 1;
}
//-----------------------------------------------------------------------------
} // namespace impl_bb

/// Axis-Aligned bounding box binary tree. It is used to find entities
/// in a collection (often a mesh::Mesh).
template <std::floating_point T>
class BoundingBoxTree
{
private:
  /// @brief Return a range of entity indices of the given topological dimension
  /// (including ghosts).
  /// @param topology Topology to get entities from.
  /// @param tdim Dimension of the entities.
  /// @return Range of local indices, including ghosts.
  static std::vector<std::int32_t> range(mesh::Topology& topology, int tdim)
  {
    topology.create_entities(tdim);
    auto map = topology.index_map(tdim);
    assert(map);
    const std::int32_t num_entities = map->size_local() + map->num_ghosts();
    std::vector<std::int32_t> r(num_entities);
    std::iota(r.begin(), r.end(), 0);
    return r;
  }

public:
  /// Constructor
  /// @param[in] mesh Mesh for building the bounding box tree.
  /// @param[in] tdim Topological dimension of the mesh entities to
  /// build the bounding box tree for.
  /// @param[in] padding Value to pad (extend) the bounding box of
  /// each entity by.
  /// @param[in] entities List of entity indices (local to process) to
  /// compute the bounding box for. If `std::nullopt`, the bounding box tree is
  /// computed for all local entities (including ghosts) of the given `tdim`.
  /// @param[in] num_threads Number of threads to use. Must be >= 1. The
  /// tree does not depend on the number of threads.
  BoundingBoxTree(const mesh::Mesh<T>& mesh, int tdim, double padding,
                  std::optional<std::span<const std::int32_t>> entities
                  = std::nullopt,
                  int num_threads = 1)
      : _tdim(tdim)
  {
    if (num_threads < 1)
      throw std::invalid_argument("num_threads must be >= 1.");

    // Initialize entities of given dimension if they don't exist
    mesh.topology_mutable()->create_entities(tdim);

    // Get input entities. If not provided, get all local entities of the given
    // dimension (including ghosts)
    std::span<const std::int32_t> entities_span;
    std::optional<std::vector<std::int32_t>> local_range(std::nullopt);
    if (entities)
      entities_span = entities.value();
    else
    {
      local_range.emplace(range(*mesh.topology_mutable(), tdim));
      entities_span = std::span<const std::int32_t>(local_range->data(),
                                                    local_range->size());
    }

    if (tdim < 0 or tdim > mesh.topology()->dim())
    {
      throw std::invalid_argument(
          "Dimension must be non-negative and less than or "
          "equal to the topological dimension of the mesh");
    }

    mesh.topology_mutable()->create_connectivity(tdim, mesh.topology()->dim());

    // Create bounding boxes for all mesh entities (leaves)
    // Threads are not worth starting for a few thousand entities
    constexpr std::size_t min_entities_per_thread = 4096;
    const int leaf_threads = std::min<std::size_t>(
        num_threads, entities_span.size() / min_entities_per_thread + 1);
    impl_bb::uninit_vector<impl_bb::LeafBox<T>> leaf_bboxes(
        entities_span.size());
    common::for_each_range(entities_span.size(), leaf_threads,
                           [&mesh, tdim, entities_span, padding,
                            &leaf_bboxes](std::int64_t i0, std::int64_t i1)
                           {
                             impl_bb::compute_leaf_bboxes(
                                 mesh, tdim, entities_span.subspan(i0, i1 - i0),
                                 padding,
                                 std::span(leaf_bboxes).subspan(i0, i1 - i0));
                           });

    // Recursively build the bounding box tree from the leaves
    if (!leaf_bboxes.empty())
    {
      std::tie(_bboxes, _bbox_coordinates)
          = impl_bb::build_from_leaf(std::span(leaf_bboxes), num_threads);
    }

    logger().info("Computed bounding box tree with {} nodes for {} entities",
                  num_bboxes(), entities_span.size());
  }

  /// Constructor
  /// @param[in] points Cloud of points, with associated
  /// point identifier index, to build the bounding box tree around
  BoundingBoxTree(std::vector<std::pair<std::array<T, 3>, std::int32_t>> points)
      : _tdim(0)
  {
    // Recursively build the bounding box tree from the leaves
    if (!points.empty())
    {
      _bboxes.clear();

      // A binary tree with N leaves has 2N - 1 nodes.
      const std::size_t num_nodes = 2 * points.size() - 1;
      _bboxes.reserve(2 * num_nodes);
      _bbox_coordinates.reserve(6 * num_nodes);

      impl_bb::_build_from_point(std::span(points), _bboxes, _bbox_coordinates);
    }

    logger().info("Computed bounding box tree with {} nodes for {} points.",
                  num_bboxes(), points.size());
  }

  // Copy constructor (deleted)
  BoundingBoxTree(const BoundingBoxTree& tree) = delete;

  /// Move constructor
  BoundingBoxTree(BoundingBoxTree&& tree) = default;

  /// Destructor
  ~BoundingBoxTree() = default;

  // Copy assignment (deleted)
  BoundingBoxTree& operator=(const BoundingBoxTree& other) = delete;

  /// Move assignment
  BoundingBoxTree& operator=(BoundingBoxTree&& other) = default;

  /// @brief Return bounding box coordinates for a given node in the
  /// tree,
  /// @param[in] node The bounding box node index.
  /// @return Bounding box coordinates (lower_corner, upper_corner).
  /// Shape is (2, 3), row-major storage.
  std::array<T, 6> get_bbox(std::size_t node) const
  {
    std::array<T, 6> x;
    std::copy_n(_bbox_coordinates.data() + 6 * node, 6, x.begin());
    return x;
  }

  /// Compute a global bounding tree (collective on comm)
  /// This can be used to find which process a point might have a
  /// collision with.
  /// @param[in] comm MPI Communicator for collective communication
  /// @return BoundingBoxTree where each node represents a process
  BoundingBoxTree create_global_tree(MPI_Comm comm) const
  {
    // Build tree for each rank
    const int mpi_size = dolfinx::MPI::size(comm);

    // Send root node coordinates to all processes
    // This is to counteract the fact that a process might have 0 bounding box
    // causing false positives on process collisions around (0,0,0)
    constexpr T max_val = std::numeric_limits<T>::max();
    std::array<T, 6> send_bbox
        = {max_val, max_val, max_val, max_val, max_val, max_val};
    if (num_bboxes() > 0)
      std::copy_n(std::prev(_bbox_coordinates.end(), 6), 6, send_bbox.begin());
    std::vector<T> recv_bbox(mpi_size * 6);
    MPI_Allgather(send_bbox.data(), 6, dolfinx::MPI::mpi_t<T>, recv_bbox.data(),
                  6, dolfinx::MPI::mpi_t<T>, comm);

    std::vector<impl_bb::LeafBox<T>> _recv_bbox(mpi_size);
    for (std::size_t i = 0; i < _recv_bbox.size(); ++i)
    {
      std::copy_n(std::next(recv_bbox.begin(), 6 * i), 6,
                  _recv_bbox[i].box.begin());
      _recv_bbox[i].index = i;
    }

    auto [global_bboxes, global_coords]
        = impl_bb::build_from_leaf(std::span(_recv_bbox));
    BoundingBoxTree global_tree(std::move(global_bboxes),
                                std::move(global_coords));

    logger().info("Computed global bounding box tree with {} boxes.",
                  global_tree.num_bboxes());

    return global_tree;
  }

  /// Return number of bounding boxes
  std::int32_t num_bboxes() const { return _bboxes.size() / 2; }

  /// @brief Access coordinates of lower and upper corners of bounding boxes
  /// (const version).
  ///
  /// @return The flattened row-major coordinate vector, where the shape is
  /// `(2*num_bboxes, 3)`.
  std::span<const T> bbox_coordinates() const { return _bbox_coordinates; }

  /// @brief Access coordinates of lower and upper corners of bounding boxes
  /// (non-const version)
  ///
  /// @return The flattened row-major coordinate vector, where the shape is
  /// `(2*num_bboxes, 3)`.
  std::span<T> bbox_coordinates() { return _bbox_coordinates; }

  /// Topological dimension of leaf entities
  int tdim() const { return _tdim; }

  /// Print out for debugging
  std::string str() const
  {
    std::string s;
    tree_print(s, _bboxes.size() / 2 - 1);
    return s;
  }

  /// Get bounding box child nodes.
  ///
  /// @param[in] node The bounding box node index
  /// @return The indices of the two child nodes. If @p node is a leaf
  /// nodes, then the values in the returned array are equal and
  /// correspond to the index of the entity that the leaf node bounds,
  /// e.g. the index of the cell that it bounds.
  std::array<std::int32_t, 2> bbox(std::size_t node) const
  {
    assert(2 * node + 1 < _bboxes.size());
    return {_bboxes[2 * node], _bboxes[2 * node + 1]};
  }

private:
  // Constructor
  BoundingBoxTree(impl_bb::uninit_vector<std::int32_t>&& bboxes,
                  impl_bb::uninit_vector<T>&& bbox_coords)
      : _tdim(0), _bboxes(std::move(bboxes)),
        _bbox_coordinates(std::move(bbox_coords))
  {
    // Do nothing
  }

  // Topological dimension of leaf entities
  int _tdim;

  // Print out recursively, for debugging
  void tree_print(std::string& s, std::int32_t i) const
  {
    s += "[";
    for (std::size_t j = 0; j < 2; ++j)
    {
      for (std::size_t k = 0; k < 3; ++k)
      {
        std::format_to(std::back_inserter(s), "{:.6} ",
                       _bbox_coordinates[6 * i + j * 3 + k]);
      }
      if (j == 0)
        s += "]->[";
    }
    s += "]\n";

    if (_bboxes[2 * i] == _bboxes[2 * i + 1])
    {
      std::format_to(std::back_inserter(s), "leaf containing entity ({})",
                     _bboxes[2 * i + 1]);
    }
    else
    {
      s += "{";
      tree_print(s, _bboxes[2 * i]);
      s += ", \n";
      tree_print(s, _bboxes[2 * i + 1]);
      s += "}\n";
    }
  }

  // List of bounding boxes (parent-child-entity relations)
  impl_bb::uninit_vector<std::int32_t> _bboxes;

  // List of bounding box coordinates
  impl_bb::uninit_vector<T> _bbox_coordinates;
};
} // namespace dolfinx::geometry
