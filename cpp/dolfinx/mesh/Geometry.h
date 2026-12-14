// Copyright (C) 2006-2022 Anders Logg and Garth N. Wells
//
// This file is part of DOLFINx (https://www.fenicsproject.org)
//
// SPDX-License-Identifier:    LGPL-3.0-or-later

#pragma once

#include "Topology.h"
#include <algorithm>
#include <basix/mdspan.hpp>
#include <cassert>
#include <concepts>
#include <cstdint>
#include <dolfinx/common/IndexMap.h>
#include <dolfinx/common/MPI.h>
#include <dolfinx/common/log.h>
#include <dolfinx/common/threading.h>
#include <dolfinx/fem/CoordinateElement.h>
#include <dolfinx/fem/ElementDofLayout.h>
#include <dolfinx/fem/dofmapbuilder.h>
#include <dolfinx/graph/AdjacencyList.h>
#include <dolfinx/graph/partition.h>
#include <functional>
#include <iterator>
#include <memory>
#include <numeric>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace dolfinx::mesh
{

/// @brief Geometry stores the geometry imposed on a mesh.
template <std::floating_point T>
class Geometry
{
public:
  /// @brief Value type
  using value_type = T;

  /// @brief Constructor of object that holds mesh geometry data.
  ///
  /// The geometry 'degree-of-freedom map' is a logically rectangular
  /// array (row-major) where each row corresponds to a cell, and the
  /// columns are the indices in the coordinate array of the cell
  /// coordinate degree-of-freedom. For each cell type there is a
  /// geometry degree-of-freedom map.
  ///
  /// @param[in] index_map Index map associated with the geometry
  /// degrees-of-freedom.
  /// @param[in] dofmaps The geometry (point) dofmaps for each cell type
  /// in the mesh. For a cell of a given type, the dofmap gives the
  /// position in the point array of each local geometry node of the
  /// cell. Each cell type has its own dofmap. Each dofmap uses
  /// row-major storage.
  /// @param[in] elements Elements that describe cell geometry maps.
  /// `element[i]` is the coordinate element associated with
  /// `dofmaps[i]`.
  /// @param[in] x Point coordinates. The shape is `(num_points, 3)` and
  /// the storage is row-major.
  /// @param[in] dim The geometric dimension (`0 < dim <= 3`).
  /// @param[in] input_global_indices 'Global' input index of each
  /// point, commonly from a mesh input file.
  template <typename U, typename V, typename W>
    requires std::is_convertible_v<std::remove_cvref_t<U>,
                                   std::vector<std::vector<std::int32_t>>>
                 and std::is_convertible_v<std::remove_cvref_t<V>,
                                           std::vector<T>>
                 and std::is_convertible_v<std::remove_cvref_t<W>,
                                           std::vector<std::int64_t>>
  Geometry(
      std::shared_ptr<const common::IndexMap> index_map, U&& dofmaps,
      const std::vector<fem::CoordinateElement<
          typename std::remove_reference_t<typename V::value_type>>>& elements,
      V&& x, int dim, W&& input_global_indices)
      : _dim(dim), _dofmaps(std::forward<U>(dofmaps)),
        _index_map(std::move(index_map)), _cmaps(elements),
        _x(std::forward<V>(x)),
        _input_global_indices(std::forward<W>(input_global_indices))
  {
    if (_x.size() % 3 != 0)
      throw std::invalid_argument("x size must be a multiple of 3.");
    if (_x.size() / 3 != _input_global_indices.size())
      throw std::invalid_argument("Geometry size mismatch.");

    if (_dofmaps.size() != _cmaps.size())
    {
      throw std::invalid_argument("Geometry number of dofmaps not equal to the "
                                  "number of coordinate elements.");
    }

    // TODO: check that elements dim == number of dofmap columns
  }

  /// Copy constructor
  Geometry(const Geometry&) = default;

  /// Move constructor
  Geometry(Geometry&&) = default;

  /// Destructor
  ~Geometry() = default;

  // Copy assignment (deleted)
  Geometry& operator=(const Geometry&) = delete;

  /// Move assignment
  Geometry& operator=(Geometry&&) = default;

  /// @brief Return dimension of the Euclidean coordinate system.
  int dim() const { return _dim; }

  /// @brief DofMap for the geometry.
  /// @return A 2D array with shape `(num_cells, dofs_per_cell)`.
  /// @deprecated Use dofmaps().front() instead.
  [[deprecated("Use dofmaps().front() instead.")]]
  md::mdspan<const std::int32_t, md::dextents<std::size_t, 2>> dofmap() const
  {
    if (_dofmaps.size() != 1)
      throw std::runtime_error("Multiple dofmaps");
    std::size_t ndofs = _cmaps.front().dim();
    return md::mdspan<const std::int32_t, md::dextents<std::size_t, 2>>(
        _dofmaps.front().data(), _dofmaps.front().size() / ndofs, ndofs);
  }

  /// @brief Degree-of-freedom map associated with each coordinate
  /// map element in the geometry.
  /// @return A list of dofmap arrays, each with shape `(num_cells,
  /// dofs_per_cell)`.
  std::vector<md::mdspan<const std::int32_t, md::dextents<std::size_t, 2>>>
  dofmaps() const
  {
    std::vector<md::mdspan<const std::int32_t, md::dextents<std::size_t, 2>>>
        dms(_dofmaps.size());
    for (std::size_t i = 0; i < _dofmaps.size(); ++i)
    {
      std::size_t ndofs = _cmaps.at(i).dim();
      dms[i] = md::mdspan<const std::int32_t, md::dextents<std::size_t, 2>>(
          _dofmaps.at(i).data(), _dofmaps.at(i).size() / ndofs, ndofs);
    }
    return dms;
  }

  /// @brief Index map for the geometry 'degrees-of-freedom'.
  /// @return Index map for the geometry dofs.
  std::shared_ptr<const common::IndexMap> index_map() const
  {
    return _index_map;
  }

  /// @brief Access geometry degrees-of-freedom data (const version).
  ///
  /// @return The flattened row-major geometry data, where the shape is
  /// `(num_points, 3)`.
  std::span<const value_type> x() const { return _x; }

  /// @brief Access geometry degrees-of-freedom data (non-const
  /// version).
  ///
  /// @return The flattened row-major geometry data, where the shape is
  /// `(num_points, 3)`.
  std::span<value_type> x() { return _x; }

  /// @brief The elements that describes the geometry map.
  /// @return The coordinate/geometry elements.
  const std::vector<fem::CoordinateElement<value_type>>& cmaps() const
  {
    return _cmaps;
  }

  /// @brief Global user indices.
  const std::vector<std::int64_t>& input_global_indices() const
  {
    return _input_global_indices;
  }

private:
  // Geometric dimension
  int _dim;

  // Map per cell for extracting coordinate data for each cmap
  std::vector<std::vector<std::int32_t>> _dofmaps;

  // IndexMap for geometry 'dofmap'
  std::shared_ptr<const common::IndexMap> _index_map;

  // The coordinate elements
  std::vector<fem::CoordinateElement<value_type>> _cmaps;

  // Coordinates for all points stored as a contiguous array (row-major,
  // column size = 3)
  std::vector<value_type> _x;

  // Global indices as provided on Geometry creation
  std::vector<std::int64_t> _input_global_indices;
};

/// Template type deduction
template <typename U, typename V, typename W>
Geometry(std::shared_ptr<const common::IndexMap>, U&&,
         const std::vector<fem::CoordinateElement<
             typename std::remove_reference_t<typename V::value_type>>>&,
         V&&, int, W&&)
    -> Geometry<typename std::remove_cvref_t<typename V::value_type>>;

/// @brief Build Geometry from input data.
///
/// This function should be called after the mesh topology is built and
/// 'node' coordinate data has been distributed to the processes where
/// it is required.
///
/// @note Collective.
/// @pre `topology`, `elements` and `dim` must be consistent across all
/// ranks.
///
/// @param[in] topology Mesh topology.
/// @param[in] elements List of elements that defines the geometry map for
/// each cell type.
/// @param[in] nodes Geometry node global indices for cells on this
/// process.
/// @param[in] xdofs Geometry degree-of-freedom map (using global
/// indices) for cells on this process. `nodes` is a sorted and unique
/// list of the indices in `xdofs`.
/// @param[in] x The node coordinates (row-major, with shape
/// `(num_nodes, dim)`. The global index of each node is `i +
/// rank_offset`, where `i` is the local row index in `x` and
/// `rank_offset` is the sum of `x` rows on all processes with a lower
/// rank than the caller.
/// @param[in] dim Geometric dimension (1, 2, or 3).
/// @param[in] reorder_fn Function for re-ordering the degree-of-freedom
/// map associated with the geometry data.
/// @param[in] num_threads Number of threads for building the geometry
/// dofmap. Must be >= 1.
/// @pre `nodes` must be sorted.
/// @pre If the coordinate element needs DOF permutations, i.e.
/// `elements.front().needs_dof_permutations()`, then
/// `topology.create_cell_permutations()` must have been called.
/// Otherwise `std::runtime_error` is thrown.
/// @note Experimental new interface for multiple cmap/dofmap
/// @return A mesh geometry.
template <typename U>
Geometry<typename std::remove_reference_t<typename U::value_type>>
create_geometry(const Topology& topology,
                const std::vector<fem::CoordinateElement<
                    std::remove_reference_t<typename U::value_type>>>& elements,
                std::span<const std::int64_t> nodes,
                std::span<const std::int64_t> xdofs, const U& x, int dim,
                const std::function<std::vector<int>(
                    const graph::AdjacencyList<std::int32_t>&)>& reorder_fn
                = nullptr,
                int num_threads = 1)
{
  logger().info("Create Geometry (multiple)");

  if (dim < 1 or dim > 3)
    throw std::invalid_argument("dim must be 1, 2 or 3.");

  assert(std::ranges::is_sorted(nodes));
  using T = typename std::remove_reference_t<typename U::value_type>;

  // Check elements match cell types in topology
  const int tdim = topology.dim();
  const std::size_t num_cell_types = topology.entity_types(tdim).size();
  if (elements.size() != num_cell_types)
    throw std::invalid_argument("Mismatch between topology and geometry.");

  std::vector<fem::ElementDofLayout> dof_layouts;
  dof_layouts.reserve(elements.size());
  for (auto& el : elements)
    dof_layouts.push_back(el.create_dof_layout());

  //  Build 'geometry' dofmap on the topology
  auto [_dof_index_map, bs, dofmaps]
      = fem::build_dofmap_data(topology.index_maps(topology.dim())[0]->comm(),
                               topology, dof_layouts, reorder_fn, num_threads);
  auto dof_index_map
      = std::make_shared<common::IndexMap>(std::move(_dof_index_map));

  // If the mesh has higher order geometry, permute the dofmap
  if (elements.front().needs_dof_permutations())
  {
    const std::int32_t num_cells
        = topology.connectivity(topology.dim(), 0)->num_nodes();
    const std::vector<std::uint32_t>& cell_info
        = topology.get_cell_permutation_info();
    int d = elements.front().dim();
    for (std::int32_t cell = 0; cell < num_cells; ++cell)
    {
      std::span dofs(dofmaps.front().data() + cell * d, d);
      elements.front().permute_inv(dofs, cell_info[cell]);
    }
  }

  // Compute local-to-global map from local indices in dofmap to the
  // corresponding global indices in cells, and pass to function to
  // compute local (dof) to local (position in coords) map from (i)
  // local-to-global for dofs and (ii) local-to-global for entries in
  // coords

  // Dofmaps of all cell types as one array, which with one cell type
  // is its dofmap
  std::vector<std::int32_t> all_dofmaps_storage;
  std::span<const std::int32_t> all_dofmaps;
  if (dofmaps.size() == 1)
    all_dofmaps = dofmaps.front();
  else
  {
    all_dofmaps_storage.reserve(std::accumulate(
        dofmaps.begin(), dofmaps.end(), std::size_t(0),
        [](std::size_t n, const auto& q) { return n + q.size(); }));
    for (const std::vector<std::int32_t>& q : dofmaps)
    {
      all_dofmaps_storage.insert(all_dofmaps_storage.end(), q.begin(), q.end());
    }
    all_dofmaps = all_dofmaps_storage;
  }

  const std::vector<std::int32_t> l2l = graph::build::compute_local_to_local(
      graph::build::compute_local_to_global(xdofs, all_dofmaps, num_threads),
      nodes, num_threads);

  // Cross-validate the three independently-derived quantities that the
  // rest of this function assumes are equal: the number of coordinate
  // rows in `x`, `nodes.size()`, and the geometry-dof count implied by
  // `xdofs`/`dofmaps` (l2l.size()).
  if (x.size() % dim != 0)
    throw std::invalid_argument("x size must be a multiple of dim.");
  if (x.size() / dim != nodes.size())
    throw std::invalid_argument("x row count must equal nodes.size().");
  if (l2l.size() != nodes.size())
  {
    throw std::invalid_argument(
        "Mismatch between xdofs/dofmaps and nodes: derived geometry dof "
        "count does not equal nodes.size().");
  }

  // Input global indices, and the coordinate dof array with
  // coordinates copied to their dof positions
  const std::size_t shape0 = x.size() / dim;
  const std::size_t shape1 = dim;
  std::vector<std::int64_t> igi(nodes.size());
  std::vector<T> xg(3 * shape0, 0);
  common::for_each_range(
      shape0, num_threads,
      [&l2l, nodes, &x, shape1, &igi, &xg](std::int64_t i0, std::int64_t i1)
      {
        for (std::int64_t i = i0; i < i1; ++i)
        {
          igi[i] = nodes[l2l[i]];
          std::copy_n(std::next(x.begin(), shape1 * l2l[i]), shape1,
                      std::next(xg.begin(), 3 * i));
        }
      });

  return Geometry(dof_index_map, std::move(dofmaps), elements, std::move(xg),
                  dim, std::move(igi));
}

} // namespace dolfinx::mesh
