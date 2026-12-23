// Copyright (C) 2008-2026 Anders Logg, Garth N. Wells and Jørgen S. Dokken
//
// This file is part of DOLFINx (https://www.fenicsproject.org)
//
// SPDX-License-Identifier:    LGPL-3.0-or-later

#pragma once

#include "CoordinateElement.h"
#include "DofMap.h"
#include "FiniteElement.h"
#include <algorithm>
#include <boost/uuid/uuid.hpp>
#include <boost/uuid/uuid_generators.hpp>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <dolfinx/common/IndexMap.h>
#include <dolfinx/common/log.h>
#include <dolfinx/mesh/Geometry.h>
#include <dolfinx/mesh/Mesh.h>
#include <dolfinx/mesh/Topology.h>
#include <map>
#include <memory>
#include <span>
#include <stdexcept>
#include <vector>

namespace dolfinx::fem
{
/// @brief This class represents a finite element function space defined
/// by a mesh, a finite element, and a local-to-global map of the
/// degrees-of-freedom.
/// @tparam T The floating point (real) type of the mesh geometry and
/// the finite element basis.
template <std::floating_point T>
class FunctionSpace
{
public:
  /// Geometry type of the Mesh that the FunctionSpace is defined on.
  using geometry_type = T;

  /// @brief Create function space for given mesh, element and
  /// degree-of-freedom map.
  /// @param[in] mesh Mesh that the space is defined on.
  /// @param[in] element Finite element for the space.
  /// @param[in] dofmap Degree-of-freedom map for the space.
  /// @throws std::runtime_error If an element depends on the facet
  /// signs (see FiniteElement::depends_on_facet_orientations) and they
  /// have not been computed on the mesh (see
  /// mesh::Topology::has_facet_orientations).
  FunctionSpace(std::shared_ptr<const mesh::Mesh<geometry_type>> mesh,
                std::shared_ptr<const FiniteElement<geometry_type>> element,
                std::shared_ptr<const DofMap> dofmap)
      : _mesh(mesh), _elements{element}, _dofmaps{std::move(dofmap)},
        _id(boost::uuids::random_generator()()), _root_space_id(_id)
  {
    check_facet_orientations();
  }

  /// @brief Create function space for given mesh, elements and
  /// degree-of-freedom maps.
  /// @param[in] mesh Mesh that the space is defined on.
  /// @param[in] elements Finite elements for the space, one for each cell type.
  /// The elements must be ordered to be consistent with
  /// mesh::topology::cell_types.
  /// @param[in] dofmaps Degree-of-freedom maps for the space, one for each
  /// element. The dofmaps must be ordered in the same way as the elements.
  /// @throws std::runtime_error If an element depends on the facet
  /// signs (see FiniteElement::depends_on_facet_orientations) and they
  /// have not been computed on the mesh (see
  /// mesh::Topology::has_facet_orientations).
  FunctionSpace(
      std::shared_ptr<const mesh::Mesh<geometry_type>> mesh,
      std::vector<std::shared_ptr<const FiniteElement<geometry_type>>> elements,
      std::vector<std::shared_ptr<const DofMap>> dofmaps)
      : _mesh(mesh), _elements(elements), _dofmaps(std::move(dofmaps)),
        _id(boost::uuids::random_generator()()), _root_space_id(_id)
  {
    std::vector<mesh::CellType> cell_types = mesh->topology()->cell_types();
    std::size_t num_cell_types = cell_types.size();
    if (elements.size() != num_cell_types)
    {
      throw std::invalid_argument(
          "Number of elements must match number of cell types");
    }
    if (_dofmaps.size() != num_cell_types)
    {
      throw std::invalid_argument(
          "Number of dofmaps must match number of cell types");
    }
    for (std::size_t i = 0; i < num_cell_types; ++i)
    {
      if (elements.at(i)->cell_type() != cell_types.at(i))
      {
        throw std::invalid_argument(
            "Element cell types must match mesh cell types");
      }
    }
    check_facet_orientations();
  }

  // Copy constructor (deleted)
  FunctionSpace(const FunctionSpace& V) = delete;

  /// Move constructor
  FunctionSpace(FunctionSpace&& V) = default;

  /// Destructor
  ~FunctionSpace() = default;

  // Assignment operator (delete)
  FunctionSpace& operator=(const FunctionSpace& V) = delete;

  /// Move assignment operator
  FunctionSpace& operator=(FunctionSpace&& V) = default;

  /// @brief Create a subspace (view) for a specific component.
  ///
  /// @note If the subspace is re-used, for performance reasons the
  /// returned subspace should be stored by the caller to avoid repeated
  /// re-computation of the subspace.
  ///
  /// @param[in] component Subspace component.
  /// @return A subspace.
  FunctionSpace sub(const std::vector<int>& component) const
  {
    assert(_mesh);
    assert(_elements.size() > 0);
    assert(_dofmaps.size() > 0);

    // Check that component is valid
    if (component.empty())
      throw std::invalid_argument("Component must be non-empty");

    // Extract sub-element
    std::vector<std::shared_ptr<const FiniteElement<geometry_type>>>
        sub_elements;
    for (auto e : _elements)
    {
      assert(e);
      sub_elements.push_back(e->extract_sub_element(component));
    }
    // Extract sub dofmap
    std::vector<std::shared_ptr<const DofMap>> sub_dofmaps;
    for (auto d : _dofmaps)
    {
      assert(d);
      sub_dofmaps.push_back(
          std::make_shared<const DofMap>(d->extract_sub_dofmap(component)));
    }

    // Create new sub space
    FunctionSpace sub_space(_mesh, sub_elements, sub_dofmaps);

    // Set root space id and component w.r.t. root
    sub_space._root_space_id = _root_space_id;
    sub_space._component = _component;
    sub_space._component.insert(sub_space._component.end(), component.begin(),
                                component.end());
    return sub_space;
  }

  /// @brief Check whether V is subspace of this, or this itself
  /// @param[in] V The space to be tested for inclusion
  /// @return True if V is contained in or is equal to this
  /// FunctionSpace
  bool contains(const FunctionSpace& V) const
  {
    if (this == std::addressof(V)) // Spaces are the same (same memory address)
      return true;
    else if (_root_space_id != V._root_space_id) // Different root spaces
      return false;
    else if (_component.size()
             > V._component.size()) // V is a superspace of *this
    {
      return false;
    }
    else if (!std::equal(_component.begin(), _component.end(),
                         V._component.begin())) // Components of 'this' are not
                                                // the same as the leading
                                                // components of V
    {
      return false;
    }
    else // Ok, V is really our subspace
      return true;
  }

  /// Collapse a subspace and return a new function space and a map from
  /// new to old dofs
  /// @return The new function space and a map from new to old dofs
  std::pair<FunctionSpace, std::vector<std::vector<std::int32_t>>>
  collapse() const
  {
    logger().debug("FunctionSpace::collapse");
    if (_component.empty())
      throw std::invalid_argument("Function space is not a subspace");

    // Create collapsed DofMap
    std::vector<std::shared_ptr<const DofMap>> collapsed_dofmaps;
    std::vector<std::vector<std::int32_t>> collapsed_dofs;
    for (auto d : _dofmaps)
    {
      assert(d);
      logger().debug("Call DofMap::collapse");
      auto [_collapsed_dofmap, _collapsed_dofs]
          = d->collapse(_mesh->comm(), *_mesh->topology());
      logger().debug("Got collapsed dofmap");
      collapsed_dofmaps.push_back(
          std::make_shared<DofMap>(std::move(_collapsed_dofmap)));
      collapsed_dofs.push_back(_collapsed_dofs);
    }

    return {FunctionSpace(_mesh, _elements, collapsed_dofmaps),
            std::move(collapsed_dofs)};
  }

  /// @brief Get the component with respect to the root superspace.
  /// @return The component with respect to the root superspace, i.e.
  /// `W.sub(1).sub(0) == [1, 0]`.
  std::vector<int> component() const { return _component; }

  /// @brief Indicate whether this function space represents a symmetric
  /// 2-tensor.
  bool symmetric() const
  {
    if (_elements.front())
      return _elements.front()->symmetric();
    return false;
  }

  /// @brief Tabulate the physical coordinates of all dofs on this
  /// process.
  ///
  /// @todo Remove - see function in interpolate.h
  ///
  /// @param[in] transpose If false the returned data has shape
  /// `(num_points, 3)`, otherwise it is transposed and has shape `(3,
  /// num_points)`.
  /// @return The dof coordinates `[([x0, y0, z0], [x1, y1, z1], ...)`
  /// if `transpose` is false, and otherwise the returned data is
  /// transposed. Storage is row-major.
  std::vector<geometry_type> tabulate_dof_coordinates(bool transpose) const
  {
    if (!_component.empty())
    {
      throw std::invalid_argument("Cannot tabulate coordinates for a "
                                  "FunctionSpace that is a subspace.");
    }

    assert(_elements.front());
    if (_elements.front()->is_mixed())
    {
      throw std::invalid_argument(
          "Cannot tabulate coordinates for a mixed FunctionSpace.");
    }

    // Geometric dimension
    assert(_mesh);
    assert(_elements.front());
    const std::size_t gdim = _mesh->geometry().dim();
    const int tdim = _mesh->topology()->dim();

    // Get dofmap local size
    assert(_dofmaps.front());
    std::shared_ptr<const common::IndexMap> index_map
        = _dofmaps.front()->index_map;
    assert(index_map);
    const int index_map_bs = _dofmaps.front()->index_map_bs();
    const int dofmap_bs = _dofmaps.front()->bs();

    const int element_block_size = _elements.front()->block_size();
    const std::size_t scalar_dofs
        = _elements.front()->space_dimension() / element_block_size;
    const std::int32_t num_dofs
        = index_map_bs * (index_map->size_local() + index_map->num_ghosts())
          / dofmap_bs;

    std::size_t num_cell_types = _elements.size();

    // Array to hold coordinates to return
    const std::size_t shape_c0 = transpose ? 3 : num_dofs;
    const std::size_t shape_c1 = transpose ? num_dofs : 3;
    std::vector<geometry_type> coords(shape_c0 * shape_c1, 0);

    // Marks dofs whose coordinates have been computed
    std::vector<std::int8_t> done(num_dofs, 0);
    using mdspan2_t = md::mdspan<geometry_type, md::dextents<std::size_t, 2>>;
    using cmdspan4_t
        = md::mdspan<const geometry_type, md::dextents<std::size_t, 4>>;
    std::span<const geometry_type> x_g = _mesh->geometry().x();
    std::vector<geometry_type> x_b(scalar_dofs * gdim);
    mdspan2_t x(x_b.data(), scalar_dofs, gdim);

    for (std::size_t i = 0; i < num_cell_types; ++i)
    {
      // Get the dof coordinates on the reference element
      if (!_elements[i]->interpolation_ident())
      {
        throw std::runtime_error(
            "Cannot evaluate dof coordinates - this element "
            "does not have pointwise evaluation.");
      }
      const auto [X, Xshape] = _elements[i]->interpolation_points();

      // Get coordinate map
      const CoordinateElement<geometry_type>& cmap
          = _mesh->geometry().cmaps().at(i);

      // Prepare cell geometry
      auto x_dofmap = _mesh->geometry().dofmaps().at(i);
      const std::size_t num_dofs_g = cmap.dim();
      std::vector<geometry_type> coordinate_dofs_b(num_dofs_g * gdim);
      mdspan2_t coordinate_dofs(coordinate_dofs_b.data(), num_dofs_g, gdim);

      auto map = _mesh->topology()->index_maps(tdim)[i];
      assert(map);
      const int num_cells = map->size_local() + map->num_ghosts();

      std::span<const std::uint32_t> cell_info;
      if (_elements[i]->needs_dof_transformations())
      {
        _mesh->topology_mutable()->create_cell_permutations();
        cell_info = std::span(_mesh->topology()->get_cell_permutation_info());
      }

      const std::array<std::size_t, 4> phi_shape
          = cmap.tabulate_shape(0, Xshape[0]);
      std::vector<geometry_type> phi_b(std::reduce(
          phi_shape.begin(), phi_shape.end(), 1, std::multiplies{}));
      cmdspan4_t phi_full(phi_b.data(), phi_shape);
      cmap.tabulate(0, X, Xshape, phi_b);
      auto phi
          = md::submdspan(phi_full, 0, md::full_extent, md::full_extent, 0);

      // TODO: Check transform
      //
      // Basis function reference-to-conforming transformation function.
      // This function is only reachable for elements with
      // interpolation_ident() (point evaluation, e.g. Lagrange), which
      // never need a DOF transformation, so this is always a no-op
      // (nullptr) closure.
      auto apply_dof_transformation
          = _elements[i]->template dof_transformation_fn<geometry_type>(
              doftransform::standard);

      auto set_coords = [&coords, transpose, num_dofs](
                            std::int32_t dof, std::size_t k, geometry_type v)
      {
        if (transpose)
          coords[k * num_dofs + dof] = v;
        else
          coords[dof * 3 + k] = v;
      };

      for (int c = 0; c < num_cells; ++c)
      {
        // A dof is shared by several cells: compute its coordinates
        // once, and skip cells whose dofs are all done
        std::span<const std::int32_t> dofs = _dofmaps[i]->cell_dofs(c);
        if (std::ranges::all_of(dofs, [&done](std::int32_t d)
                                { return done[d] != 0; }))
        {
          continue;
        }

        // Extract cell geometry 'dofs'
        auto x_dofs = md::submdspan(x_dofmap, c, md::full_extent);
        for (std::size_t j = 0; j < x_dofs.size(); ++j)
          for (std::size_t k = 0; k < gdim; ++k)
            coordinate_dofs(j, k) = x_g[3 * x_dofs[j] + k];

        if (apply_dof_transformation)
        {
          // Transformation mixes the cell's dofs: tabulate them all
          cmap.push_forward(x, coordinate_dofs, phi);
          apply_dof_transformation(
              x_b, std::span(cell_info.data(), cell_info.size()), c,
              x.extent(1));
          for (std::size_t j = 0; j < dofs.size(); ++j)
          {
            for (std::size_t k = 0; k < gdim; ++k)
              set_coords(dofs[j], k, x(j, k));
            done[dofs[j]] = 1;
          }
        }
        else
        {
          // x(j, :) = phi(j, :) * coordinate_dofs, as in push_forward
          for (std::size_t j = 0; j < dofs.size(); ++j)
          {
            if (done[dofs[j]])
              continue;
            for (std::size_t k = 0; k < gdim; ++k)
            {
              geometry_type v = 0;
              for (std::size_t m = 0; m < num_dofs_g; ++m)
                v += phi(j, m) * coordinate_dofs(m, k);
              set_coords(dofs[j], k, v);
            }
            done[dofs[j]] = 1;
          }
        }
      }
    }

    return coords;
  }

  /// The mesh
  std::shared_ptr<const mesh::Mesh<geometry_type>> mesh() const
  {
    return _mesh;
  }

  /// The finite element
  std::shared_ptr<const FiniteElement<geometry_type>> element() const
  {
    if (_elements.size() > 1)
    {
      throw std::invalid_argument(
          "FunctionSpace has multiple elements, call `elements` instead.");
    }

    return elements(0);
  }

  /// The finite elements
  std::shared_ptr<const FiniteElement<geometry_type>>
  elements(int cell_type_idx) const
  {
    return _elements.at(cell_type_idx);
  }

  /// The dofmap
  std::shared_ptr<const DofMap> dofmap() const
  {
    if (_dofmaps.size() > 1)
    {
      throw std::invalid_argument(
          "FunctionSpace has multiple dofmaps, call `dofmaps` instead.");
    }

    return dofmaps().front();
  }

  /// The dofmaps
  const std::vector<std::shared_ptr<const DofMap>>& dofmaps() const
  {
    return _dofmaps;
  }

private:
  // Throw if an element depends on the mesh's facet signs and they have
  // not been computed. The check is local, and its outcome is the same on
  // all ranks.
  void check_facet_orientations() const
  {
    if (_mesh->topology()->has_facet_orientations())
      return;
    for (const std::shared_ptr<const FiniteElement<geometry_type>>& e :
         _elements)
    {
      if (e->depends_on_facet_orientations())
      {
        throw std::runtime_error(
            "The basis of this element, e.g. Raviart-Thomas on a manifold, "
            "depends on the facet signs, which have not been computed. "
            "Call Topology::create_facet_orientations before creating the "
            "function space.");
      }
    }
  }

  // The mesh
  std::shared_ptr<const mesh::Mesh<geometry_type>> _mesh;

  // The finite element
  std::vector<std::shared_ptr<const FiniteElement<geometry_type>>> _elements;

  // The dofmap
  std::vector<std::shared_ptr<const DofMap>> _dofmaps;

  // The component w.r.t. to root space
  std::vector<int> _component;

  // Unique identifier for the space and for its root space
  boost::uuids::uuid _id;
  boost::uuids::uuid _root_space_id;
};

/// @brief Extract FunctionSpaces for (0) rows blocks and (1) columns
/// blocks from a rectangular array of (test, trial) space pairs.
///
/// The test space must be the same for each row and the trial spaces
/// must be the same for each column. Raises an exception if there is an
/// inconsistency. e.g. if each form in row i does not have the same
/// test space then an exception is raised.
///
/// @param[in] V Vector function spaces for (0) each row block and (1)
/// each column block
template <dolfinx::scalar T>
std::array<std::vector<std::shared_ptr<const FunctionSpace<T>>>, 2>
common_function_spaces(
    const std::vector<
        std::vector<std::array<std::shared_ptr<const FunctionSpace<T>>, 2>>>& V)
{
  assert(!V.empty());
  std::vector<std::shared_ptr<const FunctionSpace<T>>> spaces0(V.size(),
                                                               nullptr);
  std::vector<std::shared_ptr<const FunctionSpace<T>>> spaces1(V.front().size(),
                                                               nullptr);

  // Loop over rows
  for (std::size_t i = 0; i < V.size(); ++i)
  {
    // Loop over columns
    for (std::size_t j = 0; j < V[i].size(); ++j)
    {
      auto& V0 = V[i][j][0];
      auto& V1 = V[i][j][1];
      if (V0 and V1)
      {
        if (!spaces0[i])
          spaces0[i] = V0;
        else
        {
          if (spaces0[i] != V0)
            throw std::invalid_argument("Mismatched test space for row.");
        }

        if (!spaces1[j])
          spaces1[j] = V1;
        else
        {
          if (spaces1[j] != V1)
            throw std::invalid_argument("Mismatched trial space for column.");
        }
      }
    }
  }

  // Check that there are no null entries
  if (std::find(spaces0.begin(), spaces0.end(), nullptr) != spaces0.end())
    throw std::invalid_argument("Could not deduce all block test spaces.");
  if (std::find(spaces1.begin(), spaces1.end(), nullptr) != spaces1.end())
    throw std::invalid_argument("Could not deduce all block trial spaces.");

  return {spaces0, spaces1};
}

/// Type deduction
template <typename U, typename V, typename W>
FunctionSpace(U mesh, V element, W dofmap)
    -> FunctionSpace<typename std::remove_cvref<
        typename U::element_type>::type::geometry_type::value_type>;

} // namespace dolfinx::fem
