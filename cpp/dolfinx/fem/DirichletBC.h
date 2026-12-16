// Copyright (C) 2007-2026 Michal Habera, Anders Logg, Garth N. Wells, Jørgen
// S.Dokken and Paul T. Kühner
//
// This file is part of DOLFINx (https://www.fenicsproject.org)
//
// SPDX-License-Identifier:    LGPL-3.0-or-later

#pragma once

#include "Constant.h"
#include "DofMap.h"
#include "Function.h"
#include "FunctionSpace.h"
#include <algorithm>
#include <array>
#include <concepts>
#include <cstdint>
#include <dolfinx/common/types.h>
#include <format>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace dolfinx::fem
{

/// @brief Find degrees-of-freedom which belong to the provided mesh
/// entities (topological).
///
/// @note Degrees-of-freedom for discontinuous elements are associated
/// with the cell even if they may appear to be associated with a
/// facet/edge/vertex.
///
/// @param[in] topology Mesh topology.
/// @param[in] dofmaps DOF maps in topology cell-type order. They must
/// share an index map and block sizes.
/// @param[in] dim Topological dimension of mesh entities on which
/// degrees-of-freedom will be located
/// @param[in] entities Indices of mesh entities. All DOFs associated
/// with the closure of these indices will be returned
/// @param[in] entity_type_index The index of the entity type in
/// `topology.entity_types(dim)`
/// @param[in] remote True to return also "remotely located"
/// degree-of-freedom indices. Remotely located degree-of-freedom
/// indices are local/owned by the current process, but which the
/// current process cannot identify because it does not recognize mesh
/// entity as a marked. For example, a boundary condition dof at a
/// vertex where this process does not have the associated boundary
/// facet. This commonly occurs with partitioned meshes.
/// @return Array of DOF index blocks (local to the MPI rank) in the
/// space V. The array uses the block size of the dofmap associated
/// with V.
/// @pre The topology cell->entity and entity->cell connectivity must
/// have been computed before calling this function.
std::vector<std::int32_t> locate_dofs_topological(
    const mesh::Topology& topology,
    const std::vector<std::reference_wrapper<const DofMap>>& dofmaps, int dim,
    std::span<const std::int32_t> entities, int entity_type_index,
    bool remote = true);

/// @brief Find degrees-of-freedom which belong to the provided mesh
/// entities (topological).
///
/// @note Degrees-of-freedom for discontinuous elements are associated
/// with the cell even if they may appear to be associated with a
/// facet/edge/vertex.
///
/// @param[in] topology Mesh topology.
/// @param[in] dofmap Dofmap that associates DOFs with cells.
/// @param[in] dim Topological dimension of mesh entities on which
/// degrees-of-freedom will be located
/// @param[in] entities Indices of mesh entities. All DOFs associated
/// with the closure of these indices will be returned
/// @param[in] remote True to return also "remotely located"
/// degree-of-freedom indices. Remotely located degree-of-freedom
/// indices are local/owned by the current process, but which the
/// current process cannot identify because it does not recognize mesh
/// entity as a marked. For example, a boundary condition dof at a
/// vertex where this process does not have the associated boundary
/// facet. This commonly occurs with partitioned meshes.
/// @return Array of DOF index blocks (local to the MPI rank) in the
/// space V. The array uses the block size of the dofmap associated
/// with V.
/// @pre The topology cell->entity and entity->cell connectivity must
/// have been computed before calling this function.
std::vector<std::int32_t>
locate_dofs_topological(const mesh::Topology& topology, const DofMap& dofmap,
                        int dim, std::span<const std::int32_t> entities,
                        bool remote = true);

/// @brief Find degrees-of-freedom which belong to the provided mesh
/// entities (topological).
///
/// @note Degrees-of-freedom for discontinuous elements are associated
/// with the cell even if they may appear to be associated with a
/// facet/edge/vertex.
///
/// @param[in] topology Mesh topology.
/// @param[in] dofmaps The dofmaps.
/// @param[in] dim Topological dimension of mesh entities on which
/// degrees-of-freedom will be located
/// @param[in] entities Indices of mesh entities. All DOFs associated
/// with the closure of these indices will be returned
/// @param[in] remote True to return also "remotely located"
/// degree-of-freedom indices. Remotely located degree-of-freedom
/// indices are local/owned by the current process, but which the
/// current process cannot identify because it does not recognize mesh
/// entity as a marked. For example, a boundary condition dof at a
/// vertex where this process does not have the associated boundary
/// facet. This commonly occurs with partitioned meshes.
/// @return Array of DOF indices (local to the MPI rank) in the spaces
/// V[0] and V[1]. The array[0](i) entry is the DOF index in the space
/// V[0] and array[1](i) is the corresponding DOF entry in the space
/// V[1]. The returned dofs are 'unrolled', i.e. block size = 1.
/// @pre The topology cell->entity and entity->cell connectivity must
/// have been computed before calling this function.
std::array<std::vector<std::int32_t>, 2> locate_dofs_topological(
    const mesh::Topology& topology,
    std::array<std::reference_wrapper<const DofMap>, 2> dofmaps, int dim,
    std::span<const std::int32_t> entities, bool remote = true);

/// @brief Find degrees of freedom whose geometric coordinate is true
/// for the provided marking function.
///
/// @attention This function is slower than the topological version.
///
/// @param[in] V The function (sub)space on which degrees of freedom
/// will be located.
/// @param[in] marker_fn Function marking tabulated degrees of freedom
/// @return Array of DOF index blocks (local to the MPI rank) in the
/// space V. The array uses the block size of the dofmap associated
/// with V.
template <std::floating_point T, typename U>
std::vector<std::int32_t> locate_dofs_geometrical(const FunctionSpace<T>& V,
                                                  U marker_fn)
{
  // FIXME: Calling V.tabulate_dof_coordinates() is very expensive,
  // especially when we usually want the boundary dofs only. Add
  // interface that computes dofs coordinates only for specified cell.

  for (std::size_t i = 0; i < V.mesh()->topology()->cell_types().size(); ++i)
  {
    assert(V.elements(i));
    if (V.elements(i)->is_mixed())
    {
      throw std::invalid_argument(
          "Cannot locate dofs geometrically for mixed space. Use subspaces.");
    }
  }

  // Compute dof coordinates
  const std::vector<T> dof_coordinates = V.tabulate_dof_coordinates(true);

  using cmdspan3x_t
      = md::mdspan<const T, md::extents<std::size_t, 3, md::dynamic_extent>>;

  // Compute marker for each dof coordinate
  cmdspan3x_t x(dof_coordinates.data(), 3, dof_coordinates.size() / 3);
  const std::vector<std::int8_t> marked_dofs = marker_fn(x);

  std::vector<std::int32_t> dofs;
  dofs.reserve(std::count(marked_dofs.begin(), marked_dofs.end(), true));
  for (std::size_t i = 0; i < marked_dofs.size(); ++i)
  {
    if (marked_dofs[i])
      dofs.push_back(i);
  }

  return dofs;
}

/// Finds degrees of freedom whose geometric coordinate is true for the
/// provided marking function.
///
/// @attention This function is slower than the topological version
///
/// @param[in] V The function (sub)space(s) on which degrees of freedom
/// will be located. The spaces must share the same mesh and element
/// type.
/// @param[in] marker_fn Function marking tabulated degrees of freedom
/// @return Array of DOF indices (local to the MPI rank) in the spaces
/// V[0] and V[1]. The array[0](i) entry is the DOF index in the space
/// V[0] and array[1](i) is the corresponding DOF entry in the space
/// V[1]. The returned dofs are 'unrolled', i.e. block size = 1.
template <std::floating_point T, typename U>
std::array<std::vector<std::int32_t>, 2> locate_dofs_geometrical(
    std::array<std::reference_wrapper<const FunctionSpace<T>>, 2> V,
    U marker_fn)
{
  // FIXME: Calling V.tabulate_dof_coordinates() is very expensive,
  // especially when we usually want the boundary dofs only. Add
  // interface that computes dofs coordinates only for specified cell.

  // Get function spaces
  const FunctionSpace<T>& V0 = V.at(0).get();
  const FunctionSpace<T>& V1 = V.at(1).get();

  // Get mesh
  auto mesh = V0.mesh();
  assert(mesh);
  assert(V1.mesh());
  if (mesh != V1.mesh())
    throw std::invalid_argument("Meshes are not the same.");
  const int tdim = mesh->topology()->dim();

  assert(V0.element());
  assert(V1.element());
  if (*V0.element() != *V1.element())
    throw std::invalid_argument("Function spaces must have the same element.");

  // Compute dof coordinates
  const std::vector<T> dof_coordinates = V1.tabulate_dof_coordinates(true);

  using cmdspan3x_t
      = md::mdspan<const T, md::extents<std::size_t, 3, md::dynamic_extent>>;

  // Evaluate marker for each dof coordinate
  cmdspan3x_t x(dof_coordinates.data(), 3, dof_coordinates.size() / 3);
  const std::vector<std::int8_t> marked_dofs = marker_fn(x);

  // Get dofmaps
  std::shared_ptr<const DofMap> dofmap0 = V0.dofmap();
  assert(dofmap0);
  const int bs0 = dofmap0->bs();
  std::shared_ptr<const DofMap> dofmap1 = V1.dofmap();
  assert(dofmap1);
  const int bs1 = dofmap1->bs();

  const int element_bs = dofmap0->element_dof_layout().block_size();
  assert(element_bs == dofmap1->element_dof_layout().block_size());

  // Iterate over cells
  auto topology = mesh->topology();
  assert(topology);
  std::vector<std::array<std::int32_t, 2>> bc_dofs;
  for (int c = 0; c < topology->connectivity(tdim, 0)->num_nodes(); ++c)
  {
    // Get cell dofmaps
    auto cell_dofs0 = dofmap0->cell_dofs(c);
    auto cell_dofs1 = dofmap1->cell_dofs(c);

    // Loop over cell dofs and add to bc_dofs if marked.
    for (std::size_t i = 0; i < cell_dofs1.size(); ++i)
    {
      if (marked_dofs[cell_dofs1[i]])
      {
        // Unroll over blocks
        for (int k = 0; k < element_bs; ++k)
        {
          const int local_pos = element_bs * i + k;
          const std::div_t pos0 = std::div(local_pos, bs0);
          const std::div_t pos1 = std::div(local_pos, bs1);
          const std::int32_t dof_index0
              = bs0 * cell_dofs0[pos0.quot] + pos0.rem;
          const std::int32_t dof_index1
              = bs1 * cell_dofs1[pos1.quot] + pos1.rem;
          bc_dofs.push_back({dof_index0, dof_index1});
        }
      }
    }
  }

  // Remove duplicates
  std::ranges::sort(bc_dofs);
  auto [unique_end, range_end] = std::ranges::unique(bc_dofs);
  bc_dofs.erase(unique_end, range_end);

  // Copy to separate array
  std::array dofs = {std::vector<std::int32_t>(bc_dofs.size()),
                     std::vector<std::int32_t>(bc_dofs.size())};
  std::ranges::transform(bc_dofs, dofs[0].begin(),
                         [](auto dof) { return dof[0]; });
  std::ranges::transform(bc_dofs, dofs[1].begin(),
                         [](auto dof) { return dof[1]; });

  return dofs;
}

/// Object for setting (strong) Dirichlet boundary conditions
/// \f[u = g \ \text{on} \ G,\f]
/// where \f$u\f$ is the solution to be computed, \f$g\f$ is a function
/// and \f$G\f$ is a sub domain of the mesh.
///
/// A DirichletBC is specified by the function \f$g\f$, the function
/// space (trial space) and degrees of freedom to which the boundary
/// condition applies.
template <dolfinx::scalar T, std::floating_point U = dolfinx::scalar_value_t<T>>
class DirichletBC
{
private:
  /// Compute number of owned dofs indices. Will contain 'gaps' for
  /// sub-spaces. The dofs must be unrolled.
  std::size_t num_owned(const DofMap& dofmap,
                        std::span<const std::int32_t> dofs)
  {
    int bs = dofmap.index_map_bs();
    std::int32_t map_size = dofmap.index_map->size_local();
    std::int32_t owned_size = bs * map_size;
    auto it = std::ranges::lower_bound(dofs, owned_size);
    return std::ranges::distance(dofs.begin(), it);
  }

  // Throw if dofs are not strictly increasing, i.e. are unsorted or
  // hold duplicates. O(dofs.size()), so compiled away in Release.
  static void check_dofs_strictly_increasing(
      [[maybe_unused]] std::span<const std::int32_t> dofs)
  {
#ifndef NDEBUG
    auto it = std::ranges::adjacent_find(dofs, std::ranges::greater_equal());
    if (it != dofs.end())
    {
      throw std::invalid_argument(std::format(
          "DirichletBC dofs must be sorted and free of duplicates, but entry "
          "{} ({}) does not exceed the preceding entry ({}).",
          std::ranges::distance(dofs.begin(), it) + 1, *(it + 1), *it));
    }
#endif
  }

  /// Unroll dofs for block size.
  static std::vector<std::int32_t>
  unroll_dofs(std::span<const std::int32_t> dofs, int bs)
  {
    std::vector<std::int32_t> dofs_unrolled(bs * dofs.size());
    for (std::size_t i = 0; i < dofs.size(); ++i)
      for (int k = 0; k < bs; ++k)
        dofs_unrolled[bs * i + k] = bs * dofs[i] + k;
    return dofs_unrolled;
  }

public:
  /// @brief Create a representation of a Dirichlet boundary condition
  /// constrained by a scalar- or vector-valued constant.
  ///
  /// @pre `dofs` must be strictly increasing, i.e. sorted and free of
  /// duplicates. Checked in Debug builds only.
  ///
  /// @param[in] g The boundary condition value (`T` or convertible to
  /// `std::span<const T>`)
  /// @param[in] dofs Degree-of-freedom block indices to be constrained.
  /// The indices must be strictly increasing.
  /// @param[in] V The function space to be constrained
  /// @note Can be used only with point-evaluation elements.
  /// @note The indices in `dofs` are for *blocks*, e.g. a block index
  /// corresponds to 3 degrees-of-freedom if the dofmap associated with
  /// `g` has block size 3.
  /// @note The size of `g` must be equal to the block size if `V`.
  /// Use the Function version if this is not the case, e.g. for some
  /// mixed spaces.
  template <typename S, typename X>
    requires(std::is_convertible_v<S, T>
             || std::is_convertible_v<S, std::span<const T>>)
            && std::is_convertible_v<std::remove_cvref_t<X>,
                                     std::vector<std::int32_t>>
  DirichletBC(const S& g, X&& dofs, std::shared_ptr<const FunctionSpace<U>> V)
      : DirichletBC(std::make_shared<Constant<T>>(g), std::forward<X>(dofs), V)
  {
  }

  /// @brief Create a representation of a Dirichlet boundary condition
  /// constrained by a fem::Constant.
  ///
  /// @pre `dofs` must be strictly increasing, i.e. sorted and free of
  /// duplicates. Checked in Debug builds only.
  ///
  /// @param[in] g The boundary condition value.
  /// @param[in] dofs Degree-of-freedom block indices to be constrained.
  /// @param[in] V The function space to be constrained
  /// @note Can be used only with point-evaluation elements.
  /// @note The indices in `dofs` are for *blocks*, e.g. a block index
  /// corresponds to 3 degrees-of-freedom if the dofmap associated with
  /// `g` has block size 3.
  /// @note The size of `g` must be equal to the block size if `V`.
  /// Use the Function version if this is not the case, e.g. for some
  /// mixed spaces.
  template <typename X>
    requires std::is_convertible_v<std::remove_cvref_t<X>,
                                   std::vector<std::int32_t>>
  DirichletBC(std::shared_ptr<const Constant<T>> g, X&& dofs,
              std::shared_ptr<const FunctionSpace<U>> V)
      : _function_space(V), _g(g), _dofs0(std::forward<X>(dofs))
  {
    assert(g);
    assert(V);
    assert(V->elements(0));
    if (g->shape.size() != V->elements(0)->value_shape().size())
    {
      throw std::invalid_argument(
          "Rank mismatch between Constant and function space in DirichletBC");
    }

    if (g->value.size()
        != (std::size_t)_function_space->dofmaps().front()->bs())
    {
      throw std::invalid_argument(
          "Creating a DirichletBC using a Constant is not supported when the "
          "Constant size is not equal to the block size of the constrained "
          "(sub-)space. Use a fem::Function to create the fem::DirichletBC.");
    }

    if (!V->elements(0)->interpolation_ident())
    {
      throw std::invalid_argument(
          "Constant can be used only with point-evaluation elements");
    }

    // Unroll _dofs0 if dofmap block size > 1
    if (const int bs = V->dofmaps().front()->bs(); bs > 1)
      _dofs0 = unroll_dofs(_dofs0, bs);

    check_dofs_strictly_increasing(_dofs0);

    _owned_indices0 = num_owned(*_function_space->dofmaps().front(), _dofs0);
  }

  /// @brief Create a representation of a Dirichlet boundary condition
  /// where the space being constrained is the same as the function that
  /// defines the constraint Function, i.e. share the same
  /// fem::FunctionSpace.
  ///
  /// @pre `dofs` must be strictly increasing, i.e. sorted and free of
  /// duplicates. Checked in Debug builds only.
  ///
  /// @param[in] g The boundary condition value.
  /// @param[in] dofs Degree-of-freedom block indices to be constrained.
  /// @note The indices in `dofs` are for *blocks*, e.g. a block index
  /// corresponds to 3 degrees-of-freedom if the dofmap associated with
  /// `g` has block size 3.
  template <typename X>
    requires std::is_convertible_v<std::remove_cvref_t<X>,
                                   std::vector<std::int32_t>>
  DirichletBC(std::shared_ptr<const Function<T, U>> g, X&& dofs)
      : _function_space(g->function_space()), _g(g),
        _dofs0(std::forward<X>(dofs))
  {
    assert(_function_space);

    // Unroll _dofs0 if dofmap block size > 1
    if (const int bs = _function_space->dofmaps().front()->bs(); bs > 1)
      _dofs0 = unroll_dofs(_dofs0, bs);

    check_dofs_strictly_increasing(_dofs0);

    _owned_indices0 = num_owned(*_function_space->dofmaps().front(), _dofs0);
  }

  /// @brief Create a representation of a Dirichlet boundary condition
  /// where the space being constrained and the function that defines
  /// the constraint values do not share the same fem::FunctionSpace.
  ///
  /// A typical example is when applying a constraint on a subspace. The
  /// (sub)space and the constrain function must have the same finite
  /// element.
  ///
  /// @pre The two degree-of-freedom arrays in `V_g_dofs` must be
  /// sorted by the indices in the first array, which must itself be
  /// free of duplicates. Checked in Debug builds only.
  ///
  /// @param[in] g The boundary condition value
  /// @param[in] V_g_dofs Two arrays of degree-of-freedom indices
  /// (`std::array<std::vector<std::int32_t>, 2>`). First array are
  /// indices in the space where boundary condition is applied (V),
  /// second array are indices in the space of the boundary condition
  /// value function g. The dof indices are unrolled, i.e. are not by
  /// dof block.
  /// @param[in] V The function (sub)space on which the boundary
  /// condition is applied
  /// @note The indices in `V_g_dofs` are unrolled and not for blocks.
  template <typename X>
  DirichletBC(std::shared_ptr<const Function<T, U>> g, X&& V_g_dofs,
              std::shared_ptr<const FunctionSpace<U>> V)
    requires std::same_as<std::remove_cvref_t<X>,
                          std::array<std::vector<std::int32_t>, 2>>
      : _function_space(V), _g(g),
        _dofs0(std::get<0>(std::forward<X>(V_g_dofs))),
        _dofs1_g(std::get<1>(std::forward<X>(V_g_dofs))),
        _owned_indices0(num_owned(*_function_space->dofmap(), _dofs0))
  {
    check_dofs_strictly_increasing(_dofs0);
  }

  /// Copy constructor
  /// @param[in] bc The object to be copied
  DirichletBC(const DirichletBC& bc) = default;

  /// Move constructor
  /// @param[in] bc The object to be moved
  DirichletBC(DirichletBC&& bc) = default;

  /// Destructor
  ~DirichletBC() = default;

  /// Assignment operator
  /// @param[in] bc Another DirichletBC object
  DirichletBC& operator=(const DirichletBC& bc) = default;

  /// Move assignment operator
  DirichletBC& operator=(DirichletBC&& bc) = default;

  /// The function space to which boundary conditions are applied
  /// @return The function space
  std::shared_ptr<const FunctionSpace<U>> function_space() const
  {
    return _function_space;
  }

  /// Return boundary value function g
  /// @return The boundary values Function
  std::variant<std::shared_ptr<const Function<T, U>>,
               std::shared_ptr<const Constant<T>>>
  value() const
  {
    return _g;
  }

  /// @brief Dof indices constrained by this condition, and the position
  /// of the first ghost index.
  ///
  /// Indices are process-local and unrolled (block size expanded), into
  /// the dofmap of function_space(). For a condition on a sub-space
  /// they are indices in the parent space, so they apply directly to
  /// arrays over that space.
  ///
  /// The array is strictly increasing, following from the `dofs`
  /// constructor precondition that the owned/ghost split relies on.
  /// That precondition is checked in Debug builds only.
  ///
  /// @return Dof indices, and the position `pos` of the first non-owned
  /// (ghost) index. Entries `dofs[:pos]` are owned and entries
  /// `dofs[pos:]` are ghosts.
  /// @note The returned span is valid for the lifetime of this object.
  std::pair<std::span<const std::int32_t>, std::int32_t> dof_indices() const
  {
    return {_dofs0, _owned_indices0};
  }

  /// @brief Set entries in an array that are constrained by Dirichlet
  /// boundary conditions.
  ///
  /// Entries in `x` that are constrained by a Dirichlet boundary
  /// conditions are set to `alpha * (x_bc - x0)`, where `x_bc` is the
  /// (interpolated) boundary condition value.
  ///
  /// For elements with point-wise evaluated degrees-of-freedom, e.g.
  /// Lagrange elements, `x_bc` is the value of the boundary condition
  /// at the degree-of-freedom. For elements with moment
  /// degrees-of-freedom, `x_bc` is the value of the boundary condition
  /// interpolated into the finite element space.
  ///
  /// `x` may hold only owned entries or also include ghosts (entries
  /// available on the calling rank but owned by another rank); a
  /// constrained degree-of-freedom beyond the end of `x` is silently
  /// skipped, so an owned-only `x` sets only owned entries.
  ///
  /// @param[in,out] x Array to modify for Dirichlet boundary
  /// conditions. May include ghost entries.
  /// @param[in] x0 Optional array used in computing the value to set.
  /// If not provided it is treated as zero.
  /// @param[in] alpha Scaling to apply.
  /// @note If `x0` is provided, it must be at least as long as `x`
  /// (checked only in Debug builds).
  void set(std::span<T> x, std::optional<std::span<const T>> x0,
           T alpha = 1) const
  {
    // set_fn is a lambda which gets evaluated for every index in [0,
    // _dofs0.size()) and its result is assigned to x[_dofs0[i]].
    auto apply = [this, &x](std::invocable<std::int32_t> auto set_fn)
    {
      static_assert(
          std::is_same_v<std::invoke_result_t<decltype(set_fn), std::int32_t>,
                         T>);

      std::int32_t x_size = x.size();
      for (std::size_t i = 0; i < _dofs0.size(); ++i)
      {
        if (_dofs0[i] < x_size)
          x[_dofs0[i]] = set_fn(i);
      }
    };

    if (alpha == T(0)) // Optimisation for when alpha == 0
    {
      apply([](std::int32_t) -> T { return 0; });
      return;
    }

    if (std::holds_alternative<std::shared_ptr<const Function<T, U>>>(_g))
    {
      auto g = std::get<std::shared_ptr<const Function<T, U>>>(_g);
      assert(g);
      std::span<const T> values = g->x()->array();

      // Extract degrees of freedom associated with g. If g is in a collapsed
      // sub-space, get the dofs in this space, otherwise the degrees of g is
      // the same as for x
      auto dofs_g = _dofs1_g.empty() ? std::span(_dofs0) : std::span(_dofs1_g);

      if (x0)
      {
        assert(x.size() <= x0->size());
        apply(
            [dofs_g, x0 = *x0, alpha, values,
             &dofs0 = this->_dofs0](std::int32_t i) -> T
            {
              assert(dofs_g[i] < static_cast<std::int32_t>(values.size()));
              return alpha * (values[dofs_g[i]] - x0[dofs0[i]]);
            });
      }
      else
      {
        apply(
            [dofs_g, values, alpha](std::int32_t i) -> T
            {
              assert(dofs_g[i] < static_cast<std::int32_t>(values.size()));
              return alpha * values[dofs_g[i]];
            });
      }
    }
    else if (std::holds_alternative<std::shared_ptr<const Constant<T>>>(_g))
    {
      auto g = std::get<std::shared_ptr<const Constant<T>>>(_g);
      const std::vector<T>& value = g->value;
      std::int32_t bs = _function_space->dofmaps().front()->bs();
      if (x0)
      {
        assert(x.size() <= x0->size());
        apply(
            [x0 = *x0, alpha, bs, &value, &dofs0 = _dofs0](std::int32_t i) -> T
            {
              auto dof = dofs0[i];
              return alpha * (value[dof % bs] - x0[dof]);
            });
      }
      else
      {
        apply([alpha, bs, &value, &dofs0 = _dofs0](std::int32_t i) -> T
              { return alpha * value[dofs0[i] % bs]; });
      }
    }
    else
    {
      // replace with std::unreachable once C++23 is supported
      assert(false);
    }
  }

  /// @brief Set `markers[i] = true` if dof `i` has a boundary condition
  /// applied.
  ///
  /// Value of `markers[i]` is not changed otherwise.
  ///
  /// @param[in,out] markers Entry `makers[i]` is set to true if dof `i`
  /// in V0 had a boundary condition applied, i.e. dofs which are fixed
  /// by a boundary condition. Other entries in `markers` are left
  /// unchanged.
  void mark_dofs(std::span<std::int8_t> markers) const
  {
#ifndef NDEBUG
    if (!_dofs0.empty()
        and *std::ranges::max_element(_dofs0) >= (std::int32_t)markers.size())
    {
      throw std::invalid_argument("Marker array is too short for the boundary "
                                  "condition dofs.");
    }
#endif
    for (std::int32_t idx : _dofs0)
      markers[idx] = true;
  }

private:
  // The function space (possibly a sub function space)
  std::shared_ptr<const FunctionSpace<U>> _function_space;

  // The function
  std::variant<std::shared_ptr<const Function<T, U>>,
               std::shared_ptr<const Constant<T>>>
      _g;

  // Dof indices (_dofs0) in _function_space and (_dofs1_g) in the space
  // of _g. _dofs1_g may be empty if _dofs0 can be re-used
  std::vector<std::int32_t> _dofs0, _dofs1_g;

  // The first _owned_indices in _dofs are owned by this process
  std::int32_t _owned_indices0 = -1;
};
} // namespace dolfinx::fem
