// Copyright (C) 2013-2026 Garth N. Wells and Jørgen S. Dokken
//
// This file is part of DOLFINx (https://www.fenicsproject.org)
//
// SPDX-License-Identifier:    LGPL-3.0-or-later

#pragma once

#include "Constant.h"
#include "DofMap.h"
#include "FiniteElement.h"
#include "Form.h"
#include "Function.h"
#include "FunctionSpace.h"
#include "traits.h"
#include <algorithm>
#include <array>
#include <basix/mdspan.h>
#include <cassert>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <dolfinx/common/dispatch.h>
#include <dolfinx/mesh/EntityMap.h>
#include <dolfinx/mesh/Mesh.h>
#include <dolfinx/mesh/Topology.h>
#include <functional>
#include <iterator>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <ranges>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

/// @file pack.h
/// @brief Functions supporting the packing of coefficient data.

namespace dolfinx::fem
{
template <dolfinx::scalar T, std::floating_point U>
class Expression;

namespace impl
{
/// @private
/// @brief Get cell permutation data for a coefficient, if its element
/// needs it, otherwise an empty span.
/// @param[in] coefficient Coefficient to get cell permutation data for.
/// @return Cell permutation data, indexed by cell (see
/// mesh::Topology::get_cell_permutation_info), or an empty span if
/// `coefficient`'s element does not require it.
template <dolfinx::scalar T, std::floating_point U>
std::span<const std::uint32_t>
get_cell_orientation_info(const Function<T, U>& coefficient)
{
  std::span<const std::uint32_t> cell_info;
  auto element = coefficient.function_space()->element();
  assert(element);
  if (element->needs_dof_transformations())
  {
    auto mesh = coefficient.function_space()->mesh();
    mesh->topology_mutable()->create_cell_permutations();
    cell_info = std::span(mesh->topology()->get_cell_permutation_info());
  }

  return cell_info;
}

/// @brief Gather a single coefficient's degrees-of-freedom for a single
/// cell and apply its DOF transformation.
/// @param[out] coeffs Destination for this cell's packed values.
/// @param[in] cell Cell to gather DOF values for.
/// @param[in] bs Block size of `dofmap`, as a run-time `int` or a
/// compile-time `std::integral_constant<int, N>` (allows the compiler
/// to specialize and unroll the inner loop for the common block sizes
/// 1, 2 and 3).
/// @param[in] v Function values to gather from, indexed by
/// process-local DOF (see DofMap::cell_dofs).
/// @param[in] cell_info Cell permutation data (see
/// get_cell_orientation_info), passed through to `transform`.
/// @param[in] dofmap Dofmap used to look up `cell`'s DOFs.
/// @param[in] transform DOF transformation applied to `coeffs` after
/// gathering (see FiniteElement::dof_transformation_fn).
/// @param[in] transform_set Whether `transform` is a set (non-null)
/// transform (see is_transform_set) -- passed in rather than checked
/// here since it is loop-invariant across the cells a caller packs in
/// a single call.
template <dolfinx::scalar T>
void pack_impl(std::span<T> coeffs, std::int32_t cell, auto bs,
               std::span<const T> v, std::span<const std::uint32_t> cell_info,
               const DofMap& dofmap, auto transform, bool transform_set)
{
  std::span<const std::int32_t> dofs = dofmap.cell_dofs(cell);
  for (std::size_t i = 0; i < dofs.size(); ++i)
    std::copy_n(v.data() + bs * dofs[i], bs, coeffs.data() + bs * i);

  if (transform_set)
    transform(coeffs, cell_info, cell, 1);
}

/// @brief Pack a single coefficient for a set of entities.
///
/// @tparam T Scalar type of the coefficient.
/// @tparam U Floating point type of the mesh geometry.
/// @param[out] c Coefficient storage to pack into, shape
/// `(cells.extent(0), cstride)`, flattened row-major.
/// @param[in] cstride Row length of `c`, i.e. the total number of
/// coefficient values packed per entity across *all* coefficients
/// sharing `c` (not just `u`'s own `space_dim` values).
/// @param[in] u Function to extract coefficient data from.
/// @param[in] cell_info Cell permutation information, indexed by cell
/// (see get_cell_orientation_info).
/// @param[in] cells Cell index for each entity. A negative entry marks
/// an entity absent from `u`'s mesh (e.g. the far side of an
/// interface), and is skipped.
/// @param[in] active Positions in `cells` to pack. Data for position
/// `e` is packed into row `e` of `c`, and other rows are not modified.
/// @param[in] offset Offset of `u`'s data within each row of `c`.
template <dolfinx::scalar T, std::floating_point U>
void pack_coefficient_entity(std::span<T> c, int cstride,
                             const Function<T, U>& u,
                             std::span<const std::uint32_t> cell_info,
                             auto cells, const IndexList auto& active,
                             std::int32_t offset)
{
  static_assert(cells.rank() == 1);

  // Read data from coefficient Function u
  std::span<const T> v = u.x()->array();
  const DofMap& dofmap = *u.function_space()->dofmap();
  auto element = u.function_space()->element();
  assert(element);
  int space_dim = element->space_dimension();

  // Transformation from conforming degrees-of-freedom to reference
  // degrees-of-freedom
  auto transformation
      = element->template dof_transformation_fn<T>(doftransform::transpose);

  // `transformation` does not change across cells in this call, so
  // whether it is a set (non-null) transform is loop-invariant --
  // checked once here rather than on every cell.
  const bool transform_set = is_transform_set(transformation);

  // Specialise the block size so that `pack_impl` can unroll over it
  common::impl::dispatch_bs(
      dofmap.bs(),
      [&cells, &active, &c, &cstride, &offset, &space_dim, &v, &cell_info,
       &dofmap, &transformation, transform_set](auto bs)
      {
        for (std::int32_t e : active)
        {
          if (std::int32_t cell = cells(e); cell >= 0)
          {
            auto cell_coeff
                = c.subspan(std::size_t(e) * cstride + offset, space_dim);
            pack_impl(cell_coeff, cell, bs, v, cell_info, dofmap,
                      transformation, transform_set);
          }
        }
      });
}

/// @brief Size of the storage for the coefficients of an integral.
/// @param[in] form The Form
/// @param[in] integral_type Type of integral
/// @param[in] idx Integral index (see Form::domain).
/// @return Number of values for all entities, and the column stride
template <dolfinx::scalar T, std::floating_point U>
std::pair<std::size_t, int> coefficient_storage_size(const Form<T, U>& form,
                                                     IntegralType integral_type,
                                                     int idx)
{
  std::size_t num_entities = 0;
  int cstride = 0;
  if (const std::vector<std::shared_ptr<const Function<T, U>>>& coefficients
      = form.coefficients();
      !coefficients.empty())
  {
    const std::vector<int> offsets = form.coefficient_offsets();
    cstride = offsets.back();

    // `domain()` returns entities flattened as (cell,) for cell
    // integrals, (cell, local_entity_index) pairs for exterior_facet/
    // vertex/ridge integrals, and (cell, local_facet, cell,
    // local_facet) quadruples for interior_facet integrals (one '+'
    // and one '-' side). Dividing by 2 therefore gives the number of
    // entities for exterior_facet/vertex/ridge integrals, but *twice*
    // the number of facets for interior_facet integrals -- which is
    // exactly the entity count required, since interior_facet
    // coefficient data is packed at a doubled `cstride` (one side
    // each), see ::pack_coefficients.
    num_entities = form.domain(integral_type, idx, 0).size();
    if (integral_type != IntegralType::cell)
      num_entities /= 2;
  }

  return {num_entities * cstride, cstride};
}

/// @brief Pack the coefficients of a Form for some of the entities of an
/// integral.
///
/// @note Collective, including on ranks where `active` is empty, as cell
/// permutation data may be created.
///
/// @param[in] form Form to pack the coefficients for.
/// @param[in] integral_type Integral type.
/// @param[in] idx Integral index (see Form::domain).
/// @param[in] active Positions in Form::domain of the entities to pack.
/// @param[in,out] c Coefficient data for all entities of the integral,
/// with the layout described in fem::pack_coefficients. Only the rows of
/// the `active` entities are modified.
/// @param[in] cstride Number of coefficient data entries per entity.
template <dolfinx::scalar T, std::floating_point U>
void pack_coefficients(const Form<T, U>& form, IntegralType integral_type,
                       int idx, const IndexList auto& active, std::span<T> c,
                       int cstride)
{
  const std::vector<std::shared_ptr<const Function<T, U>>>& coefficients
      = form.coefficients();
  if (coefficients.empty())
    return;

  const std::vector<int> offsets = form.coefficient_offsets();
  switch (integral_type)
  {
  case IntegralType::cell:
  {
    // `form.mesh()` is fixed for the whole call, so its dimension
    // is fetched once rather than once per active coefficient.
    const int form_tdim = form.mesh()->topology()->dim();

    // Iterate over coefficients that are active in cell integrals
    for (int coeff : form.active_coeffs(IntegralType::cell, idx))
    {
      // Get coefficient mesh
      auto mesh = coefficients[coeff]->function_space()->mesh();
      assert(mesh);

      // A cell-integral coefficient must be defined over cells (or
      // a mesh view of them), not lower-codimension entities such
      // as facets -- that combination doesn't make sense and is a
      // logic error, so fail loudly rather than pack it anyway.
      if (int codim = form_tdim - mesh->topology()->dim(); codim > 0)
      {
        throw std::invalid_argument("Should not be packing coefficients with "
                                    "codim>0 in a cell integral");
      }

      std::span<const std::int32_t> cells_b
          = form.domain_coeff(IntegralType::cell, idx, coeff);
      md::mdspan cells(cells_b.data(), cells_b.size());
      std::span<const std::uint32_t> cell_info
          = impl::get_cell_orientation_info(*coefficients[coeff]);
      impl::pack_coefficient_entity(c, cstride, *coefficients[coeff], cell_info,
                                    cells, active, offsets[coeff]);
    }
    break;
  }
  case IntegralType::interior_facet:
  {
    // Iterate over coefficients that are active in interior
    // facet integrals
    for (int coeff : form.active_coeffs(IntegralType::interior_facet, idx))
    {
      auto mesh = coefficients[coeff]->function_space()->mesh();
      std::span<const std::int32_t> facets_b
          = form.domain_coeff(IntegralType::interior_facet, idx, coeff);
      md::mdspan<const std::int32_t,
                 md::extents<std::size_t, md::dynamic_extent, 4>>
          facets(facets_b.data(), facets_b.size() / 4, 4);

      std::span<const std::uint32_t> cell_info
          = impl::get_cell_orientation_info(*coefficients[coeff]);

      // Data for the '+' and '-' sides of coefficient `coeff` are
      // interleaved per-coefficient (not stored as two contiguous
      // blocks), i.e. layout is [coeff0 '+', coeff0 '-', coeff1
      // '+', coeff1 '-', ...]. `2 * offsets[coeff]` is therefore
      // the start of coefficient `coeff`'s '+' data, immediately
      // followed by its '-' data at `offsets[coeff] +
      // offsets[coeff + 1]`.

      // Pack coefficient ['+']
      auto cells0 = md::submdspan(facets, md::full_extent, 0);
      impl::pack_coefficient_entity(c, 2 * cstride, *coefficients[coeff],
                                    cell_info, cells0, active,
                                    2 * offsets[coeff]);

      // Pack coefficient ['-']
      auto cells1 = md::submdspan(facets, md::full_extent, 2);
      impl::pack_coefficient_entity(c, 2 * cstride, *coefficients[coeff],
                                    cell_info, cells1, active,
                                    offsets[coeff] + offsets[coeff + 1]);
    }
    break;
  }
  case IntegralType::exterior_facet:
  case IntegralType::vertex:
  case IntegralType::ridge:
  {
    // Iterate over coefficients that are active in exterior_facet,
    // vertex, and ridge integrals (all use the same (cell,
    // local_entity_index) entity layout)
    for (int coeff : form.active_coeffs(integral_type, idx))
    {
      // Get coefficient mesh
      auto mesh = coefficients[coeff]->function_space()->mesh();
      assert(mesh);

      std::span<const std::int32_t> entities_b
          = form.domain_coeff(integral_type, idx, coeff);
      md::mdspan<const std::int32_t,
                 md::extents<std::size_t, md::dynamic_extent, 2>>
          entities(entities_b.data(), entities_b.size() / 2, 2);
      std::span<const std::uint32_t> cell_info
          = impl::get_cell_orientation_info(*coefficients[coeff]);
      impl::pack_coefficient_entity(c, cstride, *coefficients[coeff], cell_info,
                                    md::submdspan(entities, md::full_extent, 0),
                                    active, offsets[coeff]);
    }
    break;
  }
  default:
    throw std::invalid_argument(
        "Could not pack coefficient. Integral type not supported.");
  }
}
} // namespace impl

/// @brief Allocate storage for coefficients of a pair `(integral_type,
/// idx)` from a Form.
/// @param[in] form The Form
/// @param[in] integral_type Type of integral
/// @param[in] idx Integral index in the flattened list of integral
/// kernels (see Form::domain).
/// @return A storage container and the column stride
template <dolfinx::scalar T, std::floating_point U>
std::pair<std::vector<T>, int>
allocate_coefficient_storage(const Form<T, U>& form, IntegralType integral_type,
                             int idx)
{
  auto [size, cstride]
      = impl::coefficient_storage_size(form, integral_type, idx);
  return {std::vector<T>(size), cstride};
}

/// @brief Allocate memory for packed coefficients of a Form.
/// @param[in] form The Form
/// @return Map from a form `(integral_type, idx)` pair to a `(coeffs,
/// cstride)` pair, where `idx` is the integral index in the
/// flattened list of integral kernels (see Form::domain).
template <dolfinx::scalar T, std::floating_point U>
std::map<std::pair<IntegralType, int>, std::pair<std::vector<T>, int>>
allocate_coefficient_storage(const Form<T, U>& form)
{
  std::map<std::pair<IntegralType, int>, std::pair<std::vector<T>, int>> coeffs;
  for (fem::IntegralType type : form.integral_types())
  {
    // `num_integrals` scans all of `form`'s integrals, so it is
    // evaluated once per `type` here rather than as the loop
    // condition (which would re-scan on every iteration).
    const int n = form.num_integrals(type, 0);
    for (int idx = 0; idx < n; ++idx)
    {
      coeffs.emplace_hint(coeffs.end(), std::pair{type, idx},
                          allocate_coefficient_storage(form, type, idx));
    }
  }

  return coeffs;
}

/// @brief Pack coefficients of a Form.
///
/// @param[in] form Form to pack the coefficients for.
/// @param[in,out] coeffs Map from a `(integral_type, idx)` pair, where
/// `idx` is the integral index in the flattened list of integral
/// kernels (see Form::domain), to a `(coeffs, cstride)` pair, as
/// returned by ::allocate_coefficient_storage.
/// - `coeffs` is an array of shape `(num_int_entities, cstride)` into
/// which coefficient data will be packed.
/// - `num_int_entities` is the number of entities over which
/// coefficient data is packed.
/// - `cstride` is the number of coefficient data entries per entity.
/// - `coeffs` is flattened using  row-major layout.
///
/// @note The `(num_int_entities, cstride)` shape above holds as stated
/// for `IntegralType::cell`, `exterior_facet`, `vertex`, and `ridge`
/// integrals. For `IntegralType::interior_facet`, each facet's row
/// holds `2 * cstride` values -- one side's worth of data per
/// coefficient immediately followed by the other's -- and
/// `num_int_entities` is twice the number of facets; see the packing
/// code below for the exact per-facet layout.
template <dolfinx::scalar T, std::floating_point U>
void pack_coefficients(const Form<T, U>& form,
                       std::map<std::pair<IntegralType, int>,
                                std::pair<std::vector<T>, int>>& coeffs)
{
  if (form.coefficients().empty())
    return;

  for (auto& [integral_key, coeff_data] : coeffs)
  {
    auto [integral_type, idx] = integral_key;
    auto& [c, cstride] = coeff_data;
    const std::int32_t num_entities = form.domain(integral_type, idx, 0).size()
                                      / entity_width(integral_type);
    impl::pack_coefficients(form, integral_type, idx,
                            std::views::iota(std::int32_t(0), num_entities),
                            std::span(c), cstride);
  }
}

/// @brief Pack coefficient data over a list of cells, facets, ridges or
/// peaks.
///
/// Typically used to prepare coefficient data for an ::Expression.
/// @tparam T Data type of coefficients
/// @tparam U Floating point type of mesh geometry
/// @param coeffs Coefficients to pack
/// @param topology Topology that the entities belong to
/// @param entities Entities to pack over: either a rank-1 list of cell
/// indices, or a rank-2 list of (cell, local_entity_index) pairs.
/// @param dim Topological dimension of `entities`.
/// @param entity_maps Bidirectional maps between the entities of a
/// parent mesh and a submesh in case of coefficients being defined on
/// both.
/// @param offsets Insertion offset for each of the `coeffs` when packed
/// into `c`.
/// @param[in,out] c Packed coefficients.
/// @throws std::invalid_argument if `entities` cannot be mapped to the
/// cells of a coefficient's mesh (see mesh::check_entity_cell_mapping).
template <dolfinx::scalar T, std::floating_point U>
void pack_coefficients(
    const std::vector<std::reference_wrapper<const Function<T, U>>>& coeffs,
    const mesh::Topology& topology, fem::MDSpan2 auto entities, int dim,
    const std::vector<std::reference_wrapper<const dolfinx::mesh::EntityMap>>&
        entity_maps,
    std::span<const int> offsets, std::span<T> c)
{

  assert(!offsets.empty());
  const int cstride = offsets.back();

  if (c.size() < entities.extent(0) * offsets.back())
    throw std::invalid_argument("Coefficient packing span is too small.");

  // Check that the entities can be mapped to the cells of each
  // coefficient's mesh before packing
  std::vector<std::optional<std::reference_wrapper<const mesh::EntityMap>>>
      emaps(coeffs.size());
  for (std::size_t coeff = 0; coeff < coeffs.size(); ++coeff)
  {
    const mesh::Topology& topology_c
        = *coeffs[coeff].get().function_space()->mesh()->topology();
    if (&topology_c != &topology)
    {
      mesh::check_entity_cell_mapping(topology_c, topology, dim);
      emaps[coeff]
          = std::cref(mesh::find_entity_map(entity_maps, topology, topology_c));
    }
  }

  // Cells of `topology`, shared by all coefficients on it
  std::vector<std::int32_t> cells;
  if (std::ranges::any_of(
          emaps,
          [](const std::optional<std::reference_wrapper<const mesh::EntityMap>>&
                 emap) { return !emap; }))
  {
    cells = mesh::extract_cells_from_entities(topology, topology, entities,
                                              std::nullopt);
  }

  for (std::size_t coeff = 0; coeff < coeffs.size(); ++coeff)
  {
    std::vector<std::int32_t> cells_c;
    if (emaps[coeff])
    {
      cells_c = mesh::extract_cells_from_entities(
          *coeffs[coeff].get().function_space()->mesh()->topology(), topology,
          entities, emaps[coeff]);
    }
    std::span<const std::int32_t> coeff_cells = emaps[coeff] ? cells_c : cells;

    std::span<const std::uint32_t> cell_info
        = impl::get_cell_orientation_info(coeffs[coeff].get());
    impl::pack_coefficient_entity(
        std::span(c), cstride, coeffs[coeff].get(), cell_info,
        md::mdspan(coeff_cells.data(), coeff_cells.size()),
        std::views::iota(std::int32_t(0), std::int32_t(coeff_cells.size())),
        offsets[coeff]);
  }
}

/// @brief Pack constants of an Expression or Form into a single array
/// ready for assembly.
/// @tparam T Scalar type of the constants.
/// @param c Constants to pack.
/// @return Packed constants, as the concatenation of each constant's
/// values in order.
template <typename T>
std::vector<T> pack_constants(
    const std::vector<std::reference_wrapper<const fem::Constant<T>>>& c)
{
  // Calculate size of array needed to store packed constants
  std::int32_t size = std::accumulate(
      c.cbegin(), c.cend(), 0, [](std::int32_t sum, auto& constant)
      { return sum + constant.get().value.size(); });

  // Pack constants
  std::vector<T> constant_values(size);
  std::int32_t offset = 0;
  for (auto& constant : c)
  {
    std::ranges::copy(constant.get().value,
                      std::next(constant_values.begin(), offset));
    offset += constant.get().value.size();
  }

  return constant_values;
}

/// @brief Pack constants of an Expression or Form into a single array
/// ready for assembly.
/// @param u The Expression or Form to pack constant data for.
/// @return Packed constants
template <typename U>
  requires std::convertible_to<
               U, fem::Expression<typename std::decay_t<U>::scalar_type,
                                  typename std::decay_t<U>::geometry_type>>
           or std::convertible_to<
               U, fem::Form<typename std::decay_t<U>::scalar_type,
                            typename std::decay_t<U>::geometry_type>>
std::vector<typename U::scalar_type> pack_constants(const U& u)
{
  using T = typename std::decay_t<U>::scalar_type;
  std::vector<std::reference_wrapper<const Constant<T>>> c;
  c.reserve(u.constants().size());
  std::ranges::transform(u.constants(), std::back_inserter(c),
                         [](auto& c) -> const Constant<T>& { return *c; });
  return fem::pack_constants(c);
}

} // namespace dolfinx::fem
