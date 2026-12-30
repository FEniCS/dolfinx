// Copyright (C) 2019-2025 Garth N. Wells and Paul T. Kühner
//
// This file is part of DOLFINx (https://www.fenicsproject.org)
//
// SPDX-License-Identifier:    LGPL-3.0-or-later

#pragma once

#include "Constant.h"
#include "Form.h"
#include "FunctionSpace.h"
#include "traits.h"
#include <algorithm>
#include <array>
#include <basix/mdspan.h>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <dolfinx/common/IndexMap.h>
#include <dolfinx/mesh/Geometry.h>
#include <dolfinx/mesh/Mesh.h>
#include <dolfinx/mesh/Topology.h>
#include <iterator>
#include <memory>
#include <numeric>
#include <ranges>
#include <span>
#include <vector>

namespace dolfinx::fem::impl
{
/// @brief Assemble functional over cells.
///
/// @note This function must not perform any dynamic (heap) memory
/// allocation. It may be called over only a small number of cells, so
/// a per-call allocation would not be amortized. The buffer must be
/// sized by the caller and passed in via `cdofs_b`.
///
/// @tparam T Scalar type.
/// @tparam XD Geometry dofmap type.
/// @tparam U Geometry (coordinate) scalar type.
/// @param[in] geometry Mesh geometry dofmap and coordinates.
/// @param[in] cells Cell indices to execute the kernel over. These are
/// the indices into the geometry dofmap.
/// @param[in] kernel Kernel function to execute over each cell.
/// @param[in] constants Constant data.
/// @param[in] coeffs Coefficient data array of shape `(cells.size(),
/// cstride)`.
/// @param[in] cdofs_b Buffer for local element geometry. Size must be
/// exactly `3 * geometry.dofmap.extent(1)`.
/// @return Sum of the kernel's contributions over `cells`.
template <dolfinx::scalar T, MDSpan2Int32 XD, std::floating_point U>
T assemble_cells_scalar(
    GeometryPack<XD, U> geometry, const IndexList auto& cells,
    const FEkernel<T, U> auto& kernel, std::span<const T> constants,
    md::mdspan<const T, md::dextents<std::size_t, 2>> coeffs,
    ScratchBuffer<U> auto cdofs_b)
{
  T value(0);
  if (std::ranges::empty(cells))
    return value;

  const auto x_dofmap = geometry.dofmap;
  const auto ndofs_x = x_dofmap.extent(1);
  assert(cdofs_b.size() == 3 * static_cast<std::size_t>(ndofs_x));

  const T* coeffs_data = coeffs.data_handle();
  const auto cstride = coeffs.extent(1);

  // Each kernel call sets its own entry of `v`, and `v` is summed in
  // blocks, so the loop does not wait on each kernel's store.
  const std::size_t n = std::ranges::size(cells);
  std::array<T, 64> v;
  for (std::size_t i0 = 0; i0 < n; i0 += v.size())
  {
    const std::size_t m = std::min(v.size(), n - i0);
    for (std::size_t i = 0; i < m; ++i)
    {
      const std::size_t index = i0 + i;
      gather_cell_coordinates(geometry, cells[index], cdofs_b.data());
      v[i] = 0; // Kernels may add into their value
      kernel(&v[i], coeffs_data + index * cstride, constants.data(),
             cdofs_b.data(), nullptr, nullptr, nullptr);
    }
    value = std::accumulate(v.begin(), std::next(v.begin(), m), value);
  }

  return value;
}

/// @brief Execute kernel over entities of codimension ≥ 1 and accumulate result
/// in a scalar.
///
/// Each entity is represented by (i) a cell that the entity is attached to
/// and (ii) the local index of the entity  with respect to the cell. The
/// kernel is executed for each entity. The kernel can access data
/// (e.g., coefficients, basis functions) associated with the attached cell.
/// However, entities may be attached to more than one cell. This function
/// therefore computes 'one-sided' integrals, i.e. evaluates integrals as seen
/// from cell used to define the entity.
///
/// @note This function must not perform any dynamic (heap) memory
/// allocation. It may be called over only a small number of entities,
/// so a per-call allocation would not be amortized. The buffer must
/// be sized by the caller and passed in via `cdofs_b`.
///
/// @tparam T Scalar type.
/// @tparam XD Geometry dofmap type.
/// @tparam U Geometry (coordinate) scalar type.
/// @param[in] geometry Mesh geometry dofmap and coordinates.
/// @param[in] entities Entities (in the integration domain mesh) to
/// execute the kernel over, as (cell, local entity index) pairs.
/// @param[in] kernel Kernel function to execute over each entity.
/// @param[in] constants Constant data.
/// @param[in] coeffs Coefficient data array of shape
/// `(entities.extent(0), cstride)`.
/// @param[in] perms Entity permutation integer. Empty if entity
/// permutations are not required.
/// @param[in] cdofs_b Buffer for local element geometry. Size must be
/// exactly `3 * geometry.dofmap.extent(1)`.
/// @return Sum of the kernel's contributions over `entities`.
template <dolfinx::scalar T, MDSpan2Int32 XD, std::floating_point U>
T assemble_entities_scalar(
    GeometryPack<XD, U> geometry,
    md::mdspan<const std::int32_t,
               md::extents<std::size_t, md::dynamic_extent, 2>>
        entities,
    const FEkernel<T, U> auto& kernel, std::span<const T> constants,
    md::mdspan<const T, md::dextents<std::size_t, 2>> coeffs,
    md::mdspan<const std::uint8_t, md::dextents<std::size_t, 2>> perms,
    ScratchBuffer<U> auto cdofs_b)
{
  T value(0);
  if (entities.empty())
    return value;

  const auto x_dofmap = geometry.dofmap;
  const auto ndofs_x = x_dofmap.extent(1);
  assert(cdofs_b.size() == 3 * static_cast<std::size_t>(ndofs_x));

  const T* coeffs_data = coeffs.data_handle();
  const auto cstride = coeffs.extent(1);

  // Summed in blocks, as in assemble_cells_scalar
  const std::size_t n = entities.extent(0);
  std::array<T, 64> v;
  for (std::size_t f0 = 0; f0 < n; f0 += v.size())
  {
    const std::size_t m = std::min(v.size(), n - f0);
    for (std::size_t i = 0; i < m; ++i)
    {
      const std::size_t f = f0 + i;
      std::int32_t cell = entities(f, 0);
      std::int32_t local_entity = entities(f, 1);
      gather_cell_coordinates(geometry, cell, cdofs_b.data());
      std::uint8_t perm = perms.empty() ? 0 : perms(cell, local_entity);
      v[i] = 0;
      kernel(&v[i], coeffs_data + f * cstride, constants.data(), cdofs_b.data(),
             &local_entity, &perm, nullptr);
    }
    value = std::accumulate(v.begin(), std::next(v.begin(), m), value);
  }

  return value;
}

/// @brief Assemble functional over interior facets.
///
/// @note This function must not perform any dynamic (heap) memory
/// allocation. It may be called over only a small number of facets,
/// so a per-call allocation would not be amortized. The buffer must
/// be sized by the caller and passed in via `cdofs_b`.
///
/// @tparam T Scalar type.
/// @tparam XD Geometry dofmap type.
/// @tparam U Geometry (coordinate) scalar type.
/// @param[in] geometry Mesh geometry dofmap and coordinates.
/// @param[in] facets Facets (in the integration domain mesh) to execute
/// the kernel over, as a (cell, local facet index) pair for each of the
/// two attached cells.
/// @param[in] kernel Kernel function to execute over each facet.
/// @param[in] constants Constant data.
/// @param[in] coeffs Coefficient data array of shape
/// `(facets.extent(0), 2, cstride)`.
/// @param[in] perms Facet permutation integer. Empty if facet
/// permutations are not required.
/// @param[in] cdofs_b Buffer for local element geometry. Size must be
/// exactly `2 * 3 * geometry.dofmap.extent(1)`.
/// @return Sum of the kernel's contributions over `facets`.
template <dolfinx::scalar T, MDSpan2Int32 XD, std::floating_point U>
T assemble_interior_facets_scalar(
    GeometryPack<XD, U> geometry,
    md::mdspan<const std::int32_t,
               md::extents<std::size_t, md::dynamic_extent, 2, 2>>
        facets,
    const FEkernel<T, U> auto& kernel, std::span<const T> constants,
    md::mdspan<const T, md::extents<std::size_t, md::dynamic_extent, 2,
                                    md::dynamic_extent>>
        coeffs,
    md::mdspan<const std::uint8_t, md::dextents<std::size_t, 2>> perms,
    ScratchBuffer<U> auto cdofs_b)
{
  T value(0);
  if (facets.empty())
    return value;

  // Create data structures used in assembly
  const auto x_dofmap = geometry.dofmap;
  const auto ndofs_x = x_dofmap.extent(1);
  assert(cdofs_b.size() == 2 * 3 * static_cast<std::size_t>(ndofs_x));
  U* cdofs0 = cdofs_b.data();
  U* cdofs1 = cdofs_b.data() + 3 * ndofs_x;

  const T* coeffs_data = coeffs.data_handle();
  const auto cstride = 2 * coeffs.extent(2);

  // Summed in blocks, as in assemble_cells_scalar
  const std::size_t n = facets.extent(0);
  std::array<T, 64> v;
  for (std::size_t f0 = 0; f0 < n; f0 += v.size())
  {
    const std::size_t m = std::min(v.size(), n - f0);
    for (std::size_t i = 0; i < m; ++i)
    {
      const std::size_t f = f0 + i;
      std::array cells = {facets(f, 0, 0), facets(f, 1, 0)};
      std::array local_facet = {facets(f, 0, 1), facets(f, 1, 1)};
      gather_cell_coordinates(geometry, cells[0], cdofs0);
      gather_cell_coordinates(geometry, cells[1], cdofs1);
      std::array perm = perms.empty()
                            ? std::array<std::uint8_t, 2>{0, 0}
                            : std::array{perms(cells[0], local_facet[0]),
                                         perms(cells[1], local_facet[1])};
      v[i] = 0;
      kernel(&v[i], coeffs_data + f * cstride, constants.data(), cdofs_b.data(),
             local_facet.data(), perm.data(), nullptr);
    }
    value = std::accumulate(v.begin(), std::next(v.begin(), m), value);
  }

  return value;
}

/// @brief Assemble functional into a scalar, with the mesh geometry
/// provided.
///
/// @tparam T Scalar type.
/// @tparam U Geometry (coordinate) scalar type.
/// @param[in] M Functional to assemble.
/// @param[in] x_dofmap Dofmap for the mesh geometry.
/// @param[in] x Mesh coordinates.
/// @param[in] constants Packed constants that appear in `M`.
/// @param[in] coefficients Packed coefficients that appear in `M`.
/// @param[in] cell_type_idx Index of the cell type to assemble over.
/// @return Contribution to the functional from this cell type on the
/// local process. The caller accumulates over cell types and across
/// processes.
template <dolfinx::scalar T, std::floating_point U>
T assemble_scalar(
    const fem::Form<T, U>& M, mdspan2_t x_dofmap,
    md::mdspan<const U, md::extents<std::size_t, md::dynamic_extent, 3>> x,
    std::span<const T> constants,
    const std::map<std::pair<IntegralType, int>,
                   std::pair<std::span<const T>, int>>& coefficients,
    std::size_t cell_type_idx)
{
  std::shared_ptr<const mesh::Mesh<U>> mesh = M.mesh();
  assert(mesh);

  // Sized for the worst case (interior facets, which touch two cells).
  // The kernels require an exactly-sized buffer, so the one-cell
  // integrals get the leading half.
  std::vector<U> cdofs_b(2 * 3 * x_dofmap.extent(1));
  std::span cdofs_b1 = std::span(cdofs_b).first(3 * x_dofmap.extent(1));
  GeometryPack geometry{x_dofmap, x};

  T value = 0;
  for (int i = 0; i < M.num_integrals(IntegralType::cell, cell_type_idx); ++i)
  {
    auto fn = M.kernel(IntegralType::cell, i, cell_type_idx);
    assert(fn);
    auto& [coeffs, cstride] = coefficients.at({IntegralType::cell, i});
    std::span<const std::int32_t> cells
        = M.domain(IntegralType::cell, i, cell_type_idx);
    assert(cells.size() * cstride == coeffs.size());
    value += impl::assemble_cells_scalar(
        geometry, cells, fn, constants,
        md::mdspan(coeffs.data(), cells.size(), cstride), cdofs_b1);
  }

  md::mdspan<const std::uint8_t, md::dextents<std::size_t, 2>> facet_perms;
  if (M.needs_facet_permutations())
  {
    facet_perms = mesh::entity_permutations(
        *mesh->topology_mutable(),
        integral_entity_dim(IntegralType::interior_facet,
                            mesh->topology()->dim()),
        cell_type_idx);
  }

  for (int i = 0;
       i < M.num_integrals(IntegralType::interior_facet, cell_type_idx); ++i)
  {
    auto fn = M.kernel(IntegralType::interior_facet, i, cell_type_idx);
    assert(fn);
    auto& [coeffs, cstride]
        = coefficients.at({IntegralType::interior_facet, i});
    std::span facets = M.domain(IntegralType::interior_facet, i, cell_type_idx);

    constexpr std::size_t num_adjacent_cells = 2;
    // Two values per each adj. cell (cell index and local facet index).
    constexpr std::size_t shape1 = 2 * num_adjacent_cells;

    assert((facets.size() / shape1) * 2 * cstride == coeffs.size());
    value += impl::assemble_interior_facets_scalar(
        geometry,
        md::mdspan<const std::int32_t,
                   md::extents<std::size_t, md::dynamic_extent, 2, 2>>(
            facets.data(), facets.size() / shape1, 2, 2),
        fn, constants,
        md::mdspan<const T, md::extents<std::size_t, md::dynamic_extent, 2,
                                        md::dynamic_extent>>(
            coeffs.data(), facets.size() / shape1, 2, cstride),
        facet_perms, std::span(cdofs_b));
  }

  for (auto itg_type : {fem::IntegralType::exterior_facet,
                        fem::IntegralType::vertex, fem::IntegralType::ridge})
  {
    const int num_itg = M.num_integrals(itg_type, cell_type_idx);
    if (num_itg == 0)
      continue;

    // Each integral type is over entities of a different
    // codimension, so only the permutations this form actually
    // integrates over are computed.
    md::mdspan<const std::uint8_t, md::dextents<std::size_t, 2>> perms;
    if (M.needs_facet_permutations())
    {
      perms = mesh::entity_permutations(
          *mesh->topology_mutable(),
          integral_entity_dim(itg_type, mesh->topology()->dim()),
          cell_type_idx);
    }

    for (int i = 0; i < num_itg; ++i)
    {
      auto fn = M.kernel(itg_type, i, cell_type_idx);
      assert(fn);
      auto& [coeffs, cstride] = coefficients.at({itg_type, i});

      std::span entities = M.domain(itg_type, i, cell_type_idx);

      // Two values per each adj. cell (cell index and local entity index).
      assert((entities.size() / 2) * cstride == coeffs.size());
      value += impl::assemble_entities_scalar(
          geometry,
          md::mdspan<const std::int32_t,
                     md::extents<std::size_t, md::dynamic_extent, 2>>(
              entities.data(), entities.size() / 2, 2),
          fn, constants,
          md::mdspan(coeffs.data(), entities.size() / 2, cstride), perms,
          cdofs_b1);
    }
  }

  return value;
}

} // namespace dolfinx::fem::impl
