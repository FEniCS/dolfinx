// Copyright (C) 2018-2026 Garth N. Wells and Paul T. Kühner
//
// This file is part of DOLFINx (https://www.fenicsproject.org)
//
// SPDX-License-Identifier:    LGPL-3.0-or-later

#pragma once

#include "Constant.h"
#include "DirichletBC.h"
#include "DofMap.h"
#include "Form.h"
#include "assemble_matrix_impl.h"
#include "traits.h"
#include <algorithm>
#include <array>
#include <basix/mdspan.h>
#include <concepts>
#include <cstdint>
#include <dolfinx/common/IndexMap.h>
#include <dolfinx/common/dispatch.h>
#include <dolfinx/mesh/Geometry.h>
#include <dolfinx/mesh/Mesh.h>
#include <dolfinx/mesh/Topology.h>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace dolfinx::fem
{
template <dolfinx::scalar T, std::floating_point U>
class DirichletBC;
}

namespace dolfinx::fem::impl
{
/// @cond
using mdspan2_t = md::mdspan<const std::int32_t, md::dextents<std::size_t, 2>>;
/// @endcond

/// @brief Execute kernel over cells and accumulate result in vector.
///
/// @note This function must not perform any dynamic (heap) memory
/// allocation. It may be called over only a small number of cells, so
/// a per-call allocation would not be amortized. Buffers must be
/// sized by the caller and passed in via `be_b`/`cdofs_b`.
///
/// @tparam V Vector container type (i.e. the type of `b`).
/// @tparam XD Geometry dofmap type.
/// @tparam U Geometry (coordinate) scalar type.
/// @tparam T Scalar type.
/// @param[in,out] b Array to accumulate into.
/// @param[in] geometry Mesh geometry dofmap and coordinates.
/// @param[in] cells Cell indices to execute the kernel over. These are
/// the indices into the geometry dofmap.
/// @param[in] arg0 Test function (row) data: dofmap, block size, cell
/// indices, dof transformation and cell permutation information.
/// @param[in] kernel Kernel function to execute over each cell.
/// @param[in] constants Constant coefficient data in the kernel.
/// @param[in] coeffs Coefficient data in the kernel. It has shape
/// `(cells.size(), num_cell_coeffs)`. `coeffs(i, j)` is the `j`th
/// coefficient for cell `i`.
/// @param[in] be_b Buffer for local element vector. Size must be
/// exactly `bs * arg0.dofmap.map.extent(1)`.
/// @param[in] cdofs_b Buffer for local element geometry. Size must be
/// exactly `3 * geometry.dofmap.extent(1)`.
template <typename V, MDSpan2Int32 XD, std::floating_point U,
          dolfinx::scalar T = typename std::remove_cvref_t<V>::value_type>
  requires AssemblyVector<V, T>
void assemble_cells_vector(
    V&& b, GeometryPack<XD, U> geometry, const IndexList auto& cells,
    const FormArgumentCells<T> auto& arg0, const FEkernel<T, U> auto& kernel,
    std::span<const T> constants,
    md::mdspan<const T, md::dextents<std::size_t, 2>> coeffs,
    ScratchBuffer<T> auto be_b, ScratchBuffer<U> auto cdofs_b)
{
  if (std::ranges::empty(cells))
    return;

  // By value: the sizes below fold only if not read through a
  // reference (see fem::DofMapPack). mdspan and span are two-word
  // copies.
  const auto dmap = arg0.dofmap.map;
  const auto bs = arg0.dofmap.bs;
  // By reference: a generated range (e.g. iota) does not convert to a
  // span, and a caller's std::vector must not be copied.
  const auto& cells0 = arg0.dofmap.entities;
  const auto& P0 = arg0.transform;
  std::span<const std::uint32_t> cell_info0 = arg0.cell_info;

  const auto ndofs_x = geometry.dofmap.extent(1);
  const auto ndofs = dmap.extent(1);
  assert(be_b.size() == static_cast<std::size_t>(bs) * ndofs);
  assert(cdofs_b.size() == 3 * static_cast<std::size_t>(ndofs_x));

  const std::int32_t* dmap_ptr = dmap.data_handle();
  const T* coeffs_data = coeffs.data_handle();
  const auto cstride = coeffs.extent(1);

  // P0 does not change across cells in this call, so whether it is a
  // set (non-null) transform is loop-invariant.
  const bool p0_set = is_transform_set(P0);

  const std::size_t num_cells = std::ranges::size(cells);
  assert(std::ranges::size(cells0) == num_cells);

  // The integration-domain and argument cell lists are usually the same
  // span, making the second lookup redundant. Loop-invariant, so the
  // branch predicts perfectly. Both concepts require a sized range.
  bool same_cells = false;
  if constexpr (std::ranges::contiguous_range<decltype(cells)>
                and std::ranges::contiguous_range<decltype(cells0)>)
  {
    same_cells = std::ranges::data(cells0) == std::ranges::data(cells)
                 and std::ranges::size(cells0) == num_cells;
  }

  // Zero once, then during the scatter: a per-cell fill of run-time
  // length is a memset call, costly next to a low-order kernel.
  std::ranges::fill(be_b, T(0));

  // Iterate over active cells
  for (std::size_t index = 0; index < num_cells; ++index)
  {
    // Integration domain cell and test function cell
    const std::int32_t c = cells[index];
    const std::int32_t c0 = same_cells ? c : cells0[index];

    gather_cell_coordinates(geometry, c, cdofs_b.data());

    // Tabulate vector for cell
    kernel(be_b.data(), coeffs_data + index * cstride, constants.data(),
           cdofs_b.data(), nullptr, nullptr, nullptr);
    if (p0_set)
      P0(std::span<T>(be_b), cell_info0, c0, 1);

    // Scatter cell vector to 'global' vector array, and zero it
    const std::int32_t* dofs
        = dmap_ptr + static_cast<std::ptrdiff_t>(c0) * ndofs;
    for (std::size_t i = 0; i < ndofs; ++i)
    {
      const std::int32_t dof = bs * dofs[i];
      for (int k = 0; k < bs; ++k)
      {
        b[dof + k] += be_b[bs * i + k];
        be_b[bs * i + k] = T(0);
      }
    }
  }
}

/// @brief Execute kernel over entities of codimension ≥ 1 and accumulate result
/// in a matrix.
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
/// allocation. It may be called over only a small number of
/// entities, so a per-call allocation would not be amortized. Buffers
/// must be sized by the caller and passed in via `be_b`/`cdofs_b`.
///
/// @tparam V Vector container type (i.e. the type of `b`).
/// @tparam XD Geometry dofmap type.
/// @tparam U Geometry (coordinate) scalar type.
/// @tparam T Scalar type.
/// @param[in,out] b The vector to accumulate into.
/// @param[in] geometry Mesh geometry dofmap and coordinates.
/// @param[in] entities Entities (in the integration domain mesh) to execute
/// the kernel over.
/// @param[in] arg0 Test function (row) data: dofmap, block size, entity
/// indices, dof transformation and cell permutation information.
/// @param[in] kernel Kernel function to execute over each cell.
/// @param[in] constants The constant data.
/// @param[in] coeffs The coefficient data array of shape
/// `(cells.size(), coeffs_per_cell)`.
/// @param[in] perms Entity permutation integer. Empty if entity
/// permutations are not required.
/// @param[in] be_b Buffer for local element vector. Size must be
/// exactly `bs * arg0.dofmap.map.extent(1)`.
/// @param[in] cdofs_b Buffer for local element geometry. Size must be
/// exactly `3 * geometry.dofmap.extent(1)`.
template <typename V, MDSpan2Int32 XD, std::floating_point U,
          dolfinx::scalar T = typename std::remove_cvref_t<V>::value_type>
  requires AssemblyVector<V, T>
void assemble_entities_vector(
    V&& b, GeometryPack<XD, U> geometry,
    md::mdspan<const std::int32_t,
               md::extents<std::size_t, md::dynamic_extent, 2>>
        entities,
    const FormArgumentEntities<T> auto& arg0, const FEkernel<T, U> auto& kernel,
    std::span<const T> constants,
    md::mdspan<const T, md::dextents<std::size_t, 2>> coeffs,
    md::mdspan<const std::uint8_t, md::dextents<std::size_t, 2>> perms,
    ScratchBuffer<T> auto be_b, ScratchBuffer<U> auto cdofs_b)
{
  if (entities.empty())
    return;

  // By value: the sizes below fold only if not read through a
  // reference (see fem::DofMapPack). mdspan and span are two-word
  // copies.
  const auto dmap = arg0.dofmap.map;
  const auto bs = arg0.dofmap.bs;
  const auto entities0 = arg0.dofmap.entities;
  const auto& P0 = arg0.transform;
  std::span<const std::uint32_t> cell_info0 = arg0.cell_info;

  const auto num_dofs = dmap.extent(1);
  const auto num_x_dofs_cell = geometry.dofmap.extent(1);
  assert(cdofs_b.size() == 3 * static_cast<std::size_t>(num_x_dofs_cell));
  assert(be_b.size() == static_cast<std::size_t>(bs) * num_dofs);
  assert(entities0.size() == entities.size());

  const std::int32_t* dmap_ptr = dmap.data_handle();

  const bool p0_set = is_transform_set(P0);

  const T* coeffs_data = coeffs.data_handle();
  const std::size_t cstride = coeffs.extent(1);

  // Zeroed here and then as it is scattered (see
  // assemble_cells_vector)
  std::ranges::fill(be_b, T(0));

  for (std::size_t f = 0; f < entities.extent(0); ++f)
  {
    // Cell in the integration domain, local facet index relative to the
    // integration domain cell, and cell in the test function mesh
    std::int32_t cell = entities(f, 0);
    std::int32_t local_entity = entities(f, 1);
    std::int32_t cell0 = entities0(f, 0);

    gather_cell_coordinates(geometry, cell, cdofs_b.data());

    // Permutations
    std::uint8_t perm = perms.empty() ? 0 : perms(cell, local_entity);

    // Tabulate element vector
    kernel(be_b.data(), coeffs_data + f * cstride, constants.data(),
           cdofs_b.data(), &local_entity, &perm, nullptr);
    if (p0_set)
      P0(std::span<T>(be_b), cell_info0, cell0, 1);

    // Add to global vector, and zero the element vector
    const std::int32_t* dofs
        = dmap_ptr + static_cast<std::ptrdiff_t>(cell0) * num_dofs;
    for (std::size_t i = 0; i < num_dofs; ++i)
    {
      const std::int32_t dof = bs * dofs[i];
      for (int k = 0; k < bs; ++k)
      {
        b[dof + k] += be_b[bs * i + k];
        be_b[bs * i + k] = T(0);
      }
    }
  }
}

/// @brief Assemble linear form interior facet integrals into an vector.
///
/// @note This function must not perform any dynamic (heap) memory
/// allocation. It may be called over only a small number of facets,
/// so a per-call allocation would not be amortized. Buffers must be
/// sized by the caller and passed in via `be_b`/`cdofs_b`.
///
/// @tparam V Vector container type (i.e. the type of `b`).
/// @tparam XD Geometry dofmap type.
/// @tparam U Geometry (coordinate) scalar type.
/// @tparam T Scalar type.
/// @param[in,out] b The vector to accumulate into.
/// @param[in] geometry Mesh geometry dofmap and coordinates.
/// @param[in] facets Facets (in the integration domain mesh) to execute
/// the kernel over.
/// @param[in] arg0 Test function (row) data: dofmap, block size, facet
/// indices, dof transformation and cell permutation information. Cells
/// that don't exist in the test function domain should be marked with
/// -1 in the facet indices list.
/// @param[in] kernel Kernel function to execute over each cell.
/// @param[in] constants Constant data.
/// @param[in] coeffs Coefficient data array of shape
/// `(facets.extent(0), 2, cstride)`.
/// @param[in] perms Facet permutation integer. Empty if facet
/// permutations are not required.
/// @param[in] be_b Buffer for local element vector. Size must be
/// exactly `2 * bs * arg0.dofmap.map.extent(1)`.
/// @param[in] cdofs_b Buffer for local element geometry. Size must be
/// exactly `2 * 3 * geometry.dofmap.extent(1)`.
template <typename V, MDSpan2Int32 XD, std::floating_point U,
          dolfinx::scalar T = typename std::remove_cvref_t<V>::value_type>
  requires AssemblyVector<V, T>
void assemble_interior_facets_vector(
    V&& b, GeometryPack<XD, U> geometry,
    md::mdspan<const std::int32_t,
               md::extents<std::size_t, md::dynamic_extent, 2, 2>>
        facets,
    const FormArgumentFacets<T> auto& arg0, const FEkernel<T, U> auto& kernel,
    std::span<const T> constants,
    md::mdspan<const T, md::extents<std::size_t, md::dynamic_extent, 2,
                                    md::dynamic_extent>>
        coeffs,
    md::mdspan<const std::uint8_t, md::dextents<std::size_t, 2>> perms,
    ScratchBuffer<T> auto be_b, ScratchBuffer<U> auto cdofs_b)
{
  if (facets.empty())
    return;

  // By value: the sizes below fold only if not read through a
  // reference (see fem::DofMapPack). mdspan and span are two-word
  // copies.
  const auto dmap = arg0.dofmap.map;
  const auto bs = arg0.dofmap.bs;
  const auto facets0 = arg0.dofmap.entities;
  const auto& P0 = arg0.transform;
  std::span<const std::uint32_t> cell_info0 = arg0.cell_info;

  const auto num_x_dofs_cell = geometry.dofmap.extent(1);
  const auto dmap_size = dmap.extent(1);
  assert(cdofs_b.size() == 2 * static_cast<std::size_t>(num_x_dofs_cell) * 3);
  assert(be_b.size() == static_cast<std::size_t>(bs) * 2 * dmap_size);
  assert(facets0.size() == facets.size());
  U* cdofs0 = cdofs_b.data();
  U* cdofs1 = cdofs_b.data() + num_x_dofs_cell * 3;

  const T* coeffs_data = coeffs.data_handle();
  const auto cstride = 2 * coeffs.extent(2);

  const bool p0_set = is_transform_set(P0);

  for (std::size_t f = 0; f < facets.extent(0); ++f)
  {
    // Cells in integration domain and test function domain meshes
    std::array<std::int32_t, 2> cells{facets(f, 0, 0), facets(f, 1, 0)};
    std::array<std::int32_t, 2> cells0{facets0(f, 0, 0), facets0(f, 1, 0)};

    // Local facet indices
    std::array<std::int32_t, 2> local_facet{facets(f, 0, 1), facets(f, 1, 1)};

    gather_cell_coordinates(geometry, cells[0], cdofs0);
    gather_cell_coordinates(geometry, cells[1], cdofs1);

    // Get dofmaps for cells. When integrating over interfaces between
    // two domains, the test function might only be defined on one side,
    // so we check which cells exist in the test function domain.
    std::span dmap0 = cells0[0] >= 0 ? std::span(&dmap(cells0[0], 0), dmap_size)
                                     : std::span<const std::int32_t>();
    std::span dmap1 = cells0[1] >= 0 ? std::span(&dmap(cells0[1], 0), dmap_size)
                                     : std::span<const std::int32_t>();

    // Tabulate element vector. Zeroed per facet, not during the scatter
    // (see assemble_cells_vector): a side absent from the test function
    // domain is not scattered.
    std::ranges::fill(be_b, T(0));
    std::array perm = perms.empty()
                          ? std::array<std::uint8_t, 2>{0, 0}
                          : std::array{perms(cells[0], local_facet[0]),
                                       perms(cells[1], local_facet[1])};
    kernel(be_b.data(), coeffs_data + f * cstride, constants.data(),
           cdofs_b.data(), local_facet.data(), perm.data(), nullptr);

    if (p0_set and cells0[0] >= 0)
      P0(std::span<T>(be_b), cell_info0, cells0[0], 1);
    if (p0_set and cells0[1] >= 0)
    {
      std::span sub_be(be_b.data() + bs * dmap_size, bs * dmap_size);
      P0(sub_be, cell_info0, cells0[1], 1);
    }

    // Add element vector to global vector
    for (std::size_t i = 0; i < dmap0.size(); ++i)
    {
      std::int32_t dof = bs * dmap0[i];
      std::int32_t offset = bs * i;
      for (int k = 0; k < bs; ++k)
        b[dof + k] += be_b[offset + k];
    }
    for (std::size_t i = 0; i < dmap1.size(); ++i)
    {
      std::int32_t dof = bs * dmap1[i];
      std::int32_t offset = bs * (i + dmap_size);
      for (int k = 0; k < bs; ++k)
        b[dof + k] += be_b[offset + k];
    }
  }
}

/// @brief Find the entities of an integral that have a constrained trial
/// function (column) dof, i.e. those that can contribute to lifting.
///
/// @param[in] type Integral type.
/// @param[in] entities1 Integration entities in the trial function mesh
/// (see Form::domain_arg).
/// @param[in] dofmap1 Trial function dofmap.
/// @param[in] bs1 Block size of `dofmap1`.
/// @param[in] bc1 Markers for constrained trial function dofs
/// (unrolled).
/// @return Positions in the list of entities, in ascending order.
inline std::vector<std::int32_t>
constrained_entities(IntegralType type, std::span<const std::int32_t> entities1,
                     mdspan2_t dofmap1, int bs1,
                     std::span<const std::int8_t> bc1)
{
  // A cell is stored as its index, and any other entity as a (cell,
  // local index) pair for each attached cell
  const bool two_sided = type == IntegralType::interior_facet;
  const std::size_t width = type == IntegralType::cell ? 1 : two_sided ? 4 : 2;
  const std::int32_t num_entities = entities1.size() / width;

  std::vector<std::int32_t> active;
  auto find = [&active, &entities1, &dofmap1, &bc1, num_entities, two_sided,
               width](auto bs, auto num_dofs)
  {
    auto has_bc = [&dofmap1, &bc1, bs, num_dofs](std::int32_t cell)
    {
      // Few cells are constrained, so test every dof rather than branch
      // on each to exit early. A loop with a compile-time length goes
      // innermost, to be unrolled.
      const std::int32_t* dofs = dofmap1.data_handle() + cell * num_dofs;
      std::int8_t marked = 0;
      if constexpr (std::integral<decltype(num_dofs)>)
      {
        for (std::size_t i = 0; i < num_dofs; ++i)
          for (int k = 0; k < bs; ++k)
            marked |= bc1[bs * dofs[i] + k];
      }
      else
      {
        for (int k = 0; k < bs; ++k)
          for (std::size_t i = 0; i < num_dofs; ++i)
            marked |= bc1[bs * dofs[i] + k];
      }
      return marked != 0;
    };

    for (std::int32_t i = 0; i < num_entities; ++i)
    {
      // A negative index marks a cell that is not in the trial function
      // mesh
      const std::int32_t* cells = entities1.data() + i * width;
      if ((cells[0] >= 0 and has_bc(cells[0]))
          or (two_sided and cells[2] >= 0 and has_bc(cells[2])))
      {
        active.push_back(i);
      }
    }
  };

  // This loop is over all entities, and is a large part of the cost of
  // lifting. It is short for each cell, so fix the number of block dofs
  // per cell at compile time for common elements to unroll it.
  common::impl::dispatch_bs(
      bs1,
      [&find, num_dofs = dofmap1.extent(1)](auto bs)
      {
        switch (num_dofs)
        {
        case 3:
          return find(bs, std::integral_constant<std::size_t, 3>{});
        case 4:
          return find(bs, std::integral_constant<std::size_t, 4>{});
        case 6:
          return find(bs, std::integral_constant<std::size_t, 6>{});
        case 8:
          return find(bs, std::integral_constant<std::size_t, 8>{});
        case 10:
          return find(bs, std::integral_constant<std::size_t, 10>{});
        default:
          return find(bs, num_dofs);
        }
      });

  return active;
}

/// Modify RHS vector to account for boundary condition such that:
///
/// b <- b - alpha * A.(x_bc - x0)
///
/// @param[in,out] b Vector to be modified.
/// @param[in] a Bilinear form that generates A.
/// @param[in] constants Constants that appear in `a`.
/// @param[in] coefficients Coefficients that appear in `a`.
/// @param[in] bc_values1 Boundary condition 'values'.
/// @param[in] bc_markers1 Indices (columns of A, rows of x) to
/// which bcs belong.
/// @param[in] x0 Array used in the lifting, typically a 'current
/// solution' in a Newton method.
/// @param[in] alpha Scaling to apply.
template <dolfinx::scalar T, std::floating_point U, typename V>
  requires AssemblyVector<V, T>
void lift_bc(V&& b, const Form<T, U>& a, std::span<const T> constants,
             const std::map<std::pair<IntegralType, int>,
                            std::pair<std::span<const T>, int>>& coefficients,
             std::span<const T> bc_values1,
             std::span<const std::int8_t> bc_markers1, std::span<const T> x0,
             T alpha)
{
  auto lifting_fn = [alpha, &b, &bc_values1, &bc_markers1,
                     &x0](auto rows, auto bs0, auto cols, auto bs1, auto Ae)
  {
    const std::size_t nc = cols.size() * bs1;
    for (std::size_t i = 0; i < cols.size(); ++i)
    {
      for (int k = 0; k < bs1; ++k)
      {
        const std::int32_t ii = cols[i] * bs1 + k;
        if (bc_markers1[ii])
        {
          const T x_bc = bc_values1[ii];
          const T _x0 = x0.empty() ? 0 : x0[ii];
          const T value = alpha * (x_bc - _x0);
          for (std::size_t j = 0; j < rows.size(); ++j)
          {
            for (int m = 0; m < bs0; ++m)
            {
              const std::int32_t jj = rows[j] * bs0 + m;
              b[jj] -= Ae[(j * bs0 + m) * nc + (i * bs1 + k)] * value;
            }
          }
        }
      }
    }
  };

  // Only entities with a constrained trial function dof contribute
  auto select = [&a, &bc_markers1](IntegralType type, int i, int cell_type_idx,
                                   std::int32_t)
  {
    const DofMap& dofmap1
        = *a.function_spaces().at(1)->dofmaps().at(cell_type_idx);
    return constrained_entities(type, a.domain_arg(type, 1, i, cell_type_idx),
                                dofmap1.map(), dofmap1.bs(), bc_markers1);
  };

  // Use the matrix assembler to work on the vector b. No markers are
  // passed because the constrained columns must not be zeroed.
  std::shared_ptr<const mesh::Mesh<U>> mesh = a.mesh();
  assert(mesh);
  std::span x = mesh->geometry().x();
  md::mdspan<const U, md::extents<std::size_t, md::dynamic_extent, 3>> _x(
      x.data(), x.size() / 3, 3);
  impl::assemble_matrix(lifting_fn, a, _x, constants, coefficients, {}, {},
                        select);
}

/// @brief Assemble linear form into a vector.
///
/// @param[in,out] b Array to be accumulated into. It will not be zeroed
/// before assembly.
/// @param[in] L Linear forms to assemble into b.
/// @param[in] x Mesh coordinates.
/// @param[in] constants Packed constants that appear in `L`.
/// @param[in] coefficients Packed coefficients that appear in `L`.
template <typename V, std::floating_point U,
          dolfinx::scalar T = typename std::remove_cvref_t<V>::value_type>
  requires AssemblyVector<V, T>
void assemble_vector(
    V&& b, const Form<T, U>& L,
    md::mdspan<const U, md::extents<std::size_t, md::dynamic_extent, 3>> x,
    std::span<const T> constants,
    const std::map<std::pair<IntegralType, int>,
                   std::pair<std::span<const T>, int>>& coefficients)
{
  // Integration domain mesh
  std::shared_ptr<const mesh::Mesh<U>> mesh = L.mesh();
  assert(mesh);

  // Test function mesh
  auto mesh0 = L.function_spaces().at(0)->mesh();
  assert(mesh0);

  const int num_cell_types = mesh->topology()->cell_types().size();
  for (int cell_type_idx = 0; cell_type_idx < num_cell_types; ++cell_type_idx)
  {
    // Geometry dofmap and data
    mdspan2_t x_dofmap = mesh->geometry().dofmaps().at(cell_type_idx);
    GeometryPack geometry{x_dofmap, x};

    // Get dofmap data
    assert(L.function_spaces().at(0));
    auto element = L.function_spaces().at(0)->elements(cell_type_idx);
    assert(element);
    std::shared_ptr<const fem::DofMap> dofmap
        = L.function_spaces().at(0)->dofmaps().at(cell_type_idx);
    assert(dofmap);
    auto dofs = dofmap->map();
    const int bs = dofmap->bs();

    // Buffers reused across all integral kernels for this cell type,
    // sized for the worst case (interior facets, which touch two
    // cells). The kernels require an exactly-sized buffer, so the
    // one-cell integrals get the leading half.
    std::vector<T> be_buffer(2 * bs * dofs.extent(1));
    std::vector<U> cdofs_buffer(2 * 3 * x_dofmap.extent(1));
    std::span be_b(be_buffer);
    std::span cdofs_b(cdofs_buffer);
    std::span be_b1 = be_b.first(bs * dofs.extent(1));
    std::span cdofs_b1 = cdofs_b.first(3 * x_dofmap.extent(1));

    const fem::DofTransformKernel<T> auto& P0
        = element->template dof_transformation_fn<T>(doftransform::standard);

    std::span<const std::uint32_t> cell_info0;
    if (element->needs_dof_transformations())
    {
      mesh0->topology_mutable()->create_cell_permutations();
      cell_info0 = std::span(mesh0->topology()->get_cell_permutation_info());
    }

    for (int i = 0; i < L.num_integrals(IntegralType::cell, 0); ++i)
    {
      auto fn = L.kernel(IntegralType::cell, i, cell_type_idx);
      assert(fn);
      std::span cells = L.domain(IntegralType::cell, i, cell_type_idx);
      std::span cells0 = L.domain_arg(IntegralType::cell, 0, i, cell_type_idx);
      auto& [coeffs, cstride] = coefficients.at({IntegralType::cell, i});
      assert(cells.size() * cstride == coeffs.size());
      common::impl::dispatch_bs(
          bs,
          [&b, &geometry, &cells, &dofs, &cells0, &P0, &cell_info0, &fn,
           &constants, &coeffs, cstride, &be_b1, &cdofs_b1](auto bs)
          {
            impl::assemble_cells_vector(
                b, geometry, cells,
                FormArgument{DofMapPack{dofs, bs, cells0}, P0, cell_info0}, fn,
                constants, md::mdspan(coeffs.data(), cells.size(), cstride),
                be_b1, cdofs_b1);
          });
    }

    md::mdspan<const std::uint8_t, md::dextents<std::size_t, 2>> facet_perms;
    if (L.needs_facet_permutations())
    {
      facet_perms = mesh::entity_permutations(
          *mesh->topology_mutable(),
          integral_entity_dim(IntegralType::interior_facet,
                              mesh->topology()->dim()),
          0);
    }

    using mdspanx2_t
        = md::mdspan<const std::int32_t,
                     md::extents<std::size_t, md::dynamic_extent, 2>>;
    using mdspanx22_t
        = md::mdspan<const std::int32_t,
                     md::extents<std::size_t, md::dynamic_extent, 2, 2>>;
    using mdspanx2x_t
        = md::mdspan<const T, md::extents<std::size_t, md::dynamic_extent, 2,
                                          md::dynamic_extent>>;

    for (int i = 0; i < L.num_integrals(IntegralType::interior_facet, 0); ++i)
    {
      auto fn = L.kernel(IntegralType::interior_facet, i, 0);
      assert(fn);
      auto& [coeffs, cstride]
          = coefficients.at({IntegralType::interior_facet, i});
      std::span facets = L.domain(IntegralType::interior_facet, i, 0);
      std::span facets1 = L.domain_arg(IntegralType::interior_facet, 0, i, 0);
      assert((facets.size() / 4) * 2 * cstride == coeffs.size());

      mdspanx22_t facets_mdspan(facets.data(), facets.size() / 4, 2, 2);
      mdspanx22_t facets1_mdspan(facets1.data(), facets1.size() / 4, 2, 2);
      common::impl::dispatch_bs(
          bs,
          [&b, &geometry, &facets_mdspan, &dofs, &facets1_mdspan, &P0,
           &cell_info0, &fn, &constants, &coeffs, &facets, cstride,
           &facet_perms, &be_b, &cdofs_b](auto bs)
          {
            impl::assemble_interior_facets_vector(
                b, geometry, facets_mdspan,
                FormArgument{DofMapPack{dofs, bs, facets1_mdspan}, P0,
                             cell_info0},
                fn, constants,
                mdspanx2x_t(coeffs.data(), facets.size() / 4, 2, cstride),
                facet_perms, be_b, cdofs_b);
          });
    }

    for (auto itg_type : {fem::IntegralType::exterior_facet,
                          fem::IntegralType::vertex, fem::IntegralType::ridge})
    {
      const int num_itg = L.num_integrals(itg_type, 0);
      if (num_itg == 0)
        continue;

      // Each integral type is over entities of a different
      // codimension, so only the permutations this form actually
      // integrates over are computed.
      md::mdspan<const std::uint8_t, md::dextents<std::size_t, 2>> perms;
      if (L.needs_facet_permutations())
      {
        perms = mesh::entity_permutations(
            *mesh->topology_mutable(),
            integral_entity_dim(itg_type, mesh->topology()->dim()), 0);
      }

      for (int i = 0; i < num_itg; ++i)
      {
        auto fn = L.kernel(itg_type, i, 0);
        assert(fn);
        auto& [coeffs, cstride] = coefficients.at({itg_type, i});
        std::span e = L.domain(itg_type, i, 0);
        mdspanx2_t entities(e.data(), e.size() / 2, 2);
        std::span e1 = L.domain_arg(itg_type, 0, i, 0);
        mdspanx2_t entities1(e1.data(), e1.size() / 2, 2);
        assert((entities.size() / 2) * cstride == coeffs.size());
        common::impl::dispatch_bs(
            bs,
            [&b, &geometry, &entities, &dofs, &entities1, &P0, &cell_info0, &fn,
             &constants, &coeffs, cstride, &perms, &be_b1, &cdofs_b1](auto bs)
            {
              impl::assemble_entities_vector(
                  b, geometry, entities,
                  FormArgument{DofMapPack{dofs, bs, entities1}, P0, cell_info0},
                  fn, constants,
                  md::mdspan(coeffs.data(), entities.extent(0), cstride), perms,
                  be_b1, cdofs_b1);
            });
      }
    }
  }
}

/// @brief Assemble linear form into a vector.
/// @param[in,out] b Array to accumulate into. It will not be zeroed
/// before assembly.
/// @param[in] L Linear forms to assemble into b.
/// @param[in] constants Packed constants that appear in `L`.
/// @param[in] coefficients Packed coefficients that appear in `L.`
template <typename V, std::floating_point U,
          dolfinx::scalar T = typename std::remove_cvref_t<V>::value_type>
  requires AssemblyVector<V, T>
void assemble_vector(
    V&& b, const Form<T, U>& L, std::span<const T> constants,
    const std::map<std::pair<IntegralType, int>,
                   std::pair<std::span<const T>, int>>& coefficients)
{
  using mdspanx3_t
      = md::mdspan<const U, md::extents<std::size_t, md::dynamic_extent, 3>>;

  std::shared_ptr<const mesh::Mesh<U>> mesh = L.mesh();
  assert(mesh);
  auto x = mesh->geometry().x();
  impl::assemble_vector(b, L, mdspanx3_t(x.data(), x.size() / 3, 3), constants,
                        coefficients);
}
} // namespace dolfinx::fem::impl
