// Copyright (C) 2026 Garth N. Wells
//
// This file is part of DOLFINx (https://www.fenicsproject.org)
//
// SPDX-License-Identifier:    LGPL-3.0-or-later

#include "assemble_vector_impl.h"
#include "Form.h"
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <dolfinx/common/dispatch.h>
#include <span>
#include <type_traits>
#include <vector>

using namespace dolfinx;

//-----------------------------------------------------------------------------
std::vector<std::int32_t> fem::impl::constrained_entities(
    IntegralType type, std::span<const std::int32_t> entities1,
    mdspan2_t dofmap1, int bs1, std::span<const std::int8_t> bc1)
{
  const int width = entity_width(type);
  const bool two_cells = type == IntegralType::interior_facet;
  const std::int32_t num_entities = entities1.size() / width;
  std::vector<std::int32_t> active;
  auto find = [&active, &entities1, &dofmap1, &bc1, num_entities, width,
               two_cells](auto bs, auto num_dofs)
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
      const std::int32_t* cells = entities1.data() + std::size_t(i) * width;
      if ((cells[0] >= 0 and has_bc(cells[0]))
          or (two_cells and cells[2] >= 0 and has_bc(cells[2])))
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
//-----------------------------------------------------------------------------
