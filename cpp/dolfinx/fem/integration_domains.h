// Copyright (C) 2013-2026 Johan Hake, Jan Blechta, Garth N. Wells, Paul T.
// Kühner and Jørgen S. Dokken
//
// This file is part of DOLFINx (https://www.fenicsproject.org)
//
// SPDX-License-Identifier:    LGPL-3.0-or-later

#pragma once

#include "Form.h"
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <dolfinx/graph/AdjacencyList.h>
#include <dolfinx/mesh/Topology.h>
#include <iterator>
#include <ranges>
#include <span>
#include <vector>

/// @file integration_domains.h
/// @brief Functions for computing integration domains.

namespace dolfinx::fem
{
namespace impl
{
/// @brief Get the (cell, local entity index) pair of an entity for each
/// of the given cells.
/// @tparam num_cells Number of cells, e.g. 1 for a one-sided integral
/// and 2 for an interior facet integral.
/// @param[in] e Entity index (local to the process).
/// @param[in] cells Cells (local to the process) incident to `e`,
/// exactly `num_cells` of them. For a one-sided integral over an entity
/// with several incident cells, pass the one cell to integrate from.
/// @param[in] c_to_e Cell-to-entity connectivity.
/// @return Flattened (cell, local entity index) pairs, in the order of
/// `cells`. The local entity index is the position of `e` among the
/// entities of the cell, i.e. in `c_to_e.links(cell)`.
/// @pre `cells.size() == num_cells`, and `e` is an entity of each cell.
template <int num_cells>
std::array<std::int32_t, 2 * num_cells>
get_cell_entity_pairs(std::int32_t e, std::span<const std::int32_t> cells,
                      const graph::AdjacencyList<std::int32_t>& c_to_e)
{
  static_assert(num_cells > 0);
  assert(cells.size() == num_cells);
  std::array<std::int32_t, 2 * num_cells> pairs;
  for (int c = 0; c < num_cells; ++c)
  {
    std::span<const std::int32_t> cell_entities = c_to_e.links(cells[c]);
    auto it = std::ranges::find(cell_entities, e);
    assert(it != cell_entities.end());
    pairs[2 * c] = cells[c];
    pairs[2 * c + 1] = std::ranges::distance(cell_entities.begin(), it);
  }

  return pairs;
}

} // namespace impl

/// @brief Compute the integration data of a list of entities.
///
/// For each owned entity in `entities`, the data is
/// - `IntegralType::cell`: the cell,
/// - `IntegralType::interior_facet`: `(cell0, local_facet0, cell1,
///   local_facet1)` for the two cells of the facet,
/// - `IntegralType::exterior_facet`, `IntegralType::ridge` and
///   `IntegralType::peak`: `(cell, local_entity)` for the first cell
///   of the entity.
///
/// Cell and entity indices are local to the process. `local_facet` and
/// `local_entity` are the index of the entity among the entities of the
/// cell.
///
/// Ghost entities are skipped, and for `IntegralType::interior_facet`
/// so are facets with one cell. The data is typically passed to
/// fem::create_form.
///
/// @note For ridge and peak integrals each entity is paired with the
/// first cell attached to it. Only a function single-valued on the
/// entity (H1-conforming) is then well defined; for a discontinuous
/// function build the `(cell, local_entity)` pairs explicitly to fix
/// the cell it is evaluated in.
///
/// @param[in] integral_type Integral type.
/// @param[in] topology Mesh topology.
/// @param[in] entities Indices (local to the process) of the cells,
/// facets, ridges or peaks to integrate over, depending on
/// `integral_type`.
/// @return Flattened integration data of the owned entities, in the
/// order of `entities`.
/// @throws std::runtime_error If the entity-to-cell or cell-to-entity
/// connectivity of `topology` has not been computed, for any
/// `integral_type` except `IntegralType::cell`.
/// @throws std::invalid_argument For `IntegralType::interior_facet`, if
/// an owned facet with one cell is shared with another process, i.e.
/// the mesh was not created with the shared-facet ghost mode.
std::vector<std::int32_t>
compute_integration_domains(IntegralType integral_type,
                            const mesh::Topology& topology,
                            std::span<const std::int32_t> entities);
} // namespace dolfinx::fem
