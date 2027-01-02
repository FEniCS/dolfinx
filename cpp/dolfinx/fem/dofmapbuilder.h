// Copyright (C) 2008-2018 Anders Logg, Ola Skavhaug and Garth N. Wells
//
// This file is part of DOLFINx (https://www.fenicsproject.org)
//
// SPDX-License-Identifier:    LGPL-3.0-or-later

#pragma once

#include <cstdint>
#include <dolfinx/graph/AdjacencyList.h>
#include <functional>
#include <mpi.h>
#include <tuple>
#include <vector>

namespace dolfinx::common
{
class IndexMap;
}

namespace dolfinx::mesh
{
class Topology;
}

namespace dolfinx::fem
{
class ElementDofLayout;
class DofMap;

/// Build dofmap data for elements on a mesh topology
/// @param[in] comm MPI communicator
/// @param[in] topology The mesh topology
/// @param[in] element_dof_layouts The element dof layouts for each cell
/// type in `topology`.
/// @param[in] reorder_fn Graph reordering function that is applied to
/// the dofmaps. If empty (`nullptr`), the dofmaps are not reordered.
/// @param[in] num_threads Number of threads to use. Must be >= 1. It is
/// not passed to `reorder_fn`.
/// @return The index map, block size, and dofmaps for each element type
/// @note The dofmaps are not un-permuted. If the element needs dof
/// permutations, the caller must apply the inverse permutation to the
/// dofs of each cell, as in fem::create_dofmaps.
std::tuple<common::IndexMap, int, std::vector<std::vector<std::int32_t>>>
build_dofmap_data(MPI_Comm comm, const mesh::Topology& topology,
                  const std::vector<ElementDofLayout>& element_dof_layouts,
                  const std::function<std::vector<int>(
                      const graph::AdjacencyList<std::int32_t>&)>& reorder_fn,
                  int num_threads);

/// @brief Build a dofmap on a real element, i.e. a single constant dof shared
/// by all cells.
///
/// @param[in] topology The mesh topology.
/// @param[in] dof_layout The element dof layout for the real element.
/// @return The dofmap for the real element.
fem::DofMap build_real_element_dofmap(const mesh::Topology& topology,
                                      const fem::ElementDofLayout& dof_layout);

} // namespace dolfinx::fem
