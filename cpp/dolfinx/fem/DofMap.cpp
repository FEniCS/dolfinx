// Copyright (C) 2007-2022 Anders Logg and Garth N. Wells
//
// This file is part of DOLFINx (https://www.fenicsproject.org)
//
// SPDX-License-Identifier:    LGPL-3.0-or-later

#include "DofMap.h"
#include "ElementDofLayout.h"
#include "dofmapbuilder.h"
#include "utils.h"
#include <cstdint>
#include <dolfinx/common/IndexMap.h>
#include <dolfinx/common/MPI.h>
#include <dolfinx/common/log.h>
#include <dolfinx/common/sort.h>
#include <dolfinx/graph/AdjacencyList.h>
#include <dolfinx/mesh/Topology.h>
#include <memory>
#include <stdexcept>
#include <utility>

using namespace dolfinx;
using namespace dolfinx::fem;

namespace
{
//-----------------------------------------------------------------------------
// Throw if any rank saw a dof acquire a new owner when building a
// sub-index map. `create_sub_index_map` reports this per rank, so it is
// reduced first: throwing on only some ranks would leave the others in
// a later collective. Developer builds only, since the check requires
// MPI communication.
void reject_owner_change([[maybe_unused]] const common::IndexMap& map,
                         [[maybe_unused]] bool owners_changed)
{
#ifndef NDEBUG
  int changed = owners_changed;
  int changed_any;
  const int ierr
      = MPI_Allreduce(&changed, &changed_any, 1, MPI_INT, MPI_LOR, map.comm());
  dolfinx::MPI::check_error(map.comm(), ierr);
  if (changed_any)
    throw std::runtime_error("Index owner change detected.");
#endif
}
//-----------------------------------------------------------------------------
// Build and re-order a new DofMap with the block structure of the
// element layout.
fem::DofMap build_blocked_dofmap(
    MPI_Comm comm, const mesh::Topology& topology,
    const ElementDofLayout& layout,
    const std::function<void(std::span<std::int32_t>, std::uint32_t)>&
        permute_inv,
    const std::function<std::vector<int>(
        const graph::AdjacencyList<std::int32_t>&)>& reorder_fn,
    int num_threads)
{
  auto [index_map, bs, dofmaps]
      = build_dofmap_data(comm, topology, {layout}, reorder_fn, num_threads);

  // Un-permute the dofs on each cell, as in fem::create_dofmaps
  if (permute_inv)
  {
    const std::vector<std::uint32_t>& cell_info
        = topology.get_cell_permutation_info();
    const int num_dofs = layout.num_dofs();
    const std::int32_t num_cells = dofmaps.front().size() / num_dofs;
    for (std::int32_t c = 0; c < num_cells; ++c)
    {
      permute_inv(std::span(dofmaps.front().data() + c * num_dofs, num_dofs),
                  cell_info[c]);
    }
  }

  // Collapsed dofmap is not a view, so discard the parent data
  return DofMap(layout.copy(),
                std::make_shared<common::IndexMap>(std::move(index_map)), bs,
                std::move(dofmaps.front()), bs);
}
//-----------------------------------------------------------------------------
// Build a collapsed DofMap from a dofmap view. Extracts dofs and
// doesn't build a new re-ordered dofmap.
fem::DofMap build_collapsed_dofmap(const DofMap& dofmap_view)
{
  logger().info("Build collapsed DofMap");

  if (dofmap_view.element_dof_layout().block_size() > 1)
  {
    throw std::invalid_argument("Cannot collapse a dofmap view with "
                                "block size greater "
                                "than 1 when the parent has a block "
                                "size of 1. Create new dofmap "
                                "first.");
  }

  // Build set of dofs that are in the new dofmap (un-blocked)
  auto dofs_view_md = dofmap_view.map();
  std::vector<std::int32_t> dofs_view(dofs_view_md.data_handle(),
                                      dofs_view_md.data_handle()
                                          + dofs_view_md.size());
  dolfinx::radix_sort(dofs_view);
  auto [unique_end, range_end] = std::ranges::unique(dofs_view);
  dofs_view.erase(unique_end, range_end);

  // Get block size
  int bs_view = dofmap_view.index_map_bs();

  // Create sub-index map
  std::shared_ptr<common::IndexMap> index_map;
  // Map from indices in the sub-index map to indices in the original
  // index map
  std::vector<std::int32_t> sub_imap_to_imap;
  logger().debug("bs_view={}", bs_view);
  if (bs_view == 1)
  {
    auto [_index_map, _sub_imap_to_imap, owners_changed]
        = common::create_sub_index_map(*dofmap_view.index_map, dofs_view,
                                       common::IndexMapOrder::preserve);
    reject_owner_change(*dofmap_view.index_map, owners_changed);
    index_map = std::make_shared<common::IndexMap>(std::move(_index_map));
    sub_imap_to_imap = std::move(_sub_imap_to_imap);
  }
  else
  {
    std::vector<std::int32_t> indices;
    indices.reserve(dofs_view.size());
    std::ranges::transform(dofs_view, std::back_inserter(indices),
                           [bs_view](auto idx) { return idx / bs_view; });
    auto [_index_map, _sub_imap_to_imap, owners_changed]
        = common::create_sub_index_map(*dofmap_view.index_map, indices,
                                       common::IndexMapOrder::preserve);
    reject_owner_change(*dofmap_view.index_map, owners_changed);
    index_map = std::make_shared<common::IndexMap>(std::move(_index_map));
    sub_imap_to_imap = std::move(_sub_imap_to_imap);
  }

  logger().debug("Map old to new dofs");
  // Create a map from old dofs to new dofs
  std::size_t array_size = dofs_view.empty() ? 0 : dofs_view.back() + bs_view;
  std::vector<std::int32_t> old_to_new(array_size, -1);
  for (std::size_t new_idx = 0; new_idx < sub_imap_to_imap.size(); ++new_idx)
  {
    for (int k = 0; k < bs_view; ++k)
    {
      std::int32_t old_idx = sub_imap_to_imap[new_idx] * bs_view + k;
      assert(old_idx < (int)old_to_new.size());
      old_to_new[old_idx] = new_idx;
    }
  }

  logger().debug("Map to new collapsed indices");
  // Map dofs to new collapsed indices for new dofmap
  auto dof_array_view = dofmap_view.map();
  std::vector<std::int32_t> dofmap;
  dofmap.reserve(dof_array_view.size());
  std::transform(dof_array_view.data_handle(),
                 dof_array_view.data_handle() + dof_array_view.size(),
                 std::back_inserter(dofmap),
                 [&old_to_new](auto idx_old) { return old_to_new[idx_old]; });

  // Sanity check
  assert(dofmap.size()
         == dofmap_view.map().extent(0)
                * dofmap_view.element_dof_layout().num_dofs());
  assert(dofmap.size() % dofmap_view.element_dof_layout().num_dofs() == 0);

  // Copy dof layout, discarding parent data
  logger().debug("Copy element layout");
  ElementDofLayout element_dof_layout = dofmap_view.element_dof_layout().copy();

  // Create new dofmap and return
  return DofMap(std::move(element_dof_layout), index_map, 1, std::move(dofmap),
                1);
}

} // namespace

//-----------------------------------------------------------------------------
graph::AdjacencyList<std::int32_t> fem::transpose_dofmap(
    md::mdspan<const std::int32_t, md::dextents<std::size_t, 2>> dofmap,
    std::int32_t num_cells)
{
  // Count number of cell contributions to each global index
  const std::int32_t max_index = *std::max_element(
      dofmap.data_handle(),
      std::next(dofmap.data_handle(), num_cells * dofmap.extent(1)));

  std::vector<int> num_local_contributions(max_index + 1, 0);
  for (std::int32_t c = 0; c < num_cells; ++c)
  {
    auto dofs = md::submdspan(dofmap, c, md::full_extent);
    for (std::size_t d = 0; d < dofmap.extent(1); ++d)
      num_local_contributions[dofs[d]]++;
  }

  // Compute offset for each global index
  std::vector<int> index_offsets(num_local_contributions.size() + 1, 0);
  std::partial_sum(num_local_contributions.begin(),
                   num_local_contributions.end(), index_offsets.begin() + 1);

  std::vector<std::int32_t> data(index_offsets.back());
  std::vector<int> pos = index_offsets;
  int cell_offset = 0;
  for (std::int32_t c = 0; c < num_cells; ++c)
  {
    auto dofs = md::submdspan(dofmap, c, md::full_extent);
    for (std::size_t d = 0; d < dofmap.extent(1); ++d)
      data[pos[dofs[d]]++] = cell_offset++;
  }

  // `data` is already sorted per index: `cell_offset` only increases,
  // so repeat occurrences of a dof are written in increasing order.

  return graph::AdjacencyList(std::move(data), std::move(index_offsets));
}
//-----------------------------------------------------------------------------
bool DofMap::operator==(const DofMap& map) const
{
  return this->_index_map_bs == map._index_map_bs
         and this->_dofmap == map._dofmap and this->_bs == map._bs;
}
//-----------------------------------------------------------------------------
int DofMap::bs() const noexcept { return _bs; }
//-----------------------------------------------------------------------------
DofMap DofMap::extract_sub_dofmap(std::span<const int> component) const
{
  assert(!component.empty());

  // Get (unrolled) dofs in parent map that correspond to sub-dofs
  const std::vector sub_element_map_view
      = this->element_dof_layout().sub_view(component);

  // Build dofmap by extracting from parent
  const std::int32_t num_cells = this->_dofmap.size() / this->_shape1;

  const std::int32_t dofs_per_cell = sub_element_map_view.size();
  std::vector<std::int32_t> dofmap(num_cells * dofs_per_cell);
  const int bs_parent = this->bs();

  // Split each entry once, rather than dividing per cell below
  std::vector<std::int32_t> parent_dof_index(dofs_per_cell);
  std::vector<std::int32_t> parent_dof_component(dofs_per_cell);
  for (std::int32_t i = 0; i < dofs_per_cell; ++i)
  {
    std::div_t pos = std::div(sub_element_map_view[i], bs_parent);
    parent_dof_index[i] = pos.quot;
    parent_dof_component[i] = pos.rem;
  }

  for (std::int32_t c = 0; c < num_cells; ++c)
  {
    auto cell_dmap_parent = this->cell_dofs(c);
    for (std::int32_t i = 0; i < dofs_per_cell; ++i)
    {
      dofmap[c * dofs_per_cell + i]
          = bs_parent * cell_dmap_parent[parent_dof_index[i]]
            + parent_dof_component[i];
    }
  }

  // Set element dof layout and cell dimension
  ElementDofLayout sub_dof_layout = _element_dof_layout.sub_layout(component);
  return DofMap(std::move(sub_dof_layout), this->index_map,
                this->index_map_bs(), std::move(dofmap), 1);
}
//-----------------------------------------------------------------------------
std::pair<DofMap, std::vector<std::int32_t>> DofMap::collapse(
    MPI_Comm comm, const mesh::Topology& topology,
    const std::function<void(std::span<std::int32_t>, std::uint32_t)>&
        permute_inv,
    std::function<std::vector<int>(const graph::AdjacencyList<std::int32_t>&)>&&
        reorder_fn,
    int num_threads) const
{
  logger().debug("DofMap::collapse");
  if (num_threads < 1)
    throw std::invalid_argument("num_threads must be >= 1.");

  if (!reorder_fn)
  {
    reorder_fn = [num_threads](const graph::AdjacencyList<std::int32_t>& g)
    { return graph::reorder_rcm(g, num_threads); };
  }

  // Rebuild if the sub-map has a block structure that the parent does
  // not have, otherwise extract the dofs without re-ordering
  DofMap dofmap_new
      = index_map_bs() == 1 and _element_dof_layout.block_size() > 1
            ? build_blocked_dofmap(comm, topology, _element_dof_layout,
                                   permute_inv, reorder_fn, num_threads)
            : build_collapsed_dofmap(*this);

  // Build map from collapsed dof index to original dof index
  logger().debug("New IndexMap");
  auto index_map_new = dofmap_new.index_map;
  const std::int32_t size
      = (index_map_new->size_local() + index_map_new->num_ghosts())
        * dofmap_new.index_map_bs();
  std::vector<std::int32_t> collapsed_map(size);

  const int bs = dofmap_new.bs();

  std::size_t num_cells = _dofmap.size() / _shape1;
  for (std::size_t c = 0; c < num_cells; ++c)
  {
    std::span<const std::int32_t> cell_dofs_view = this->cell_dofs(c);
    std::span<const std::int32_t> cell_dofs = dofmap_new.cell_dofs(c);
    for (std::size_t i = 0; i < cell_dofs.size(); ++i)
    {
      for (int k = 0; k < bs; ++k)
      {
        assert(bs * cell_dofs[i] + k < (int)collapsed_map.size());
        assert(bs * i + k < cell_dofs_view.size());
        collapsed_map[bs * cell_dofs[i] + k] = cell_dofs_view[bs * i + k];
      }
    }
  }

  return {std::move(dofmap_new), std::move(collapsed_map)};
}
//-----------------------------------------------------------------------------
md::mdspan<const std::int32_t, md::dextents<std::size_t, 2>> DofMap::map() const
{
  return md::mdspan<const std::int32_t, md::dextents<std::size_t, 2>>(
      _dofmap.data(), _dofmap.size() / _shape1, _shape1);
}
//-----------------------------------------------------------------------------
int DofMap::index_map_bs() const { return _index_map_bs; }
//-----------------------------------------------------------------------------
