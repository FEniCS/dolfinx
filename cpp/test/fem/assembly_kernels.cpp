// Copyright (C) 2026 Garth N. Wells
//
// This file is part of DOLFINx (https://www.fenicsproject.org)
//
// SPDX-License-Identifier:    LGPL-3.0-or-later

// Tests that drive the assembly implementation kernels directly rather
// than through fem::assemble_*. The kernels are local loops over
// caller-supplied arrays, so the data is synthetic and identical on
// every rank: no mesh, no communication.
//
// Covered are the cases a form-level test cannot reach conveniently:
// block sizes other than one, an integration domain whose cell list
// differs from the argument's, and an active dof transformation.

#include <algorithm>
#include <array>
#include <basix/mdspan.h>
#include <catch2/catch_test_macros.hpp>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <dolfinx/common/types.h>
// fem/assembler.h, not the assemble_*_impl.h headers directly: those are
// not self-contained (fem/Function.h and fem/assembler.h include one
// another), and assembler.h includes them in a working order.
#include <dolfinx/fem/assembler.h>
#include <functional>
#include <map>
#include <ranges>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

using namespace dolfinx;

namespace
{
using T = double;

/// Dofmap view with three entries per cell carried in the type.
using dofmap3_t = md::mdspan<const std::int32_t,
                             md::extents<std::size_t, md::dynamic_extent, 3>>;

/// Two P1 triangles embedded in 3D, sharing the edge (1, 2).
constexpr std::array<std::int32_t, 6> x_dofs = {0, 1, 2, 1, 3, 2};
constexpr std::array<T, 12> x_coords = {0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 1, 0};

/// Test/trial dofmap. Cell 1 is not the identity, so a scatter using
/// the integration cell is caught.
constexpr std::array<std::int32_t, 6> dofs = {0, 1, 2, 3, 2, 1};
constexpr std::size_t num_cells = 2;
constexpr std::size_t num_dofs_cell = 3;
constexpr std::size_t num_dofs = 4;

/// Per-cell permutation words, distinct so a transformation handed the
/// wrong cell index gives the wrong answer.
constexpr std::array<std::uint32_t, 2> cell_info = {2, 5};

auto geometry_pack()
{
  return fem::GeometryPack{
      dofmap3_t(x_dofs.data(), num_cells),
      md::mdspan<const T, md::extents<std::size_t, md::dynamic_extent, 3>>(
          x_coords.data(), x_coords.size() / 3, 3)};
}

/// Element vector entry for local dof `i`, component `k`, on a cell with
/// gathered coordinates `cdofs`. Coordinate-dependent, so a wrong
/// geometry gather is caught.
constexpr T be_value(const T* cdofs, std::size_t i, int k)
{
  return 100 * cdofs[3 * i] + 10 * cdofs[3 * i + 1] + (k + 1);
}

/// Kernel writing `be_value` into a `(num_dofs_cell, bs)` element vector.
template <int bs>
void vector_kernel(T* be, const T*, const T*, const T* cdofs, const int*,
                   const std::uint8_t*, void*)
{
  for (std::size_t i = 0; i < num_dofs_cell; ++i)
    for (int k = 0; k < bs; ++k)
      be[bs * i + k] = be_value(cdofs, i, k);
}

/// Reference result for assembling `vector_kernel` over `cells`,
/// scattering through `cells0`. Written independently of the assembler.
template <int bs>
std::vector<T> reference_vector(std::span<const std::int32_t> cells,
                                std::span<const std::int32_t> cells0,
                                std::span<const std::uint32_t> info)
{
  std::vector<T> b(bs * num_dofs, 0);
  for (std::size_t e = 0; e < cells.size(); ++e)
  {
    // Gather the cell coordinates from the integration domain cell.
    std::array<T, 3 * num_dofs_cell> cdofs;
    for (std::size_t i = 0; i < num_dofs_cell; ++i)
    {
      const std::int32_t node = x_dofs[num_dofs_cell * cells[e] + i];
      for (std::size_t c = 0; c < 3; ++c)
        cdofs[3 * i + c] = x_coords[3 * node + c];
    }

    // Scatter through the argument's cell.
    const std::int32_t cell0 = cells0[e];
    for (std::size_t i = 0; i < num_dofs_cell; ++i)
    {
      const std::int32_t dof = dofs[num_dofs_cell * cell0 + i];
      for (int k = 0; k < bs; ++k)
      {
        const T scale = info.empty() ? 1 : static_cast<T>(info[cell0]);
        b[bs * dof + k] += scale * be_value(cdofs.data(), i, k);
      }
    }
  }

  return b;
}

/// Assemble `vector_kernel` with the given block size, cell lists and
/// transformation, and return the result.
template <int bs>
std::vector<T>
assemble(const fem::IndexList auto& cells, const fem::IndexList auto& cells0,
         const auto& transform, std::span<const std::uint32_t> info)
{
  std::vector<T> b(bs * num_dofs, 0);
  std::array<T, bs * num_dofs_cell> be_b;
  std::array<T, 3 * num_dofs_cell> cdofs_b;
  fem::impl::assemble_cells_vector(
      b, geometry_pack(), cells,
      fem::FormArgument{fem::DofMapPack{dofmap3_t(dofs.data(), num_cells),
                                        std::integral_constant<int, bs>{},
                                        cells0},
                        transform, info},
      vector_kernel<bs>, {}, {}, std::span<T>(be_b), std::span<T>(cdofs_b));
  return b;
}

/// Scales the element tensor by the cell's permutation word, making the
/// cell index the assembler passes observable in the result.
void scale_by_cell_info(std::span<T> be, std::span<const std::uint32_t> info,
                        std::int32_t cell, int)
{
  for (T& v : be)
    v *= static_cast<T>(info[cell]);
}
} // namespace

// The kernels fold the element tensor offsets only if the block size
// and per-cell dofmap length survive the unpack as compile-time
// constants. Reading either through a reference -- as a structured
// binding of a tuple-like type does -- loses that silently, so pin it
// here where the compiler can check.
namespace
{
using pack_t = fem::DofMapPack<dofmap3_t, std::integral_constant<int, 3>,
                               std::span<const std::int32_t>>;
static_assert(std::same_as<decltype(std::declval<const pack_t&>().bs),
                           std::integral_constant<int, 3>>);
static_assert(decltype(std::declval<const pack_t&>().map)::static_extent(1)
              == 3);
} // namespace

TEST_CASE("Assemble cells into a vector (block sizes)", "[assembly_kernels]")
{
  constexpr std::array<std::int32_t, 2> cells = {0, 1};
  std::span<const std::int32_t> c(cells);
  auto none = std::span<const std::uint32_t>();
  auto unset = std::function<void(std::span<T>, std::span<const std::uint32_t>,
                                  std::int32_t, int)>();

  // Block size 1 and 3 take the compile-time path in the drivers, 2 the
  // run-time one; all three must give the same answer.
  CHECK(assemble<1>(c, c, unset, none) == reference_vector<1>(c, c, none));
  CHECK(assemble<2>(c, c, unset, none) == reference_vector<2>(c, c, none));
  CHECK(assemble<3>(c, c, unset, none) == reference_vector<3>(c, c, none));
}

TEST_CASE("Assemble cells into a vector (argument cell list differs)",
          "[assembly_kernels]")
{
  // The integration and test function domains number cells differently,
  // so geometry is gathered through `cells` and the result scattered
  // through `cells0`.
  constexpr std::array<std::int32_t, 2> cells = {0, 1};
  constexpr std::array<std::int32_t, 2> cells0 = {1, 0};
  std::span<const std::int32_t> c(cells), c0(cells0);
  auto none = std::span<const std::uint32_t>();
  auto unset = std::function<void(std::span<T>, std::span<const std::uint32_t>,
                                  std::int32_t, int)>();

  CHECK(assemble<2>(c, c0, unset, none) == reference_vector<2>(c, c0, none));

  // The swapped list must not give the same answer as the matched one,
  // or the check above would pass for an assembler that ignored cells0.
  CHECK(assemble<2>(c, c0, unset, none) != assemble<2>(c, c, unset, none));

  // The argument list need not have the same range type or contiguity as the
  // integration-domain list.
  auto generated_cells0
      = std::views::iota(std::int32_t(0), std::int32_t(cells0.size()));
  CHECK(assemble<2>(c, generated_cells0, unset, none)
        == reference_vector<2>(c, c, none));
}

TEST_CASE("Assemble cells into a vector (dof transformation)",
          "[assembly_kernels]")
{
  constexpr std::array<std::int32_t, 2> cells = {0, 1};
  constexpr std::array<std::int32_t, 2> cells0 = {1, 0};
  std::span<const std::int32_t> c(cells), c0(cells0);
  std::span<const std::uint32_t> info(cell_info);

  // An active transformation is applied once per cell, with the
  // argument's cell index and the argument's permutation data.
  CHECK(assemble<2>(c, c0, scale_by_cell_info, info)
        == reference_vector<2>(c, c0, info));

  // A transformation handed the integration cell instead of the
  // argument cell would produce this, which must differ.
  CHECK(assemble<2>(c, c0, scale_by_cell_info, info)
        != reference_vector<2>(c, c, info));

  // A null std::function is "no transformation", not a call through a
  // null target.
  auto unset = std::function<void(std::span<T>, std::span<const std::uint32_t>,
                                  std::int32_t, int)>();
  auto none = std::span<const std::uint32_t>();
  CHECK(assemble<2>(c, c0, unset, info) == reference_vector<2>(c, c0, none));
}

TEST_CASE("Assemble cells into a matrix (block sizes and bcs)",
          "[assembly_kernels]")
{
  constexpr std::array<std::int32_t, 2> cells = {0, 1};
  std::span<const std::int32_t> c(cells);
  auto none = std::span<const std::uint32_t>();
  auto unset = std::function<void(std::span<T>, std::span<const std::uint32_t>,
                                  std::int32_t, int)>();

  constexpr int bs = 2;
  constexpr std::size_t ndim = bs * num_dofs_cell;

  // Element matrix with a distinct value in every entry.
  auto kernel = [](T* Ae, const T*, const T*, const T* cdofs, const int*,
                   const std::uint8_t*, void*)
  {
    for (std::size_t r = 0; r < ndim; ++r)
      for (std::size_t c1 = 0; c1 < ndim; ++c1)
        Ae[ndim * r + c1] = 100 * cdofs[0] + 10 * r + c1 + 1;
  };

  // Collect the inserted blocks rather than build a matrix, so the rows,
  // columns and values handed to `mat_set` are visible.
  auto collect = [](std::map<std::pair<std::int32_t, std::int32_t>, T>& out)
  {
    return
        [&out](std::span<const std::int32_t> r, int,
               std::span<const std::int32_t> c1, int, std::span<const T> vals)
    {
      const std::size_t nc = bs * c1.size();
      for (std::size_t i = 0; i < bs * r.size(); ++i)
      {
        for (std::size_t j = 0; j < nc; ++j)
        {
          const std::int32_t row = bs * r[i / bs] + static_cast<int>(i % bs);
          const std::int32_t col = bs * c1[j / bs] + static_cast<int>(j % bs);
          out[{row, col}] += vals[nc * i + j];
        }
      }
    };
  };

  auto arg = [&c, &unset, &none]()
  {
    return fem::FormArgument{fem::DofMapPack{dofmap3_t(dofs.data(), num_cells),
                                             std::integral_constant<int, bs>{},
                                             c},
                             unset, none};
  };

  std::array<T, ndim * ndim> Ab;
  std::array<T, 3 * num_dofs_cell> cdofs_b;

  auto all = std::views::iota(std::int32_t(0), std::int32_t(cells.size()));
  std::map<std::pair<std::int32_t, std::int32_t>, T> full;
  fem::impl::assemble_cells_matrix(collect(full), geometry_pack(), c, all,
                                   arg(), arg(), {}, {}, kernel, {}, {},
                                   std::span<T>(Ab), std::span<T>(cdofs_b));

  // Every (test, trial) dof pair sharing a cell is touched, and no
  // entry is zero.
  CHECK(!full.empty());
  for (const auto& [rc, v] : full)
    CHECK(v != T(0));

  // Marking a row for a Dirichlet condition zeros that row of the
  // element matrix, and leaves the others alone.
  std::vector<std::int8_t> bc0(bs * num_dofs, 0);
  bc0[0] = 1;
  std::map<std::pair<std::int32_t, std::int32_t>, T> zeroed;
  fem::impl::assemble_cells_matrix(collect(zeroed), geometry_pack(), c, all,
                                   arg(), arg(), bc0, {}, kernel, {}, {},
                                   std::span<T>(Ab), std::span<T>(cdofs_b));

  for (const auto& [rc, v] : zeroed)
  {
    if (rc.first == 0)
      CHECK(v == T(0));
    else
      CHECK(v == full.at(rc));
  }
}

namespace
{
/// Entity list: (cell, local entity index) pairs, one per cell, with
/// distinct local indices so the kernel can check what it is handed.
constexpr std::array<std::int32_t, 4> entity_pairs = {0, 2, 1, 1};

/// The same entities as seen by the argument, whose mesh numbers the
/// cells the other way round.
constexpr std::array<std::int32_t, 4> entity_pairs0 = {1, 2, 0, 1};
using entities_t = md::mdspan<const std::int32_t,
                              md::extents<std::size_t, md::dynamic_extent, 2>>;

/// Entity permutations, indexed (cell, local entity).
constexpr std::array<std::uint8_t, 6> entity_perms = {0, 1, 2, 3, 4, 5};
using perms_t = md::mdspan<const std::uint8_t, md::dextents<std::size_t, 2>>;

/// Element vector kernel for an entity integral. The local entity index
/// and permutation are folded into the value so that passing the wrong
/// one is caught.
template <int bs>
void entity_kernel(T* be, const T*, const T*, const T* cdofs,
                   const int* local_entity, const std::uint8_t* perm, void*)
{
  for (std::size_t i = 0; i < num_dofs_cell; ++i)
    for (int k = 0; k < bs; ++k)
    {
      be[bs * i + k] = be_value(cdofs, i, k) + 1000 * (*local_entity)
                       + 10000 * static_cast<T>(*perm);
    }
}

/// Facet list: one interior facet between cells 0 and 1, as
/// ((cell, local facet), (cell, local facet)).
constexpr std::array<std::int32_t, 4> facet_entry = {0, 1, 1, 2};
using facets_t = md::mdspan<const std::int32_t,
                            md::extents<std::size_t, md::dynamic_extent, 2, 2>>;
using fcoeffs_t
    = md::mdspan<const T, md::extents<std::size_t, md::dynamic_extent, 2,
                                      md::dynamic_extent>>;

/// Element vector kernel for an interior facet integral. Writes a
/// `(2 * num_dofs_cell, bs)` element vector whose two halves are
/// distinguishable, from the coordinates of both attached cells.
template <int bs>
void facet_kernel(T* be, const T*, const T*, const T* cdofs,
                  const int* local_facet, const std::uint8_t*, void*)
{
  for (std::size_t side = 0; side < 2; ++side)
  {
    const T* c = cdofs + side * 3 * num_dofs_cell;
    for (std::size_t i = 0; i < num_dofs_cell; ++i)
      for (int k = 0; k < bs; ++k)
      {
        be[bs * (side * num_dofs_cell + i) + k]
            = be_value(c, i, k) + 1000 * local_facet[side];
      }
  }
}

auto unset_transform()
{
  return std::function<void(std::span<T>, std::span<const std::uint32_t>,
                            std::int32_t, int)>();
}
} // namespace

TEST_CASE("Assemble entities into a vector", "[assembly_kernels]")
{
  constexpr int bs = 2;
  entities_t entities(entity_pairs.data(), num_cells, 2);
  entities_t entities0(entity_pairs0.data(), num_cells, 2);
  perms_t perms(entity_perms.data(), num_cells, 3);

  std::vector<T> b(bs * num_dofs, 0);
  std::array<T, bs * num_dofs_cell> be_b;
  std::array<T, 3 * num_dofs_cell> cdofs_b;
  auto unset = unset_transform();
  fem::impl::assemble_entities_vector(
      b, geometry_pack(), entities,
      fem::FormArgument{fem::DofMapPack{dofmap3_t(dofs.data(), num_cells),
                                        std::integral_constant<int, bs>{},
                                        entities0},
                        unset,
                        {}},
      entity_kernel<bs>, {}, {}, perms, std::span<T>(be_b),
      std::span<T>(cdofs_b));

  // Reference: gather through the entity's cell, scatter through the
  // argument's cell, with the entity's local index and permutation.
  std::vector<T> expected(bs * num_dofs, 0);
  for (std::size_t e = 0; e < num_cells; ++e)
  {
    const std::int32_t cell = entity_pairs[2 * e];
    const std::int32_t cell0 = entity_pairs0[2 * e];
    const std::int32_t local = entity_pairs[2 * e + 1];
    std::array<T, 3 * num_dofs_cell> cdofs;
    for (std::size_t i = 0; i < num_dofs_cell; ++i)
    {
      const std::int32_t node = x_dofs[num_dofs_cell * cell + i];
      for (std::size_t c = 0; c < 3; ++c)
        cdofs[3 * i + c] = x_coords[3 * node + c];
    }
    const T perm = entity_perms[3 * cell + local];
    for (std::size_t i = 0; i < num_dofs_cell; ++i)
      for (int k = 0; k < bs; ++k)
      {
        expected[bs * dofs[num_dofs_cell * cell0 + i] + k]
            += be_value(cdofs.data(), i, k) + 1000 * local + 10000 * perm;
      }
  }

  CHECK(b == expected);
}

TEST_CASE("Assemble entities into a scalar", "[assembly_kernels]")
{
  entities_t entities(entity_pairs.data(), num_cells, 2);
  perms_t perms(entity_perms.data(), num_cells, 3);
  std::array<T, 3 * num_dofs_cell> cdofs_b;

  // Accumulates the first coordinate of each entity's cell, so both the
  // gather and the per-entity accumulation are checked.
  auto kernel = [](T* value, const T*, const T*, const T* cdofs, const int*,
                   const std::uint8_t*, void*) { *value += cdofs[0] + 1; };

  const T value = fem::impl::assemble_entities_scalar<T>(
      geometry_pack(), entities, kernel, {}, {}, perms, std::span<T>(cdofs_b));

  T expected = 0;
  for (std::size_t e = 0; e < num_cells; ++e)
  {
    const std::int32_t node = x_dofs[num_dofs_cell * entity_pairs[2 * e]];
    expected += x_coords[3 * node] + 1;
  }

  CHECK(value == expected);
}

TEST_CASE("Assemble interior facets into a vector", "[assembly_kernels]")
{
  constexpr int bs = 2;
  facets_t facets(facet_entry.data(), 1, 2, 2);
  std::array<T, bs * 2 * num_dofs_cell> be_b;
  std::array<T, 2 * 3 * num_dofs_cell> cdofs_b;
  auto unset = unset_transform();

  // The element vector the kernel writes, computed independently.
  auto element_vector = [&]()
  {
    std::array<T, bs * 2 * num_dofs_cell> be{};
    for (std::size_t side = 0; side < 2; ++side)
    {
      const std::int32_t cell = facet_entry[2 * side];
      const std::int32_t local = facet_entry[2 * side + 1];
      std::array<T, 3 * num_dofs_cell> cdofs;
      for (std::size_t i = 0; i < num_dofs_cell; ++i)
      {
        const std::int32_t node = x_dofs[num_dofs_cell * cell + i];
        for (std::size_t c = 0; c < 3; ++c)
          cdofs[3 * i + c] = x_coords[3 * node + c];
      }
      for (std::size_t i = 0; i < num_dofs_cell; ++i)
        for (int k = 0; k < bs; ++k)
        {
          be[bs * (side * num_dofs_cell + i) + k]
              = be_value(cdofs.data(), i, k) + 1000 * local;
        }
    }
    return be;
  }();

  auto assemble_facets = [&](std::span<const std::int32_t> facets0_data)
  {
    std::vector<T> b(bs * num_dofs, 0);
    facets_t facets0(facets0_data.data(), 1, 2, 2);
    fem::impl::assemble_interior_facets_vector(
        b, geometry_pack(), facets,
        fem::FormArgument{fem::DofMapPack{dofmap3_t(dofs.data(), num_cells),
                                          std::integral_constant<int, bs>{},
                                          facets0},
                          unset,
                          {}},
        facet_kernel<bs>, {}, fcoeffs_t(nullptr, 1, 2, 0), perms_t(),
        std::span<T>(be_b), std::span<T>(cdofs_b));
    return b;
  };

  SECTION("both sides in the argument domain")
  {
    const std::vector<T> b = assemble_facets(facet_entry);

    std::vector<T> expected(bs * num_dofs, 0);
    for (std::size_t side = 0; side < 2; ++side)
    {
      const std::int32_t cell = facet_entry[2 * side];
      for (std::size_t i = 0; i < num_dofs_cell; ++i)
        for (int k = 0; k < bs; ++k)
        {
          expected[bs * dofs[num_dofs_cell * cell + i] + k]
              += element_vector[bs * (side * num_dofs_cell + i) + k];
        }
    }

    CHECK(b == expected);
  }

  SECTION("one side absent from the argument domain")
  {
    // A cell marked -1 does not exist in the test function domain, so
    // only the other side's block is scattered.
    constexpr std::array<std::int32_t, 4> facets0 = {0, 1, -1, 2};
    const std::vector<T> b = assemble_facets(facets0);

    std::vector<T> expected(bs * num_dofs, 0);
    for (std::size_t i = 0; i < num_dofs_cell; ++i)
      for (int k = 0; k < bs; ++k)
        expected[bs * dofs[i] + k] += element_vector[bs * i + k];

    CHECK(b == expected);

    // The absent side must contribute nothing, so this differs from the
    // both-sides result.
    CHECK(b != assemble_facets(facet_entry));
  }
}

TEST_CASE("Assemble interior facets into a scalar", "[assembly_kernels]")
{
  facets_t facets(facet_entry.data(), 1, 2, 2);
  std::array<T, 2 * 3 * num_dofs_cell> cdofs_b;

  // Uses a coordinate from each side, so a gather that filled only one
  // half of the buffer is caught.
  auto kernel = [](T* value, const T*, const T*, const T* cdofs, const int*,
                   const std::uint8_t*, void*)
  { *value += cdofs[0] + cdofs[3 * num_dofs_cell]; };

  const T value = fem::impl::assemble_interior_facets_scalar<T>(
      geometry_pack(), facets, kernel, {}, fcoeffs_t(nullptr, 1, 2, 0),
      perms_t(), std::span<T>(cdofs_b));

  const std::int32_t node0 = x_dofs[num_dofs_cell * facet_entry[0]];
  const std::int32_t node1 = x_dofs[num_dofs_cell * facet_entry[2]];
  CHECK(value == x_coords[3 * node0] + x_coords[3 * node1]);
}

namespace
{
/// Row dofs, column dofs and first value passed to each insertion.
struct Insertions
{
  std::vector<std::vector<std::int32_t>> rows;
  std::vector<std::vector<std::int32_t>> cols;
  std::vector<T> values;

  bool operator==(const Insertions&) const = default;

  /// Insertion callback that records what it is passed.
  auto callback()
  {
    return [this](std::span<const std::int32_t> r, int,
                  std::span<const std::int32_t> c, int, std::span<const T> A)
    {
      rows.emplace_back(r.begin(), r.end());
      cols.emplace_back(c.begin(), c.end());
      values.push_back(A.front());
    };
  }
};

/// Dofs of a cell.
std::vector<std::int32_t> cell_dofs(std::int32_t cell)
{
  auto it = dofs.begin() + num_dofs_cell * cell;
  return std::vector<std::int32_t>(it, it + num_dofs_cell);
}
} // namespace

TEST_CASE("Assemble selected cells into a matrix", "[assembly_kernels]")
{
  // The three meshes number the cells differently, and coefficients are
  // ordered by position in the lists
  constexpr std::array<std::int32_t, 3> cells = {0, 1, 0};
  constexpr std::array<std::int32_t, 3> cells0 = {1, 0, 0};
  constexpr std::array<std::int32_t, 3> cells1 = {0, 0, 1};
  constexpr std::array<T, 6> coeffs = {10, 11, 20, 21, 30, 31};
  auto unset = unset_transform();

  // Folds the second coefficient and the first node's x-coordinate (0
  // on cell 0 and 1 on cell 1) into the first entry
  auto kernel
      = [](T* Ae, const T* w, const T*, const T* cdofs, const int*,
           const std::uint8_t*, void*) { Ae[0] = w[1] + 100 * cdofs[0]; };

  auto arg = [&unset](std::span<const std::int32_t> e)
  {
    return fem::FormArgument{fem::DofMapPack{dofmap3_t(dofs.data(), num_cells),
                                             std::integral_constant<int, 1>{},
                                             e},
                             unset,
                             {}};
  };

  auto run = [&](const fem::IndexList auto& active)
  {
    std::array<T, num_dofs_cell * num_dofs_cell> Ab;
    std::array<T, 3 * num_dofs_cell> cdofs_b;
    Insertions out;
    fem::impl::assemble_cells_matrix(
        out.callback(), geometry_pack(), std::span(cells), active, arg(cells0),
        arg(cells1), {}, {}, kernel, {},
        md::mdspan<const T, md::dextents<std::size_t, 2>>(coeffs.data(), 3, 2),
        std::span<T>(Ab), std::span<T>(cdofs_b));
    return out;
  };

  const Insertions all{{cell_dofs(1), cell_dofs(0), cell_dofs(0)},
                       {cell_dofs(0), cell_dofs(0), cell_dofs(1)},
                       {11, 121, 31}};
  CHECK(run(std::views::iota(std::int32_t(0), std::int32_t(3))) == all);
  CHECK(run(std::vector<std::int32_t>{0, 1, 2}) == all);
  CHECK(run(std::vector<std::int32_t>{1, 2})
        == Insertions{{cell_dofs(0), cell_dofs(0)},
                      {cell_dofs(0), cell_dofs(1)},
                      {121, 31}});
  CHECK(run(std::vector<std::int32_t>{}) == Insertions{});
}

TEST_CASE("Assemble selected entities into a matrix", "[assembly_kernels]")
{
  entities_t entities(entity_pairs.data(), num_cells, 2);
  entities_t entities0(entity_pairs0.data(), num_cells, 2);
  constexpr std::array<T, 2> coeffs = {10, 20};
  auto unset = unset_transform();

  auto kernel = [](T* Ae, const T* w, const T*, const T*, const int* entity,
                   const std::uint8_t* perm, void*)
  { Ae[0] = w[0] + 100 * (*entity) + 1000 * static_cast<T>(*perm); };

  auto arg = [&unset](entities_t e)
  {
    return fem::FormArgument{fem::DofMapPack{dofmap3_t(dofs.data(), num_cells),
                                             std::integral_constant<int, 1>{},
                                             e},
                             unset,
                             {}};
  };

  std::array<T, num_dofs_cell * num_dofs_cell> Ab;
  std::array<T, 3 * num_dofs_cell> cdofs_b;
  Insertions out;
  fem::impl::assemble_entities_matrix(
      out.callback(), geometry_pack(), entities, std::vector<std::int32_t>{1},
      arg(entities0), arg(entities), {}, {}, kernel, {},
      md::mdspan<const T, md::dextents<std::size_t, 2>>(coeffs.data(), 2, 1),
      perms_t(entity_perms.data(), num_cells, 3), std::span<T>(Ab),
      std::span<T>(cdofs_b));

  // Entity 1 is local entity 1 of cell 1, with permutation 4, and is
  // attached to cell 0 in the test function mesh
  CHECK(out == Insertions{{cell_dofs(0)}, {cell_dofs(1)}, {20 + 100 + 4000}});
}

TEST_CASE("Assemble selected interior facets into a matrix",
          "[assembly_kernels]")
{
  // Two synthetic interior facets between cells 0 and 1. In the trial
  // function mesh the second facet has no first cell.
  constexpr std::array<std::int32_t, 8> facet_pairs = {0, 0, 1, 0, 0, 1, 1, 1};
  constexpr std::array<std::int32_t, 8> trial_pairs = {0, 0, 1, 0, -1, 1, 1, 1};
  constexpr std::array<T, 4> coeffs = {1, 2, 3, 4};
  facets_t facets(facet_pairs.data(), 2, 2, 2);
  facets_t trial_facets(trial_pairs.data(), 2, 2, 2);
  auto unset = unset_transform();

  auto kernel = [](T* Ae, const T* w, const T*, const T*, const int* facet,
                   const std::uint8_t*, void*)
  {
    std::fill_n(Ae, 4 * num_dofs_cell * num_dofs_cell,
                w[0] + 10 * w[1] + 100 * facet[1]);
  };

  auto arg = [&unset](facets_t e)
  {
    return fem::FormArgument{fem::DofMapPack{dofmap3_t(dofs.data(), num_cells),
                                             std::integral_constant<int, 1>{},
                                             e},
                             unset,
                             {}};
  };

  std::array<T, 4 * num_dofs_cell * num_dofs_cell> Ab;
  std::array<T, 2 * 3 * num_dofs_cell> cdofs_b;
  std::array<std::int32_t, 4 * num_dofs_cell> dofs_b;
  std::array<T, num_dofs_cell * num_dofs_cell> Ae_block_b;
  Insertions out;
  fem::impl::assemble_interior_facets_matrix(
      out.callback(), geometry_pack(), facets, std::vector<std::int32_t>{1},
      arg(facets), arg(trial_facets), {}, {}, kernel, {},
      fcoeffs_t(coeffs.data(), 2, 2, 1), perms_t(), std::span<T>(Ab),
      std::span<T>(cdofs_b), std::span<std::int32_t>(dofs_b),
      std::span<T>(Ae_block_b));

  // Only the blocks for the trial cell that exists are inserted
  CHECK(out
        == Insertions{{cell_dofs(0), cell_dofs(1)},
                      {cell_dofs(1), cell_dofs(1)},
                      {143, 143}});
}

TEST_CASE("Find entities with a constrained column", "[assembly_kernels]")
{
  using positions_t = std::vector<std::int32_t>;
  fem::impl::mdspan2_t dofmap(dofs.data(), num_cells, num_dofs_cell);

  // Dof 0 is on cell 0 only, dof 3 on cell 1 only and dof 2 on both. Only
  // the last component is marked. Block size 4 takes the run-time path.
  for (int bs : {1, 2, 4})
  {
    auto find = [&dofmap, bs](fem::IntegralType type,
                              std::span<const std::int32_t> entities1, int dof)
    {
      std::vector<std::int8_t> bc1(bs * num_dofs, 0);
      if (dof >= 0)
        bc1[bs * dof + bs - 1] = 1;
      return fem::impl::constrained_entities(type, entities1, dofmap, bs, bc1);
    };

    // A negative cell is not in the trial function mesh
    constexpr std::array<std::int32_t, 4> cells = {1, 0, -1, 1};
    CHECK(find(fem::IntegralType::cell, cells, 0) == positions_t{1});
    CHECK(find(fem::IntegralType::cell, cells, 3) == positions_t{0, 3});
    CHECK(find(fem::IntegralType::cell, cells, 2) == positions_t{0, 1, 3});
    CHECK(find(fem::IntegralType::cell, cells, -1).empty());
    CHECK(find(fem::IntegralType::cell, {}, 0).empty());

    // (cell, local index) pairs. The local index is not a cell.
    constexpr std::array<std::int32_t, 6> entities = {1, 0, 0, 1, -1, 0};
    for (auto type : {fem::IntegralType::exterior_facet,
                      fem::IntegralType::vertex, fem::IntegralType::ridge})
    {
      CHECK(find(type, entities, 0) == positions_t{1});
      CHECK(find(type, entities, 3) == positions_t{0});
    }

    // The second facet has no first cell and the third no second cell
    constexpr std::array<std::int32_t, 12> facets
        = {0, 0, 1, 0, -1, 1, 1, 1, 0, 2, -1, 2};
    CHECK(find(fem::IntegralType::interior_facet, facets, 0)
          == positions_t{0, 2});
    CHECK(find(fem::IntegralType::interior_facet, facets, 3)
          == positions_t{0, 1});
    CHECK(find(fem::IntegralType::interior_facet, facets, 2)
          == positions_t{0, 1, 2});
  }
}

TEST_CASE("Find cells with a constrained column (block dofs per cell)",
          "[assembly_kernels]")
{
  // Numbers of block dofs with and without a compile-time path
  for (std::size_t n : {1, 3, 4, 5, 6, 8, 10, 20})
  {
    // Three cells with no shared block dofs, numbered in reverse
    std::vector<std::int32_t> dmap(3 * n);
    std::ranges::copy(
        std::views::iota(std::int32_t(0), std::int32_t(dmap.size()))
            | std::views::reverse,
        dmap.begin());
    fem::impl::mdspan2_t dofmap(dmap.data(), 3, n);
    constexpr std::array<std::int32_t, 3> cells = {2, 0, 1};
    for (int bs : {1, 2, 3, 4})
    {
      // Mark each component of each block dof in turn
      for (std::size_t i = 0; i < dmap.size(); ++i)
      {
        for (int k = 0; k < bs; ++k)
        {
          std::vector<std::int8_t> bc1(bs * dmap.size(), 0);
          bc1[bs * dmap[i] + k] = 1;
          const auto it = std::ranges::find(cells, std::int32_t(i / n));
          CHECK(fem::impl::constrained_entities(fem::IntegralType::cell, cells,
                                                dofmap, bs, bc1)
                == std::vector<std::int32_t>{
                    std::int32_t(std::ranges::distance(cells.begin(), it))});
        }
      }
    }
  }
}
