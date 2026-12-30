// Copyright (C) 2018-2026 Chris Richardson and Garth N. Wells
//
// This file is part of DOLFINx (https://www.fenicsproject.org)
//
// SPDX-License-Identifier:    LGPL-3.0-or-later

#include <algorithm>
#include <array>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <cstdint>
#include <dolfinx/common/IndexMap.h>
#include <dolfinx/common/MPI.h>
#include <dolfinx/common/Scatterer.h>
#include <dolfinx/common/defines.h>
#include <dolfinx/common/utils.h>
#include <functional>
#include <iostream>
#include <numeric>
#include <set>
#include <stdexcept>
#include <utility>
#include <vector>

using namespace dolfinx;

namespace
{
common::IndexMap create_index_map(MPI_Comm comm, int size_local, int num_ghosts)
{
  const int mpi_size = dolfinx::MPI::size(comm);
  const int mpi_rank = dolfinx::MPI::rank(comm);

  // Create some ghost entries on next process
  std::vector<std::int64_t> ghosts(num_ghosts);
  for (int i = 0; i < num_ghosts; ++i)
    ghosts[i] = (mpi_rank + 1) % mpi_size * size_local + i;

  std::vector<int> global_ghost_owner(ghosts.size(), (mpi_rank + 1) % mpi_size);

  // Create an IndexMap
  return common::IndexMap(MPI_COMM_WORLD, size_local, ghosts,
                          global_ghost_owner);
}

void test_scatter_fwd(int n, bool use_dtype)
{
  const int mpi_size = dolfinx::MPI::size(MPI_COMM_WORLD);
  const int mpi_rank = dolfinx::MPI::rank(MPI_COMM_WORLD);
  constexpr int size_local = 100;

  // Create an IndexMap
  const common::IndexMap idx_map
      = create_index_map(MPI_COMM_WORLD, size_local, (mpi_size - 1) * 3);
  std::int32_t num_ghosts = idx_map.num_ghosts();

  // Move, rather than copy, the Scatterer: a copy would duplicate the
  // communicators, which is collective
  common::Scatterer sct0(idx_map);
  common::Scatterer sct = std::move(sct0);

  // Create some data to scatter
  const std::int64_t val = 11;
  std::vector<std::int64_t> data_local(n * size_local, val * mpi_rank);
  std::vector<std::int64_t> data_ghost(n * num_ghosts, -1);

  // Scatter values to ghost and check value is correctly received
  {
    std::vector<std::int64_t> send_buffer(n * sct.local_indices_block().size());
    {
      auto& idx = sct.local_indices_block();
      for (std::size_t i = 0; i < idx.size(); ++i)
        for (int j = 0; j < n; ++j)
          send_buffer[i * n + j] = data_local[idx[i] * n + j];
    }
    std::vector<std::int64_t> recv_buffer(n
                                          * sct.remote_indices_block().size());
    MPI_Request request = MPI_REQUEST_NULL;
    if (use_dtype)
    {
      // Destroyed before scatter_fwd_end, since MPI keeps a datatype
      // alive until communication using it has completed
      const dolfinx::MPI::Datatype<std::int64_t> type(n);
      sct.scatter_fwd_begin_dtype(send_buffer.data(), recv_buffer.data(),
                                  type.type(), request);
    }
    else
      sct.scatter_fwd_begin(send_buffer.data(), recv_buffer.data(), n, request);
    sct.scatter_fwd_end(request);
    {
      auto& idx = sct.remote_indices_block();
      for (std::size_t i = 0; i < idx.size(); ++i)
        for (int j = 0; j < n; ++j)
          data_ghost[idx[i] * n + j] = recv_buffer[i * n + j];
    }
    CHECK((int)data_ghost.size() == n * num_ghosts);
    CHECK(std::ranges::all_of(
        data_ghost, [&val, &mpi_rank, &mpi_size](auto i)
        { return i == val * ((mpi_rank + 1) % mpi_size); }));
  }
}

void test_scatter_rev(bool use_dtype)
{
  // Block size
  auto n = GENERATE(1, 5, 10);

  const int mpi_size = dolfinx::MPI::size(MPI_COMM_WORLD);
  constexpr int size_local = 100;

  // Create an IndexMap
  const common::IndexMap idx_map
      = create_index_map(MPI_COMM_WORLD, size_local, (mpi_size - 1) * 3);
  std::int32_t num_ghosts = idx_map.num_ghosts();

  common::Scatterer<std::vector<std::int32_t>> sct(idx_map);
  {
    common::Scatterer<std::vector<std::int64_t>> sct2(sct);
  }

  // Start a reverse scatter through either the block size or the MPI
  // datatype interface
  auto rev_begin_fn
      = [&sct, n, use_dtype](const std::int64_t* send_buffer,
                             std::int64_t* recv_buffer, MPI_Request& request)
  {
    if (use_dtype)
    {
      const dolfinx::MPI::Datatype<std::int64_t> type(n);
      sct.scatter_rev_begin_dtype(send_buffer, recv_buffer, type.type(),
                                  request);
    }
    else
      sct.scatter_rev_begin(send_buffer, recv_buffer, n, request);
  };

  auto pack_fn = [n](auto&& in, auto&& idx, auto&& out)
  {
    for (std::size_t i = 0; i < idx.size(); ++i)
      for (int j = 0; j < n; ++j)
        out[i * n + j] = in[idx[i] * n + j];
  };
  auto unpack_fn = [n](auto&& in, auto&& idx, auto&& out, auto op)
  {
    for (std::size_t i = 0; i < idx.size(); ++i)
      for (int j = 0; j < n; ++j)
      {
        auto& o = out[idx[i] * n + j];
        o = op(o, in[i * n + j]);
      }
  };

  // Create some data, setting ghost values
  std::int64_t value = 15;
  std::vector<std::int64_t> data_local(n * size_local, 0);
  std::vector<std::int64_t> data_ghost(n * num_ghosts, value);
  {
    MPI_Request request = MPI_REQUEST_NULL;
    std::vector<std::int64_t> send_buffer(n * sct.remote_indices_block().size(),
                                          0);
    pack_fn(data_ghost, sct.remote_indices_block(), send_buffer);
    std::vector<std::int64_t> recv_buffer(n * sct.local_indices_block().size(),
                                          0);
    rev_begin_fn(send_buffer.data(), recv_buffer.data(), request);
    sct.scatter_rev_end(request);
    unpack_fn(recv_buffer, sct.local_indices_block(), data_local,
              std::plus<>{});

    std::int64_t sum;
    CHECK((int)data_local.size() == n * size_local);
    sum = std::reduce(data_local.begin(), data_local.end(), 0);
    CHECK(sum == n * value * num_ghosts);
  }

  // Repeat, to check accumulation onto the already-populated
  // data_local rather than overwriting it
  {
    MPI_Request request = MPI_REQUEST_NULL;
    std::vector<std::int64_t> send_buffer(n * sct.remote_indices_block().size(),
                                          0);
    pack_fn(data_ghost, sct.remote_indices_block(), send_buffer);
    std::vector<std::int64_t> recv_buffer(n * sct.local_indices_block().size(),
                                          0);
    rev_begin_fn(send_buffer.data(), recv_buffer.data(), request);
    sct.scatter_rev_end(request);
    unpack_fn(recv_buffer, sct.local_indices_block(), data_local,
              std::plus<>{});

    std::int64_t sum = std::reduce(data_local.begin(), data_local.end(), 0);
    CHECK(sum == 2 * n * value * num_ghosts);
  }
}

void test_scatter_with_isolated_rank()
{
  const int mpi_size = dolfinx::MPI::size(MPI_COMM_WORLD);
  const int mpi_rank = dolfinx::MPI::rank(MPI_COMM_WORLD);
  if (mpi_size < 3)
    return;

  std::array<std::vector<int>, 2> src_dest;
  std::vector<std::int64_t> ghosts;
  std::vector<int> owners;
  if (mpi_rank == 0)
    src_dest[1] = {1};
  else if (mpi_rank == 1)
  {
    src_dest[0] = {0};
    ghosts = {0};
    owners = {0};
  }

  const common::IndexMap map(MPI_COMM_WORLD, 1, src_dest, ghosts, owners);
  const common::Scatterer scatterer(map);

  {
    std::vector<std::int64_t> send_buffer(
        scatterer.local_indices_block().size(), 17);
    std::vector<std::int64_t> recv_buffer(
        scatterer.remote_indices_block().size());
    MPI_Request request = MPI_REQUEST_NULL;
    scatterer.scatter_fwd_begin(send_buffer.data(), recv_buffer.data(), 1,
                                request);
    CHECK(request != MPI_REQUEST_NULL);
    scatterer.scatter_fwd_end(request);
    if (mpi_rank == 1)
      CHECK(recv_buffer == std::vector<std::int64_t>{17});
  }

  {
    std::vector<std::int64_t> send_buffer(
        scatterer.remote_indices_block().size(), 29);
    std::vector<std::int64_t> recv_buffer(
        scatterer.local_indices_block().size());
    MPI_Request request = MPI_REQUEST_NULL;
    scatterer.scatter_rev_begin(send_buffer.data(), recv_buffer.data(), 1,
                                request);
    CHECK(request != MPI_REQUEST_NULL);
    scatterer.scatter_rev_end(request);
    if (mpi_rank == 0)
      CHECK(recv_buffer == std::vector<std::int64_t>{29});
  }
}

// A copy of a Scatterer duplicates the communicators, so the copy must
// describe the same communication pattern as the original. A move takes
// the communicators over.
void test_scatter_copy_move()
{
  const int mpi_size = dolfinx::MPI::size(MPI_COMM_WORLD);
  const int mpi_rank = dolfinx::MPI::rank(MPI_COMM_WORLD);
  // Must be at least the ghost count, so that every ghost index is in
  // the owning rank's range
  constexpr int size_local = 100;
  const common::IndexMap idx_map
      = create_index_map(MPI_COMM_WORLD, size_local, (mpi_size - 1) * 3);

  const std::int64_t val = 11;
  const std::vector<std::int64_t> data_local(size_local, val * mpi_rank);

  // Forward scatter data_local through `s`, returning the ghost values
  // received
  auto fwd = [&data_local](auto&& s)
  {
    const auto& idx_local = s.local_indices_block();
    std::vector<std::int64_t> send_buffer(idx_local.size());
    for (std::size_t i = 0; i < idx_local.size(); ++i)
      send_buffer[i] = data_local[idx_local[i]];

    std::vector<std::int64_t> recv_buffer(s.remote_indices_block().size(), -1);
    MPI_Request request = MPI_REQUEST_NULL;
    s.scatter_fwd_begin(send_buffer.data(), recv_buffer.data(), 1, request);
    s.scatter_fwd_end(request);
    return recv_buffer;
  };

  common::Scatterer sct(idx_map);
  const std::vector<std::int64_t> expected = fwd(sct);
  // `val` is a constant expression, so it needs no capture
  CHECK(
      std::ranges::all_of(expected, [mpi_rank, mpi_size](std::int64_t i)
                          { return i == val * ((mpi_rank + 1) % mpi_size); }));

  // Copy, and copy to a different index container type
  {
    const common::Scatterer sct_copy(sct);
    CHECK(sct_copy.local_indices_block() == sct.local_indices_block());
    CHECK(sct_copy.remote_indices_block() == sct.remote_indices_block());
    CHECK(fwd(sct_copy) == expected);

    const common::Scatterer<std::vector<std::int64_t>> sct_cast(sct);
    CHECK(fwd(sct_cast) == expected);
  }

  // Move construction, then move assignment onto a Scatterer that
  // already holds communicators
  {
    common::Scatterer sct_move(std::move(sct));
    CHECK(fwd(sct_move) == expected);

    common::Scatterer sct_target(idx_map);
    sct_target = std::move(sct_move);
    CHECK(fwd(sct_target) == expected);
  }
}

// On a single-rank communicator there are no neighbours, so a scatter
// performs no communication and leaves the request as MPI_REQUEST_NULL
void test_scatter_single_rank()
{
  const common::IndexMap map(MPI_COMM_SELF, 4);
  const common::Scatterer sct(map);
  CHECK(sct.local_indices_block().empty());
  CHECK(sct.remote_indices_block().empty());

  std::vector<std::int64_t> send_buffer(4, 0), recv_buffer(4, 0);
  MPI_Request request = MPI_REQUEST_NULL;
  sct.scatter_fwd_begin(send_buffer.data(), recv_buffer.data(), 1, request);
  CHECK(request == MPI_REQUEST_NULL);
  sct.scatter_fwd_end(request);

  sct.scatter_rev_begin(send_buffer.data(), recv_buffer.data(), 1, request);
  CHECK(request == MPI_REQUEST_NULL);
  sct.scatter_rev_end(request);
}

void test_consensus_exchange()
{
  const int mpi_size = dolfinx::MPI::size(MPI_COMM_WORLD);
  const int mpi_rank = dolfinx::MPI::rank(MPI_COMM_WORLD);
  const int size_local = 100;

  // Create some ghost entries on next process
  const int num_ghosts = (mpi_size - 1) * 3;
  std::vector<std::int64_t> ghosts(num_ghosts);
  for (int i = 0; i < num_ghosts; ++i)
    ghosts[i] = (mpi_rank + 1) % mpi_size * size_local + i;

  std::vector<int> global_ghost_owner(ghosts.size(), (mpi_rank + 1) % mpi_size);

  // Create an IndexMap
  std::vector<int> src_ranks = global_ghost_owner;
  std::ranges::sort(src_ranks);
  auto [unique_end, range_end] = std::ranges::unique(src_ranks);
  src_ranks.erase(unique_end, range_end);

  auto dest_ranks0
      = dolfinx::MPI::compute_graph_edges_nbx(MPI_COMM_WORLD, src_ranks);
  auto dest_ranks1
      = dolfinx::MPI::compute_graph_edges_pcx(MPI_COMM_WORLD, src_ranks);
  std::ranges::sort(dest_ranks0);
  std::ranges::sort(dest_ranks1);

  CHECK(dest_ranks0 == dest_ranks1);
}

void test_rank_split()
{
  const int mpi_size = dolfinx::MPI::size(MPI_COMM_WORLD);
  constexpr int size_local = 100;
  const common::IndexMap idx_map
      = create_index_map(MPI_COMM_WORLD, size_local, (mpi_size - 1) * 3);

  {
    auto [dest_local, src_local] = idx_map.rank_type(MPI_COMM_TYPE_SHARED);
    REQUIRE(dest_local.size() <= idx_map.dest().size());
    REQUIRE(src_local.size() <= idx_map.src().size());
  }
}

void test_rank_weights()
{
  const int mpi_size = dolfinx::MPI::size(MPI_COMM_WORLD);
  constexpr int size_local = 100;
  const common::IndexMap idx_map
      = create_index_map(MPI_COMM_WORLD, size_local, (mpi_size - 1) * 3);

  std::vector<std::int32_t> weights_src = idx_map.weights_src();
  std::vector<std::int32_t> weight_dest = idx_map.weights_dest();

  if (mpi_size > 1)
  {
    REQUIRE(weights_src == std::vector<std::int32_t>(1, (mpi_size - 1) * 3));
    REQUIRE(weight_dest == std::vector<std::int32_t>(1, (mpi_size - 1) * 3));
  }
  else
  {
    REQUIRE(weights_src.empty());
    REQUIRE(weight_dest.empty());
  }
}

void test_index_map_preconditions()
{
  // local_size >= 0 and a ghosts/owners length mismatch are checked
  // locally and unconditionally (no MPI collective), in both Developer
  // and Release builds: a mismatch would otherwise be an out-of-bounds
  // access in internal communication setup. Because the check is local
  // only, it is not safe to make it inconsistent across ranks (e.g.
  // valid on rank 0 but not rank 1): that would make the invalid rank
  // throw and leave before entering compute_layout's collectives, while
  // the other ranks proceed into them and hang. Every rank below passes
  // the same (valid or invalid) argument.
  CHECK_THROWS_AS(common::IndexMap(MPI_COMM_WORLD, -1), std::invalid_argument);
  const std::vector<std::int64_t> mismatched_ghosts = {0, 1};
  const std::vector<int> mismatched_owners = {0};
  CHECK_THROWS_AS(
      common::IndexMap(MPI_COMM_WORLD, 1, mismatched_ghosts, mismatched_owners),
      std::invalid_argument);
  const std::array<std::vector<int>, 2> empty_src_dest = {};
  CHECK_THROWS_AS(common::IndexMap(MPI_COMM_WORLD, 1, empty_src_dest,
                                   mismatched_ghosts, mismatched_owners),
                  std::invalid_argument);

  const common::IndexMap map(MPI_COMM_WORLD, 1);
  const std::vector<std::int32_t> valid_indices = {0};
  auto [submap, submap_to_map, owners_changed]
      = common::create_sub_index_map(map, valid_indices);
  CHECK(submap.size_local() == 1);
  CHECK(submap_to_map == valid_indices);
  CHECK_FALSE(owners_changed);
}

// Preconditions that the library checks only when it is compiled with
// assertions on.
void test_index_map_debug_preconditions()
{
  const int mpi_size = dolfinx::MPI::size(MPI_COMM_WORLD);
  const int owner = (dolfinx::MPI::rank(MPI_COMM_WORLD) + 1) % mpi_size;
  const std::vector<std::int64_t> ghosts = {0};
  const std::vector<int> owners = {owner};
  const std::array<std::vector<int>, 2> src_dest = {};
  CHECK_THROWS_AS(common::IndexMap(MPI_COMM_WORLD, 1, src_dest, ghosts, owners),
                  std::invalid_argument);

  if (mpi_size > 1)
  {
    const int rank = dolfinx::MPI::rank(MPI_COMM_WORLD);
    const std::vector<std::int64_t> ghost_owned_locally = {rank};
    const std::vector<int> remote_owner = {(rank + 1) % mpi_size};
    const std::vector<int> destination = {(rank + mpi_size - 1) % mpi_size};
    const std::array<std::vector<int>, 2> invalid_src_dest
        = {remote_owner, destination};
    CHECK_THROWS_AS(
        common::IndexMap(MPI_COMM_WORLD, 1, ghost_owned_locally, remote_owner),
        std::invalid_argument);
    CHECK_THROWS_AS(common::IndexMap(MPI_COMM_WORLD, 1, invalid_src_dest,
                                     ghost_owned_locally, remote_owner),
                    std::invalid_argument);

    const std::vector<std::int64_t> out_of_range_ghost = {mpi_size};
    CHECK_THROWS_AS(common::IndexMap(MPI_COMM_WORLD, 1, invalid_src_dest,
                                     out_of_range_ghost, remote_owner),
                    std::invalid_argument);

    if (mpi_size > 2)
    {
      const std::vector<std::int64_t> ghost_owned_remotely = {remote_owner[0]};
      const std::array<std::vector<int>, 2> mismatched_src_dest
          = {remote_owner, remote_owner};
      CHECK_THROWS_AS(common::IndexMap(MPI_COMM_WORLD, 1, mismatched_src_dest,
                                       ghost_owned_remotely, remote_owner),
                      std::invalid_argument);
    }
  }

  const common::IndexMap map(MPI_COMM_WORLD, 1);
  const std::vector<std::int32_t> duplicate_indices = {0, 0};
  const std::vector<std::int32_t> out_of_range_indices = {1};
  CHECK_THROWS_AS(common::create_sub_index_map(map, duplicate_indices),
                  std::invalid_argument);
  CHECK_THROWS_AS(common::compute_owned_indices(duplicate_indices, map),
                  std::invalid_argument);
  CHECK_THROWS_AS(common::create_sub_index_map(map, out_of_range_indices),
                  std::invalid_argument);
  CHECK_THROWS_AS(common::compute_owned_indices(out_of_range_indices, map),
                  std::invalid_argument);
}

void test_compute_owned_indices()
{
  const int mpi_size = dolfinx::MPI::size(MPI_COMM_WORLD);
  if (mpi_size == 1)
  {
    const common::IndexMap map(MPI_COMM_WORLD, 1);
    const std::vector<std::int32_t> selected;
    CHECK(common::compute_owned_indices(selected, map).empty());
    return;
  }

  const int mpi_rank = dolfinx::MPI::rank(MPI_COMM_WORLD);
  const int owner = (mpi_rank + 1) % mpi_size;
  const std::vector<std::int64_t> ghosts = {owner};
  const std::vector<int> owners = {owner};
  const common::IndexMap map(MPI_COMM_WORLD, 1, ghosts, owners);

  // Each rank selects its only ghost. Its predecessor therefore selects the
  // local entry owned by this rank.
  const std::vector<std::int32_t> selected = {1};
  const std::vector<std::int32_t> expected = {0};
  CHECK(common::compute_owned_indices(selected, map) == expected);
}

void test_local_global_index_conversion()
{
  const common::IndexMap map(MPI_COMM_WORLD, 2);
  std::vector<std::int64_t> global(1);
  const std::vector<std::int32_t> local_two = {0, 1};
  CHECK_THROWS_AS(map.local_to_global(local_two, global),
                  std::invalid_argument);
  if (dolfinx::has_debug())
  {
    const std::vector<std::int32_t> local_negative = {-1};
    const std::vector<std::int32_t> local_out_of_range = {2};
    CHECK_THROWS_AS(map.local_to_global(local_negative, global),
                    std::out_of_range);
    CHECK_THROWS_AS(map.local_to_global(local_out_of_range, global),
                    std::out_of_range);
  }

  // local_to_global accepts a larger output buffer and leaves its tail
  // unchanged.
  std::vector<std::int64_t> global_larger(3, -1);
  map.local_to_global(local_two, global_larger);
  const std::int64_t offset = map.local_range()[0];
  CHECK(global_larger == std::vector<std::int64_t>{offset, offset + 1, -1});

  // global_to_local requires exactly matching input and output sizes.
  std::vector<std::int32_t> local(1);
  const std::vector<std::int64_t> global_two = {0, 1};
  CHECK_THROWS_AS(map.global_to_local(global_two, local),
                  std::invalid_argument);
}
/// Cross-check num_sharing_ranks against IndexMap::index_to_dest_ranks,
/// which lists the sharing ranks of every local index bar the calling
/// rank, for owned and ghost indices alike.
void test_num_sharing_ranks()
{
  const int size = dolfinx::MPI::size(MPI_COMM_WORLD);
  const int rank = dolfinx::MPI::rank(MPI_COMM_WORLD);

  // Each rank owns one index and ghosts its neighbours', so every index
  // is shared by min(size, 3) ranks
  const std::int32_t n = 1;
  std::vector<std::int64_t> ghosts;
  std::vector<int> owners;
  for (int r : {(rank + size - 1) % size, (rank + 1) % size})
  {
    if (r != rank
        and std::ranges::find(ghosts, static_cast<std::int64_t>(r))
                == ghosts.end())
    {
      ghosts.push_back(r);
      owners.push_back(r);
    }
  }
  const common::IndexMap map(MPI_COMM_WORLD, n, ghosts, owners);

  const std::int32_t num_local = map.size_local() + map.num_ghosts();
  std::vector<std::int32_t> indices(num_local);
  std::iota(indices.begin(), indices.end(), 0);

  std::vector<std::int32_t> count = common::num_sharing_ranks(map, indices, 1);
  REQUIRE(count.size() == static_cast<std::size_t>(num_local));

  auto [data, offsets] = map.index_to_dest_ranks();
  REQUIRE(offsets.size() == static_cast<std::size_t>(num_local) + 1);
  for (std::int32_t i = 0; i < num_local; ++i)
    CHECK(count[i] == offsets[i + 1] - offsets[i] + 1);

  // Reusing an existing Scatterer must give the same answer
  common::Scatterer sc(map);
  std::vector<std::int32_t> count_sc
      = common::num_sharing_ranks(map, sc, indices, 1);
  CHECK(count_sc == count);

  // A block size unrolls each block into bs consecutive entries, which
  // share the count of their block
  const int bs = 3;
  std::vector<std::int32_t> unrolled(bs * num_local);
  std::iota(unrolled.begin(), unrolled.end(), 0);
  std::vector<std::int32_t> count_bs
      = common::num_sharing_ranks(map, unrolled, bs);
  for (std::int32_t i = 0; i < bs * num_local; ++i)
    CHECK(count_bs[i] == count[i / bs]);

  // The indices above are all shared alike, so a per-index count is
  // indistinguishable from a constant. A star pattern is not.
  std::vector<std::int64_t> star_ghosts;
  std::vector<int> star_owners;
  if (rank != 0)
  {
    star_ghosts.push_back(0);
    star_owners.push_back(0);
  }
  const common::IndexMap star(MPI_COMM_WORLD, 1, star_ghosts, star_owners);
  const std::int32_t num_star = star.size_local() + star.num_ghosts();
  std::vector<std::int32_t> star_indices(num_star);
  std::iota(star_indices.begin(), star_indices.end(), 0);
  std::vector<std::int32_t> star_count
      = common::num_sharing_ranks(star, star_indices, 1);
  if (rank == 0)
    CHECK(star_count[0] == size);
  else
  {
    CHECK(star_count[0] == 1);
    CHECK(star_count[1] == size);
  }

  // Precondition violations, on every rank together
  CHECK_THROWS_AS(common::num_sharing_ranks(map, indices, 0),
                  std::invalid_argument);
  CHECK_THROWS_AS(common::num_sharing_ranks(map, indices, -1),
                  std::invalid_argument);
  const std::vector<std::int32_t> past_end{num_local};
  CHECK_THROWS_AS(common::num_sharing_ranks(map, past_end, 1),
                  std::out_of_range);
  const std::vector<std::int32_t> negative{-1};
  CHECK_THROWS_AS(common::num_sharing_ranks(map, negative, 1),
                  std::out_of_range);
  CHECK_THROWS_AS(common::num_sharing_ranks(map, negative, bs),
                  std::out_of_range);
}

} // namespace

TEST_CASE("Scatter forward using IndexMap", "[index_map_scatter_fwd]")
{
  auto n = GENERATE(1, 5, 10);
  auto use_dtype = GENERATE(false, true);
  CHECK_NOTHROW(test_scatter_fwd(n, use_dtype));
}

TEST_CASE("Scatter reverse using IndexMap", "[index_map_scatter_rev]")
{
  auto use_dtype = GENERATE(false, true);
  CHECK_NOTHROW(test_scatter_rev(use_dtype));
}

TEST_CASE("Scatter with a copied and a moved Scatterer", "[index_map_scatter]")
{
  CHECK_NOTHROW(test_scatter_copy_move());
}

TEST_CASE("Scatter on a single rank", "[index_map_scatter]")
{
  CHECK_NOTHROW(test_scatter_single_rank());
}

TEST_CASE("Scatter with an isolated rank", "[index_map_scatter]")
{
  CHECK_NOTHROW(test_scatter_with_isolated_rank());
}

TEST_CASE("Communication graph edges via consensus "
          "exchange",
          "[consensus_exchange]")
{
  CHECK_NOTHROW(test_consensus_exchange());
}

TEST_CASE("Split IndexMap communicator by type", "[index_map_comm_split]")
{
  CHECK_NOTHROW(test_rank_split());
}

TEST_CASE("IndexMap stats", "[index_map_stats]")
{
  CHECK_NOTHROW(test_rank_weights());
}

TEST_CASE("IndexMap preconditions", "[index_map_preconditions]")
{
  CHECK_NOTHROW(test_index_map_preconditions());
}

TEST_CASE("IndexMap debug preconditions", "[index_map_debug_preconditions]")
{
  if (!dolfinx::has_debug())
    SKIP("Preconditions are checked only by debug builds of the library.");
  CHECK_NOTHROW(test_index_map_debug_preconditions());
}

TEST_CASE("Compute owned IndexMap indices", "[index_map_owned_indices]")
{
  CHECK_NOTHROW(test_compute_owned_indices());
}

TEST_CASE("IndexMap local/global conversions", "[index_map_conversions]")
{
  CHECK_NOTHROW(test_local_global_index_conversion());
}

TEST_CASE("Number of sharing ranks", "[index_map_num_sharing_ranks]")
{
  CHECK_NOTHROW(test_num_sharing_ranks());
}
