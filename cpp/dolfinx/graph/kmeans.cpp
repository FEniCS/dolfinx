// Copyright (C) 2026 Garth N. Wells
//
// This file is part of DOLFINx (https://www.fenicsproject.org)
//
// SPDX-License-Identifier:    LGPL-3.0-or-later

#include "kmeans.h"
#include "sfc.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <dolfinx/common/MPI.h>
#include <dolfinx/common/Timer.h>
#include <limits>
#include <numeric>
#include <optional>
#include <span>
#include <utility>
#include <vector>

using namespace dolfinx;

namespace
{
/// Largest partition weight relative to the average to aim for.
constexpr double balance_tol = 1.02;

/// Largest partition weight relative to the average that is accepted.
constexpr double balance_max = 1.05;

/// Average number of points per partition used to move the centres.
constexpr std::int64_t sample_per_part = 500;

/// Number of iterations in which centres move.
constexpr int num_move = 60;

/// Maximum number of iterations that only improve the balance.
constexpr int num_balance = 60;

/// Number of points in a block.
constexpr std::size_t block_size = 64;

/// Number of blocks in a group of blocks.
constexpr std::size_t group_size = 32;

/// Axis-aligned bounding box.
struct Box
{
  std::array<double, 3> x0
      = {std::numeric_limits<double>::max(), std::numeric_limits<double>::max(),
         std::numeric_limits<double>::max()};
  std::array<double, 3> x1 = {std::numeric_limits<double>::lowest(),
                              std::numeric_limits<double>::lowest(),
                              std::numeric_limits<double>::lowest()};

  void add(const Box& b)
  {
    for (int d = 0; d < 3; ++d)
    {
      x0[d] = std::min(x0[d], b.x0[d]);
      x1[d] = std::max(x1[d], b.x1[d]);
    }
  }
};

/// Points in blocks of nearby points, with bounding boxes. Coordinates
/// have three components, with trailing zeros if gdim < 3.
struct Points
{
  std::vector<std::int32_t> index; // Index of each point in the input
  std::array<std::vector<double>, 3> x;
  std::vector<double> weight;
  std::vector<Box> block;
  std::vector<Box> group;
  Box all;
};

/// Partition centres. The distance of a point to a centre is the squared
/// Euclidean distance plus the offset.
struct Centres
{
  std::array<std::vector<double>, 3> x;
  std::vector<double> offset;
};

/// @brief Create Points from the points `index`, which should be ordered
/// such that consecutive points are close to each other.
Points create_points(std::span<const double> x, int gdim,
                     std::optional<std::span<const std::int32_t>> weights,
                     std::vector<std::int32_t> index)
{
  Points p;
  const std::size_t n = index.size();
  p.weight.resize(n);
  for (std::size_t i = 0; i < n; ++i)
    p.weight[i] = weights ? (*weights)[index[i]] : 1;
  for (int d = 0; d < 3; ++d)
  {
    p.x[d].resize(n, 0);
    if (d < gdim)
    {
      for (std::size_t i = 0; i < n; ++i)
        p.x[d][i] = x[gdim * index[i] + d];
    }
  }

  for (std::size_t i0 = 0; i0 < n; i0 += block_size)
  {
    Box b;
    for (int d = 0; d < 3; ++d)
    {
      auto [x0, x1] = std::ranges::minmax(
          std::span(p.x[d]).subspan(i0, std::min(block_size, n - i0)));
      b.x0[d] = x0;
      b.x1[d] = x1;
    }
    if (p.block.size() % group_size == 0)
      p.group.push_back(Box());
    p.block.push_back(b);
    p.group.back().add(b);
    p.all.add(b);
  }
  p.index = std::move(index);
  return p;
}

/// @brief Find the centres that can be the closest centre of a point in
/// a box.
/// @param[in] c Centres.
/// @param[in] candidates Centres to consider. Must not be empty.
/// @param[in] box Bounding box.
/// @param[out] out Subset of `candidates`, in the same order.
/// @param[in,out] lower Work array.
void find_candidates(const Centres& c, std::span<const std::int32_t> candidates,
                     const Box& box, std::vector<std::int32_t>& out,
                     std::vector<double>& lower)
{
  // A centre is not a candidate if its smallest distance to the box is
  // larger than the largest distance of another centre
  double upper = std::numeric_limits<double>::max();
  lower.resize(candidates.size());
  for (std::size_t k = 0; k < candidates.size(); ++k)
  {
    const std::int32_t i = candidates[k];
    double min2 = 0;
    double max2 = 0;
    for (int d = 0; d < 3; ++d)
    {
      const double a = c.x[d][i] - box.x0[d];
      const double b = box.x1[d] - c.x[d][i];
      const double r = std::max({-a, -b, 0.0});
      const double s = std::max(a, b);
      min2 += r * r;
      max2 += s * s;
    }
    lower[k] = min2 + c.offset[i];
    upper = std::min(upper, max2 + c.offset[i]);
  }

  // Allow for rounding errors, to never exclude all centres
  upper += 1e-12 * std::abs(upper);
  out.clear();
  for (std::size_t k = 0; k < candidates.size(); ++k)
  {
    if (lower[k] <= upper)
      out.push_back(candidates[k]);
  }
}

/// @brief Find the closest centre of each point.
/// @param[in] p Points.
/// @param[in] c Centres.
/// @param[in] fn Function called for each block as `fn(i0, closest,
/// distance2)`, with the index of the first point, and the closest
/// centre and squared Euclidean distance to it for each point.
template <typename F>
void assign(const Points& p, const Centres& c, F fn)
{
  if (p.index.empty())
    return;

  std::vector<std::int32_t> all(c.offset.size());
  std::iota(all.begin(), all.end(), 0);
  std::vector<double> work;
  std::vector<std::int32_t> cand_rank, cand_group, cand;
  find_candidates(c, all, p.all, cand_rank, work);

  std::array<double, block_size> best;
  std::array<double, block_size> dist2 = {};
  std::array<std::int32_t, block_size> closest = {};
  for (std::size_t b = 0; b < p.block.size(); ++b)
  {
    if (b % group_size == 0)
      find_candidates(c, cand_rank, p.group[b / group_size], cand_group, work);
    find_candidates(c, cand_group, p.block[b], cand, work);

    const std::size_t i0 = b * block_size;
    const std::size_t n = std::min(block_size, p.index.size() - i0);
    const double* x0 = p.x[0].data() + i0;
    const double* x1 = p.x[1].data() + i0;
    const double* x2 = p.x[2].data() + i0;
    best.fill(std::numeric_limits<double>::max());
    for (std::int32_t i : cand)
    {
      const double c0 = c.x[0][i];
      const double c1 = c.x[1][i];
      const double c2 = c.x[2][i];
      const double offset = c.offset[i];
      for (std::size_t j = 0; j < n; ++j)
      {
        const double r0 = x0[j] - c0;
        const double r1 = x1[j] - c1;
        const double r2 = x2[j] - c2;
        const double d2 = r0 * r0 + r1 * r1 + r2 * r2;
        const bool closer = d2 + offset < best[j];
        best[j] = closer ? d2 + offset : best[j];
        dist2[j] = closer ? d2 : dist2[j];
        closest[j] = closer ? i : closest[j];
      }
    }
    fn(i0, std::span<const std::int32_t>(closest.data(), n),
       std::span<const double>(dist2.data(), n));
  }
}
} // namespace

//-----------------------------------------------------------------------------
std::vector<int>
graph::partition_kmeans(MPI_Comm comm, int nparts, std::span<const double> x,
                        int gdim,
                        std::optional<std::span<const std::int32_t>> weights)
{
  common::Timer timer("Compute k-means partition of points");

  // Initial partition. Also checks the input.
  std::vector<int> part = partition_sfc_hilbert(comm, nparts, x, gdim, weights);
  if (nparts == 1)
    return part;

  // Order points along a curve, to get blocks of nearby points
  const std::size_t num_points = part.size();
  std::vector<std::int32_t> order(num_points);
  {
    const std::vector<std::int32_t> map = reorder_sfc_hilbert(x, gdim);
    for (std::size_t i = 0; i < num_points; ++i)
      order[map[i]] = static_cast<std::int32_t>(i);
  }
  const Points points = create_points(x, gdim, weights, std::move(order));

  auto sum = [comm](std::vector<double>& v)
  {
    int err = MPI_Allreduce(MPI_IN_PLACE, v.data(), v.size(), MPI_DOUBLE,
                            MPI_SUM, comm);
    dolfinx::MPI::check_error(comm, err);
  };

  // For each partition: weight, weighted sum of coordinates, and
  // weighted sum of squared distances to the centre
  constexpr int width = 5;
  std::vector<double> data(width * nparts);
  auto add = [&data](const Points& p, std::size_t i, std::int32_t c, double d2)
  {
    const double w = p.weight[i];
    double* v = data.data() + width * c;
    v[0] += w;
    v[1] += w * p.x[0][i];
    v[2] += w * p.x[1][i];
    v[3] += w * p.x[2][i];
    v[4] += w * d2;
  };

  // Weight of the largest partition relative to the average
  auto imbalance = [&data, nparts]()
  {
    double total = 0;
    double max = 0;
    for (int i = 0; i < nparts; ++i)
    {
      total += data[width * i];
      max = std::max(max, data[width * i]);
    }
    return total > 0 ? max * nparts / total : 1.0;
  };

  // Initial centres
  Centres centres;
  centres.offset.resize(nparts, 0);
  std::ranges::fill(centres.x, std::vector<double>(nparts, 0));
  auto move_centres = [&centres, &data, nparts]()
  {
    for (int i = 0; i < nparts; ++i)
    {
      const double* v = data.data() + width * i;
      if (v[0] > 0)
      {
        for (int d = 0; d < 3; ++d)
          centres.x[d][i] = v[1 + d] / v[0];
      }
    }
  };
  for (std::size_t i = 0; i < num_points; ++i)
    add(points, i, part[points.index[i]], 0);
  const std::int64_t num_local = num_points;
  std::int64_t num_global = 0;
  int err
      = MPI_Allreduce(&num_local, &num_global, 1, MPI_INT64_T, MPI_SUM, comm);
  dolfinx::MPI::check_error(comm, err);
  sum(data);
  const double imbalance0 = imbalance();
  move_centres();

  // Mean squared distance to the centre, which is a measure of the size
  // of a partition
  std::vector<double> size2(nparts, 0);

  // Increase the offset (distance) of large partitions, and decrease it
  // for small ones. For a cube-shaped partition with side h and
  // neighbours on all sides, a change e of the offset changes the
  // relative volume by gdim * e / h^2, and the mean squared distance to
  // the centre is gdim * h^2 / 12. This does not hold if the density of
  // points varies, so the step is increased while a partition stays too
  // large or too small, and decreased when this changes.
  std::vector<double> step(nparts, 0.6);
  std::vector<double> diff(nparts, 0);
  auto update_offsets = [&centres, &data, &size2, &step, &diff, nparts, gdim]()
  {
    double total = 0;
    for (int i = 0; i < nparts; ++i)
      total += data[width * i];
    for (int i = 0; i < nparts; ++i)
    {
      const double* v = data.data() + width * i;
      if (v[0] > 0)
        size2[i] = v[4] / v[0];
      const double diff0 = std::exchange(
          diff[i], std::clamp(v[0] * nparts / total - 1, -1.0, 1.0));
      step[i]
          = std::clamp(step[i] * (diff0 * diff[i] < 0 ? 0.5 : 1.2), 0.1, 4.0);
      centres.offset[i] += step[i] * 12.0 / (gdim * gdim) * size2[i] * diff[i];
    }
  };

  // Move the centres, using a sample of the points
  {
    const std::int64_t stride
        = std::max<std::int64_t>(1, num_global / (sample_per_part * nparts));
    std::vector<std::int32_t> index;
    for (std::size_t i = dolfinx::MPI::rank(comm) % stride; i < num_points;
         i += stride)
      index.push_back(points.index[i]);
    const Points sample = create_points(x, gdim, weights, std::move(index));
    for (int k = 0; k < num_move; ++k)
    {
      std::ranges::fill(data, 0);
      assign(sample, centres,
             [&](std::size_t i0, auto closest, auto dist2)
             {
               for (std::size_t j = 0; j < closest.size(); ++j)
                 add(sample, i0 + j, closest[j], dist2[j]);
             });
      sum(data);
      update_offsets();
      move_centres();
    }
  }

  // Improve the balance, using all points
  double best = std::numeric_limits<double>::max();
  std::vector<int> part_new(num_points);
  std::vector<int> part_best;
  for (int k = 0; k < num_balance; ++k)
  {
    std::ranges::fill(data, 0);
    assign(points, centres,
           [&](std::size_t i0, auto closest, auto dist2)
           {
             for (std::size_t j = 0; j < closest.size(); ++j)
             {
               add(points, i0 + j, closest[j], dist2[j]);
               part_new[points.index[i0 + j]] = closest[j];
             }
           });
    sum(data);
    if (double r = imbalance(); r < best)
    {
      best = r;
      part_best = part_new;
    }
    if (best <= balance_tol)
      break;
    update_offsets();
  }

  // All ranks have the same data, and so take the same decision
  return best <= std::max(balance_max, imbalance0) ? part_best : part;
}
//-----------------------------------------------------------------------------
