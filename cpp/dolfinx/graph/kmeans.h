// Copyright (C) 2026 Garth N. Wells
//
// This file is part of DOLFINx (https://www.fenicsproject.org)
//
// SPDX-License-Identifier:    LGPL-3.0-or-later

#pragma once

#include <cstdint>
#include <mpi.h>
#include <optional>
#include <span>
#include <vector>

/// @file kmeans.h
/// @brief Point partitioning by balanced k-means clustering.

namespace dolfinx::graph
{
/// @brief Partition points into `nparts` compact groups using balanced
/// k-means clustering.
///
/// Starting from ::partition_sfc_hilbert, each point is assigned to the
/// closest partition centre, and each centre is moved to the centroid of
/// its points, repeatedly. An offset that is added to the squared
/// distance to each centre is adjusted to balance the partitions.
/// Partitions have smaller interfaces than from ::partition_sfc_hilbert,
/// but take longer to compute.
///
/// The weight of the largest partition is normally at most 2% above the
/// average, and at most 5%. If this cannot be reached, e.g. if the
/// density of the points varies strongly, the partition from
/// ::partition_sfc_hilbert is returned.
///
/// @note Collective.
///
/// @note There is no graph, so this assigns exactly one destination per
/// point. mesh::create_mesh adds ghost cells, if requested.
///
/// @param[in] comm MPI communicator that the points are distributed
/// across.
/// @param[in] nparts Number of partitions to divide the points into.
/// @param[in] x Point coordinates, row-major with `gdim` columns.
/// @param[in] gdim Number of coordinate components per point. Must be
/// 1, 2 or 3.
/// @param[in] weights Point weights, one entry per row of `x`. Each
/// weight must be positive. If `std::nullopt`, points are treated as
/// having equal weight.
/// @return Destination rank for each point, one entry per row of `x`.
std::vector<int>
partition_kmeans(MPI_Comm comm, int nparts, std::span<const double> x, int gdim,
                 std::optional<std::span<const std::int32_t>> weights
                 = std::nullopt);
} // namespace dolfinx::graph
