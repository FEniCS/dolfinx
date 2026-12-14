// Copyright (C) 2017-2026 Chris N. Richardson and Garth N. Wells
//
// This file is part of DOLFINx (https://www.fenicsproject.org)
//
// SPDX-License-Identifier:    LGPL-3.0-or-later

#pragma once

#include "array.h"
#include "caster_mpi.h"
#include <algorithm>
#include <array>
#include <boost/multiprecision/cpp_bin_float.hpp>
#include <concepts>
#include <cstdint>
#include <dolfinx/geometry/BoundingBoxTree.h>
#include <dolfinx/geometry/gjk.h>
#include <dolfinx/geometry/utils.h>
#include <dolfinx/graph/AdjacencyList.h>
#include <dolfinx/mesh/Mesh.h>
#include <format>
#include <iterator>
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>
#include <optional>
#include <ranges>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace dolfinx_wrappers
{
namespace nb = nanobind;

/// Number of points in an array assumed to hold 3D point coordinates,
/// either as a single point (shape (3,)) or a list of points (shape
/// (num_points, 3)). Throws if the array shape is not consistent with
/// that assumption.
template <typename T>
std::size_t num_points_3d(const nb::ndarray<const T, nb::c_contig>& x,
                          std::string_view name)
{
  if (x.ndim() == 1 and x.shape(0) == 3)
    return 1;
  else if (x.ndim() == 2 and x.shape(1) == 3)
    return x.shape(0);
  else
  {
    throw std::invalid_argument(
        std::format("{} must have shape (3,) or (num_points, 3).", name));
  }
}

/// Higher-precision type for GJK internal computations: `double` for
/// `float`, 80-bit extended for `double`.
template <std::floating_point T>
using extended_precision_t
    = std::conditional_t<std::is_same_v<T, float>, double,
                         boost::multiprecision::cpp_bin_float_double_extended>;

/// Declare geometry-related objects (BoundingBoxTree, PointOwnershipData) and
/// functions for a given scalar type
/// @param m The nanobind module
/// @param type String representation of the scalar type (e.g., "float64",
/// "float32")
template <typename T>
void declare_bbtree(nb::module_& m, std::string_view type)
{
  // dolfinx::geometry::BoundingBoxTree
  std::string pyclass_name = std::string("BoundingBoxTree_").append(type);
  nb::class_<dolfinx::geometry::BoundingBoxTree<T>>(m, pyclass_name.c_str())
      .def(
          "__init__",
          [](dolfinx::geometry::BoundingBoxTree<T>* bbt,
             const dolfinx::mesh::Mesh<T>& mesh, int dim, double padding,
             std::optional<
                 nb::ndarray<const std::int32_t, nb::ndim<1>, nb::c_contig>>
                 entities)
          {
            std::optional<std::span<const std::int32_t>> ents
                = entities ? std::span<const std::int32_t>(
                                 entities->data(),
                                 entities->data() + entities->size())
                           : std::optional<std::span<const std::int32_t>>(
                                 std::nullopt);
            new (bbt)
                dolfinx::geometry::BoundingBoxTree<T>(mesh, dim, padding, ents);
          },
          nb::arg("mesh"), nb::arg("dim"), nb::arg("padding"),
          nb::arg("entities").none())
      .def_prop_ro("num_bboxes",
                   &dolfinx::geometry::BoundingBoxTree<T>::num_bboxes)
      .def_prop_ro(
          "bbox_coordinates",
          [](dolfinx::geometry::BoundingBoxTree<T>& self)
          {
            std::span<T> bbox_coordinates = self.bbox_coordinates();
            return nb::ndarray<T, nb::shape<-1, 3>, nb::numpy>(
                bbox_coordinates.data(), {bbox_coordinates.size() / 3, 3});
          },
          nb::rv_policy::reference_internal,
          "Return coordinates of bounding boxes."
          "Row `2*ibbox` and `2*ibbox+1` correspond "
          "to the lower and upper corners of bounding box `ibbox`.")
      .def(
          "get_bbox",
          [](const dolfinx::geometry::BoundingBoxTree<T>& self, std::size_t i)
          {
            std::array<T, 6> bbox = self.get_bbox(i);
            return nb::ndarray<T, nb::shape<2, 3>, nb::numpy>(bbox.data())
                .cast();
          },
          nb::arg("i"))
      .def("__repr__", &dolfinx::geometry::BoundingBoxTree<T>::str)
      .def(
          "create_global_tree",
          [](const dolfinx::geometry::BoundingBoxTree<T>& self,
             MPICommWrapper comm)
          { return self.create_global_tree(comm.get()); },
          nb::arg("comm"));

  m.def(
      "compute_collisions_points",
      [](const dolfinx::geometry::BoundingBoxTree<T>& tree,
         nb::ndarray<const T, nb::shape<3>, nb::c_contig> points)
      {
        return dolfinx::geometry::compute_collisions<T>(
            tree, std::span(points.data(), 3));
      },
      nb::arg("tree"), nb::arg("points"));
  m.def(
      "compute_collisions_points",
      [](const dolfinx::geometry::BoundingBoxTree<T>& tree,
         nb::ndarray<const T, nb::shape<-1, 3>, nb::c_contig> points)
      {
        return dolfinx::geometry::compute_collisions<T>(
            tree, std::span(points.data(), points.size()));
      },
      nb::arg("tree"), nb::arg("points"));
  m.def(
      "compute_collisions_trees",
      [](const dolfinx::geometry::BoundingBoxTree<T>& treeA,
         const dolfinx::geometry::BoundingBoxTree<T>& treeB)
      {
        std::vector coll
            = dolfinx::geometry::compute_collisions<T>(treeA, treeB);
        return dolfinx_wrappers::as_nbarray(std::move(coll),
                                            {coll.size() / 2, 2});
      },
      nb::arg("tree0"), nb::arg("tree1"));
  m.def(
      "compute_closest_entity",
      [](const dolfinx::geometry::BoundingBoxTree<T>& tree,
         const dolfinx::geometry::BoundingBoxTree<T>& midpoint_tree,
         const dolfinx::mesh::Mesh<T>& mesh,
         nb::ndarray<const T, nb::shape<3>, nb::c_contig> points)
      {
        return dolfinx_wrappers::as_nbarray(
            dolfinx::geometry::compute_closest_entity<T>(
                tree, midpoint_tree, mesh,
                std::span(points.data(), points.size())));
      },
      nb::arg("tree"), nb::arg("midpoint_tree"), nb::arg("mesh"),
      nb::arg("points"));
  m.def(
      "compute_closest_entity",
      [](const dolfinx::geometry::BoundingBoxTree<T>& tree,
         const dolfinx::geometry::BoundingBoxTree<T>& midpoint_tree,
         const dolfinx::mesh::Mesh<T>& mesh,
         nb::ndarray<const T, nb::shape<-1, 3>, nb::c_contig> points)
      {
        return dolfinx_wrappers::as_nbarray(
            dolfinx::geometry::compute_closest_entity<T>(
                tree, midpoint_tree, mesh,
                std::span(points.data(), points.size())));
      },
      nb::arg("tree"), nb::arg("midpoint_tree"), nb::arg("mesh"),
      nb::arg("points"));
  m.def(
      "create_midpoint_tree",
      [](const dolfinx::mesh::Mesh<T>& mesh, int tdim,
         nb::ndarray<const std::int32_t, nb::ndim<1>, nb::c_contig> entities)
      {
        return dolfinx::geometry::create_midpoint_tree(
            mesh, tdim,
            std::span<const std::int32_t>(entities.data(), entities.size()));
      },
      nb::arg("mesh"), nb::arg("tdim"), nb::arg("entities"));
  m.def(
      "compute_colliding_cells",
      [](const dolfinx::mesh::Mesh<T>& mesh,
         const dolfinx::graph::AdjacencyList<int>& candidate_cells,
         nb::ndarray<const T, nb::shape<3>, nb::c_contig> points)
      {
        return dolfinx::geometry::compute_colliding_cells<T>(
            mesh, candidate_cells, std::span(points.data(), points.size()));
      },
      nb::arg("mesh"), nb::arg("candidate_cells"), nb::arg("points"));
  m.def(
      "compute_colliding_cells",
      [](const dolfinx::mesh::Mesh<T>& mesh,
         const dolfinx::graph::AdjacencyList<int>& candidate_cells,
         nb::ndarray<const T, nb::shape<-1, 3>, nb::c_contig> points)
      {
        return dolfinx::geometry::compute_colliding_cells<T>(
            mesh, candidate_cells, std::span(points.data(), points.size()));
      },
      nb::arg("mesh"), nb::arg("candidate_cells"), nb::arg("points"));

  std::string gjk_name = std::string("compute_distance_gjk_").append(type);
  m.def(
      gjk_name.c_str(),
      [](nb::ndarray<const T, nb::c_contig> p,
         nb::ndarray<const T, nb::c_contig> q, bool extended_precision,
         int max_iterations)
      {
        if (max_iterations <= 0)
          throw std::invalid_argument("max_iterations must be >= 1.");
        std::size_t p_s0 = num_points_3d(p, "p");
        std::size_t q_s0 = num_points_3d(q, "q");
        std::span<const T> _p(p.data(), 3 * p_s0), _q(q.data(), 3 * q_s0);
        auto [d, converged]
            = extended_precision
                  ? dolfinx::geometry::compute_distance_gjk<
                        extended_precision_t<T>>(_p, _q, max_iterations)
                  : dolfinx::geometry::compute_distance_gjk<T>(_p, _q,
                                                               max_iterations);
        return nb::make_tuple(
            nb::ndarray<T, nb::numpy>(d.data(), {d.size()}).cast(), converged);
      },
      nb::arg("p"), nb::arg("q"), nb::arg("extended_precision"),
      nb::arg("max_iterations"));

  std::string gjks_name = std::string("compute_distances_gjk_").append(type);
  m.def(
      gjks_name.c_str(),
      [](const std::vector<nb::ndarray<const T, nb::c_contig>>& bodies,
         nb::ndarray<const T, nb::c_contig> q, int num_threads,
         bool extended_precision, int max_iterations)
      {
        std::size_t q_s0 = num_points_3d(q, "q");
        std::span<const T> _q(q.data(), 3 * q_s0);

        std::vector<std::span<const T>> _bodies;
        _bodies.reserve(bodies.size());

        std::ranges::transform(
            bodies, std::back_inserter(_bodies),
            [](auto& body)
            {
              std::size_t body_s0 = num_points_3d(body, "body");
              return std::span<const T>(body.data(), 3 * body_s0);
            });

        auto [distances, converged]
            = extended_precision
                  ? dolfinx::geometry::compute_distances_gjk<
                        extended_precision_t<T>>(_bodies, _q, num_threads,
                                                 max_iterations)
                  : dolfinx::geometry::compute_distances_gjk<T>(
                        _bodies, _q, num_threads, max_iterations);
        std::size_t num_bodies = converged.size();
        return nb::make_tuple(
            dolfinx_wrappers::as_nbarray(std::move(distances), {num_bodies, 3}),
            dolfinx_wrappers::as_nbarray(std::move(converged)));
      },
      nb::arg("bodies"), nb::arg("q"), nb::arg("num_threads"),
      nb::arg("extended_precision"), nb::arg("max_iterations"));

  m.def(
      "squared_distance",
      [](const dolfinx::mesh::Mesh<T>& mesh, int dim,
         nb::ndarray<const std::int32_t, nb::ndim<1>, nb::c_contig> indices,
         nb::ndarray<const T, nb::c_contig> points)
      {
        std::size_t p_s0 = num_points_3d(points, "points");
        std::span<const T> _p(points.data(), 3 * p_s0);
        return dolfinx_wrappers::as_nbarray(
            dolfinx::geometry::squared_distance<T>(
                mesh, dim, std::span(indices.data(), indices.size()), _p));
      },
      nb::arg("mesh"), nb::arg("dim"), nb::arg("indices"), nb::arg("points"));
  m.def(
      "determine_point_ownership",
      [](const dolfinx::mesh::Mesh<T>& mesh,
         nb::ndarray<const T, nb::c_contig> points, T padding,
         std::optional<
             nb::ndarray<const std::int32_t, nb::ndim<1>, nb::c_contig>>
             cells,
         bool find_closest_cell)
      {
        std::size_t p_s0 = num_points_3d(points, "points");
        std::span<const T> _p(points.data(), 3 * p_s0);
        if (cells.has_value())
        {
          return dolfinx::geometry::determine_point_ownership<T>(
              mesh, _p, padding, std::span(cells->data(), cells->size()),
              find_closest_cell);
        }
        else
        {
          return dolfinx::geometry::determine_point_ownership<T>(
              mesh, _p, padding, std::nullopt, find_closest_cell);
        }
      },
      nb::arg("mesh"), nb::arg("points"), nb::arg("padding"),
      nb::arg("cells").none(), nb::arg("find_closest_cell"),
      "Compute point ownership data for mesh-points pair.");

  std::string pod_pyclass_name
      = std::string("PointOwnershipData_").append(type);
  nb::class_<dolfinx::geometry::PointOwnershipData<T>>(m,
                                                       pod_pyclass_name.c_str())
      .def(
          "__init__",
          [](dolfinx::geometry::PointOwnershipData<T>* self,
             nb::ndarray<const std::int32_t, nb::ndim<1>, nb::c_contig>
                 src_owner,
             nb::ndarray<const std::int32_t, nb::ndim<1>, nb::c_contig>
                 dest_owners,
             nb::ndarray<const T, nb::ndim<1>, nb::c_contig> dest_points,
             nb::ndarray<const std::int32_t, nb::ndim<1>, nb::c_contig>
                 dest_cells)
          {
            new (self) dolfinx::geometry::PointOwnershipData<T>{
                .src_owner = std::vector(src_owner.data(),
                                         src_owner.data() + src_owner.size()),
                .dest_owners
                = std::vector(dest_owners.data(),
                              dest_owners.data() + dest_owners.size()),
                .dest_points
                = std::vector(dest_points.data(),
                              dest_points.data() + dest_points.size()),
                .dest_cells = std::vector(
                    dest_cells.data(), dest_cells.data() + dest_cells.size())};
          },
          nb::arg("src_owner"), nb::arg("dest_owners"), nb::arg("dest_points"),
          nb::arg("dest_cells"))
      .def_prop_ro(
          "src_owner",
          [](const dolfinx::geometry::PointOwnershipData<T>& self)
          {
            return nb::ndarray<const std::int32_t, nb::ndim<1>, nb::numpy>(
                self.src_owner.data(), {self.src_owner.size()});
          },
          nb::rv_policy::reference_internal)
      .def_prop_ro(
          "dest_owners",
          [](const dolfinx::geometry::PointOwnershipData<T>& self)
          {
            return nb::ndarray<const std::int32_t, nb::ndim<1>, nb::numpy>(
                self.dest_owners.data(), {self.dest_owners.size()});
          },
          nb::rv_policy::reference_internal)
      .def_prop_ro(
          "dest_points",
          [](const dolfinx::geometry::PointOwnershipData<T>& self)
          {
            return nb::ndarray<const T, nb::shape<-1, 3>, nb::numpy>(
                self.dest_points.data(), {self.dest_points.size() / 3, 3});
          },
          nb::rv_policy::reference_internal, "Destination point")
      .def_prop_ro(
          "dest_cells",
          [](const dolfinx::geometry::PointOwnershipData<T>& self)
          {
            return nb::ndarray<const std::int32_t, nb::numpy>(
                self.dest_cells.data(), {self.dest_cells.size()});
          },
          nb::rv_policy::reference_internal);
}

} // namespace dolfinx_wrappers
