// Copyright (C) 2020-2026 Chris Richardson and Jørgen S. Dokken
// Copyright (C) 2026 Garth N. Wells
//
// This file is part of DOLFINx (https://www.fenicsproject.org)
//
// SPDX-License-Identifier:    LGPL-3.0-or-later

#pragma once

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <dolfinx/common/math.h>
#include <dolfinx/common/threading.h>
#include <iterator>
#include <limits>
#include <ranges>
#include <spdlog/spdlog.h>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace dolfinx::geometry
{

namespace impl_gjk
{

/// @brief Scalar type for internal GJK computations: `T`, or `double`
/// if `T` is less precise.
template <std::floating_point T>
using scalar_t = std::conditional_t<(std::numeric_limits<T>::digits
                                     < std::numeric_limits<double>::digits),
                                    double, T>;

/// @brief Dot product of vectors a and b, both size 3.
/// @param a Vector of size 3
/// @param b Vector of size 3
/// @returns a.b
template <typename Vec>
Vec::value_type dot3(const Vec& a, const Vec& b)
{
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

/// @brief Vertex `i` of a simplex.
template <typename T>
std::array<T, 3> vertex(const std::array<T, 12>& s, int i)
{
  return {s[3 * i], s[3 * i + 1], s[3 * i + 2]};
}

/// @brief a - b.
template <typename T>
std::array<T, 3> sub3(const std::array<T, 3>& a, const std::array<T, 3>& b)
{
  return {a[0] - b[0], a[1] - b[1], a[2] - b[2]};
}

/// @brief Twice the signed area of triangle (a, b, c) projected onto
/// the coordinate plane (j, k).
template <typename T>
T area2(const std::array<T, 3>& a, const std::array<T, 3>& b,
        const std::array<T, 3>& c, int j, int k)
{
  return (b[j] - a[j]) * (c[k] - a[k]) - (b[k] - a[k]) * (c[j] - a[j]);
}

/// @brief Normal (v1 - v0) x (v2 - v0) of triangle (v0, v1, v2).
///
/// Computed from the two shortest edges. Using a long edge would make
/// the direction of the normal of a thin triangle inaccurate.
template <typename T>
std::array<T, 3> normal(const std::array<T, 3>& v0, const std::array<T, 3>& v1,
                        const std::array<T, 3>& v2)
{
  // Edges e[m] = v[m + 1] - v[m]. Cyclic products e0 x e1 = e1 x e2 =
  // e2 x e0 all equal the normal.
  const std::array<std::array<T, 3>, 3> e
      = {sub3(v1, v0), sub3(v2, v1), sub3(v0, v2)};
  const std::array<T, 3> l
      = {dot3(e[0], e[0]), dot3(e[1], e[1]), dot3(e[2], e[2])};
  if (l[0] >= l[1] and l[0] >= l[2])
    return math::cross(e[1], e[2]);
  else if (l[1] >= l[2])
    return math::cross(e[2], e[0]);
  else
    return math::cross(e[0], e[1]);
}

/// @brief True if `a` and `b` are non-zero and of equal sign.
template <typename T>
bool same_sign(T a, T b)
{
  return (a > 0 and b > 0) or (a < 0 and b < 0);
}

/// @brief Point closest to the origin on the segment (s_i0, s_i1).
/// @param[in] s Simplex vertices, row-major.
/// @param[in] i0, i1 Segment vertex indices.
/// @param[in,out] lm Barycentric coordinates; entries `i0` and `i1`
/// are set.
/// @return Closest point.
template <typename T>
std::array<T, 3> nearest_segment(const std::array<T, 12>& s, int i0, int i1,
                                 std::array<T, 4>& lm)
{
  const std::array<T, 3> a = vertex(s, i0);
  const std::array<T, 3> b = vertex(s, i1);
  const std::array<T, 3> t = sub3(b, a);

  // Origin projects to a + u t, u = -a.t / t.t. a.t is computed
  // directly, not as a.a - a.b, to avoid cancellation.
  const T at = dot3(a, t);
  const T tt = dot3(t, t);
  if (at >= 0 or tt == 0)
  {
    lm[i0] = 1;
    lm[i1] = 0;
    return a;
  }
  else if (-at >= tt)
  {
    lm[i0] = 0;
    lm[i1] = 1;
    return b;
  }
  else
  {
    const T u = -at / tt;
    lm[i0] = 1 - u;
    lm[i1] = u;

    // x = t x (a x t) / t.t. Computing a + u t, or a x t by plain
    // products, cancels when |x| << |a|, and the inaccurate direction
    // of x can stall GJK on thin cells.
    const std::array<T, 3> c
        = {math::difference_of_products(a[1], a[2], t[1], t[2]),
           math::difference_of_products(a[2], a[0], t[2], t[0]),
           math::difference_of_products(a[0], a[1], t[0], t[1])};
    return {(t[1] * c[2] - t[2] * c[1]) / tt, (t[2] * c[0] - t[0] * c[2]) / tt,
            (t[0] * c[1] - t[1] * c[0]) / tt};
  }
}

/// @brief Point closest to the origin on the triangle (s_i0, s_i1,
/// s_i2).
///
/// Signed-area test on the projection of the origin onto the triangle
/// plane, in the coordinate plane where the triangle's projected area is
/// largest.
///
/// @param[in] s Simplex vertices, row-major.
/// @param[in] i0, i1, i2 Triangle vertex indices.
/// @param[out] lm Barycentric coordinates; entries other than `i0`,
/// `i1` and `i2` are zero.
/// @return Closest point.
template <typename T>
std::array<T, 3> nearest_triangle(const std::array<T, 12>& s, int i0, int i1,
                                  int i2, std::array<T, 4>& lm)
{
  const std::array<int, 3> id = {i0, i1, i2};
  const std::array<std::array<T, 3>, 3> v
      = {vertex(s, i0), vertex(s, i1), vertex(s, i2)};
  const std::array<T, 3> n = normal(v[0], v[1], v[2]);
  const T nn = dot3(n, n);

  // Edges to test if the origin does not project into the interior.
  // Only an edge opposite a vertex whose signed area disagrees with the
  // triangle's can be closest.
  std::array<bool, 3> test_edge = {true, true, true};
  if (nn > 0)
  {
    // Projection of the origin onto the triangle plane. Computed along
    // n rather than as sum_i lm_i v_i: its direction is then accurate
    // when |p| is small compared to |v_i|.
    const T f = dot3(v[0], n) / nn;
    const std::array<T, 3> p = {f * n[0], f * n[1], f * n[2]};

    // Drop the axis i of largest |n|. (j, k) is cyclic, so the
    // projected area has the sign of n[i].
    int i = 0;
    if (std::abs(n[1]) > std::abs(n[i]))
      i = 1;
    if (std::abs(n[2]) > std::abs(n[i]))
      i = 2;
    const int j = (i + 1) % 3;
    const int k = (i + 2) % 3;

    const T mu = area2(v[0], v[1], v[2], j, k);
    const std::array<T, 3> c
        = {area2(p, v[1], v[2], j, k), area2(v[0], p, v[2], j, k),
           area2(v[0], v[1], p, j, k)};
    if (same_sign(mu, c[0]) and same_sign(mu, c[1]) and same_sign(mu, c[2]))
    {
      lm = {0, 0, 0, 0};
      for (int m = 0; m < 3; ++m)
        lm[id[m]] = c[m] / mu;
      return p;
    }

    for (int m = 0; m < 3; ++m)
      test_edge[m] = !same_sign(mu, c[m]);
  }

  T d2 = std::numeric_limits<T>::max();
  std::array<T, 3> x = {0, 0, 0};
  for (int m = 0; m < 3; ++m)
  {
    if (test_edge[m])
    {
      std::array<T, 4> l = {0, 0, 0, 0};
      const std::array<T, 3> x_edge
          = nearest_segment(s, id[(m + 1) % 3], id[(m + 2) % 3], l);
      if (T d2_edge = dot3(x_edge, x_edge); d2_edge < d2)
      {
        d2 = d2_edge;
        x = x_edge;
        lm = l;
      }
    }
  }

  return x;
}

/// @brief Point closest to the origin in the tetrahedron `s`.
///
/// Signed-volume test with volumes computed from edge vectors. If the
/// origin is outside, only faces opposite a vertex whose signed volume
/// disagrees with the tetrahedron's can be closest.
///
/// @param[in] s Tetrahedron vertices, row-major.
/// @param[out] lm Barycentric coordinates.
/// @return Closest point.
template <typename T>
std::array<T, 3> nearest_tetrahedron(const std::array<T, 12>& s,
                                     std::array<T, 4>& lm)
{
  const std::array<T, 3> a = vertex(s, 0);
  const std::array<T, 3> b = vertex(s, 1);
  const std::array<T, 3> c2 = vertex(s, 2);
  const std::array<T, 3> d = vertex(s, 3);
  const std::array<T, 3> ba = sub3(b, a);
  const std::array<T, 3> ca = sub3(c2, a);
  const std::array<T, 3> da = sub3(d, a);
  const std::array<T, 3> ma = {-a[0], -a[1], -a[2]};
  const std::array<T, 3> ca_da = math::cross(ca, da);

  // c[m]: signed volume with vertex m replaced by the origin. The c[m]
  // sum to mu.
  const T mu = dot3(ba, ca_da);
  const std::array<T, 4> c
      = {dot3(b, math::cross(c2, d)), dot3(ma, ca_da),
         dot3(ba, math::cross(ma, da)), dot3(ba, math::cross(ca, ma))};
  if (same_sign(mu, c[0]) and same_sign(mu, c[1]) and same_sign(mu, c[2])
      and same_sign(mu, c[3]))
  {
    for (int m = 0; m < 4; ++m)
      lm[m] = c[m] / mu;
    return {0, 0, 0};
  }

  // Test faces; a degenerate tetrahedron (mu = 0) tests all four
  constexpr int faces[4][3] = {{1, 2, 3}, {0, 2, 3}, {0, 1, 3}, {0, 1, 2}};
  T d2 = std::numeric_limits<T>::max();
  std::array<T, 3> x = {0, 0, 0};
  for (int m = 0; m < 4; ++m)
  {
    if (mu == 0 or !same_sign(mu, c[m]))
    {
      std::array<T, 4> l = {0, 0, 0, 0};
      const std::array<T, 3> x_face
          = nearest_triangle(s, faces[m][0], faces[m][1], faces[m][2], l);
      if (T d2_face = dot3(x_face, x_face); d2_face < d2)
      {
        d2 = d2_face;
        x = x_face;
        lm = l;
      }
    }
  }

  return x;
}

/// @brief Point in simplex `s` closest to the origin.
///
/// Signed-volume distance sub-algorithm of Montanari, Petrinic and
/// Barbieri, ACM Trans. Graph. 36(3), 2017,
/// https://doi.org/10.1145/3083724. It avoids Gram determinants, which
/// lose all accuracy for high-aspect-ratio simplices.
///
/// @tparam T Scalar type of the coordinates.
/// @tparam simplex_size Number of points in the simplex (2, 3 or 4).
/// @param[in] s Simplex vertices in 3D, row-major.
/// @param[out] coordinates Barycentric coordinates of the closest point.
/// Vertices not needed to express it have coordinate exactly zero.
/// @return Closest point.
template <typename T, std::size_t simplex_size>
std::array<T, 3> nearest_simplex(const std::array<T, 12>& s,
                                 std::array<T, 4>& coordinates)
{
  static_assert(simplex_size >= 2 and simplex_size <= 4,
                "Simplex must have 2, 3 or 4 points.");
  std::ranges::fill(coordinates, T(0));
  if constexpr (simplex_size == 2)
    return nearest_segment(s, 0, 1, coordinates);
  else if constexpr (simplex_size == 3)
    return nearest_triangle(s, 0, 1, 2, coordinates);
  else
    return nearest_tetrahedron(s, coordinates);
}

/// @brief 'support' function, finds point p in bd which maximises p.v
/// @param bd Body described by set of 3D points, flattened
/// @param v A point in 3D
/// @returns Index of point p in `bd` which maximises p.v
template <std::ranges::random_access_range R>
int support(const R& bd, const std::array<std::ranges::range_value_t<R>, 3>& v)
{
  using T = std::ranges::range_value_t<R>;
  int i = 0;
  T qmax = bd[0] * v[0] + bd[1] * v[1] + bd[2] * v[2];
  for (std::size_t m = 1; m < std::ranges::size(bd) / 3; ++m)
  {
    T q = bd[3 * m] * v[0] + bd[3 * m + 1] * v[1] + bd[3 * m + 2] * v[2];
    if (q > qmax)
    {
      qmax = q;
      i = m;
    }
  }

  return i;
}
} // namespace impl_gjk

/// @brief Sized contiguous range of floating point values.
///
/// GJK functions take these rather than `std::span` so that the value
/// type is deduced from the arguments: a `std::span<const T>` parameter
/// does not accept a `std::vector` or `std::array` without an explicit
/// `<T>`.
template <typename R>
concept FloatingPointRange
    = std::ranges::contiguous_range<R> and std::ranges::sized_range<R>
      and std::floating_point<std::ranges::range_value_t<R>>;

/// @brief Compute the distance between two convex bodies `p0` and `q0`, each
/// defined by a set of points.
///
/// Uses the Gilbert–Johnson–Keerthi (GJK) distance algorithm.
///
/// @param[in] p0 Body 1 list of points, `shape=(num_points, 3)`. Row-major
/// storage.
/// @param[in] q0 Body 2 list of points, `shape=(num_points, 3)`. Row-major
/// storage.
/// @param[in] max_iterations Maximum number of GJK iterations (simplex
/// updates). The iterate of the last update is also checked for
/// convergence. Must be >= 1. Not checked in release builds, since this
/// function is called in hot loops.
/// @return Shortest vector between the bodies, and `true` if GJK
/// converged within `max_iterations`. If not converged, the vector is
/// the last iterate, whose norm is an upper bound on the distance; a
/// retry with more iterations may converge.
/// @tparam P Contiguous range of floating point values, e.g.
/// `std::vector<T>`, `std::array<T, N>` or `std::span<const T, N>`.
/// @tparam Q Contiguous range with the same value type as `P`.
/// @note Computes in the input precision, or in `double` if the input
/// is less precise. Results are accurate to the rounding level of the
/// input coordinates, including for high-aspect-ratio bodies.
template <FloatingPointRange P, FloatingPointRange Q>
  requires std::same_as<std::ranges::range_value_t<P>,
                        std::ranges::range_value_t<Q>>
std::pair<std::array<std::ranges::range_value_t<P>, 3>, bool>
compute_distance_gjk(const P& p0, const Q& q0, int max_iterations = 15)
{
  using T = std::ranges::range_value_t<P>;
  using U = impl_gjk::scalar_t<T>;
  assert(std::ranges::size(p0) > 0 and std::ranges::size(p0) % 3 == 0);
  assert(std::ranges::size(q0) > 0 and std::ranges::size(q0) % 3 == 0);
  assert(max_iterations > 0);

  // Relative tolerance at the rounding level of the input type T, also
  // when U is more precise (double for float input): iterating below
  // the rounding of the input coordinates creates degenerate simplices.
  // Tolerances are relative to |x_k| or to the coordinate magnitude
  // s_max.
  const U eps = 10 * static_cast<U>(std::numeric_limits<T>::epsilon());

  // Initialize distance vector x_k
  std::array<U, 3> x_k = {static_cast<U>(p0[0]) - static_cast<U>(q0[0]),
                          static_cast<U>(p0[1]) - static_cast<U>(q0[1]),
                          static_cast<U>(p0[2]) - static_cast<U>(q0[2])};

  // Largest coordinate magnitude of the support points (Minkowski
  // difference) found so far
  U s_max = std::max({std::abs(x_k[0]), std::abs(x_k[1]), std::abs(x_k[2])});
  // Initialize simplex (max simplex is a tetrahedron)
  std::array<U, 12> s = {x_k[0], x_k[1], x_k[2]};
  std::array<U, 4> lmn = {0}; // Scratch memory for barycentric
                              // coordinates of closest point in simplex
  std::size_t simplex_size = 1;

  // Begin GJK iteration. Pass k = max_iterations only checks the last
  // iterate for convergence.
  bool converged = false;
  for (int k = 0; k <= max_iterations; ++k)
  {
    const U x_norm2 = impl_gjk::dot3(x_k, x_k);
    const U x_norm = std::sqrt(x_norm2);

    // Support search direction. Its length does not matter; normalize
    // only when casting to a less precise T, so that x_k does not
    // underflow.
    std::array<U, 3> x_dir = x_k;
    if (!std::is_same_v<T, U> and x_norm > 0)
    {
      U inv_norm = U(1.0) / x_norm;
      x_dir[0] *= inv_norm;
      x_dir[1] *= inv_norm;
      x_dir[2] *= inv_norm;
    }
    // Compute support point in original precision
    std::array<T, 3> dir_q
        = {static_cast<T>(x_dir[0]), static_cast<T>(x_dir[1]),
           static_cast<T>(x_dir[2])};
    std::array<T, 3> dir_p = {-dir_q[0], -dir_q[1], -dir_q[2]};
    int ip = impl_gjk::support(p0, dir_p);
    int iq = impl_gjk::support(q0, dir_q);

    // Only cast the winning support points to U
    std::array<U, 3> s_k
        = {static_cast<U>(p0[ip * 3]) - static_cast<U>(q0[iq * 3]),
           static_cast<U>(p0[ip * 3 + 1]) - static_cast<U>(q0[iq * 3 + 1]),
           static_cast<U>(p0[ip * 3 + 2]) - static_cast<U>(q0[iq * 3 + 2])};

    // Break if the newly found support point s_k is already in the simplex
    std::size_t m;
    for (m = 0; m < simplex_size; ++m)
    {
      auto it = std::next(s.begin(), 3 * m);
      if (std::equal(it, std::next(it, 3), s_k.begin(), s_k.end()))
        break;
    }

    if (m != simplex_size)
    {
      converged = true;
      break;
    }

    s_max = std::max(
        {s_max, std::abs(s_k[0]), std::abs(s_k[1]), std::abs(s_k[2])});

    // 1st exit condition: (x_k - s_k).x_k = 0, to the rounding level of
    // (x_k - s_k).x_k
    const U xs_diff = x_norm2 - impl_gjk::dot3(x_k, s_k);
    const U xs_tol = eps * x_norm * std::max(x_norm, s_max);
    if (xs_diff <= xs_tol)
    {
      converged = true;
      break;
    }

    // Iteration limit reached and x_k not optimal
    if (k == max_iterations)
      break;

    SPDLOG_DEBUG("GJK: xs_diff={}, tolerance={}", static_cast<double>(xs_diff),
                 static_cast<double>(xs_tol));

    // Add new vertex to simplex
    assert(simplex_size < 4);
    std::ranges::copy(s_k, s.begin() + 3 * simplex_size);
    ++simplex_size;

    // Find nearest point x_k in the simplex and the subset of the simplex
    // that supports it
    const std::array<U, 3> x_prev = x_k;
    switch (simplex_size)
    {
    case 2:
      x_k = impl_gjk::nearest_simplex<U, 2>(s, lmn);
      break;
    case 3:
      x_k = impl_gjk::nearest_simplex<U, 3>(s, lmn);
      break;
    case 4:
      x_k = impl_gjk::nearest_simplex<U, 4>(s, lmn);
      break;
    default:
      throw std::runtime_error("Invalid simplex size");
    }

    // Keep points with non-zero values in lmn
    std::size_t j = 0;
    for (std::size_t i = 0; i < simplex_size; ++i)
    {
      if (lmn[i] > 0)
      {
        if (i > j)
        {
          std::ranges::copy_n(std::next(s.begin(), 3 * i), 3,
                              std::next(s.begin(), 3 * j));
        }
        ++j;
      }
    }
    simplex_size = j;

    // Origin is in the interior of a tetrahedron: bodies intersect and
    // x_k = 0. The simplex cannot grow further.
    if (simplex_size == 4)
    {
      converged = true;
      break;
    }

    // 2nd exit condition - strict monotonicity
    const U x_next_norm2 = impl_gjk::dot3(x_k, x_k);
    if (x_norm2 <= x_next_norm2)
    {
      // No progress: the previous iterate is optimal to rounding, so
      // return it rather than the (not smaller) new one
      x_k = x_prev;
      converged = true;
      break;
    }

    // 3rd exit condition - intersecting or touching: |x_k| at the
    // rounding level of the coordinates
    if (x_next_norm2 <= (eps * s_max) * (eps * s_max))
    {
      converged = true;
      break;
    }
  }

  return {
      {static_cast<T>(x_k[0]), static_cast<T>(x_k[1]), static_cast<T>(x_k[2])},
      converged};
}

/// @brief Compute the distance between a sequence of convex bodies `p0, ...,
/// pN` and `q`, each defined by a set of points.
///
/// Uses the Gilbert–Johnson–Keerthi (GJK) distance algorithm.
///
/// @param[in] bodies List of the list of points that make up each of  N
/// bodies considered as body 1. `shape=(num_bodies, (num_points_body_j, 3)`.
/// Row-major storage.
/// @param[in] q Body 2 list of points, `shape=(num_points, 3)`. Row-major
/// storage.
/// @param[in] num_threads Number of threads to use. Must be >= 1.
/// @param[in] max_iterations Maximum number of GJK iterations per body.
/// Must be >= 1.
///
/// @tparam B Random access range of bodies, each a contiguous range of
/// floating point values, e.g. `std::vector<std::span<const T>>` or
/// `std::vector<std::vector<T>>`.
/// @tparam Q Contiguous range with the same value type as the bodies.
/// @return For each body in `p_j`, the shortest distance vector to body
/// 2 (`shape=(num_bodies, 3)`, row-major), and a flag per body that is
/// 1 if GJK converged and 0 otherwise (see compute_distance_gjk).
template <std::ranges::random_access_range B, FloatingPointRange Q>
  requires std::ranges::sized_range<B>
           and FloatingPointRange<std::ranges::range_value_t<B>>
           and std::same_as<
               std::ranges::range_value_t<std::ranges::range_value_t<B>>,
               std::ranges::range_value_t<Q>>
std::pair<std::vector<std::ranges::range_value_t<Q>>, std::vector<std::uint8_t>>
compute_distances_gjk(const B& bodies, const Q& q, int num_threads,
                      int max_iterations = 15)
{
  using T = std::ranges::range_value_t<Q>;
  const std::size_t num_bodies = std::ranges::size(bodies);
  if (max_iterations <= 0)
    throw std::invalid_argument("max_iterations must be >= 1.");

  std::vector<T> results(num_bodies * 3);
  std::vector<std::uint8_t> converged(num_bodies);
  common::for_each_range(
      num_bodies, num_threads,
      [&results, &converged, &bodies, &q, max_iterations](std::int64_t c0,
                                                          std::int64_t c1)
      {
        for (std::int64_t i = c0; i < c1; ++i)
        {
          auto [dist, conv]
              = compute_distance_gjk(bodies[i], q, max_iterations);
          std::ranges::copy(dist, std::next(results.begin(), 3 * i));
          converged[i] = conv;
        }
      });

  return {std::move(results), std::move(converged)};
}

} // namespace dolfinx::geometry
