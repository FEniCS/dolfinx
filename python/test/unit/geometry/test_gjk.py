# Copyright (C) 2020 Jørgen S. Dokken and Chris N. Richardson
#
# This file is part of DOLFINx (https://www.fenicsproject.org)
#
# SPDX-License-Identifier:    LGPL-3.0-or-later

from mpi4py import MPI

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

import ufl
from basix.ufl import element
from dolfinx import geometry
from dolfinx.geometry import compute_distance_gjk, compute_distances_gjk
from dolfinx.mesh import create_mesh


def atol(dtype, tol=1e-8):
    """Absolute tolerance ``tol``, but no tighter than ``dtype`` resolves."""
    return max(tol, 10 * np.finfo(dtype).eps)


def gjk(p, q):
    """GJK shortest vector, checking that GJK converged."""
    d, converged = compute_distance_gjk(p, q)
    assert converged
    return d


def distance_point_to_line_3D(P1, P2, point):
    """Distance from point to line."""
    return np.linalg.norm(np.cross(P2 - P1, P1 - point)) / np.linalg.norm(P2 - P1)


def distance_point_to_plane_3D(P1, P2, P3, point):
    """Distance from point to plane."""
    return np.abs(
        np.dot(np.cross(P2 - P1, P3 - P1) / np.linalg.norm(np.cross(P2 - P1, P3 - P1)), point - P2)
    )


@pytest.mark.parametrize("delta", [0.1, 1e-12, 0, -2])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_line_point_distance(delta, dtype) -> None:
    line = np.array([[0.1, 0.2, 0.3], [0.5, 0.8, 0.7]], dtype=dtype)
    point_on_line = line[0] + 0.27 * (line[1] - line[0])
    normal = np.cross(line[0], line[1])
    point = point_on_line + delta * normal
    d = gjk(line, point)
    distance = np.linalg.norm(d)
    actual_distance = distance_point_to_line_3D(line[0], line[1], point)
    assert np.isclose(distance, actual_distance, atol=atol(dtype))


@pytest.mark.parametrize("delta", [0.1, 1e-12, 0])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_line_line_distance(delta, dtype) -> None:
    line = np.array([[-0.5, -0.7, -0.3], [1, 2, 3]], dtype=dtype)
    point_on_line = line[0] + 0.38 * (line[1] - line[0])
    normal = np.cross(line[0], line[1])
    point = point_on_line + delta * normal
    line_2 = np.array([point, [2, 5, 6]], dtype=dtype)
    distance = np.linalg.norm(gjk(line, line_2))
    actual_distance = distance_point_to_line_3D(line[0], line[1], line_2[0])
    assert np.isclose(distance, actual_distance, atol=1e-7)


@pytest.mark.parametrize("delta", [0.1 ** (3 * i) for i in range(6)])
@pytest.mark.parametrize("dtype", [np.float64])
def test_tri_distance(delta, dtype) -> None:
    tri_1 = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=dtype)
    tri_2 = np.array([[1, delta, 0], [3, 1.2, 0], [1, 1, 0]], dtype=dtype)
    P1 = tri_1[2]
    P2 = tri_1[1]
    point = tri_2[0]
    actual_distance = distance_point_to_line_3D(P1, P2, point)
    distance = np.linalg.norm(gjk(tri_1, tri_2))
    assert np.isclose(distance, actual_distance, atol=1e-6)


@pytest.mark.parametrize("delta", [0.1 * 0.1 ** (3 * i) for i in range(6)])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_quad_distance2d(delta, dtype) -> None:
    quad_1 = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], dtype=dtype)
    quad_2 = np.array([[0, 1 + delta, 0], [2, 2, 0], [2, 4, 0], [4, 4, 0]], dtype=dtype)
    P1 = quad_1[2]
    P2 = quad_1[3]
    point = quad_2[0]
    actual_distance = distance_point_to_line_3D(P1, P2, point)
    distance = np.linalg.norm(gjk(quad_1, quad_2))
    assert np.isclose(distance, actual_distance, atol=atol(dtype))


@pytest.mark.parametrize("delta", [1 * 0.5 ** (3 * i) for i in range(7)])
def test_tetra_distance_3d(delta) -> None:
    tetra_1 = np.array([[0, 0, 0.2], [1, 0, 0.1], [0, 1, 0.3], [0, 0, 1]], dtype=np.float64)
    tetra_2 = np.array([[0, 0, -3], [1, 0, -3], [0, 1, -3], [0.5, 0.3, -delta]], dtype=np.float64)
    actual_distance = distance_point_to_plane_3D(tetra_1[0], tetra_1[1], tetra_1[2], tetra_2[3])
    distance = np.linalg.norm(gjk(tetra_1, tetra_2))
    assert np.isclose(distance, actual_distance, atol=1e-15)


@pytest.mark.parametrize("scale", [1e3, 1.0, 1e-3, 1e-6])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_tetra_distance_scale_invariant(scale, dtype) -> None:
    """GJK tolerances are relative to the size of the bodies."""
    tetra = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=dtype)
    p = (scale * tetra).astype(dtype)
    q = (scale * (tetra + 2)).astype(dtype)
    distance = np.linalg.norm(gjk(p, q))
    assert np.isclose(distance, scale * 5 / np.sqrt(3), rtol=10 * np.finfo(dtype).eps, atol=0)


@pytest.mark.parametrize("scale", [1e-23, 1e23])
def test_gjk_extreme_float32_coordinates(scale) -> None:
    """Cast both bodies to float64 at extreme coordinate magnitudes."""
    segment = np.array([[2 * scale, 0, 0], [scale, 0, 0]], dtype=np.float32)
    point = np.zeros(3, dtype=np.float32)
    d = gjk(segment.astype(np.float64), point.astype(np.float64))
    assert d.dtype == np.float64
    np.testing.assert_array_equal(d, segment[1])


@pytest.mark.parametrize("delta", [(-1) ** i * np.sqrt(2) * 0.1 ** (3 * i) for i in range(6)])
def test_tetra_collision_3d(delta) -> None:
    tetra_1 = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float64)
    tetra_2 = np.array([[0, 0, -3], [1, 0, -3], [0, 1, -3], [0.5, 0.3, -delta]], dtype=np.float64)
    actual_distance = distance_point_to_plane_3D(tetra_1[0], tetra_1[1], tetra_1[2], tetra_2[3])
    distance = np.linalg.norm(gjk(tetra_1, tetra_2))
    if delta < 0:
        assert np.isclose(distance, 0, atol=1e-15)
    else:
        assert np.isclose(distance, actual_distance, atol=1e-15)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_point_enclosed_by_tetrahedron_simplex(dtype) -> None:
    """Check that GJK returns a zero distance when its simplex encloses the origin.

    The point lies just inside the hull of the nodes of a P2 tetrahedron.
    GJK ends on a tetrahedron enclosing the origin, but rounding leaves the
    residual above the exit tolerance. GJK used to keep iterating and write
    a fifth vertex past its simplex array.

    The point is about 1.9e-6 inside the hull.
    """
    nodes = np.array(
        [
            [0.0, 0.0, 0.0],
            [-1.326575, -0.125697, 1.564126],
            [-1.709156, 2.721552, -0.127763],
            [-2.829747, 0.88992, 0.127775],
            [-2.262845, 1.801349, -0.000755],
            [-2.0781, 0.382074, 0.845939],
            [-1.522157, 1.30023, 0.719219],
            [-1.414813, 0.444922, 0.063876],
            [-0.858869, 1.363078, -0.062844],
            [-0.663287, -0.062848, 0.782063],
        ],
        dtype=dtype,
    )
    point = np.array([[-1.492347, 0.107545, 1.069778]], dtype=dtype)
    d = gjk(point, nodes)
    assert d.dtype == dtype
    eps = np.finfo(dtype).eps
    assert np.linalg.norm(d) < 10 * eps * np.abs(nodes).max()


@pytest.mark.parametrize("delta", [0, -0.1, -0.49, -0.51])
def test_hex_collision_3d(delta) -> None:
    hex_1 = np.array(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0], [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1]],
        dtype=np.float64,
    )
    P0 = np.array([1.5 + delta, 1.5 + delta, 0.5], dtype=np.float64)
    P1 = np.array([2, 2, 1], dtype=np.float64)
    P2 = np.array([2, 1.25, 0.25], dtype=np.float64)
    P3 = P1 + P2 - P0
    quad_1 = np.array([P0, P1, P2, P3], dtype=np.float64)
    n = np.cross(quad_1[1] - quad_1[0], quad_1[2] - quad_1[0]) / np.linalg.norm(
        np.cross(quad_1[1] - quad_1[0], quad_1[2] - quad_1[0])
    )
    quad_2 = quad_1 + n
    hex_2 = np.zeros((8, 3), dtype=np.float64)
    hex_2[:4, :] = quad_1
    hex_2[4:, :] = quad_2
    actual_distance = np.linalg.norm(np.array([1, 1, P0[2]], dtype=np.float64) - hex_2[0])
    distance = np.linalg.norm(gjk(hex_1, hex_2))
    if P0[0] < 1:
        assert np.isclose(distance, 0, atol=1e-15)
    else:
        assert np.isclose(distance, actual_distance, atol=1e-15)


@pytest.mark.parametrize("delta", [1e8, 1.0, 1e-6, 1e-12])
@pytest.mark.parametrize("scale", [1000.0, 1.0, 1e-4])
@pytest.mark.parametrize("dtype", [np.float64])
def test_cube_distance(delta, scale, dtype) -> None:
    cubes = [
        scale
        * np.array(
            [
                [-1, -1, -1],
                [1, -1, -1],
                [-1, 1, -1],
                [1, 1, -1],
                [-1, -1, 1],
                [1, -1, 1],
                [-1, 1, 1],
                [1, 1, 1],
            ],
            dtype=dtype,
        )
    ]

    # Rotate cube 45 degrees around z, so that an edge faces along
    # x-axis (vertical)
    r = Rotation.from_euler("z", 45, degrees=True)
    cubes.append(r.apply(cubes[0]))

    # Rotate cube around y, so that a corner faces along the x-axis
    r = Rotation.from_euler("y", np.arctan2(1.0, np.sqrt(2)))
    cubes.append(r.apply(cubes[1]))

    # Rotate cube 45 degrees around y, so that an edge faces along
    # x-axis (horizontal)
    r = Rotation.from_euler("y", 45, degrees=True)
    cubes.append(r.apply(cubes[0]))

    # Rotate scene through an arbitrary angle
    r = Rotation.from_euler("xyz", [22, 13, -47], degrees=True)

    for c0 in range(4):
        for c1 in range(4):
            dx = cubes[c0][:, 0].max() - cubes[c1][:, 0].min()
            cube0 = cubes[c0]
            # Separate cubes along x-axis by distance delta
            cube1 = cubes[c1] + np.array([dx + delta, 0, 0])
            c0rot = r.apply(cube0)
            c1rot = r.apply(cube1)
            assert c0rot.dtype == dtype
            assert c1rot.dtype == dtype
            d = gjk(c0rot, c1rot)
            assert d.dtype == dtype
            distance = np.linalg.norm(d)
            assert np.isclose(distance, delta)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("aspect_ratio", [1e2, 1e4, 1e6, 1e8])
@pytest.mark.parametrize("shape", ["needle", "sliver"])
def test_high_aspect_ratio_tetrahedron(shape, aspect_ratio, dtype) -> None:
    """Check point-tetrahedron distances for thin tetrahedra.

    Points inside the tetrahedron must have zero distance to the rounding
    level of the coordinates, and a point outside its exact distance.
    """
    h = 1.0 / aspect_ratio
    if shape == "needle":
        nodes = np.array([[0, 0, 0], [1, 0, 0], [0, h, 0], [0, 0, h]])
        # Opposite the face x = 0, projecting into its interior
        outside, delta = np.array([-0.1, h / 4, h / 4]), 0.1
    else:
        nodes = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0.3, 0.3, h]])
        # Below the face z = 0, projecting into its interior
        outside, delta = np.array([0.25, 0.25, -0.1]), 0.1

    r = Rotation.from_euler("xyz", [22, 13, -47], degrees=True)
    nodes = r.apply(nodes).astype(dtype)
    outside = r.apply(outside).astype(dtype)
    tol = 100 * np.finfo(dtype).eps * np.abs(nodes).max()

    rng = np.random.default_rng(0)
    lm = rng.random((200, 4))
    lm[1::2, 0] = 0  # Half of the points on a face
    lm /= lm.sum(axis=1)[:, None]
    points = (lm @ nodes.astype(np.float64)).astype(dtype)
    for p in points:
        assert np.linalg.norm(gjk(p, nodes)) <= tol

    assert np.isclose(np.linalg.norm(gjk(outside, nodes)), delta, rtol=0, atol=tol)


def test_thin_hexahedron_face_midpoint() -> None:
    """A rounded distance plateau must not stop a thin-cell query."""
    a, b = np.float32(0.833333373), np.float32(1)
    low, high = np.float32(8.333333244e-5), np.float32(1e-4)
    nodes = np.array(
        [
            [b, b, high],
            [a, b, low],
            [b, a, high],
            [a, b, high],
            [b, b, low],
            [b, a, low],
            [a, a, high],
            [a, a, low],
        ],
        dtype=np.float32,
    )
    mid = (a + b) / np.float32(2)
    point = np.array([mid, mid, low], dtype=np.float32)
    assert np.linalg.norm(gjk(point, nodes)) < 100 * np.finfo(np.float32).eps


def test_thin_triangle_far_from_origin() -> None:
    """Check a point inside a very thin triangle far from the origin.

    The triangle height (~2.5e-9) is a few hundred ulps of the
    coordinates, and the point is ~1.2e-9 from each edge.
    """
    tri = np.array(
        [
            [35009.53004922004, 35009.836437186816, 0],
            [35009.732270136185, 35009.097190257715, 0],
            [35009.631159492688, 35009.466814409599, 0],
        ]
    )
    p = np.array([35009.628584434126, 35009.476227892577, 0])
    tol = 100 * np.finfo(np.float64).eps * np.abs(tri).max()
    assert np.linalg.norm(gjk(p, tri)) <= tol


@pytest.mark.parametrize("dtype, h", [(np.float32, 1e-4), (np.float64, 1e-8)])
def test_flat_tetrahedron_point_above_vertex(dtype, h) -> None:
    """Check convergence when the closest point is within rounding of a vertex.

    The point lies at height h above vertex 0 of a flat tetrahedron. On
    the closest edge, the projection of the point is within rounding of
    vertex 0.
    """
    cell = np.array([[0, 0, 0], [1, 0, 0], [1, 0, h], [2, 1, 2 * h]], dtype=dtype)
    point = np.array([0, 0, h], dtype=dtype)
    distance = np.linalg.norm(gjk(point, cell))
    assert np.isclose(distance, point[2], rtol=10 * np.finfo(dtype).eps, atol=0)


@pytest.mark.skip_in_parallel
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_collision_2nd_order_triangle(dtype) -> None:
    points = np.array(
        [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.65, 0.65], [0.0, 0.5], [0.5, 0.0]], dtype=dtype
    )
    cells = np.array([[0, 1, 2, 3, 4, 5]])
    domain = ufl.Mesh(element("Lagrange", "triangle", 2, shape=(2,), dtype=dtype))
    mesh = create_mesh(MPI.COMM_WORLD, cells, domain, points)

    # Sample points along an interior line of the domain. The last point
    # is outside the simplex made by the vertices.
    sample_points = np.array([[0.1, 0.3, 0.0], [0.2, 0.5, 0.0], [0.6, 0.6, 0.0]])

    # Create boundingboxtree
    tree = geometry.bb_tree(mesh, mesh.geometry.dim, padding=0.0)
    cell_candidates = geometry.compute_collisions_points(tree, sample_points)
    colliding_cells = geometry.compute_colliding_cells(mesh, cell_candidates, sample_points)
    # Check for collision
    for i in range(colliding_cells.num_nodes):
        assert len(colliding_cells.links(i)) == 1

    # Check if there is a point on the linear approximation of the
    # curved facet
    def line_through_points(p0, p1):
        return lambda x: (p1[1] - p0[1]) / (p1[0] - p0[0]) * (x - p0[0]) + p0[1]

    line_func = line_through_points(points[2], points[3])
    point = np.array([0.2, line_func(0.2), 0])

    # Point inside 2nd order geometry, outside linear approximation
    # Useful for debugging on a later stage
    # point = np.array([0.25, 0.89320760, 0])
    distance = geometry.squared_distance(
        mesh, mesh.topology.dim - 1, np.array([2], dtype=np.int32), point
    )
    assert np.isclose(distance, 0)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_not_converged(dtype) -> None:
    """Check the convergence flag when the iteration limit is reached."""
    rng = np.random.default_rng(1)
    p = rng.random((20, 3)).astype(dtype)
    q = (rng.random((20, 3)) + np.array([1.2, 0.0, 0.0])).astype(dtype)

    d_ref, converged = compute_distance_gjk(p, q)
    assert converged
    assert d_ref.dtype == dtype

    # One iteration cannot confirm convergence; the last iterate is an
    # upper bound on the distance
    d, converged = compute_distance_gjk(p, q, max_iterations=1)
    assert not converged
    assert np.linalg.norm(d) >= np.linalg.norm(d_ref)

    # The iterate after the last allowed update is checked: the smallest
    # iteration limit that converges gives the full result, and every
    # smaller limit gives an upper bound
    n = 1
    while True:
        d, converged = compute_distance_gjk(p, q, max_iterations=n)
        if converged:
            break
        assert np.linalg.norm(d) >= np.linalg.norm(d_ref)
        n += 1
    assert n > 1
    assert np.array_equal(d, d_ref)

    _, converged = compute_distances_gjk([p, p], q, 2, max_iterations=1)
    assert converged.dtype == np.bool_
    assert converged.shape == (2,)
    assert not converged.any()

    distances, converged = compute_distances_gjk([p, p], q, 2)
    assert converged.all()
    assert np.allclose(distances, [d_ref, d_ref])

    with pytest.raises(ValueError):
        compute_distance_gjk(p, q, max_iterations=0)
