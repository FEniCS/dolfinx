# Copyright (C) 2014-2018 Garth N. Wells
#
# This file is part of DOLFINx (https://www.fenicsproject.org)
#
# SPDX-License-Identifier:    LGPL-3.0-or-later
"""Unit tests for nullspaces."""

from mpi4py import MPI

import numpy as np
import pytest

import ufl
from dolfinx import la
from dolfinx.fem import assemble_matrix, form, functionspace
from dolfinx.mesh import CellType, GhostMode, create_box, create_unit_cube, create_unit_square
from ufl import TestFunction, TrialFunction, dx, grad, inner


def build_elastic_nullspace(V, dtype):
    """Function to build nullspace for 2D/3D elasticity."""
    # Get geometric dim
    gdim = V.mesh.geometry.dim
    assert gdim == 2 or gdim == 3

    # Set dimension of nullspace
    dim = 3 if gdim == 2 else 6

    # Create list of vectors for null space
    ns = [la.vector(V.dofmap.index_map, V.dofmap.index_map_bs) for i in range(dim)]

    # View each vector as a (num_nodes, gdim) array; dofs of a node are
    # contiguous
    basis = [x.array.reshape(-1, gdim) for x in ns]
    x = V.tabulate_dof_coordinates()

    # Build translational null space basis
    for i in range(gdim):
        basis[i][:, i] = 1.0

    # Build rotational null space basis
    if gdim == 2:
        basis[2][:, 0], basis[2][:, 1] = -x[:, 1], x[:, 0]
    elif gdim == 3:
        basis[3][:, 0], basis[3][:, 1] = -x[:, 1], x[:, 0]
        basis[4][:, 0], basis[4][:, 2] = x[:, 2], -x[:, 0]
        basis[5][:, 2], basis[5][:, 1] = x[:, 1], -x[:, 2]

    return ns


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
@pytest.mark.parametrize("gdim", [2, 3])
@pytest.mark.parametrize("degree", [1, 2])
def test_nullspace_orthogonal(gdim, degree, dtype) -> None:
    """Test null spaces orthogonalisation."""
    xtype = dtype(0).real.dtype
    if gdim == 2:
        mesh = create_unit_square(MPI.COMM_WORLD, 12, 13, dtype=xtype)
    elif gdim == 3:
        mesh = create_unit_cube(MPI.COMM_WORLD, 12, 18, 15, dtype=xtype)

    V = functionspace(mesh, ("Lagrange", degree, (gdim,)))
    nullspace = build_elastic_nullspace(V, dtype)
    assert not la.is_orthonormal(nullspace, eps=1.0e-4)
    la.orthonormalize(nullspace)
    assert la.is_orthonormal(nullspace, eps=1.0e-3)


@pytest.mark.parametrize(
    "dtype",
    [
        np.float32,
        np.float64,
        pytest.param(np.complex64, marks=pytest.mark.xfail_win32_complex),
        pytest.param(np.complex128, marks=pytest.mark.xfail_win32_complex),
    ],
)
@pytest.mark.parametrize("gdim", [2, 3])
@pytest.mark.parametrize("degree", [1, 2])
def test_nullspace_check(gdim, degree, dtype) -> None:
    """Test that elasticity nullspace is actually a nullspace."""
    # TODO: Once we support SpMV, run on MPI.COMM_WORLD
    comm = MPI.COMM_SELF
    xtype = dtype(0).real.dtype
    if gdim == 2:
        mesh = create_unit_square(comm, 12, 13, dtype=xtype)
    elif gdim == 3:
        mesh = create_box(
            comm,
            [np.array([0.8, -0.2, -5.0]), np.array([3.0, 11.0, 1.2])],
            [12, 18, 25],
            cell_type=CellType.tetrahedron,
            ghost_mode=GhostMode.none,
            dtype=xtype,
        )

    gdim = mesh.geometry.dim
    V = functionspace(mesh, ("Lagrange", degree, (gdim,)))
    u, v = TrialFunction(V), TestFunction(V)

    E, nu = 2.0e2, 0.3
    mu = E / (2.0 * (1.0 + nu))
    lmbda = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))

    def sigma(w, gdim):
        return 2.0 * mu * ufl.sym(grad(w)) + lmbda * ufl.tr(grad(w)) * ufl.Identity(gdim)

    a = form(inner(sigma(u, mesh.geometry.dim), grad(v)) * dx, dtype=dtype)

    # Assemble matrix and create compatible vector
    A = assemble_matrix(a)
    A.scatter_reverse()

    # Create null space basis and test
    nullspace = build_elastic_nullspace(V, dtype)
    la.orthonormalize(nullspace)
    As = A.to_scipy()

    eps = np.sqrt(np.finfo(dtype).eps)
    for x in nullspace:
        assert np.isclose(np.linalg.norm(As * nullspace[0].array), 0, atol=eps)


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
def test_orthonormalize_random(dtype) -> None:
    """Test orthonormalisation of random vectors, with complex entries for complex types."""
    mesh = create_unit_square(MPI.COMM_WORLD, 9, 7)
    imap = functionspace(mesh, ("Lagrange", 2)).dofmap.index_map
    rng = np.random.default_rng(MPI.COMM_WORLD.rank)
    basis = [la.vector(imap, 1, dtype=dtype) for _ in range(5)]
    for b in basis:
        b.array[:] = rng.random(b.array.size)
        if np.issubdtype(dtype, np.complexfloating):
            b.array[:] += 1j * rng.random(b.array.size)
    la.orthonormalize(basis)
    # is_orthonormal compares squared errors, so machine epsilon is loose
    assert la.is_orthonormal(basis, eps=np.finfo(dtype).eps)
