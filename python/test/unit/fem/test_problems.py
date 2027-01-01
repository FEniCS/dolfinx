# Copyright (C) 2026 Jack S. Hale, Chris Richardson
#
# This file is part of DOLFINx (https://www.fenicsproject.org)
#
# SPDX-License-Identifier:    LGPL-3.0-or-later
"""Unit tests for native variational problem classes."""

from mpi4py import MPI

import numpy as np
import pytest

import dolfinx
from dolfinx.fem import (
    Constant,
    Function,
    assemble_scalar,
    dirichletbc,
    form,
    functionspace,
    locate_dofs_geometrical,
    locate_dofs_topological,
)
from dolfinx.mesh import create_unit_square, exterior_facet_indices
from ufl import SpatialCoordinate, TestFunction, TrialFunction, action, div, dx, grad, inner


@pytest.mark.parametrize(
    "dtype",
    [
        np.float32,
        np.float64,
        np.complex128,
    ],
)
@pytest.mark.skipif(not dolfinx.has_superlu_dist, reason="No SuperLU_DIST")
def test_superlu_problem(dtype) -> None:
    """Manufactured Poisson and screened problem with exact solution u = x[1]**3."""
    from dolfinx.fem.problems import LinearProblem

    mesh_dtype = dtype().real.dtype
    mesh = create_unit_square(MPI.COMM_WORLD, 5, 5, dtype=mesh_dtype)
    V = functionspace(mesh, ("Lagrange", 4))
    u, v = TrialFunction(V), TestFunction(V)

    a = inner(grad(u), grad(v)) * dx

    # Exact solution
    def u_ex(x):
        return x[1] ** 3

    x = SpatialCoordinate(mesh)
    f = -div(grad(u_ex(x)))
    L = inner(f, v) * dx

    u_bc = Function(V, dtype=dtype)
    u_bc.interpolate(u_ex)

    # Create Dirichlet boundary condition
    facetdim = mesh.topology.dim - 1
    mesh.topology.create_connectivity(facetdim, mesh.topology.dim)
    bndry_facets = exterior_facet_indices(mesh.topology)
    bdofs = locate_dofs_topological(V, facetdim, bndry_facets)
    bc = dirichletbc(u_bc, bdofs)

    def check_error(u_ex, uh):
        M = (u_ex(x) - uh) ** 2 * dx
        M = form(M, dtype=dtype)
        error = mesh.comm.allreduce(assemble_scalar(M), op=MPI.SUM)
        eps = np.sqrt(np.finfo(dtype).eps)
        assert np.isclose(error, 0.0, atol=eps)

    problem = LinearProblem(a, L, [bc], dtype=dtype, superlu_dist_options={"SymmetricMode": "YES"})
    uh = problem.solve()

    check_error(u_ex, uh)

    # Second solve
    uh = problem.solve()
    check_error(u_ex, uh)


@pytest.mark.skipif(not dolfinx.has_superlu_dist, reason="No SuperLU_DIST")
def test_superlu_problem_default_args() -> None:
    from dolfinx.fem.problems import LinearProblem

    mesh = create_unit_square(MPI.COMM_WORLD, 5, 5)
    V = functionspace(mesh, ("Lagrange", 4))
    u, v = TrialFunction(V), TestFunction(V)

    a = inner(grad(u), grad(v)) * dx + inner(u, v) * dx
    L = inner(1.0, v) * dx

    # Check that no optional arguments leads to successful solve
    problem = LinearProblem(a, L)
    _ = problem.solve()


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex128])
@pytest.mark.skipif(not dolfinx.has_superlu_dist, reason="No SuperLU_DIST")
def test_superlu_problem_changed_coefficients(dtype) -> None:
    """Test that each solve uses the current coefficients and constants.

    The exact solution does not depend on the coefficients, but is found
    only if the matrix, the lifting and the right-hand side all use the
    same values of them.
    """
    from dolfinx.fem.problems import LinearProblem

    mesh = create_unit_square(MPI.COMM_WORLD, 6, 6, dtype=dtype().real.dtype)
    V = functionspace(mesh, ("Lagrange", 1))
    k, m = Function(V, dtype=dtype), Function(V, dtype=dtype)
    c = Constant(mesh, dtype(0))

    # Exact solution, also used as the boundary value
    u_ex = Function(V, dtype=dtype)
    u_ex.interpolate(lambda x: 1 + x[0] + 3 * x[1])
    bc = dirichletbc(u_ex, locate_dofs_geometrical(V, lambda x: np.isclose(x[0], 0)))

    u, v = TrialFunction(V), TestFunction(V)
    a = (k + c * m) * inner(u, v) * dx
    problem = LinearProblem(a, action(a, u_ex), bcs=[bc], dtype=dtype)

    tol = 500 * np.finfo(dtype).eps
    for i in (1, 2):
        k.interpolate(lambda x: i + x[0])
        m.interpolate(lambda x: 3 - i * x[1])
        c.value = i
        uh = problem.solve()
        close = np.allclose(uh.x.array, u_ex.x.array, atol=tol, rtol=tol)
        assert mesh.comm.allreduce(close, op=MPI.LAND)
