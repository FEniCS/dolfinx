# Copyright (C) 2018-2026 Garth N. Wells, Jørgen S. Dokken and Paul T. Kühner
#
# This file is part of DOLFINx (https://www.fenicsproject.org)
#
# SPDX-License-Identifier:    LGPL-3.0-or-later
"""Unit tests for assembly."""

import math
import os

from mpi4py import MPI

import numpy as np
import pytest
import scipy.sparse

import basix
import dolfinx
import ufl
from basix.ufl import element, mixed_element, quadrature_element
from dolfinx import default_real_type, default_scalar_type, fem, graph, la, mesh
from dolfinx.fem import (
    Constant,
    Function,
    assemble_matrix,
    assemble_scalar,
    assemble_vector,
    bcs_by_block,
    dirichletbc,
    extract_function_spaces,
    form,
    functionspace,
    locate_dofs_geometrical,
    locate_dofs_topological,
    pack_coefficients,
    pack_constants,
)
from dolfinx.mesh import (
    CellType,
    GhostMode,
    cell_num_entities,
    create_mesh,
    create_rectangle,
    create_unit_cube,
    create_unit_square,
    exterior_facet_indices,
    locate_entities,
    locate_entities_boundary,
    meshtags,
)
from ufl import derivative, dp, dr, dS, ds, dx, inner
from ufl.geometry import SpatialCoordinate

dtype_parametrize = pytest.mark.parametrize(
    "dtype",
    [
        np.float32,
        np.float64,
        pytest.param(np.complex64, marks=pytest.mark.xfail_win32_complex),
        pytest.param(np.complex128, marks=pytest.mark.xfail_win32_complex),
    ],
)


@pytest.mark.parametrize("mode", [GhostMode.none, GhostMode.shared_facet])
@dtype_parametrize
def test_assemble_functional_dx(mode, dtype) -> None:
    xtype = dtype(0).real.dtype
    mesh = create_unit_square(MPI.COMM_WORLD, 12, 12, ghost_mode=mode, dtype=xtype)
    M = form(1.0 * dx(domain=mesh), dtype=dtype)
    value = assemble_scalar(M)
    value = mesh.comm.allreduce(value, op=MPI.SUM)
    assert value == pytest.approx(1.0, 1e-5)
    x = ufl.SpatialCoordinate(mesh)
    M = form(x[0] * dx(domain=mesh), dtype=dtype)
    value = assemble_scalar(M)
    value = mesh.comm.allreduce(value, op=MPI.SUM)
    assert value == pytest.approx(0.5, 1e-6)


@pytest.mark.parametrize("mode", [GhostMode.none, GhostMode.shared_facet])
@dtype_parametrize
def test_assemble_functional_ds(mode, dtype) -> None:
    xtype = dtype(0).real.dtype
    mesh = create_unit_square(MPI.COMM_WORLD, 12, 12, ghost_mode=mode, dtype=xtype)
    M = form(1.0 * ds(domain=mesh), dtype=dtype)
    value = assemble_scalar(M)
    value = mesh.comm.allreduce(value, op=MPI.SUM)
    assert value == pytest.approx(4.0, 1e-6)


@dtype_parametrize
def test_assemble_derivatives(dtype) -> None:
    """Test the original_coefficient_positions.

    Positions  may change under differentiation (some coefficients and
    constants are eliminated.
    """
    mesh = create_unit_square(MPI.COMM_WORLD, 12, 12, dtype=dtype(0).real.dtype)
    Q = functionspace(mesh, ("Lagrange", 1))
    u = Function(Q, dtype=dtype)
    v = ufl.TestFunction(Q)
    du = ufl.TrialFunction(Q)
    b = Function(Q, dtype=dtype)
    c1 = Constant(mesh, np.array([[1.0, 0.0], [3.0, 4.0]], dtype=dtype))
    c2 = Constant(mesh, dtype(2.0))

    b.x.array[:] = 2.0

    # derivative eliminates 'u' and 'c1'
    L = ufl.inner(c1, c1) * v * dx + c2 * b * inner(u, v) * dx
    a = form(derivative(L, u, du), dtype=dtype)

    A1 = assemble_matrix(a)
    A1.scatter_reverse()
    a = form(c2 * b * inner(du, v) * dx, dtype=dtype)
    A2 = assemble_matrix(a)
    A2.scatter_reverse()
    assert np.allclose(A1.data, A2.data)


@pytest.mark.parametrize("mode", [GhostMode.none, GhostMode.shared_facet])
@dtype_parametrize
def test_basic_assembly(mode, dtype) -> None:
    mesh = create_unit_square(MPI.COMM_WORLD, 12, 12, ghost_mode=mode, dtype=dtype(0).real.dtype)
    V = functionspace(mesh, ("Lagrange", 1))
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)

    f = Function(V, dtype=dtype)
    f.x.array[:] = 10.0
    a = inner(f * u, v) * dx + inner(u, v) * ds
    L = inner(f, v) * dx + inner(2.0, v) * ds
    a, L = form(a, dtype=dtype), form(L, dtype=dtype)

    # Initial assembly
    A = assemble_matrix(a)
    A.scatter_reverse()
    assert isinstance(A, la.MatrixCSR)
    b = assemble_vector(L)
    b.scatter_reverse(la.InsertMode.add)
    assert isinstance(b, la.Vector)

    # Second assembly
    normA = A.squared_norm()
    A.set_value(0)
    A = assemble_matrix(A, a)
    A.scatter_reverse()
    assert isinstance(A, la.MatrixCSR)
    assert normA == pytest.approx(A.squared_norm())
    normb = la.norm(b)
    b.array[:] = 0
    assemble_vector(b.array, L)
    b.scatter_reverse(la.InsertMode.add)
    assert normb == pytest.approx(la.norm(b))

    # Vector re-assembly - no zeroing (but need to zero ghost entries)
    b.array[b.index_map.size_local * b.block_size :] = 0
    assemble_vector(b.array, L)
    b.scatter_reverse(la.InsertMode.add)
    assert 2 * normb == pytest.approx(la.norm(b))

    # Matrix re-assembly (no zeroing)
    assemble_matrix(A, a)
    A.scatter_reverse()
    assert 4 * normA == pytest.approx(A.squared_norm())


def nest_matrix_norm(A):
    """Return norm of a MatNest matrix."""
    assert A.getType() == "nest"
    norm = 0.0
    nrows, ncols = A.getNestSize()
    for row in range(nrows):
        for col in range(ncols):
            A_sub = A.getNestSubMatrix(row, col)
            if A_sub:
                _norm = A_sub.norm()
                norm += _norm * _norm
    return math.sqrt(norm)


@pytest.mark.petsc4py
def test_vector_single_space_as_block() -> None:
    from dolfinx.fem.petsc import create_vector as petsc_create_vector

    mesh = create_unit_square(MPI.COMM_WORLD, 3, 3)
    gdim = mesh.geometry.dim
    V = functionspace(mesh, ("Lagrange", 1, (gdim,)))
    assert petsc_create_vector(V).getAttr("_blocks") is None
    assert petsc_create_vector(V, kind="mpi").getAttr("_blocks") is not None


@pytest.mark.petsc4py
class TestPETScAssemblers:
    """Test PETSc-based assemblers for matrices and vectors."""

    @pytest.mark.parametrize("mode", [GhostMode.none, GhostMode.shared_facet])
    def test_basic_assembly_petsc_matrixcsr(self, mode) -> None:
        """Test basic assembly of PETSc Mat and compare with MatrixCSR assembly."""
        from petsc4py import PETSc

        from dolfinx.fem.petsc import assemble_matrix as petsc_assemble_matrix

        mesh = create_unit_square(MPI.COMM_WORLD, 12, 12, ghost_mode=mode)
        V = functionspace(mesh, ("Lagrange", 1))
        u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
        a = form(inner(u, v) * dx + inner(u, v) * ds)

        A0 = assemble_matrix(a)
        A0.scatter_reverse()
        assert isinstance(A0, la.MatrixCSR)
        A1 = petsc_assemble_matrix(a)
        A1.assemble()
        assert isinstance(A1, PETSc.Mat)
        assert np.sqrt(A0.squared_norm()) == pytest.approx(A1.norm(), 1.0e-5)
        A1.destroy()

        gdim = mesh.geometry.dim
        V = functionspace(mesh, ("Lagrange", 1, (gdim,)))
        u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
        a = form(inner(u, v) * dx + inner(u, v) * ds)
        A0 = assemble_matrix(a)
        A0.scatter_reverse()
        assert isinstance(A0, la.MatrixCSR)
        A1 = petsc_assemble_matrix(a)
        A1.assemble()
        assert isinstance(A1, PETSc.Mat)
        assert np.sqrt(A0.squared_norm()) == pytest.approx(A1.norm(), rel=1.0e-8, abs=1.0e-5)
        A1.destroy()

    @pytest.mark.parametrize("tdim", [2, 3])
    @pytest.mark.parametrize("mode", [GhostMode.none, GhostMode.shared_facet])
    def test_assembly_bcs(self, mode, tdim):
        """Test assembly with boundary conditions and lifting."""
        from petsc4py import PETSc

        from dolfinx.fem.petsc import apply_lifting as petsc_apply_lifting
        from dolfinx.fem.petsc import assemble_matrix as petsc_assemble_matrix
        from dolfinx.fem.petsc import assemble_vector as petsc_assemble_vector
        from dolfinx.fem.petsc import set_bc as petsc_set_bc

        if tdim == 2:
            mesh = create_unit_square(MPI.COMM_WORLD, 12, 12, ghost_mode=mode)
        else:
            mesh = create_unit_cube(MPI.COMM_WORLD, 6, 6, 6, ghost_mode=mode)
        V = functionspace(mesh, ("Lagrange", 1))
        u, v = ufl.TrialFunction(V), ufl.TestFunction(V)

        exterior_ridges = locate_entities_boundary(
            mesh, mesh.topology.dim - 2, lambda x: np.full(x.shape[1], True, dtype=bool)
        )
        ridge_tags = dolfinx.mesh.meshtags(
            mesh,
            mesh.topology.dim - 2,
            exterior_ridges,
            np.ones_like(exterior_ridges, dtype=np.int32),
        )
        dr_exterior = dr(subdomain_data=ridge_tags, subdomain_id=1)
        x = ufl.SpatialCoordinate(mesh)
        f = ufl.exp(x[0] + x[1])
        a = inner(u, v) * dx + inner(u, v) * ds - inner(u, v) * dr_exterior
        if tdim == 3:
            exterior_vertices = locate_entities_boundary(
                mesh, 0, lambda x: np.isclose(x[0], 0.0) | np.isclose(x[1], 1.0)
            )
            vertex_tags = dolfinx.mesh.meshtags(
                mesh, 0, exterior_vertices, np.ones_like(exterior_vertices, dtype=np.int32)
            )
            a += f * inner(u, v) * dp(subdomain_data=vertex_tags, subdomain_id=1)
        a = form(a)
        L = form(inner(1.0, v) * dx)

        bdofsV = locate_dofs_geometrical(V, lambda x: np.isclose(x[0], 0.0) | np.isclose(x[0], 1.0))
        bc = dirichletbc(PETSc.ScalarType(1), bdofsV, V)

        # Assemble and apply 'global' lifting of bcs
        A = petsc_assemble_matrix(a)
        A.assemble()
        b = petsc_assemble_vector(L)
        b.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
        g = b.duplicate()
        with g.localForm() as g_local:
            g_local.set(0.0)
        petsc_set_bc(g, [bc])
        # f = b - A * g
        f = b.duplicate()
        A.multAdd(-g, b, f)
        petsc_set_bc(f, [bc])

        # Assemble vector and apply lifting of bcs during assembly
        b_bc = petsc_assemble_vector(L)
        petsc_apply_lifting(b_bc, [a], [[bc]])
        b_bc.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
        petsc_set_bc(b_bc, [bc])
        assert (f - b_bc).norm() == pytest.approx(0.0, rel=1e-6, abs=1e-6)
        A.destroy(), b.destroy(), g.destroy()

    @pytest.mark.skip_in_parallel
    def test_petsc_assemble_manifold(self):
        """Test assembly of poisson problem on a mesh with topological
        dimension 1 but embedded in 2D (gdim=2).
        """
        from petsc4py import PETSc

        from dolfinx.fem.petsc import apply_lifting as petsc_apply_lifting
        from dolfinx.fem.petsc import assemble_matrix as petsc_assemble_matrix
        from dolfinx.fem.petsc import assemble_vector as petsc_assemble_vector
        from dolfinx.fem.petsc import set_bc as petsc_set_bc

        points = np.array(
            [[0.0, 0.0], [0.2, 0.0], [0.4, 0.0], [0.6, 0.0], [0.8, 0.0], [1.0, 0.0]],
            dtype=default_real_type,
        )
        cells = np.array([[0, 1], [1, 2], [2, 3], [3, 4], [4, 5]], dtype=np.int32)
        domain = ufl.Mesh(
            element(
                basix.ElementFamily.P,
                basix.CellType.interval,
                1,
                shape=(points.shape[1],),
                dtype=default_real_type,
            )
        )
        mesh = create_mesh(MPI.COMM_WORLD, cells, domain, points)
        assert mesh.geometry.dim == 2
        assert mesh.topology.dim == 1

        U = functionspace(mesh, ("P", 1))
        u, v = ufl.TrialFunction(U), ufl.TestFunction(U)
        a = ufl.inner(ufl.grad(u), ufl.grad(v)) * ufl.dx(mesh)
        L = ufl.inner(1.0, v) * ufl.dx(mesh)
        a = form(a)
        L = form(L)

        bcdofs = locate_dofs_geometrical(U, lambda x: np.isclose(x[0], 0.0))
        bcs = [dirichletbc(PETSc.ScalarType(0), bcdofs, U)]
        A = petsc_assemble_matrix(a, bcs=bcs)
        A.assemble()

        b = petsc_assemble_vector(L)
        petsc_apply_lifting(b, [a], bcs=[bcs])
        petsc_set_bc(b, bcs)

        assert np.isclose(b.norm(), 0.41231)
        assert np.isclose(A.norm(), 25.0199)
        A.destroy(), b.destroy()

    @pytest.mark.parametrize("mode", [GhostMode.none, GhostMode.shared_facet])
    def test_matrix_assembly_block(self, mode):
        """Test assembly of block matrices and vectors.

        Tests assembly into (a) monolithic blocked structures, PETSc
        Nest structures, and monolithic structures.
        """
        from petsc4py import PETSc

        from dolfinx.fem.petsc import apply_lifting as petsc_apply_lifting
        from dolfinx.fem.petsc import assemble_matrix as petsc_assemble_matrix
        from dolfinx.fem.petsc import assemble_vector as petsc_assemble_vector
        from dolfinx.fem.petsc import set_bc as petsc_set_bc

        mesh = create_unit_square(MPI.COMM_WORLD, 4, 8, ghost_mode=mode)
        p0, p1 = 1, 2
        P0 = element("Lagrange", mesh.basix_cell(), p0, dtype=default_real_type)
        P1 = element("Lagrange", mesh.basix_cell(), p1, dtype=default_real_type)
        P2 = element("Lagrange", mesh.basix_cell(), p0, dtype=default_real_type)
        V0 = functionspace(mesh, P0)
        V1 = functionspace(mesh, P1)
        V2 = functionspace(mesh, P2)

        # Locate facets on boundary
        facetdim = mesh.topology.dim - 1
        bndry_facets = locate_entities_boundary(
            mesh, facetdim, lambda x: np.isclose(x[0], 0.0) | np.isclose(x[0], 1.0)
        )
        bdofsV1 = locate_dofs_topological(V1, facetdim, bndry_facets)
        u_bc = PETSc.ScalarType(50.0)
        bc = dirichletbc(u_bc, bdofsV1, V1)

        # Define variational problem
        u, p, r = ufl.TrialFunction(V0), ufl.TrialFunction(V1), ufl.TrialFunction(V2)
        v, q, s = ufl.TestFunction(V0), ufl.TestFunction(V1), ufl.TestFunction(V2)
        g = -3.0

        a00 = inner(u, v) * dx
        a01 = inner(p, v) * dx
        a02 = inner(r, v) * dx
        a10 = inner(u, q) * dx
        a11 = inner(p, q) * dx
        a12 = inner(r, q) * dx
        a20 = inner(u, s) * dx
        a21 = inner(p, s) * dx
        a22 = inner(r, s) * dx

        L0 = ufl.ZeroBaseForm((v,))
        L1 = inner(g, q) * dx
        L2 = inner(g, s) * dx

        a_block = form([[a00, a01, a02], [a10, a11, a12], [a20, a21, a22]])
        L_block = form([L0, L1, L2])

        # Prepare a block problem with "None" on (1, 1) diagonal
        a_block_none = form([[a00, a01, a02], [None, None, a12], [a20, a21, a22]])

        def blocked():
            """Monolithic blocked."""
            A = petsc_assemble_matrix(a_block, bcs=[bc])
            A.assemble()
            b = petsc_assemble_vector(L_block, kind=PETSc.Vec.Type.MPI)
            bcs1 = fem.bcs_by_block(fem.extract_function_spaces(a_block, 1), bcs=[bc])
            petsc_apply_lifting(b, a_block, bcs=bcs1)
            b.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
            bcs0 = fem.bcs_by_block(fem.extract_function_spaces(L_block), [bc])
            petsc_set_bc(b, bcs0)

            assert A.getType() != "nest"

            with pytest.raises(ValueError):
                petsc_assemble_matrix(a_block_none, bcs=[bc])

            return A, b

        def nest():
            """Nested (MatNest)."""
            A = petsc_assemble_matrix(
                a_block,
                bcs=[bc],
                kind=[["baij", "aij", "aij"], ["aij", "", "aij"], ["aij", "aij", "aij"]],
            )
            A.assemble()
            assert A.type == "nest"

            with pytest.raises(ValueError):
                petsc_assemble_matrix(a_block_none, bcs=[bc])

            b = petsc_assemble_vector(L_block, kind="nest")
            bcs1 = fem.bcs_by_block(fem.extract_function_spaces(a_block, 1), bcs=[bc])
            petsc_apply_lifting(b, a_block, bcs=bcs1)
            for b_sub in b.getNestSubVecs():
                b_sub.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
            bcs0 = bcs_by_block([L.function_spaces[0] for L in L_block], [bc])
            petsc_set_bc(b, bcs0)
            b.assemble()

            return A, b

        def monolithic():
            """Monolithic version."""
            W = functionspace(mesh, mixed_element([P0, P1, P2]))
            u0, u1, u2 = ufl.TrialFunctions(W)
            v0, v1, v2 = ufl.TestFunctions(W)
            a = (
                inner(u0, v0) * dx
                + inner(u1, v1) * dx
                + inner(u0, v1) * dx
                + inner(u1, v0) * dx
                + inner(u0, v2) * dx
                + inner(u1, v2) * dx
                + inner(u2, v2) * dx
                + inner(u2, v0) * dx
                + inner(u2, v1) * dx
            )
            L = ufl.ZeroBaseForm((v0,)) + inner(g, v1) * dx + inner(g, v2) * dx
            a, L = form(a), form(L)

            bdofsW_V1 = locate_dofs_topological(W.sub(1), mesh.topology.dim - 1, bndry_facets)
            bc = dirichletbc(u_bc, bdofsW_V1, W.sub(1))
            A = petsc_assemble_matrix(a, bcs=[bc])
            A.assemble()
            b = petsc_assemble_vector(L)
            petsc_apply_lifting(b, [a], bcs=[[bc]])
            b.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
            petsc_set_bc(b, [bc])
            assert A.getType() != "nest"

            return A, b

        A_blocked, b_blocked = blocked()
        A_nest, b_nest = nest()
        A_monolithic, b_monolithic = monolithic()

        assert A_blocked.equal(A_nest)
        assert b_blocked.equal(b_nest)

        assert A_blocked.norm() == pytest.approx(A_monolithic.norm(), 1.0e-4)
        assert b_blocked.norm() == pytest.approx(b_monolithic.norm(), 1.0e-6)

        A_nest.destroy(), b_nest.destroy()
        A_blocked.destroy(), b_blocked.destroy()
        A_monolithic.destroy(), b_monolithic.destroy()

    @pytest.mark.parametrize("mode", [GhostMode.none, GhostMode.shared_facet])
    def test_matrix_assembly_block_vector(self, mode):
        """Test assembly of block matrices and vectors.

        Tests assembly into (a) monolithic blocked structures, PETSc
        Nest structures, and monolithic structures.
        """
        from petsc4py import PETSc

        from dolfinx.fem.petsc import apply_lifting as petsc_apply_lifting
        from dolfinx.fem.petsc import assemble_matrix as petsc_assemble_matrix
        from dolfinx.fem.petsc import assemble_vector as petsc_assemble_vector
        from dolfinx.fem.petsc import set_bc as petsc_set_bc

        mesh = create_unit_square(MPI.COMM_WORLD, 4, 8, ghost_mode=mode)

        P0 = element("Lagrange", mesh.basix_cell(), 2, dtype=default_real_type, shape=(2,))
        P1 = element("Lagrange", mesh.basix_cell(), 1, dtype=default_real_type)
        V0 = functionspace(mesh, P0)
        V1 = functionspace(mesh, P1)

        # Locate facets on boundary
        facetdim = mesh.topology.dim - 1
        bndry_facets = locate_entities_boundary(
            mesh, facetdim, lambda x: np.isclose(x[0], 0.0) | np.isclose(x[0], 1.0)
        )
        bdofsV1 = locate_dofs_topological(V1, facetdim, bndry_facets)
        u_bc = PETSc.ScalarType(50.0)
        bc = dirichletbc(u_bc, bdofsV1, V1)

        # Define variational problem
        u, p = ufl.TrialFunction(V0), ufl.TrialFunction(V1)
        v, q = ufl.TestFunction(V0), ufl.TestFunction(V1)
        g = -3.0

        a00 = inner(u, v) * dx
        a01 = inner(p, v[0] + v[1]) * dx
        a10 = inner(u[0] + u[1], q) * dx
        a11 = inner(p, q) * dx

        L0 = ufl.ZeroBaseForm((v,))
        L1 = inner(g, q) * dx

        a_block = form([[a00, a01], [a10, a11]])
        L_block = form([L0, L1])

        def blocked():
            """Monolithic blocked."""
            A = petsc_assemble_matrix(a_block, bcs=[bc])
            A.assemble()
            b = petsc_assemble_vector(L_block, kind=PETSc.Vec.Type.MPI)
            bcs1 = fem.bcs_by_block(fem.extract_function_spaces(a_block, 1), bcs=[bc])
            petsc_apply_lifting(b, a_block, bcs=bcs1)
            b.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
            bcs0 = fem.bcs_by_block(fem.extract_function_spaces(L_block), [bc])
            petsc_set_bc(b, bcs0)

            assert A.getType() != "nest"
            return A, b

        def nest():
            """Nested (MatNest)."""
            A = petsc_assemble_matrix(a_block, bcs=[bc], kind="nest")
            A.assemble()

            assert A.type == "nest"

            b = petsc_assemble_vector(L_block, kind="nest")
            bcs1 = fem.bcs_by_block(fem.extract_function_spaces(a_block, 1), bcs=[bc])
            petsc_apply_lifting(b, a_block, bcs=bcs1)
            for b_sub in b.getNestSubVecs():
                b_sub.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
            bcs0 = bcs_by_block([L.function_spaces[0] for L in L_block], [bc])
            petsc_set_bc(b, bcs0)
            b.assemble()

            return A, b

        def monolithic():
            """Monolithic version."""
            W = functionspace(mesh, mixed_element([P0, P1]))
            u0, u1 = ufl.TrialFunctions(W)
            v0, v1 = ufl.TestFunctions(W)
            a = (
                inner(u0, v0) * dx
                + inner(u1, v1) * dx
                + inner(u0[0] + u0[1], v1) * dx
                + inner(u1, v0[0] + v0[1]) * dx
            )
            L = ufl.ZeroBaseForm((v0,)) + inner(g, v1) * dx
            a, L = form(a), form(L)

            bdofsW_V1 = locate_dofs_topological(W.sub(1), mesh.topology.dim - 1, bndry_facets)
            bc = dirichletbc(u_bc, bdofsW_V1, W.sub(1))
            A = petsc_assemble_matrix(a, bcs=[bc])
            A.assemble()
            b = petsc_assemble_vector(L)
            petsc_apply_lifting(b, [a], bcs=[[bc]])
            b.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
            petsc_set_bc(b, [bc])
            assert A.getType() != "nest"

            return A, b

        A_blocked, b_blocked = blocked()
        A_nest, b_nest = nest()
        A_monolithic, b_monolithic = monolithic()

        assert A_blocked.equal(A_nest)
        assert b_blocked.equal(b_nest)

        assert A_blocked.norm() == pytest.approx(A_monolithic.norm(), 1.0e-4)
        assert b_blocked.norm() == pytest.approx(b_monolithic.norm(), 1.0e-6)

        A_nest.destroy(), b_nest.destroy()
        A_blocked.destroy(), b_blocked.destroy()
        A_monolithic.destroy(), b_monolithic.destroy()

    @pytest.mark.parametrize("mode", [GhostMode.none, GhostMode.shared_facet])
    def test_assembly_solve_block(self, mode):
        """Solve a two-field mass-matrix like problem with block matrix approaches."""
        from petsc4py import PETSc

        from dolfinx.fem.petsc import apply_lifting as petsc_apply_lifting
        from dolfinx.fem.petsc import assemble_matrix as petsc_assemble_matrix
        from dolfinx.fem.petsc import assemble_vector as petsc_assemble_vector
        from dolfinx.fem.petsc import set_bc as petsc_set_bc

        mesh = create_unit_square(MPI.COMM_WORLD, 32, 31, ghost_mode=mode)
        P = element("Lagrange", mesh.basix_cell(), 1, dtype=default_real_type)
        V0 = functionspace(mesh, P)
        V1 = V0.clone()

        # Locate facets on boundary
        facetdim = mesh.topology.dim - 1
        bndry_facets = locate_entities_boundary(
            mesh, facetdim, lambda x: np.isclose(x[0], 0.0) | np.isclose(x[0], 1.0)
        )

        bdofsV0 = locate_dofs_topological(V0, facetdim, bndry_facets)
        bdofsV1 = locate_dofs_topological(V1, facetdim, bndry_facets)

        u0_bc = PETSc.ScalarType(50.0)
        u1_bc = PETSc.ScalarType(20.0)
        bcs = [dirichletbc(u0_bc, bdofsV0, V0), dirichletbc(u1_bc, bdofsV1, V1)]

        # Variational problem
        u, p = ufl.TrialFunction(V0), ufl.TrialFunction(V1)
        v, q = ufl.TestFunction(V0), ufl.TestFunction(V1)
        f = 1.0
        g = -3.0

        a00 = form(inner(u, v) * dx)
        a01 = None
        a10 = None
        a11 = form(inner(p, q) * dx)
        L0 = form(inner(f, v) * dx)
        L1 = form(inner(g, q) * dx)

        def monitor(ksp, its, rnorm):
            pass
            # print("Norm:", its, rnorm)

        def blocked():
            """Blocked."""
            a = [[a00, a01], [a10, a11]]
            A = petsc_assemble_matrix(a, bcs=bcs)
            b = petsc_assemble_vector([L0, L1], kind=PETSc.Vec.Type.MPI)
            bcs1 = fem.bcs_by_block(fem.extract_function_spaces(a, 1), bcs=bcs)
            petsc_apply_lifting(b, a, bcs=bcs1)
            b.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
            bcs0 = fem.bcs_by_block(fem.extract_function_spaces([L0, L1]), bcs)
            petsc_set_bc(b, bcs0)

            A.assemble()
            x = A.createVecLeft()
            ksp = PETSc.KSP()
            ksp.create(mesh.comm)
            ksp.setOperators(A)
            ksp.setMonitor(monitor)
            ksp.setType("cg")
            ksp.setTolerances(rtol=1.0e-14)
            ksp.setFromOptions()
            ksp.solve(b, x)

            Anorm = A.norm()
            bnorm = b.norm()
            xnorm = x.norm()
            ksp.destroy(), A.destroy(), b.destroy(), x.destroy()
            return Anorm, bnorm, xnorm

        def nested():
            """Nested (MatNest)."""
            a = [[a00, a01], [a10, a11]]
            A = petsc_assemble_matrix(a, bcs=bcs, diag=1.0, kind="nest")
            A.assemble()
            b = petsc_assemble_vector([L0, L1], kind="nest")
            bcs1 = fem.bcs_by_block(fem.extract_function_spaces(a, 1), bcs=bcs)
            petsc_apply_lifting(b, a, bcs=bcs1)
            for b_sub in b.getNestSubVecs():
                b_sub.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
            bcs0 = bcs_by_block([L0.function_spaces[0], L1.function_spaces[0]], bcs)
            petsc_set_bc(b, bcs0)
            b.assemble()

            x = b.copy()
            ksp = PETSc.KSP()
            ksp.create(mesh.comm)
            ksp.setMonitor(monitor)
            ksp.setOperators(A)
            ksp.setType("cg")
            ksp.setTolerances(rtol=1.0e-12)
            ksp.setFromOptions()
            ksp.solve(b, x)

            Anorm = nest_matrix_norm(A)
            # bnorm = b.norm()
            bnorm = 0.0
            for b_sub in b.getNestSubVecs():
                bnorm += b_sub.norm() ** 2
            bnorm = np.sqrt(bnorm)
            xnorm = x.norm()
            ksp.destroy(), A.destroy(), b.destroy(), x.destroy()

            return Anorm, bnorm, xnorm

        def monolithic():
            """Monolithic version."""
            E = mixed_element([P, P])
            W = functionspace(mesh, E)
            u0, u1 = ufl.TrialFunctions(W)
            v0, v1 = ufl.TestFunctions(W)
            a = inner(u0, v0) * dx + inner(u1, v1) * dx
            L = inner(f, v0) * ufl.dx + inner(g, v1) * dx
            a, L = form(a), form(L)

            bdofsW0_V0 = locate_dofs_topological(W.sub(0), facetdim, bndry_facets)
            bdofsW1_V1 = locate_dofs_topological(W.sub(1), facetdim, bndry_facets)
            bcs = [
                dirichletbc(u0_bc, bdofsW0_V0, W.sub(0)),
                dirichletbc(u1_bc, bdofsW1_V1, W.sub(1)),
            ]

            A = petsc_assemble_matrix(a, bcs=bcs)
            A.assemble()
            b = petsc_assemble_vector(L)
            petsc_apply_lifting(b, [a], [bcs])
            b.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
            petsc_set_bc(b, bcs)

            x = b.copy()
            ksp = PETSc.KSP()
            ksp.create(mesh.comm)
            ksp.setMonitor(monitor)
            ksp.setOperators(A)
            ksp.setType("cg")
            ksp.getPC().setType("jacobi")
            ksp.setTolerances(rtol=1.0e-12)
            ksp.setFromOptions()
            ksp.solve(b, x)
            Anorm = A.norm()
            bnorm = b.norm()
            xnorm = x.norm()
            ksp.destroy(), A.destroy(), b.destroy(), x.destroy()
            return Anorm, bnorm, xnorm

        Anorm0, bnorm0, xnorm0 = blocked()
        Anorm1, bnorm1, xnorm1 = nested()
        assert Anorm1 == pytest.approx(Anorm0, 1.0e-6)
        assert bnorm1 == pytest.approx(bnorm0, 1.0e-6)
        assert xnorm1 == pytest.approx(xnorm0, 1.0e-5)

        Anorm2, bnorm2, xnorm2 = monolithic()
        assert Anorm2 == pytest.approx(Anorm0, 1.0e-6)
        assert bnorm2 == pytest.approx(bnorm0, 1.0e-6)
        assert xnorm2 == pytest.approx(xnorm0, 1.0e-5)

    @pytest.mark.parametrize(
        "mesh",
        [
            create_unit_square(MPI.COMM_WORLD, 12, 11, ghost_mode=GhostMode.none),
            create_unit_square(MPI.COMM_WORLD, 12, 11, ghost_mode=GhostMode.shared_facet),
            create_unit_cube(MPI.COMM_WORLD, 3, 7, 3, ghost_mode=GhostMode.none),
            create_unit_cube(MPI.COMM_WORLD, 3, 7, 3, ghost_mode=GhostMode.shared_facet),
        ],
    )
    def test_assembly_solve_taylor_hood(self, mesh) -> None:
        """Assemble Stokes problem with Taylor-Hood elements and solve."""
        from petsc4py import PETSc

        from dolfinx.fem.petsc import apply_lifting as petsc_apply_lifting
        from dolfinx.fem.petsc import assemble_matrix as petsc_assemble_matrix
        from dolfinx.fem.petsc import assemble_vector as petsc_assemble_vector
        from dolfinx.fem.petsc import set_bc as petsc_set_bc

        gdim = mesh.geometry.dim
        P2 = functionspace(mesh, ("Lagrange", 2, (gdim,)))
        P1 = functionspace(mesh, ("Lagrange", 1))

        def boundary0(x):
            """Define boundary x = 0."""
            return np.isclose(x[0], 0.0)

        def boundary1(x):
            """Define boundary x = 1."""
            return np.isclose(x[0], 1.0)

        # Locate facets on boundaries
        facetdim = mesh.topology.dim - 1
        bndry_facets0 = locate_entities_boundary(mesh, facetdim, boundary0)
        bndry_facets1 = locate_entities_boundary(mesh, facetdim, boundary1)

        bdofs0 = locate_dofs_topological(P2, facetdim, bndry_facets0)
        bdofs1 = locate_dofs_topological(P2, facetdim, bndry_facets1)

        bc_value = np.ones(mesh.geometry.dim, dtype=PETSc.ScalarType)
        bc0 = dirichletbc(bc_value, bdofs0, P2)
        bc1 = dirichletbc(bc_value, bdofs1, P2)

        u, p = ufl.TrialFunction(P2), ufl.TrialFunction(P1)
        v, q = ufl.TestFunction(P2), ufl.TestFunction(P1)

        a00 = inner(ufl.grad(u), ufl.grad(v)) * dx
        a01 = ufl.inner(p, ufl.div(v)) * dx
        a10 = ufl.inner(ufl.div(u), q) * dx
        a11 = None

        p00 = a00
        p01, p10 = None, None
        p11 = inner(p, q) * dx

        # We need a 'zero' form for the 'zero' part of L
        f = Function(P2)
        L0 = ufl.inner(f, v) * dx
        L1 = ufl.ZeroBaseForm((q,))

        def nested_solve():
            """Nested solver."""
            a = form([[a00, a01], [a10, a11]])
            L = form([L0, L1])
            A = petsc_assemble_matrix(a, bcs=[bc0, bc1], kind=[["baij", "aij"], ["aij", ""]])
            A.assemble()
            P = petsc_assemble_matrix(
                form([[p00, p01], [p10, p11]]), bcs=[bc0, bc1], kind=[["aij", "aij"], ["aij", ""]]
            )
            P.assemble()
            b = petsc_assemble_vector(L, kind="nest")

            bcs1 = fem.bcs_by_block(fem.extract_function_spaces(a, 1), [bc0, bc1])
            petsc_apply_lifting(b, a, bcs1)
            for b_sub in b.getNestSubVecs():
                b_sub.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
            bcs0 = bcs_by_block(extract_function_spaces(L), [bc0, bc1])
            petsc_set_bc(b, bcs0)
            b.assemble()

            ksp = PETSc.KSP()
            ksp.create(mesh.comm)
            ksp.setOperators(A, P)
            nested_IS = P.getNestISs()
            ksp.setType("minres")
            pc = ksp.getPC()
            pc.setType("fieldsplit")
            pc.setFieldSplitIS(["u", nested_IS[0][0]], ["p", nested_IS[1][1]])
            ksp_u, ksp_p = pc.getFieldSplitSubKSP()
            ksp_u.setType("preonly")
            ksp_u.getPC().setType("lu")
            ksp_p.setType("preonly")
            ksp_p.getPC().setType("lu")

            def monitor(ksp, its, rnorm):
                pass

            ksp.setTolerances(rtol=1.0e-8, max_it=50)
            ksp.setMonitor(monitor)
            ksp.setFromOptions()
            x = b.copy()
            ksp.solve(b, x)
            assert ksp.getConvergedReason() > 0
            norms = (b.norm(), x.norm(), nest_matrix_norm(A), nest_matrix_norm(P))
            pc.destroy(), ksp.destroy()
            A.destroy()
            b.destroy(), x.destroy()
            return norms

        def blocked_solve():
            """Blocked (monolithic) solver."""
            A = petsc_assemble_matrix(form([[a00, a01], [a10, a11]]), bcs=[bc0, bc1])
            A.assemble()
            P = petsc_assemble_matrix(form([[p00, p01], [p10, p11]]), bcs=[bc0, bc1])
            P.assemble()
            L, a = form([L0, L1]), form([[a00, a01], [a10, a11]])
            b = petsc_assemble_vector(L, kind=PETSc.Vec.Type.MPI)
            bcs1 = fem.bcs_by_block(fem.extract_function_spaces(a, 1), [bc0, bc1])
            petsc_apply_lifting(b, a, bcs=bcs1)
            b.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
            bcs0 = fem.bcs_by_block(fem.extract_function_spaces(L), bcs=[bc0, bc1])
            petsc_set_bc(b, bcs0)

            ksp = PETSc.KSP()
            ksp.create(mesh.comm)
            ksp.setOperators(A, P)
            ksp.setType("minres")
            pc = ksp.getPC()
            pc.setType("lu")
            ksp.setTolerances(rtol=1.0e-8, max_it=50)
            ksp.setFromOptions()
            x = A.createVecRight()
            ksp.solve(b, x)
            assert ksp.getConvergedReason() > 0
            ksp.destroy()
            return b.norm(), x.norm(), A.norm(), P.norm()

        def monolithic_solve():
            """Monolithic (interleaved) solver."""
            P2_el = element(
                "Lagrange",
                mesh.basix_cell(),
                2,
                shape=(mesh.geometry.dim,),
                dtype=default_real_type,
            )
            P1_el = element("Lagrange", mesh.basix_cell(), 1, dtype=default_real_type)
            TH = mixed_element([P2_el, P1_el])
            W = functionspace(mesh, TH)
            (u, p) = ufl.TrialFunctions(W)
            (v, q) = ufl.TestFunctions(W)
            a00 = ufl.inner(ufl.grad(u), ufl.grad(v)) * dx
            a01 = ufl.inner(p, ufl.div(v)) * dx
            a10 = ufl.inner(ufl.div(u), q) * dx
            a = a00 + a01 + a10

            p00 = ufl.inner(ufl.grad(u), ufl.grad(v)) * dx
            p11 = ufl.inner(p, q) * dx
            p_form = p00 + p11

            f = Function(W.sub(0).collapse()[0])
            L0 = inner(f, v) * dx
            L1 = ufl.ZeroBaseForm((q,))
            L = L0 + L1
            a, p_form, L = form(a), form(p_form), form(L)

            bdofsW0_P2_0 = locate_dofs_topological((W.sub(0), P2), facetdim, bndry_facets0)
            bdofsW0_P2_1 = locate_dofs_topological((W.sub(0), P2), facetdim, bndry_facets1)
            u0 = Function(P2)
            u0.x.array[:] = 1.0
            bc0 = dirichletbc(u0, bdofsW0_P2_0, W.sub(0))
            bc1 = dirichletbc(u0, bdofsW0_P2_1, W.sub(0))

            A = petsc_assemble_matrix(a, bcs=[bc0, bc1])
            A.assemble()
            P = petsc_assemble_matrix(p_form, bcs=[bc0, bc1])
            P.assemble()

            b = petsc_assemble_vector(L)
            petsc_apply_lifting(b, [a], bcs=[[bc0, bc1]])
            b.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
            petsc_set_bc(b, [bc0, bc1])

            ksp = PETSc.KSP()
            ksp.create(mesh.comm)
            ksp.setOperators(A, P)
            ksp.setType("minres")
            pc = ksp.getPC()
            pc.setType("lu")

            def monitor(ksp, its, rnorm):
                # print("Num it, rnorm:", its, rnorm)
                pass

            ksp.setTolerances(rtol=1.0e-8, max_it=100)
            ksp.setMonitor(monitor)
            ksp.setFromOptions()
            x = A.createVecRight()
            ksp.solve(b, x)
            assert ksp.getConvergedReason() > 0
            ksp.destroy()
            return b.norm(), x.norm(), A.norm(), P.norm()

        bnorm0, xnorm0, Anorm0, Pnorm0 = nested_solve()
        bnorm1, xnorm1, Anorm1, Pnorm1 = blocked_solve()
        assert bnorm1 == pytest.approx(bnorm0, 1.0e-6)
        assert xnorm1 == pytest.approx(xnorm0, 1.0e-5)
        assert Anorm1 == pytest.approx(Anorm0, 1.0e-4)
        assert Pnorm1 == pytest.approx(Pnorm0, 1.0e-6)

        bnorm2, xnorm2, Anorm2, Pnorm2 = monolithic_solve()
        assert bnorm2 == pytest.approx(bnorm1, 1.0e-6)
        assert xnorm2 == pytest.approx(xnorm1, 1.0e-5)
        assert Anorm2 == pytest.approx(Anorm1, 1.0e-4)
        assert Pnorm2 == pytest.approx(Pnorm1, 1.0e-6)

    def test_basic_interior_facet_assembly(self) -> None:
        """Test basic assembly of interior facet terms."""
        from petsc4py import PETSc

        from dolfinx.fem.petsc import assemble_matrix as petsc_assemble_matrix
        from dolfinx.fem.petsc import assemble_vector as petsc_assemble_vector

        mesh = create_rectangle(
            MPI.COMM_WORLD,
            [np.array([0.0, 0.0]), np.array([1.0, 1.0])],
            [5, 5],
            cell_type=CellType.triangle,
            ghost_mode=GhostMode.shared_facet,
        )
        V = functionspace(mesh, ("DG", 1))
        u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
        a = ufl.inner(ufl.avg(u), ufl.avg(v)) * ufl.dS
        a = form(a)
        A = petsc_assemble_matrix(a)
        A.assemble()
        assert isinstance(A, PETSc.Mat)
        L = ufl.conj(ufl.avg(v)) * ufl.dS
        L = form(L)
        b = petsc_assemble_vector(L)
        b.assemble()
        assert isinstance(b, PETSc.Vec)
        A.destroy()
        b.destroy()

    @pytest.mark.parametrize(
        "mesh",
        [
            create_unit_square(MPI.COMM_WORLD, 5, 5, ghost_mode=GhostMode.shared_facet),
            create_unit_cube(MPI.COMM_WORLD, 5, 5, 5, ghost_mode=GhostMode.shared_facet),
        ],
    )
    def test_symmetry_interior_facet_assembly(self, mesh):
        """Test that assembled matrices from interior facet terms are symmetric."""
        from petsc4py import PETSc

        from dolfinx.fem.petsc import apply_lifting as petsc_apply_lifting
        from dolfinx.fem.petsc import assemble_matrix as petsc_assemble_matrix
        from dolfinx.fem.petsc import assemble_vector as petsc_assemble_vector
        from dolfinx.fem.petsc import set_bc as petsc_set_bc

        def bc(V):
            facetdim = mesh.topology.dim - 1
            bndry_facets = locate_entities_boundary(mesh, facetdim, lambda x: np.isclose(x[0], 0.0))
            bdofsV = locate_dofs_topological(V, facetdim, bndry_facets)
            u_bc = Function(V)
            return dirichletbc(u_bc, bdofsV)

        V0 = functionspace(mesh, ("N2E", 2))
        V1 = functionspace(mesh, ("RT", 3))
        u0, v0 = ufl.TrialFunction(V0), ufl.TestFunction(V0)
        u1, v1 = ufl.TrialFunction(V1), ufl.TestFunction(V1)
        a00 = inner(u0, v0) * dx
        a11 = inner(u1, v1) * dx
        a01 = inner(ufl.avg(u1), ufl.avg(v0)) * dS
        a10 = inner(ufl.avg(u0), ufl.avg(v1)) * dS
        a = form([[a00, a01], [a10, a11]])
        L0 = inner(ufl.unit_vector(0, mesh.geometry.dim), ufl.avg(v0)) * dS
        L1 = inner(ufl.unit_vector(1, mesh.geometry.dim), ufl.avg(v1)) * dS
        L = form([L0, L1])
        # without boundary conditions
        A = petsc_assemble_matrix(a)
        A.assemble()
        assert isinstance(A, PETSc.Mat)
        assert A.isSymmetric(tol=1.0e-4)
        A.destroy()

        # With boundary conditions
        bcs = [bc(V0), bc(V1)]
        A = petsc_assemble_matrix(a, bcs=bcs)
        b = petsc_assemble_vector(L, kind=PETSc.Vec.Type.MPI)
        bcs1 = fem.bcs_by_block(fem.extract_function_spaces(a, 1), bcs)
        petsc_apply_lifting(b, a, bcs=bcs1)
        b.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
        bcs0 = fem.bcs_by_block(fem.extract_function_spaces(L), bcs=bcs)
        petsc_set_bc(b, bcs0)

        A.assemble()
        b.assemble()
        assert isinstance(A, PETSc.Mat)
        assert isinstance(b, PETSc.Vec)
        assert A.isSymmetric(tol=1.0e-4)
        A.destroy()
        b.destroy()

        V0 = functionspace(mesh, ("N2E", 1))
        V1 = functionspace(mesh, ("Regge", 1))
        u0, v0 = ufl.TrialFunction(V0), ufl.TestFunction(V0)
        u1, v1 = ufl.TrialFunction(V1), ufl.TestFunction(V1)
        n = ufl.FacetNormal(mesh)
        a00 = inner(u0, v0) * dx
        a11 = inner(u1, v1) * dx
        a01 = inner(ufl.dot(ufl.avg(u1), n("+")), ufl.avg(v0)) * dS
        a10 = inner(ufl.avg(u0), ufl.dot(ufl.avg(v1), n("+"))) * dS
        a = form([[a00, a01], [a10, a11]])
        L0 = inner(ufl.unit_vector(0, mesh.geometry.dim), ufl.avg(v0)) * dS
        L1 = inner(ufl.unit_matrix(1, 1, mesh.geometry.dim), ufl.avg(v1)) * dS
        L = form([L0, L1])

        # Without boundary conditions
        A = petsc_assemble_matrix(a)
        A.assemble()
        assert isinstance(A, PETSc.Mat)
        assert A.isSymmetric(tol=1.0e-4)
        A.destroy()

        # With boundary conditions
        bcs = [bc(V0), bc(V1)]
        A = petsc_assemble_matrix(a, bcs=bcs)
        b = petsc_assemble_vector(L, kind=PETSc.Vec.Type.MPI)
        bcs1 = fem.bcs_by_block(fem.extract_function_spaces(a, 1), bcs=bcs)
        petsc_apply_lifting(b, a, bcs=bcs1)
        b.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
        bcs0 = fem.bcs_by_block(fem.extract_function_spaces(L), bcs=bcs)
        petsc_set_bc(b, bcs0)

        A.assemble()
        b.assemble()
        assert isinstance(A, PETSc.Mat)
        assert isinstance(b, PETSc.Vec)
        assert A.isSymmetric(tol=1.0e-4)
        A.destroy()
        b.destroy()

    @pytest.mark.parametrize("kind", ["nest", "mpi", None])
    def test_pack_coefficients(self, kind):
        """Test packing of form coefficients ahead of main assembly call."""
        from petsc4py import PETSc

        from dolfinx.fem.petsc import assemble_matrix as petsc_assemble_matrix
        from dolfinx.fem.petsc import assemble_vector as petsc_assemble_vector

        mesh = create_unit_square(MPI.COMM_WORLD, 12, 15)

        if kind is None:
            # Non-blocked
            V = functionspace(mesh, ("Lagrange", 1))
            u = Function(V)
            v = ufl.TestFunction(V)
            c = Constant(mesh, PETSc.ScalarType(12.0))
            F = ufl.inner(c, v) * dx - c * ufl.sqrt(u * u) * ufl.inner(u, v) * dx
            u.x.array[:] = 10.0
            _F = form(F)
        else:
            V = functionspace(mesh, ("Lagrange", 1))
            V2 = V.clone()
            # Each block needs its own test space: a space shared by two
            # rows leaves the block a dof belongs to ambiguous
            V3 = V.clone()
            u = Function(V)
            u.interpolate(lambda x: x[0] * x[1])
            u2 = Function(V2)
            v2 = ufl.TestFunction(V2)
            v3 = ufl.TestFunction(V3)
            c = Constant(mesh, PETSc.ScalarType(12.0))
            u2.interpolate(lambda x: x[0] + x[1])
            F = [c**2 * ufl.inner(u * u2, v2) * dx, c * ufl.inner(u * u2 * u2, v3) * dx]
            _F = form(F)

        # -- Test vector
        b0 = petsc_assemble_vector(_F, kind=kind)
        b0.assemble()
        constants = pack_constants(_F)
        coeffs = pack_coefficients(_F)
        with b0.localForm() as _b0:
            for c in [(None, None), (None, coeffs), (constants, None), (constants, coeffs)]:
                b = petsc_assemble_vector(_F, c[0], c[1], kind=kind)
                b.assemble()
                with b.localForm() as _b:
                    assert (_b0.array_r == _b.array_r).all()

        # Change coefficients and constants, check that it reflected in the vector
        if kind is None:
            constants *= 5.0
        else:
            for const in constants:
                const *= 5.0
        if kind is None:
            for coeff in coeffs.values():
                coeff *= 5.0
        else:
            for coeff in coeffs:
                for c in coeff.values():
                    c *= 5.0

        for c in [(constants, None), (None, coeffs), (constants, coeffs)]:
            b = petsc_assemble_vector(_F, c[0], c[1], kind=kind)
            b.assemble()
            diff = b0.copy()
            diff.axpy(-1.0, b)
            assert diff.norm() > 1.0e-5

        # -- Test matrix
        if kind is None:
            du = ufl.TrialFunction(V)
            _J = ufl.derivative(F, u, du)
        else:
            du = [ufl.TrialFunction(V), ufl.TrialFunction(V2)]
            us = [u, u2]
            _J = [
                [ufl.derivative(F[j], us[i], du[i]) for i in range(len(F))] for j in range(len(du))
            ]

        J = form(_J)
        A0 = petsc_assemble_matrix(J, kind=kind)
        A0.assemble()

        constants = pack_constants(J)
        coeffs = pack_coefficients(J)
        tol = float(100 * np.finfo(default_scalar_type()).eps)
        for c in [(None, None), (None, coeffs), (constants, None), (constants, coeffs)]:
            A = petsc_assemble_matrix(J, constants=c[0], coeffs=c[1], kind=kind)
            A.assemble()
            if kind == "nest":
                # Nest does not have norm implemented
                for i in range(2):
                    for j in range(2):
                        Asub = A.getNestSubMatrix(i, j)
                        A0sub = A0.getNestSubMatrix(i, j)
                        assert 0.0 == pytest.approx((Asub - A0sub).norm(), abs=tol)  # /NOSONAR
                        Asub.destroy()
                        A0sub.destroy()
            else:
                assert 0.0 == pytest.approx((A - A0).norm(), abs=tol)  # /NOSONAR

        # Change coefficients and constants
        if kind is None:
            constants *= 5.0
        else:
            for ci in constants:
                for cij in ci:
                    cij *= 5.0
        if kind is None:
            for coeff in coeffs.values():
                coeff *= 5.0
        else:
            for ci in coeffs:
                for cij in ci:
                    for c in cij.values():
                        c *= 5.0
        # Re-assemble with either new coefficients, new constants or both and check that
        # the matrix changes
        for c in [(None, coeffs), (constants, None), (constants, coeffs)]:
            A = petsc_assemble_matrix(J, constants=c[0], coeffs=c[1], kind=kind)
            A.assemble()
            if kind == "nest":
                # Nest does not have norm implemented
                for i in range(2):
                    for j in range(2):
                        Asub = A.getNestSubMatrix(i, j)
                        A0sub = A0.getNestSubMatrix(i, j)
                        assert (Asub - A0sub).norm() > 1.0e-5  # /NOSONAR
                        Asub.destroy()
                        A0sub.destroy()
            else:
                assert (A - A0).norm() > 1.0e-5  # /NOSONAR
            A.destroy()
        A0.destroy()

    @pytest.mark.parametrize("kind", ["nest", "mpi"])
    def test_lifting_coefficients(self, kind):
        """Test applying lifting with packed coefficients."""
        from dolfinx.fem.petsc import apply_lifting as petsc_apply_lifting
        from dolfinx.fem.petsc import create_vector as petsc_create_vector

        mesh = create_unit_square(MPI.COMM_WORLD, 12, 15)
        V = functionspace(mesh, ("Lagrange", 1))
        Q = V.clone()
        k = Function(V)
        k.interpolate(lambda x: x[0] * x[1])
        u = ufl.TrialFunction(V)
        v = ufl.TestFunction(V)
        p = ufl.TrialFunction(Q)
        q = ufl.TestFunction(Q)

        J = form(
            [[k * ufl.inner(u, v) * dx, None], [ufl.inner(u, q) * dx, k * ufl.inner(p, q) * dx]]
        )

        mesh.topology.create_connectivity(mesh.topology.dim - 1, mesh.topology.dim)
        bndry_facets = exterior_facet_indices(mesh.topology)
        bndry_dofs = locate_dofs_topological(V, mesh.topology.dim - 1, bndry_facets)
        bcs = [dirichletbc(default_scalar_type(2.0), bndry_dofs, V)]

        bcs1 = bcs_by_block(extract_function_spaces(J, 1), bcs)

        # Apply lifting with input coefficient
        coeffs = pack_coefficients(J)
        b = petsc_create_vector([V, Q], kind=kind)
        assert b.equal(petsc_create_vector([V, Q]))
        petsc_apply_lifting(b, J, bcs=bcs1, coeffs=coeffs)
        b.assemble()

        # Reference lifting
        b_ref = petsc_create_vector([V, Q], kind=kind)
        petsc_apply_lifting(b_ref, J, bcs=bcs1)
        b_ref.assemble()

        np.testing.assert_allclose(b.array_r, b_ref.array_r, rtol=1e-12)

    def test_coefficents_non_constant(self) -> None:
        """Test packing coefficients with non-constant values."""
        from dolfinx.fem.petsc import assemble_vector as petsc_assemble_vector

        mesh = create_unit_square(MPI.COMM_WORLD, 3, 5)
        V = functionspace(mesh, ("Lagrange", 3))  # degree 3 so that interpolation is exact

        u = Function(V)
        u.interpolate(lambda x: x[0] * x[1] ** 2)
        x = SpatialCoordinate(mesh)

        v = ufl.TestFunction(V)

        # -- Volume integral vector
        F = form((ufl.inner(u, v) - ufl.inner(x[0] * x[1] ** 2, v)) * dx)
        b0 = petsc_assemble_vector(F)
        b0.assemble()
        assert np.linalg.norm(b0.array) == pytest.approx(
            0.0, abs=float(np.sqrt(np.finfo(mesh.geometry.x.dtype).eps))
        )

        # -- Exterior facet integral vector
        F = form((ufl.inner(u, v) - ufl.inner(x[0] * x[1] ** 2, v)) * ds)
        b0 = petsc_assemble_vector(F)
        b0.assemble()
        assert np.linalg.norm(b0.array) == pytest.approx(
            0.0, abs=float(np.sqrt(np.finfo(mesh.geometry.x.dtype).eps))
        )

        # -- Interior facet integral vector
        V = functionspace(mesh, ("DG", 3))  # degree 3 so that interpolation is exact

        u0 = Function(V)
        u0.interpolate(lambda x: x[1] ** 2)
        u1 = Function(V)
        u1.interpolate(lambda x: x[0])
        x = SpatialCoordinate(mesh)

        v = ufl.TestFunction(V)

        F = (
            ufl.inner(u1("+") * u0("-"), ufl.avg(v)) - ufl.inner(x[0] * x[1] ** 2, ufl.avg(v))
        ) * ufl.dS
        F = form(F)
        b0 = petsc_assemble_vector(F)
        b0.assemble()
        assert np.linalg.norm(b0.array) == pytest.approx(
            0.0, abs=float(np.sqrt(np.finfo(mesh.geometry.x.dtype).eps))
        )

        b0.destroy()

    def test_assemble_empty_rank_mesh(self):
        """Assembly on mesh where some ranks are empty."""
        from petsc4py import PETSc

        from dolfinx.fem.petsc import assemble_matrix as petsc_assemble_matrix
        from dolfinx.fem.petsc import assemble_vector as petsc_assemble_vector

        comm = MPI.COMM_WORLD
        cell_type = CellType.triangle
        domain = ufl.Mesh(
            element("Lagrange", cell_type.name, 1, shape=(2,), dtype=default_real_type)
        )

        def partitioner(comm, nparts, dual_graph, cell_weights, edge_weights, ghosting):
            """Leave cells on the current rank."""
            dest = np.full(len(cells), comm.rank, dtype=np.int32)
            return graph.adjacencylist(dest)

        if comm.rank == 0:
            # Put cells on rank 0
            cells = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
            x = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=default_real_type)
        else:
            # No cells on other ranks
            cells = np.empty((0, 3), dtype=np.int64)
            x = np.empty((0, 2), dtype=default_real_type)

        mesh = create_mesh(comm, cells, domain, x, partitioner)

        V = functionspace(mesh, ("Lagrange", 2))
        u, v = ufl.TrialFunction(V), ufl.TestFunction(V)

        f, k, zero = Function(V), Function(V), Function(V)
        f.x.array[:] = 10.0
        k.x.array[:] = 1.0
        zero.x.array[:] = 0.0
        a = form(inner(k * u, v) * dx + inner(zero * u, v) * ds)
        L = form(inner(f, v) * dx + inner(zero, v) * ds)
        M = form(2 * k * dx + k * ds)

        sum = comm.allreduce(assemble_scalar(M), op=MPI.SUM)
        assert sum == pytest.approx(6.0)

        # Assemble
        A = petsc_assemble_matrix(a)
        A.assemble()
        b = petsc_assemble_vector(L)
        b.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)

        # Solve
        ksp = PETSc.KSP()
        ksp.create(mesh.comm)
        ksp.setOperators(A)
        ksp.setTolerances(rtol=1.0e-9, max_it=50)
        ksp.setFromOptions()
        x = b.copy()
        ksp.solve(b, x)
        assert np.allclose(x.array, 10.0)
        ksp.destroy(), b.destroy(), A.destroy()

    @pytest.mark.parametrize("mode", [GhostMode.none, GhostMode.shared_facet])
    def test_matrix_assembly_rectangular(self, mode) -> None:
        """Test assembly of block rectangular block matrices."""
        from petsc4py import PETSc

        from dolfinx.fem.petsc import assemble_matrix as petsc_assemble_matrix

        msh = create_unit_square(MPI.COMM_WORLD, 4, 8, ghost_mode=mode)
        V0 = functionspace(msh, ("Lagrange", 1))
        V1 = V0.clone()
        u = ufl.TrialFunction(V0)
        v0, v1 = ufl.TestFunction(V0), ufl.TestFunction(V1)

        def single():
            a = form(ufl.inner(u, v0) * ufl.dx)
            A = petsc_assemble_matrix(a, bcs=[])
            A.assemble()
            return A

        def block():
            a = form([[ufl.inner(u, v0) * ufl.dx], [ufl.inner(u, v1) * ufl.dx]])
            A0 = petsc_assemble_matrix(a, bcs=[])
            A0.assemble()
            A1 = petsc_assemble_matrix(a, bcs=[], kind="nest")
            A1.assemble()
            return A0, A1

        A0 = single()
        A1, A2 = block()
        assert A1.norm() == pytest.approx(np.sqrt(2) * A0.norm(), rel=1.0e-6, abs=1.0e-6)
        for row in range(2):
            A_sub = A2.getNestSubMatrix(row, 0)
            assert A_sub.getSize() == A0.getSize()
            # Mat.equal is exact, but in parallel the nest and monolithic
            # paths accumulate off-process contributions separately.
            inf = PETSc.NormType.INFINITY
            D = A_sub.copy()
            D.axpy(-1.0, A0, structure=PETSc.Mat.Structure.SAME_NONZERO_PATTERN)
            tol = max(1.0e-12, 100 * float(np.finfo(PETSc.ScalarType).eps) * A0.norm(inf))
            assert D.norm(inf) == pytest.approx(0.0, abs=tol)
            D.destroy()

        A0.destroy(), A1.destroy(), A2.destroy()

    def test_block_null_lifting(self):
        """Test assembly of block vector with a zero block in the form."""
        from petsc4py import PETSc

        from dolfinx.fem.petsc import assemble_vector as petsc_assemble_vector

        comm = MPI.COMM_WORLD
        msh = create_unit_square(comm, 2, 2)
        V = functionspace(msh, ("Lagrange", 1))
        W = functionspace(msh, ("Lagrange", 2))
        v, w = ufl.TestFunction(V), ufl.TestFunction(W)
        L = form([ufl.conj(v) * ufl.dx, ufl.conj(w) * ufl.dx])
        b = petsc_assemble_vector(L, kind=PETSc.Vec.Type.MPI)
        b.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)

    def test_zero_diagonal_block_no_bcs(self) -> None:
        """Test assembly of block matrix with a zero diagonal block and no BCs."""
        from dolfinx.fem.petsc import assemble_matrix as petsc_assemble_matrix

        msh = create_unit_square(MPI.COMM_WORLD, 2, 2)
        V = functionspace(msh, ("Lagrange", 1))
        W = functionspace(msh, ("Lagrange", 2))
        u, p = ufl.TrialFunction(V), ufl.TrialFunction(W)
        v, q = ufl.TestFunction(V), ufl.TestFunction(W)
        a = form(
            [[ufl.inner(u, v) * ufl.dx, ufl.inner(p, v) * ufl.dx], [ufl.inner(u, q) * ufl.dx, None]]
        )
        A = petsc_assemble_matrix(a, kind="mpi")
        A.assemble()


@pytest.mark.parametrize("mode", [GhostMode.none, GhostMode.shared_facet])
@dtype_parametrize
def test_basic_assembly_constant(mode, dtype) -> None:
    """Tests assembly with Constant.

    The following test should be sensitive to order of flattening the
    matrix-valued constant.
    """
    xtype = dtype(0).real.dtype
    mesh = create_unit_square(MPI.COMM_WORLD, 5, 5, ghost_mode=mode, dtype=xtype)
    V = functionspace(mesh, ("Lagrange", 1))
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)

    c = Constant(mesh, np.array([[1.0, 2.0], [5.0, 3.0]], dtype=dtype))

    a = inner(c[1, 0] * u, v) * dx + inner(c[1, 0] * u, v) * ds
    L = inner(c[1, 0], v) * dx + inner(c[1, 0], v) * ds
    a, L = form(a, dtype=dtype), form(L, dtype=dtype)

    # Initial assembly
    A1 = assemble_matrix(a)
    A1.scatter_reverse()

    b1 = assemble_vector(L)
    b1.scatter_reverse(la.InsertMode.add)

    c.value = [[1.0, 2.0], [3.0, 4.0]]

    A2 = assemble_matrix(a)
    A2.scatter_reverse()
    assert np.linalg.norm(A1.data * 3.0 - A2.data * 5.0) == pytest.approx(0.0, abs=1.0e-5)

    b2 = assemble_vector(L)
    b2.scatter_reverse(la.InsertMode.add)
    assert np.linalg.norm(b1.array * 3.0 - b2.array * 5.0) == pytest.approx(0.0, abs=1.0e-5)


def test_lambda_assembler() -> None:
    """Tests assembly with a lambda function."""
    mesh = create_unit_square(MPI.COMM_WORLD, 5, 5)
    V = functionspace(mesh, ("Lagrange", 1))
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)

    a = inner(u, v) * dx

    # Initial assembly
    a_form = form(a)

    rdata = []
    cdata = []
    vdata = []

    def mat_insert(rows, cols, vals):
        vdata.append(list(vals))
        rdata.append(list(np.repeat(rows, len(cols))))
        cdata.append(list(np.tile(cols, len(rows))))
        return 0

    fem.assemble_matrix_fn(mat_insert, a_form)
    vdata = np.array(vdata).flatten()
    cdata = np.array(cdata).flatten()
    rdata = np.array(rdata).flatten()
    mat = scipy.sparse.coo_matrix((vdata, (rdata, cdata)))
    v = np.ones(mat.shape[1])
    s = MPI.COMM_WORLD.allreduce(mat.dot(v).sum(), MPI.SUM)
    assert np.isclose(s, 1.0)


@pytest.mark.xfail_win32_complex
def test_vector_types():
    """Assemble form using different types."""
    mesh0 = create_unit_square(MPI.COMM_WORLD, 3, 5, dtype=np.float32)
    mesh1 = create_unit_square(MPI.COMM_WORLD, 3, 5, dtype=np.float64)
    V0, V1 = functionspace(mesh0, ("Lagrange", 3)), functionspace(mesh1, ("Lagrange", 3))
    v0, v1 = ufl.TestFunction(V0), ufl.TestFunction(V1)

    c = Constant(mesh1, np.float64(1))
    L = inner(c, v1) * ufl.dx
    x0 = la.vector(V1.dofmap.index_map, V1.dofmap.index_map_bs, dtype=np.float64)
    L = form(L, dtype=x0.array.dtype)
    c0 = pack_constants(L)
    c1 = pack_coefficients(L)
    assemble_vector(x0.array, L, c0, c1)
    x0.scatter_reverse(la.InsertMode.add)

    c = Constant(mesh1, np.complex128(1))
    L = inner(c, v1) * ufl.dx
    x1 = la.vector(V1.dofmap.index_map, V1.dofmap.index_map_bs, dtype=np.complex128)
    L = form(L, dtype=x1.array.dtype)
    c0 = pack_constants(L)
    c1 = pack_coefficients(L)
    assemble_vector(x1.array, L, c0, c1)
    x1.scatter_reverse(la.InsertMode.add)

    c = Constant(mesh0, np.float32(1))
    L = inner(c, v0) * ufl.dx
    x2 = la.vector(V0.dofmap.index_map, V0.dofmap.index_map_bs, dtype=np.float32)
    L = form(L, dtype=x2.array.dtype)
    c0 = pack_constants(L)
    c1 = pack_coefficients(L)
    assemble_vector(x2.array, L, c0, c1)
    x2.scatter_reverse(la.InsertMode.add)

    assert np.linalg.norm(x0.array - x1.array) == pytest.approx(0.0)
    assert np.linalg.norm(x0.array - x2.array) == pytest.approx(0.0, abs=1e-7)


@dtype_parametrize
@pytest.mark.parametrize("method", ["degree", "metadata"])
def test_mixed_quadrature(dtype, method) -> None:
    xtype = dtype(0).real.dtype
    mesh = create_unit_square(MPI.COMM_WORLD, 12, 12, dtype=xtype)

    V = functionspace(mesh, ("Lagrange", 1))
    u = Function(V, dtype=dtype)
    u.interpolate(lambda x: x[0])

    tol = 500 * np.finfo(dtype).eps
    num_cells_local = (
        mesh.topology.index_map(mesh.topology.dim).size_local
        + mesh.topology.index_map(mesh.topology.dim).num_ghosts
    )
    values = np.full(num_cells_local, 1, dtype=np.int32)
    left_cells = locate_entities(mesh, mesh.topology.dim, lambda x: x[0] <= 0.5 + tol)
    values[left_cells] = 2
    top_cells = locate_entities(mesh, mesh.topology.dim, lambda x: x[1] >= 0.5 - tol)
    values[top_cells] = 3
    ct = meshtags(mesh, mesh.topology.dim, np.arange(num_cells_local, dtype=np.int32), values)

    dx = ufl.Measure("dx", domain=mesh, subdomain_data=ct)

    if method == "degree":
        dx_1 = dx(subdomain_id=(1,), degree=1)
        dx_2 = dx(subdomain_id=(1, 2), degree=2)
        dx_3 = dx(subdomain_id=(2, 3), degree=3)
    elif method == "metadata":
        dx_1 = dx(subdomain_id=(1,), metadata={"quadrature_degree": 1})
        dx_2 = dx(subdomain_id=(1, 2), metadata={"quadrature_degree": 2})
        dx_3 = dx(subdomain_id=(2, 3), metadata={"quadrature_degree": 3})
    else:
        raise ValueError(f"Invalid method {method}")
    form_1 = u * dx_1
    form_2 = u * dx_2
    form_3 = u * dx_3
    summed_form = form_1 + form_2 + form_3

    compiled_forms = form([form_1, form_2, form_3], dtype=dtype)
    local_contributions = 0
    for compiled_form in compiled_forms:
        local_contributions += assemble_scalar(compiled_form)
    global_contribution = mesh.comm.allreduce(local_contributions, op=MPI.SUM)

    compiled_form = form(summed_form, dtype=dtype)
    local_sum = assemble_scalar(compiled_form)
    global_sum = mesh.comm.allreduce(local_sum, op=MPI.SUM)
    assert np.isclose(global_contribution, global_sum, rtol=tol, atol=tol)


def vertex_to_dof_map(V):
    """Create a map from the vertices of the mesh to the corresponding degree of freedom."""
    mesh = V.mesh
    num_vertices_per_cell = cell_num_entities(mesh.topology.cell_type, 0)

    dof_layout2 = np.empty((num_vertices_per_cell,), dtype=np.int32)
    for i in range(num_vertices_per_cell):
        var = V.dofmap.dof_layout.entity_dofs(0, i)
        assert len(var) == 1
        dof_layout2[i] = var[0]

    num_vertices = mesh.topology.index_map(0).size_local + mesh.topology.index_map(0).num_ghosts

    c_to_v = mesh.topology.connectivity(mesh.topology.dim, 0)
    assert (
        c_to_v.num_nodes == 0
        or (c_to_v.offsets[1:] - c_to_v.offsets[:-1] == c_to_v.offsets[1]).all()
    ), "Single cell type supported"

    vertex_to_dof_map = np.empty(num_vertices, dtype=np.int32)
    vertex_to_dof_map[c_to_v.array] = V.dofmap.list[:, dof_layout2].reshape(-1)
    return vertex_to_dof_map


# Measure integrating over the vertices of a mesh, by topological
# dimension. In 1D, `ds` integrates over exterior vertices only.
vertex_measures = {1: "ds", 2: "dr", 3: "dp"}
vertex_integral_types = {
    1: fem.IntegralType.exterior_facet,
    2: fem.IntegralType.ridge,
    3: fem.IntegralType.peak,
}

vertex_integral_parametrize = pytest.mark.parametrize(
    "cell_type",
    [
        mesh.CellType.interval,
        mesh.CellType.triangle,
        mesh.CellType.quadrilateral,
        mesh.CellType.tetrahedron,
        # mesh.CellType.pyramid,
        mesh.CellType.prism,
        mesh.CellType.hexahedron,
    ],
)


def create_vertex_integral_mesh(cell_type, ghost_mode, dtype):
    """Unit interval, square or cube of `cell_type`."""
    comm = MPI.COMM_WORLD
    match mesh.cell_dim(cell_type):
        case 1:
            return mesh.create_unit_interval(comm, 8, ghost_mode=ghost_mode, dtype=dtype)
        case 2:
            return mesh.create_unit_square(
                comm, 4, 4, cell_type=cell_type, ghost_mode=ghost_mode, dtype=dtype
            )
        case _:
            return mesh.create_unit_cube(
                comm, 4, 4, 4, cell_type=cell_type, ghost_mode=ghost_mode, dtype=dtype
            )


def vertex_x(msh):
    """x-coordinate of every vertex (owned and ghost) of `msh`."""
    msh.topology.create_connectivity(0, msh.topology.dim)
    vertex_map = msh.topology.index_map(0)
    vertices = np.arange(vertex_map.size_local + vertex_map.num_ghosts, dtype=np.int32)
    return msh.geometry.x[mesh.entities_to_geometry(msh, 0, vertices).reshape(-1), 0]


def integrated_vertices(msh, vertices):
    """Owned vertices of `vertices` that the vertex measure of `msh` integrates over."""
    vertices = vertices[vertices < msh.topology.index_map(0).size_local]
    if msh.topology.dim == 1:
        msh.topology.create_connectivity(0, 1)
        vertices = np.intersect1d(vertices, exterior_facet_indices(msh.topology))
    return vertices


def vertex_tags(msh):
    """Tag owned vertices with x <= 0.5 by 1 and the others by 2."""
    num_vertices = msh.topology.index_map(0).size_local
    vertices = np.arange(num_vertices, dtype=np.int32)
    tags = np.where(vertex_x(msh)[:num_vertices] <= 0.5, 1, 2).astype(np.int32)
    return mesh.meshtags(msh, 0, vertices, tags)


def vertex_integration_entities(msh):
    """(cell, local vertex) pair of every owned vertex, interior ones included in 1D."""
    tdim = msh.topology.dim
    vertices = np.arange(msh.topology.index_map(0).size_local, dtype=np.int32)
    msh.topology.create_connectivity(0, tdim)
    msh.topology.create_connectivity(tdim, 0)
    return fem.compute_integration_domains(vertex_integral_types[tdim], msh.topology, vertices)


def expected_vertex_vector(V, vertices, values):
    """Owned part of the vector holding `values` at the dofs of `vertices`."""
    b = la.vector(V.dofmap.index_map, V.dofmap.index_map_bs, dtype=values.dtype)
    b.array[vertex_to_dof_map(V)[vertices]] = values
    b.scatter_reverse(la.InsertMode.add)
    return b.array[: V.dofmap.index_map.size_local]


@vertex_integral_parametrize
@pytest.mark.parametrize("ghost_mode", [mesh.GhostMode.none, mesh.GhostMode.shared_facet])
@dtype_parametrize
def test_vertex_integral_rank_0(cell_type, ghost_mode, dtype):
    """Functionals over the vertices of a mesh against a sum over the vertices."""
    rdtype = np.real(dtype(0)).dtype
    msh = create_vertex_integral_mesh(cell_type, ghost_mode, rdtype)
    tdim = msh.topology.dim
    vertex_map = msh.topology.index_map(0)
    num_vertices = vertex_map.size_local
    xv = vertex_x(msh)
    tol = float(5e4 * np.finfo(rdtype).eps)

    def check(form, vertices, weights=None):
        """Compare a functional with the sum of x[0] * weights over `vertices`."""
        w = np.ones(xv.size) if weights is None else weights
        expected_l = np.sum(xv[vertices] * w[vertices])
        value_l = fem.assemble_scalar(fem.form(form, dtype=dtype))
        value, expected = msh.comm.allreduce(value_l), msh.comm.allreduce(expected_l)
        assert value_l == pytest.approx(expected_l, abs=tol)
        assert value == pytest.approx(expected, abs=tol)

    x = ufl.SpatialCoordinate(msh)
    all_vertices = np.arange(num_vertices, dtype=np.int32)
    mt = vertex_tags(msh)
    vertices_1 = integrated_vertices(msh, mt.find(1))
    vertices_2 = integrated_vertices(msh, mt.find(2))
    dm = ufl.Measure(vertex_measures[tdim], domain=msh, subdomain_data=mt)

    check(x[0] * dm, integrated_vertices(msh, all_vertices))
    check(x[0] * dm(1), vertices_1)
    check(x[0] * dm(2), vertices_2)
    check(x[0] * (dm(1) + dm(2)), np.union1d(vertices_1, vertices_2))
    check(x[0] * dm((1, 2)), np.union1d(vertices_1, vertices_2))

    # Weight by a P1 function holding the global index of each vertex
    V = fem.functionspace(msh, ("P", 1))
    u = fem.Function(V, dtype=dtype)
    local_vertices = np.arange(num_vertices + vertex_map.num_ghosts, dtype=np.int32)
    weights = vertex_map.local_to_global(local_vertices)
    u.x.array[vertex_to_dof_map(V)[local_vertices]] = weights
    check(u * x[0] * dm, integrated_vertices(msh, all_vertices), weights)
    check(u * x[0] * dm(1), vertices_1, weights)
    check(u * x[0] * dm(2), vertices_2, weights)

    # Explicit (cell, local vertex) pairs, which reach interior vertices in 1D
    entities = vertex_integration_entities(msh)
    dm_custom = ufl.Measure(
        vertex_measures[tdim], domain=msh, subdomain_data=[(3, entities)], subdomain_id=3
    )
    check(x[0] * dm_custom, all_vertices)
    check(u * x[0] * dm_custom, all_vertices, weights)

    compiled_form = fem.compile_form(
        msh.comm,
        x[0] * ufl.Measure(vertex_measures[tdim], domain=msh, subdomain_id=0),
        form_compiler_options={"scalar_type": dtype},
    )
    subdomains = {vertex_integral_types[tdim]: [(0, entities)]}
    form = fem.create_form(compiled_form, [], msh, subdomains, {}, {}, [])
    assert fem.assemble_scalar(form) == pytest.approx(np.sum(xv[all_vertices]), abs=tol)


@vertex_integral_parametrize
@pytest.mark.parametrize("ghost_mode", [mesh.GhostMode.none, mesh.GhostMode.shared_facet])
@dtype_parametrize
def test_vertex_integral_rank_1(cell_type, ghost_mode, dtype):
    """Linear forms over the vertices of a mesh hold the integrand at the vertex dofs."""
    rdtype = np.real(dtype(0)).dtype
    msh = create_vertex_integral_mesh(cell_type, ghost_mode, rdtype)
    tdim = msh.topology.dim
    vertex_map = msh.topology.index_map(0)
    num_vertices = vertex_map.size_local
    xv = vertex_x(msh)
    tol = float(5e4 * np.finfo(rdtype).eps)

    V = fem.functionspace(msh, ("P", 1))
    v = ufl.conj(ufl.TestFunction(V))

    def check(form, vertices, weights=None):
        """Compare a vector with x[0] * weights at the dofs of `vertices`."""
        w = np.ones(xv.size) if weights is None else weights
        expected = expected_vertex_vector(V, vertices, (xv[vertices] * w[vertices]).astype(dtype))
        b = fem.assemble_vector(fem.form(form, dtype=dtype))
        b.scatter_reverse(la.InsertMode.add)
        # Reduce before asserting so that a failure on one rank cannot hang the others
        all_ok = msh.comm.allreduce(
            np.allclose(b.array[: expected.size], expected, atol=tol), MPI.LAND
        )
        np.testing.assert_allclose(b.array[: expected.size], expected, atol=tol)
        assert all_ok

    x = ufl.SpatialCoordinate(msh)
    all_vertices = np.arange(num_vertices, dtype=np.int32)
    mt = vertex_tags(msh)
    vertices_1 = integrated_vertices(msh, mt.find(1))
    vertices_2 = integrated_vertices(msh, mt.find(2))
    dm = ufl.Measure(vertex_measures[tdim], domain=msh, subdomain_data=mt)

    check(x[0] * v * dm, integrated_vertices(msh, all_vertices))
    check(x[0] * v * dm(1), vertices_1)
    check(x[0] * v * dm(2), vertices_2)
    check(x[0] * v * (dm(1) + dm(2)), np.union1d(vertices_1, vertices_2))

    u = fem.Function(V, dtype=dtype)
    local_vertices = np.arange(num_vertices + vertex_map.num_ghosts, dtype=np.int32)
    weights = vertex_map.local_to_global(local_vertices)
    u.x.array[vertex_to_dof_map(V)[local_vertices]] = weights
    check(u * x[0] * v * dm, integrated_vertices(msh, all_vertices), weights)
    check(u * x[0] * v * dm(2), vertices_2, weights)

    entities = vertex_integration_entities(msh)
    dm_custom = ufl.Measure(
        vertex_measures[tdim], domain=msh, subdomain_data=[(3, entities)], subdomain_id=3
    )
    check(x[0] * v * dm_custom, all_vertices)


@vertex_integral_parametrize
@pytest.mark.parametrize("ghost_mode", [mesh.GhostMode.none, mesh.GhostMode.shared_facet])
@dtype_parametrize
def test_vertex_integral_rank_2(cell_type, ghost_mode, dtype):
    """Bilinear forms over the vertices of a mesh are diagonal in a P1 space."""
    rdtype = np.real(dtype(0)).dtype
    msh = create_vertex_integral_mesh(cell_type, ghost_mode, rdtype)
    tdim = msh.topology.dim
    num_vertices = msh.topology.index_map(0).size_local
    xv = vertex_x(msh)
    tol = float(5e4 * np.finfo(rdtype).eps)

    V = fem.functionspace(msh, ("P", 1))
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)

    def check(form, vertices):
        """Compare a matrix with the diagonal matrix of x[0] at the dofs of `vertices`."""
        diagonal = expected_vertex_vector(V, vertices, xv[vertices].astype(dtype))
        A = fem.assemble_matrix(fem.form(form, dtype=dtype))
        A.scatter_reverse()
        # Owned rows, global columns
        A_dense = A.to_dense()[: diagonal.size]
        expected = np.zeros_like(A_dense)
        rows = np.arange(diagonal.size)
        expected[rows, V.dofmap.index_map.local_range[0] + rows] = diagonal
        all_ok = msh.comm.allreduce(np.allclose(A_dense, expected, atol=tol), MPI.LAND)
        np.testing.assert_allclose(A_dense, expected, atol=tol)
        assert all_ok

    x = ufl.SpatialCoordinate(msh)
    all_vertices = np.arange(num_vertices, dtype=np.int32)
    mt = vertex_tags(msh)
    dm = ufl.Measure(vertex_measures[tdim], domain=msh, subdomain_data=mt)

    check(x[0] * ufl.inner(u, v) * dm, integrated_vertices(msh, all_vertices))
    check(x[0] * ufl.inner(u, v) * dm(2), integrated_vertices(msh, mt.find(2)))

    entities = vertex_integration_entities(msh)
    dm_custom = ufl.Measure(
        vertex_measures[tdim], domain=msh, subdomain_data=[(3, entities)], subdomain_id=3
    )
    check(x[0] * ufl.inner(u, v) * dm_custom, all_vertices)


@vertex_integral_parametrize
@pytest.mark.parametrize("ghost_mode", [mesh.GhostMode.none, mesh.GhostMode.shared_facet])
@dtype_parametrize
def test_vertex_integral_discontinuous(cell_type, ghost_mode, dtype):
    """Vertex integrals of discontinuous fields use the cell of each (cell, local vertex) pair."""
    rdtype = np.real(dtype(0)).dtype
    msh = create_vertex_integral_mesh(cell_type, ghost_mode, rdtype)
    tdim = msh.topology.dim
    xv = vertex_x(msh)
    tol = float(5e4 * np.finfo(rdtype).eps)

    entities = vertex_integration_entities(msh).reshape(-1, 2)
    cells, local_vertices = entities[:, 0], entities[:, 1]
    cell_vertices = msh.topology.connectivity(tdim, 0).array.reshape(
        -1, mesh.cell_num_vertices(cell_type)
    )
    vertices = cell_vertices[cells, local_vertices]
    dm = ufl.Measure(
        vertex_measures[tdim], domain=msh, subdomain_data=[(3, entities.ravel())], subdomain_id=3
    )

    # x[0] plus the global index of the cell: discontinuous across cells
    V = fem.functionspace(msh, ("DG", 1))
    cell_map = msh.topology.index_map(tdim)
    num_cells = cell_map.size_local + cell_map.num_ghosts
    cell_values = cell_map.local_to_global(np.arange(num_cells, dtype=np.int32))
    g = fem.Function(V, dtype=dtype)
    g.interpolate(lambda x: x[0])
    g.x.array[V.dofmap.list] += cell_values[:num_cells, np.newaxis]

    value = msh.comm.allreduce(fem.assemble_scalar(fem.form(g * dm, dtype=dtype)))
    expected = msh.comm.allreduce(np.sum(xv[vertices] + cell_values[cells]))
    assert value == pytest.approx(expected, abs=tol * abs(expected))

    # A discontinuous test function: the entry goes to the dof of the given cell only
    x = ufl.SpatialCoordinate(msh)
    b = fem.assemble_vector(fem.form(x[0] * ufl.conj(ufl.TestFunction(V)) * dm, dtype=dtype))
    b.scatter_reverse(la.InsertMode.add)
    b_expected = la.vector(V.dofmap.index_map, V.dofmap.index_map_bs, dtype=dtype)
    np.add.at(b_expected.array, V.dofmap.list[cells, local_vertices], xv[vertices])
    b_expected.scatter_reverse(la.InsertMode.add)
    n = V.dofmap.index_map.size_local
    all_ok = msh.comm.allreduce(np.allclose(b.array[:n], b_expected.array[:n], atol=tol), MPI.LAND)
    np.testing.assert_allclose(b.array[:n], b_expected.array[:n], atol=tol)
    assert all_ok


@pytest.mark.parametrize(
    "cell_type",
    [
        mesh.CellType.triangle,
        mesh.CellType.quadrilateral,
        mesh.CellType.tetrahedron,
        # mesh.CellType.pyramid,
        # mesh.CellType.prism,
        mesh.CellType.hexahedron,
    ],
)
@pytest.mark.parametrize("ghost_mode", [mesh.GhostMode.none, mesh.GhostMode.shared_facet])
@pytest.mark.parametrize(
    "dtype",
    [
        np.float32,
        np.float64,
        pytest.param(
            np.complex64,
            marks=pytest.mark.skipif(
                os.name == "nt", reason="win32 platform does not support C99 _Complex numbers"
            ),
        ),
        pytest.param(
            np.complex128,
            marks=pytest.mark.skipif(
                os.name == "nt", reason="win32 platform does not support C99 _Complex numbers"
            ),
        ),
    ],
)
def test_ridge_integrals_rank0(cell_type, ghost_mode, dtype) -> None:
    comm = MPI.COMM_WORLD
    rdtype = np.real(dtype(0)).dtype

    msh = None
    cell_dim = mesh.cell_dim(cell_type)
    if cell_dim == 2:
        msh = mesh.create_unit_square(
            comm, 4, 4, cell_type=cell_type, ghost_mode=ghost_mode, dtype=rdtype
        )
    elif cell_dim == 3:
        msh = mesh.create_unit_cube(
            comm, 4, 4, 4, cell_type=cell_type, ghost_mode=ghost_mode, dtype=rdtype
        )
    else:
        raise RuntimeError("Bad dimension")
    gdim = msh.geometry.dim

    x = ufl.SpatialCoordinate(msh)

    def marked_ridges(x):
        return np.isclose(x[0], 1) & np.isclose(x[1], 0.5)

    exterior_ridges = dolfinx.mesh.locate_entities_boundary(
        msh, msh.topology.dim - 2, marked_ridges
    )
    et = dolfinx.mesh.meshtags(
        msh, msh.topology.dim - 2, exterior_ridges, np.full_like(exterior_ridges, 33)
    )
    dr = ufl.Measure("dr", domain=msh, subdomain_data=et, subdomain_id=33)
    integrand = x[0] + x[1] + x[gdim - 1] ** 2
    J_compiled = dolfinx.fem.form(integrand * dr, dtype=dtype)
    J = dolfinx.fem.assemble_scalar(J_compiled)
    J_sum = msh.comm.allreduce(J, op=MPI.SUM)
    if cell_dim == 2:
        ref_sol = 1 + 1 / 2 + (1 / 2) ** 2
    elif cell_dim == 3:
        ref_sol = 1 + 1 / 2 + 1 / 3
    else:
        raise RuntimeError("Bad dimension")
    tol = 50 * np.finfo(rdtype).eps
    assert np.isclose(J_sum, ref_sol, atol=tol, rtol=tol)


@pytest.mark.parametrize("coefficient", [True, False])
@pytest.mark.parametrize(
    "cell_type",
    [
        mesh.CellType.tetrahedron,
        # mesh.CellType.pyramid,
        # mesh.CellType.prism,
        mesh.CellType.hexahedron,
    ],
)
@pytest.mark.parametrize("ghost_mode", [mesh.GhostMode.none, mesh.GhostMode.shared_facet])
@pytest.mark.parametrize(
    "dtype",
    [
        np.float32,
        np.float64,
        pytest.param(
            np.complex64,
            marks=pytest.mark.skipif(
                os.name == "nt", reason="win32 platform does not support C99 _Complex numbers"
            ),
        ),
        pytest.param(
            np.complex128,
            marks=pytest.mark.skipif(
                os.name == "nt", reason="win32 platform does not support C99 _Complex numbers"
            ),
        ),
    ],
)
def test_ridge_integrals_rank1_3D(cell_type, ghost_mode, dtype, coefficient) -> None:
    comm = MPI.COMM_WORLD
    rdtype = np.real(dtype(0)).dtype

    N = 4
    msh = mesh.create_unit_cube(
        comm, N, N, N, cell_type=cell_type, ghost_mode=ghost_mode, dtype=rdtype
    )
    gdim = msh.geometry.dim

    el = ("Lagrange", 3, (gdim,))

    volume_element = element(el[0], msh.basix_cell(), el[1], shape=el[2], dtype=rdtype)
    V = dolfinx.fem.functionspace(msh, volume_element)

    x = ufl.SpatialCoordinate(msh)
    v = ufl.TestFunction(V)

    def marked_ridges(x):
        return np.isclose(x[0], 1) & np.isclose(x[1], 0.5)

    exterior_ridges = dolfinx.mesh.locate_entities_boundary(
        msh, msh.topology.dim - 2, marked_ridges
    )
    et = dolfinx.mesh.meshtags(
        msh, msh.topology.dim - 2, exterior_ridges, np.full_like(exterior_ridges, 33)
    )

    def f(mod, x):
        return x[0] + mod.sin(x[1]), x[2] + x[1], x[0] ** 2 - 3 * x[1]

    def integrand(x, v):
        if coefficient:
            Z = dolfinx.fem.functionspace(v.ufl_function_space().mesh, ("Lagrange", 1, (gdim,)))
            z = dolfinx.fem.Function(Z, dtype=dtype)
            z.interpolate(lambda x: f(np, x))
        else:
            z = ufl.as_vector(f(ufl, x))
        return ufl.inner(z, v)

    metadata = {"quadrature_degree": 10}
    dr = ufl.Measure("dr", domain=msh, subdomain_data=et, subdomain_id=33, metadata=metadata)
    F = dolfinx.fem.form(integrand(x, v) * dr, dtype=dtype)
    b = dolfinx.fem.assemble_vector(F)
    b.scatter_reverse(la.InsertMode.add)
    b.scatter_forward()

    # Create reference solution on unit interval
    assert gdim == 3
    if comm.rank == 0:
        nodes = np.zeros((N + 1, gdim), dtype=rdtype)
        nodes[:, 0] = 1
        nodes[:, 1] = 0.5
        nodes[:, 2] = np.linspace(0, 1, N + 1)
        connectivity = (
            np.repeat(np.arange(nodes.shape[0]), 2)[1:-1]
            .reshape(nodes.shape[0] - 1, 2)
            .astype(np.int64)
        )
    else:
        nodes = np.zeros((0, gdim), dtype=rdtype)
        connectivity = np.zeros((0, 2), dtype=np.int64)

    c_el = ufl.Mesh(
        element("Lagrange", basix.CellType.interval, 1, shape=(nodes.shape[1],), dtype=rdtype),
    )
    line_mesh = dolfinx.mesh.create_mesh(
        MPI.COMM_WORLD,
        x=nodes,
        cells=connectivity,
        e=c_el,
        partitioner=graph.partitioner(),
        ghost_mode=ghost_mode,
    )

    line_element = element(el[0], line_mesh.basix_cell(), el[1], shape=el[2], dtype=rdtype)
    Q = dolfinx.fem.functionspace(line_mesh, line_element)
    q = ufl.TestFunction(Q)

    x_e = ufl.SpatialCoordinate(line_mesh)
    F_ref = dolfinx.fem.form(
        integrand(x_e, q) * ufl.dx(domain=line_mesh, metadata=metadata), dtype=dtype
    )
    b_ref = dolfinx.fem.assemble_vector(F_ref)
    b_ref.scatter_reverse(la.InsertMode.add)
    b_ref.scatter_forward()
    tol = 10 * np.finfo(rdtype).eps
    assert np.isclose(la.norm(b), la.norm(b_ref), rtol=tol, atol=tol)


def _unit_mesh(tdim, dtype):
    if tdim == 2:
        return mesh.create_unit_square(MPI.COMM_WORLD, 3, 3, dtype=dtype)
    else:
        return mesh.create_unit_cube(MPI.COMM_WORLD, 2, 2, 2, dtype=dtype)


def _weight(f):
    """UFL weight of the same shape as ``f``, for a linear integrand."""
    x = ufl.SpatialCoordinate(f.ufl_function_space().mesh)
    return x[0] if f.ufl_shape == () else ufl.as_vector([x[0]] * f.ufl_shape[0])


def _computed_entities_measure(msh, measure, tagged):
    """Ridge/peak measure whose integration entities DOLFINx computes."""
    if tagged:
        edim = msh.topology.dim - (2 if measure is dr else 3)
        msh.topology.create_entities(edim)
        entities = np.arange(msh.topology.index_map(edim).size_local, dtype=np.int32)
        tags = mesh.meshtags(msh, edim, entities, np.ones_like(entities))
        return measure(domain=msh, subdomain_data=tags, subdomain_id=1)
    else:
        return measure(domain=msh)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("tagged", [False, True], ids=["everywhere", "meshtags"])
@pytest.mark.parametrize("as_argument", [False, True], ids=["coefficient", "argument"])
@pytest.mark.parametrize("tdim, measure", [(2, dr), (3, dr), (3, dp)], ids=["dr2D", "dr3D", "dp3D"])
@pytest.mark.parametrize(
    "make_element",
    [
        lambda cell, dtype: element("DG", cell, 1, dtype=dtype),
        lambda cell, dtype: element("Lagrange", cell, 2, discontinuous=True, dtype=dtype),
        lambda cell, dtype: element("N1curl", cell, 1, dtype=dtype),
        lambda cell, dtype: element("RT", cell, 1, dtype=dtype),
        lambda cell, dtype: mixed_element(
            [element("Lagrange", cell, 1, dtype=dtype), element("DG", cell, 0, dtype=dtype)]
        ),
        lambda cell, dtype: quadrature_element(cell, degree=2, dtype=dtype),
    ],
    ids=["DG1", "dLagrange2", "N1curl", "RT", "mixed", "quadrature"],
)
def test_ridge_peak_integral_rejects_multi_valued(
    make_element, tdim, measure, as_argument, tagged, dtype
):
    """Reject ridge/peak integrals of functions not single-valued at the entity.

    Integration entities computed automatically attach each ridge/peak
    to an arbitrary cell, so the value of a non-H1-conforming function
    there is ambiguous. Reject before kernel compilation.
    """
    msh = _unit_mesh(tdim, dtype)
    V = fem.functionspace(msh, make_element(msh.basix_cell(), dtype))
    f = ufl.TestFunction(V) if as_argument else fem.Function(V, dtype=dtype)
    dm = _computed_entities_measure(msh, measure, tagged)
    with pytest.raises(ValueError, match="not single-valued on the integration entities"):
        fem.form(inner(_weight(f), f) * dm, dtype=dtype)


@pytest.mark.parametrize("as_argument", [False, True], ids=["coefficient", "argument"])
@pytest.mark.parametrize("tdim, measure", [(2, dr), (3, dr), (3, dp)], ids=["dr2D", "dr3D", "dp3D"])
@pytest.mark.parametrize(
    "make_element",
    [
        lambda cell: element("Lagrange", cell, 1),
        lambda cell: element("Lagrange", cell, 2, shape=(2,)),
        lambda cell: mixed_element([element("Lagrange", cell, 1), element("Lagrange", cell, 2)]),
    ],
    ids=["P1", "P2vec", "mixed"],
)
def test_ridge_peak_integral_accepts_single_valued(make_element, tdim, measure, as_argument):
    """H1-conforming functions are single-valued at ridges/peaks and accepted."""
    msh = _unit_mesh(tdim, default_real_type)
    V = fem.functionspace(msh, make_element(msh.basix_cell()))
    f = ufl.TestFunction(V) if as_argument else fem.Function(V)
    F = fem.form(inner(_weight(f), f) * measure(domain=msh))
    if as_argument:
        fem.assemble_vector(F)
    else:
        fem.assemble_scalar(F)


@pytest.mark.parametrize("tdim, measure", [(2, dr), (3, dr), (3, dp)], ids=["dr2D", "dr3D", "dp3D"])
def test_ridge_peak_integral_explicit_entities_discontinuous(tdim, measure):
    """A DG function is accepted when the integration entities fix the cell.

    With explicit ``(cell, local_entity)`` pairs the cell each entity is
    evaluated in is the user's choice, so the one-sided value is well
    defined: a DG0 function holding the cell index integrates to the sum
    of the chosen cell indices weighted by the entity sizes.
    """
    msh = _unit_mesh(tdim, default_real_type)
    edim = tdim - (2 if measure is dr else 3)
    top = msh.topology
    top.create_entities(edim)
    top.create_connectivity(edim, tdim)
    top.create_connectivity(tdim, edim)
    e_to_c, c_to_e = top.connectivity(edim, tdim), top.connectivity(tdim, edim)

    V = fem.functionspace(msh, ("DG", 0))
    u = fem.Function(V)
    num_cells = top.index_map(tdim).size_local + top.index_map(tdim).num_ghosts
    for c in range(num_cells):
        u.x.array[V.dofmap.cell_dofs(c)] = c

    # Entity sizes: 1 for vertices, the length for edges
    entities = np.arange(top.index_map(edim).size_local, dtype=np.int32)
    if edim == 0:
        sizes = np.ones(entities.size)
    else:
        nodes = mesh.entities_to_geometry(msh, edim, entities)
        x = msh.geometry.x
        sizes = np.linalg.norm(x[nodes[:, 1]] - x[nodes[:, 0]], axis=1)

    # Choose the last attached cell for each owned entity, which is not
    # the cell the automatic computation would pick for a shared entity
    pairs, expected = [], 0.0
    for e in entities:
        c = e_to_c.links(e)[-1]
        pairs += [c, int(np.flatnonzero(c_to_e.links(c) == e)[0])]
        expected += c * sizes[e]
    dm = measure(domain=msh, subdomain_data=[(1, np.array(pairs, dtype=np.int32))], subdomain_id=1)

    value = fem.assemble_scalar(fem.form(u * dm))
    assert value == pytest.approx(expected)


@pytest.mark.parametrize("tagged", [False, True], ids=["everywhere", "meshtags"])
@pytest.mark.parametrize("tdim, measure", [(2, dr), (3, dr), (3, dp)], ids=["dr2D", "dr3D", "dp3D"])
@pytest.mark.parametrize(
    "integrand",
    [
        lambda u: ufl.grad(u)[0],
        lambda u: ufl.CellDiameter(u.function_space.mesh),
        lambda u: ufl.Interpolate(u, fem.functionspace(u.function_space.mesh, ("DG", 1))),
        lambda u: ufl.Interpolate(ufl.grad(u)[0], u.function_space),
    ],
    ids=["grad", "CellDiameter", "interpolate_into_DG", "interpolate_grad"],
)
def test_ridge_peak_integral_rejects_multi_valued_expression(integrand, tdim, measure, tagged):
    """Reject expressions of H1 functions that depend on the cell.

    Derivatives, cell geometry, and interpolation into a discontinuous
    space or of a derivative (evaluated cell by cell) are multi-valued
    on a ridge/peak.
    """
    msh = _unit_mesh(tdim, default_real_type)
    u = fem.Function(fem.functionspace(msh, ("Lagrange", 1)))
    dm = _computed_entities_measure(msh, measure, tagged)
    with pytest.raises(ValueError, match="not single-valued on the integration entities"):
        fem.form(integrand(u) * dm)


@pytest.mark.parametrize("tdim, measure", [(2, dr), (3, dr), (3, dp)], ids=["dr2D", "dr3D", "dp3D"])
def test_ridge_peak_integral_explicit_entities_gradient(tdim, measure):
    """Accept a gradient when the integration entities fix the cell.

    The "everywhere" integral of the same measure uses computed
    integration entities and is still checked.
    """
    msh = _unit_mesh(tdim, default_real_type)
    edim = tdim - (2 if measure is dr else 3)
    top = msh.topology
    top.create_entities(edim)
    top.create_connectivity(edim, tdim)
    top.create_connectivity(tdim, edim)
    e_to_c, c_to_e = top.connectivity(edim, tdim), top.connectivity(tdim, edim)

    entities = np.arange(top.index_map(edim).size_local, dtype=np.int32)
    if edim == 0:
        expected = float(entities.size)
    else:
        nodes = mesh.entities_to_geometry(msh, edim, entities)
        x = msh.geometry.x
        expected = np.linalg.norm(x[nodes[:, 1]] - x[nodes[:, 0]], axis=1).sum()
    pairs = []
    for e in entities:
        c = e_to_c.links(e)[-1]
        pairs += [c, int(np.flatnonzero(c_to_e.links(c) == e)[0])]
    dm = measure(domain=msh, subdomain_data=[(1, np.array(pairs, dtype=np.int32))])

    u = fem.Function(fem.functionspace(msh, ("Lagrange", 1)))
    u.interpolate(lambda x: x[0])
    value = fem.assemble_scalar(fem.form(ufl.grad(u)[0] * dm(1)))
    assert value == pytest.approx(expected)

    with pytest.raises(ValueError, match="not single-valued on the integration entities"):
        fem.form(u * dm(1) + ufl.grad(u)[0] * dm)
