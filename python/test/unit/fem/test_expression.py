# Copyright (C) 2019-2026 Michal Habera, Matthew W. Scroggs
# and Jørgen S. Dokken
#
# This file is part of DOLFINx (https://www.fenicsproject.org)
#
# SPDX-License-Identifier:    LGPL-3.0-or-later

from mpi4py import MPI

import numpy as np
import pytest

import basix
import ufl
from basix.ufl import element, mixed_element, quadrature_element
from dolfinx import default_real_type, fem, la
from dolfinx.fem import Constant, Expression, Function, form, functionspace
from dolfinx.mesh import (
    CellType,
    compute_midpoints,
    create_rectangle,
    create_submesh,
    create_unit_cube,
    create_unit_interval,
    create_unit_square,
    exterior_facet_indices,
    locate_entities,
)


@pytest.mark.parametrize(
    "dtype",
    [
        np.float32,
        np.float64,
    ],
)
@pytest.mark.parametrize(
    "operator",
    [ufl.jump, ufl.avg, lambda u: u("+"), lambda u: u("-"), lambda u: ufl.grad(u("+"))],
    ids=["jump", "average", "positive", "negative", "nested"],
)
@pytest.mark.parametrize("entity_dim", [1, 2])
def test_restricted_expression(operator, entity_dim, dtype):
    """Reject expressions requiring cell restrictions before kernel compilation."""
    mesh = create_unit_square(MPI.COMM_WORLD, 2, 2, dtype=dtype)
    el = basix.ufl.element("CR", mesh.basix_cell(), 1, dtype=dtype)
    V = functionspace(mesh, el)
    el_dg = basix.ufl.element("CR", mesh.basix_cell(), 1, discontinuous=True, dtype=dtype)
    V_dg = functionspace(mesh, el_dg)
    u = Function(V_dg, dtype=dtype)
    points = V.element.interpolation_points if entity_dim == 2 else np.array([[0.5]])
    with pytest.raises(ValueError, match="Expressions with restrictions are not supported"):
        Expression(operator(u), points)


@pytest.mark.parametrize(
    "dtype",
    [
        np.float32,
        np.float64,
        pytest.param(np.complex64, marks=pytest.mark.xfail_win32_complex),
        pytest.param(np.complex128, marks=pytest.mark.xfail_win32_complex),
    ],
)
def test_rank0(dtype) -> None:
    """Test evaluation of UFL expression.

    This test evaluates gradient of P2 function at interpolation points
    of vector dP1 element.

    For a donor function f(x, y) = x^2 + 2*y^2 result is compared with the
    exact gradient grad f(x, y) = [2*x, 4*y].
    """
    mesh = create_unit_square(MPI.COMM_WORLD, 5, 5, dtype=dtype(0).real.dtype)
    gdim = mesh.geometry.dim
    P2 = functionspace(mesh, ("P", 2))
    vdP1 = functionspace(mesh, ("DG", 1, (gdim,)))

    f = Function(P2, dtype=dtype)
    f.interpolate(lambda x: x[0] ** 2 + 2.0 * x[1] ** 2)

    ufl_expr = ufl.grad(f)
    points = vdP1.element.interpolation_points

    compiled_expr = Expression(ufl_expr, points, dtype=dtype)
    num_cells = mesh.topology.index_map(2).size_local
    array_evaluated = compiled_expr.eval(mesh, np.arange(num_cells, dtype=np.int32))

    def scatter(vec, array_evaluated, dofmap):
        for i in range(num_cells):
            for j in range(3):
                for k in range(2):
                    vec[2 * dofmap[i * 3 + j] + k] = array_evaluated[i, j, k]

    # Data structure for the result
    b = Function(vdP1, dtype=dtype)
    dofmap = vdP1.dofmap.list.flatten()
    scatter(b.x.array, array_evaluated, dofmap)
    b.x.scatter_forward()

    b2 = Function(vdP1, dtype=dtype)
    b2.interpolate(lambda x: np.vstack((2.0 * x[0], 4.0 * x[1])))

    assert np.allclose(
        b2.x.array, b.x.array, rtol=np.sqrt(np.finfo(dtype).eps), atol=np.sqrt(np.finfo(dtype).eps)
    )


@pytest.mark.parametrize(
    "dtype",
    [
        np.float32,
        np.float64,
        pytest.param(np.complex64, marks=pytest.mark.xfail_win32_complex),
        pytest.param(np.complex128, marks=pytest.mark.xfail_win32_complex),
    ],
)
def test_rank1_hdiv(dtype) -> None:
    """Test rank-1 Expression, i.e. Expression containing Argument
    (TrialFunction).

    Test compiles linear interpolation operator RT_2 ->
    vector DG_2 and assembles it into global matrix A. Input space RT_2
    is chosen because it requires dof permutations.
    """
    mesh = create_unit_square(MPI.COMM_WORLD, 10, 10, dtype=dtype(0).real.dtype)
    gdim = mesh.geometry.dim
    vdP1 = functionspace(mesh, ("DG", 2, (gdim,)))
    RT1 = functionspace(mesh, ("RT", 2))
    f = ufl.TrialFunction(RT1)

    points = vdP1.element.interpolation_points
    expr = Expression(f, points, dtype=dtype)
    num_cells = mesh.topology.index_map(2).size_local
    array_evaluated = expr.eval(mesh, np.arange(num_cells, dtype=np.int32))

    def scatter(A, array_evaluated, dofmap0, dofmap1):
        for i in range(num_cells):
            rows = dofmap0[i, :]
            cols = dofmap1[i, :]
            A_local = array_evaluated[i, :].reshape(len(rows), len(cols))
            for local_row, row in enumerate(rows):
                for local_col, col in enumerate(cols):
                    A[row, col] = A_local[local_row, local_col]

    dofmap_col = RT1.dofmap.list
    dofmap_row = vdP1.dofmap.list
    dofmap_row_unrolled = (2 * np.repeat(dofmap_row, 2).reshape(-1, 2) + np.arange(2)).flatten()
    dofmap_row = dofmap_row_unrolled.reshape(-1, 12)

    a = form(ufl.inner(f, ufl.TestFunction(vdP1)) * ufl.dx, dtype=dtype)
    A = fem.create_matrix(a, block_mode=la.BlockMode.expanded)
    As = A.to_scipy(ghosted=True)
    scatter(As, array_evaluated, dofmap_row, dofmap_col)
    A.scatter_reverse()

    gvec = la.vector(A.index_map(1), bs=A.block_size[1], dtype=dtype)
    g = Function(RT1, gvec, name="g", dtype=dtype)

    # Interpolate a numpy expression into RT1
    g.interpolate(lambda x: np.vstack((np.sin(x[0]), np.cos(x[1]))))

    # Interpolate RT1 into vdP1 (non-compiled interpolation)
    h = Function(vdP1, dtype=dtype)
    h.interpolate(g)

    # Wrap A as SciPy sparse matrix, owned rows only
    A1 = A.to_scipy(ghosted=False)

    # Interpolate RT1 into vdP1 (compiled, mat-vec interpolation)
    h2 = Function(vdP1, dtype=dtype)
    h2.x.array[: A1.shape[0]] += A1 @ g.x.array
    h2.x.scatter_forward()
    assert np.linalg.norm(h2.x.array - h.x.array) == pytest.approx(0.0, abs=1.0e-4)


@pytest.mark.parametrize(
    "dtype",
    [
        np.float32,
        np.float64,
        pytest.param(np.complex64, marks=pytest.mark.xfail_win32_complex),
        pytest.param(np.complex128, marks=pytest.mark.xfail_win32_complex),
    ],
)
def test_simple_evaluation(dtype) -> None:
    """Test evaluation of UFL Expression.

    This test evaluates a UFL Expression on cells of the mesh and
    compares the result with an analytical expression.

    For a function f(x, y) = 3*(x^2 + 2*y^2) the result is compared with
    the exact gradient:

        grad f(x, y) = 3 * [2 * x, 4 * y].

    (x^2 + 2*y^2) is first interpolated into a P2 finite element space.
    The scaling by a constant factor of 3 and the gradient is calculated
    using code generated by FFCx. The analytical solution is found by
    evaluating the spatial coordinates as an Expression using UFL/FFCx
    and passing the result to a numpy function that calculates the exact
    gradient.
    """
    xtype = dtype(0).real.dtype
    mesh = create_unit_square(MPI.COMM_WORLD, 3, 3, dtype=xtype)
    P2 = functionspace(mesh, ("P", 2))

    # NOTE: The scaling by a constant factor of 3.0 to get f(x, y) is
    # implemented within the UFL Expression. This is to check that the
    # Constants are being set up correctly.
    def exact_expr(x):
        return x[0] ** 2 + 2 * x[1] ** 2

    # Unused, but remains for clarity.
    def f(x):
        return 3 * (x[0] ** 2 + 2.0 * x[1] ** 2)

    def exact_grad_f(x):
        values = np.zeros_like(x)
        for cell in range(x.shape[0]):
            for p in range(x.shape[1]):
                values[cell, p, 0] = 2 * x[cell, p, 0]
                values[cell, p, 1] = 4 * x[cell, p, 1]
        values *= 3.0
        return values

    expr = Function(P2, dtype=dtype)
    expr.interpolate(exact_expr)

    ufl_grad_f = Constant(mesh, dtype(3.0)) * ufl.grad(expr)
    points = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    grad_f_expr = Expression(ufl_grad_f, points, dtype=dtype)
    assert grad_f_expr.X().shape[0] == points.shape[0]
    assert grad_f_expr.value_size == 2

    # # NOTE: Cell numbering is process local
    map_c = mesh.topology.index_map(mesh.topology.dim)
    num_cells = map_c.size_local + map_c.num_ghosts
    cells = np.arange(0, num_cells, dtype=np.int32)

    grad_f_evaluated = grad_f_expr.eval(mesh, cells)
    assert grad_f_evaluated.ndim == 3
    assert grad_f_evaluated.shape[0] == cells.shape[0]
    assert grad_f_evaluated.shape[1] == grad_f_expr.X().shape[0]
    assert grad_f_evaluated.shape[2] == grad_f_expr.value_size

    # Evaluate points in global space
    ufl_x = ufl.SpatialCoordinate(mesh)
    x_expr = Expression(ufl_x, points, dtype=xtype)
    assert x_expr.X().shape[0] == points.shape[0]
    assert x_expr.value_size == 2
    x_evaluated = x_expr.eval(mesh, cells)
    assert x_evaluated.shape[0] == cells.shape[0]
    assert x_evaluated.shape[1] == x_expr.X().shape[0]
    assert x_evaluated.shape[2] == x_expr.value_size

    # Evaluate exact gradient using global points
    grad_f_exact = exact_grad_f(x_evaluated)
    assert grad_f_exact.ndim == 3
    assert np.allclose(
        grad_f_evaluated,
        grad_f_exact,
        rtol=np.sqrt(np.finfo(dtype).eps),
        atol=np.sqrt(np.finfo(dtype).eps),
    )


@pytest.mark.parametrize(
    "dtype",
    [
        np.float32,
        np.float64,
        pytest.param(np.complex64, marks=pytest.mark.xfail_win32_complex),
        pytest.param(np.complex128, marks=pytest.mark.xfail_win32_complex),
    ],
)
def test_assembly_into_quadrature_function(dtype) -> None:
    """Test assembly into a Quadrature function.

    This test evaluates a UFL Expression into a Quadrature function
    space by evaluating the Expression on all cells of the mesh, and
    then inserting the evaluated values into a Vector constructed from a
    matching Quadrature function space.

    Concretely, we consider the evaluation of:

        e = B*(K(T)))**2 * grad(T)

    where

        K = 1/(A + B*T)

    where A and B are Constants and T is a Coefficient on a P2 finite
    element space with T = x + 2*y.

    The result is compared with interpolating the analytical expression
    of e directly into the Quadrature space.

    In parallel, each process evaluates the Expression on both local
    cells and ghost cells so that no parallel communication is required
    after insertion into the vector.
    """
    xtype = dtype(0).real.dtype
    mesh = create_unit_square(MPI.COMM_WORLD, 3, 6, dtype=xtype)

    quadrature_degree = 2
    quadrature_points, _ = basix.make_quadrature(basix.CellType.triangle, quadrature_degree)
    quadrature_points = quadrature_points.astype(xtype)
    Q_element = quadrature_element("triangle", (2,), degree=quadrature_degree, scheme="default")
    Q = functionspace(mesh, Q_element)
    P2 = functionspace(mesh, ("P", 2))

    T = Function(P2, dtype=dtype)
    T.interpolate(lambda x: x[0] + 2.0 * x[1])
    A = Constant(mesh, dtype(1.0))
    B = Constant(mesh, dtype(2.0))

    K = 1.0 / (A + B * T)
    e = B * K**2 * ufl.grad(T)

    e_expr = Expression(e, quadrature_points, dtype=dtype)

    map_c = mesh.topology.index_map(mesh.topology.dim)
    num_cells = map_c.size_local + map_c.num_ghosts
    cells = np.arange(0, num_cells, dtype=np.int32)

    e_eval = e_expr.eval(mesh, cells)

    # # Assemble into Function
    e_Q = Function(Q, dtype=dtype)
    e_Q_local = e_Q.x.array
    bs = e_Q.function_space.dofmap.bs
    dofs = np.empty((bs * Q.dofmap.list.flatten().size,), dtype=np.int32)
    for i in range(bs):
        dofs[i::2] = bs * Q.dofmap.list.flatten() + i
    e_Q_local[dofs] = e_eval.flatten()

    def e_exact(x):
        T = x[0] + 2.0 * x[1]
        K = 1.0 / (A.value + B.value * T)

        grad_T = np.zeros((2, x.shape[1]))
        grad_T[0, :] = 1.0
        grad_T[1, :] = 2.0

        e = B.value * K**2 * grad_T
        return e

    # # FIXME: Below is only for testing purposes,
    # # never to be used in user code!
    # # TODO: Replace when interpolation into Quadrature element works.
    coord_dofs = mesh.geometry.dofmaps[0]
    x_g = mesh.geometry.x
    tdim = mesh.topology.dim
    Q_dofs = Q.dofmap.list

    bs = Q.dofmap.bs
    Q_dofs_unrolled = bs * np.repeat(Q_dofs, bs).reshape(-1, bs) + np.arange(bs)
    Q_dofs_unrolled = Q_dofs_unrolled.reshape(-1, bs * quadrature_points.shape[0]).astype(
        Q_dofs.dtype
    )
    local = e_Q.x.array
    e_exact_eval = np.zeros_like(local)
    for cell in range(num_cells):
        xg = x_g[coord_dofs[cell], :tdim]
        x = mesh.geometry.cmaps[0].push_forward(quadrature_points, xg)
        e_exact_eval[Q_dofs_unrolled[cell]] = e_exact(x.T).T.flatten()
    assert np.allclose(local, e_exact_eval)


@pytest.mark.parametrize(
    "dtype",
    [
        np.float32,
        np.float64,
        pytest.param(np.complex64, marks=pytest.mark.xfail_win32_complex),
        pytest.param(np.complex128, marks=pytest.mark.xfail_win32_complex),
    ],
)
def test_expression_eval_cells_subset(dtype):
    xtype = dtype(0).real.dtype
    mesh = create_unit_square(MPI.COMM_WORLD, 2, 4, dtype=xtype)
    V = fem.functionspace(mesh, ("DG", 0))

    cells_imap = mesh.topology.index_map(mesh.topology.dim)
    all_cells = np.arange(cells_imap.size_local + cells_imap.num_ghosts, dtype=np.int32)
    cells_to_dofs = np.array([V.dofmap.cell_dofs(i)[0] for i in all_cells], dtype=np.int32)
    dofs_to_cells = np.argsort(cells_to_dofs)

    u = fem.Function(V, dtype=dtype)
    u.x.array[:] = dofs_to_cells
    u.x.scatter_forward()
    e = fem.Expression(u, V.element.interpolation_points)

    # Test eval on single cell
    for c in range(cells_imap.size_local):
        u_ = e.eval(mesh, np.array([c], dtype=np.int32))
        assert np.allclose(u_, float(c))

    # Test eval on unordered cells
    cells = np.arange(cells_imap.size_local - 1, -1, -1, dtype=np.int32)
    u_ = e.eval(mesh, cells).flatten()
    assert np.allclose(u_, cells)

    # Test eval on unordered and non sequential cells
    cells = np.arange(cells_imap.size_local - 1, -1, -2, dtype=np.int32)
    u_ = e.eval(mesh, cells)
    assert np.allclose(u_.ravel(), cells)


@pytest.mark.parametrize(
    "dtype",
    [
        np.float32,
        np.float64,
        pytest.param(np.complex64, marks=pytest.mark.xfail_win32_complex),
        pytest.param(np.complex128, marks=pytest.mark.xfail_win32_complex),
    ],
)
def test_expression_comm(dtype) -> None:
    xtype = dtype(0).real.dtype
    mesh = create_unit_square(MPI.COMM_WORLD, 4, 4, dtype=xtype)
    v = Constant(mesh, dtype(1))
    u = Function(functionspace(mesh, ("Lagrange", 1)), dtype=dtype)
    Expression(v, u.function_space.element.interpolation_points, comm=MPI.COMM_WORLD)
    Expression(v, u.function_space.element.interpolation_points, comm=MPI.COMM_SELF)


def compute_exterior_facet_entities(mesh, facets):
    """Helper function to compute (cell, local_facet_index) pairs for exterior facets."""
    tdim = mesh.topology.dim
    mesh.topology.create_connectivity(tdim - 1, tdim)
    mesh.topology.create_connectivity(tdim, tdim - 1)
    c_to_f = mesh.topology.connectivity(tdim, tdim - 1)
    f_to_c = mesh.topology.connectivity(tdim - 1, tdim)
    integration_entities = np.empty((len(facets), 2), dtype=np.int32)
    for i, facet in enumerate(facets):
        cells = f_to_c.links(facet)
        assert len(cells) == 1
        cell = cells[0]
        local_facets = c_to_f.links(cell)
        local_pos = np.flatnonzero(local_facets == facet)
        integration_entities[i, 0] = cell
        integration_entities[i, 1] = local_pos[0]
    return integration_entities


@pytest.mark.parametrize(
    "dtype",
    [
        np.float32,
        np.float64,
        pytest.param(np.complex64, marks=pytest.mark.xfail_win32_complex),
        pytest.param(np.complex128, marks=pytest.mark.xfail_win32_complex),
    ],
)
def test_facet_expression(dtype) -> None:
    xtype = dtype(0).real.dtype
    mesh = create_unit_square(MPI.COMM_WORLD, 4, 3, dtype=xtype)
    n = ufl.FacetNormal(mesh)

    tdim = mesh.topology.dim
    mesh.topology.create_connectivity(tdim - 1, tdim)
    facets = exterior_facet_indices(mesh.topology)

    boundary_entities = compute_exterior_facet_entities(mesh, facets)

    # Compute facet normal at midpoint of facet
    reference_midpoint, _ = basix.quadrature.make_quadrature(
        basix.cell.CellType.interval,
        1,
        basix.quadrature.QuadratureType.default,
        basix.quadrature.PolysetType.standard,
    )
    normal_expr = Expression(n, reference_midpoint, dtype=dtype)
    facet_normals = normal_expr.eval(mesh, boundary_entities)

    # Check facet normal by using midpoint to determine what exterior cell we are at
    facet_midpoints = compute_midpoints(mesh, tdim - 1, facets)
    atol = 100 * np.finfo(dtype).resolution
    for midpoint, normal in zip(facet_midpoints, facet_normals, strict=True):
        if np.isclose(midpoint[0], 0, atol=atol):
            assert np.allclose(normal, [-1, 0])
        elif np.isclose(midpoint[0], 1, atol=atol):
            assert np.allclose(normal, [1, 0], atol=atol)
        elif np.isclose(midpoint[1], 0):
            assert np.allclose(normal, [0, -1], atol=atol)
        elif np.isclose(midpoint[1], 1, atol=atol):
            assert np.allclose(normal, [0, 1])
        else:
            raise ValueError("Invalid midpoint")

    # Check expression with coefficients from mixed space
    el_v = element("Lagrange", "triangle", 2, shape=(2,), dtype=xtype)
    el_p = element("Lagrange", "triangle", 1, dtype=xtype)
    mixed_el = mixed_element([el_v, el_p])
    W = fem.functionspace(mesh, mixed_el)
    w = fem.Function(W, dtype=dtype)
    w.sub(0).interpolate(lambda x: (x[1] ** 2 + 3 * x[0] ** 2, -5 * x[1] ** 2 - 7 * x[0] ** 2))
    w.sub(1).interpolate(lambda x: 2 * (x[1] + x[0]))
    u, p = ufl.split(w)
    n = ufl.FacetNormal(mesh)
    mixed_expr = p * ufl.dot(ufl.grad(u), n)
    facet_expression = fem.Expression(
        mixed_expr, np.array([[0.5]], dtype=np.real(dtype(0)).dtype), dtype=dtype
    )
    subset_values = facet_expression.eval(mesh, boundary_entities)
    for values, midpoint in zip(subset_values, facet_midpoints, strict=True):
        grad_u = np.array(
            [[6 * midpoint[0], 2 * midpoint[1]], [-14 * midpoint[0], -10 * midpoint[1]]],
            dtype=dtype,
        )
        if np.isclose(midpoint[0], 0, atol=atol):
            exact_n = [-1, 0]
        elif np.isclose(midpoint[0], 1, atol=atol):
            exact_n = [1, 0]
        elif np.isclose(midpoint[1], 0):
            exact_n = [0, -1]
        elif np.isclose(midpoint[1], 1, atol=atol):
            exact_n = [0, 1]

        exact_expr = 2 * (midpoint[1] + midpoint[0]) * np.dot(grad_u, exact_n)
        assert np.allclose(values, exact_expr, atol=atol)


def test_rank1_blocked() -> None:
    """Check that a test function with tensor shape is unrolled as
    (num_cells, num_points, num_dofs, bs) when evaluated as an
    expression.
    """
    mesh = create_unit_square(MPI.COMM_SELF, 3, 4, cell_type=CellType.quadrilateral)
    value_shape = (3, 2)
    vs = np.prod(value_shape)
    V = fem.functionspace(mesh, ("Lagrange", 2, value_shape))
    v = ufl.TestFunction(V)

    points = np.array([[0.513, 0.317], [0.11, 0.38]], dtype=mesh.geometry.x.dtype)
    expr = fem.Expression(v, points)

    values = expr.eval(mesh, np.array([0], dtype=np.int32))[0]

    # Tabulate returns (num_derivatives, num_points, num_dofs, value_size)
    ref_values = V.element.basix_element.tabulate(1, points)[0]

    num_points = points.shape[0]
    num_dofs = V.dofmap.dof_layout.num_dofs
    bs = V.dofmap.bs
    value_size = np.prod(values.shape)
    assert value_size == num_dofs * num_points * bs * bs
    for p in range(num_points):
        # Get basis functions for all blocks for ith point
        point_values = values[p]
        for i in range(value_shape[0]):
            for j in range(value_shape[1]):
                offset = i * value_shape[1] + j
                vals = point_values[i, j, offset::vs]
                np.testing.assert_allclose(vals, ref_values[p].flatten())

                mask = np.ones(point_values.shape[2], dtype=bool)
                mask[offset::vs] = False
                np.testing.assert_allclose(point_values[i, j, mask], 0)


@pytest.mark.parametrize("qdegree", [1, 3, 5])
@pytest.mark.parametrize(
    "dtype",
    [
        np.float32,
        np.float64,
        pytest.param(np.complex64, marks=pytest.mark.xfail_win32_complex),
        pytest.param(np.complex128, marks=pytest.mark.xfail_win32_complex),
    ],
)
def test_submesh_codim_zero(dtype, qdegree) -> None:
    xtype = dtype(0).real.dtype
    mesh = create_unit_square(MPI.COMM_WORLD, 4, 3, dtype=xtype)

    V = fem.functionspace(mesh, ("Lagrange", 1))
    u = fem.Function(V, dtype=dtype)
    u.interpolate(lambda x: x[0] + 2.0 * x[1])

    def mark_left_cells(x):
        return x[0] <= 0.5 + 100 * np.finfo(xtype).resolution

    left_cells = locate_entities(mesh, mesh.topology.dim, mark_left_cells)
    submesh, entity_map, _, _ = create_submesh(mesh, mesh.topology.dim, left_cells)
    u_sub = fem.Function(fem.functionspace(submesh, ("Lagrange", 2)), dtype=dtype)
    u_sub.interpolate(lambda x: x[1] ** 2 + x[0] ** 2)

    quadrature_points, _ = basix.make_quadrature(basix.CellType.triangle, qdegree)
    quadrature_points = quadrature_points.astype(xtype)

    sub_cellmap = submesh.topology.index_map(submesh.topology.dim)
    num_sub_cells = sub_cellmap.size_local + sub_cellmap.num_ghosts
    parent_cells = entity_map.sub_topology_to_topology(
        np.arange(num_sub_cells, dtype=np.int32), inverse=False
    )

    expr = fem.Expression(u * u_sub, quadrature_points, dtype=dtype, entity_maps=[entity_map])
    values = expr.eval(mesh, parent_cells)

    values_sub = expr.eval(submesh, np.arange(num_sub_cells, dtype=np.int32))

    tol = 50 * np.finfo(dtype).eps
    np.testing.assert_allclose(values, values_sub, atol=tol)

    x = ufl.SpatialCoordinate(mesh)
    u_exact = (x[0] + 2.0 * x[1]) * (x[1] ** 2 + x[0] ** 2)
    cell_map = mesh.topology.index_map(mesh.topology.dim)
    num_cells = cell_map.size_local + cell_map.num_ghosts
    expr_exact = fem.Expression(u_exact, quadrature_points, dtype=dtype)
    values_exact = expr_exact.eval(mesh, np.arange(num_cells, dtype=np.int32))
    np.testing.assert_allclose(values, values_exact[parent_cells], atol=tol)


@pytest.mark.parametrize("qdegree", [1, 3, 5])
@pytest.mark.parametrize(
    "dtype",
    [
        np.float32,
        np.float64,
        pytest.param(np.complex64, marks=pytest.mark.xfail_win32_complex),
        pytest.param(np.complex128, marks=pytest.mark.xfail_win32_complex),
    ],
)
def test_submesh_codim_one(dtype, qdegree) -> None:
    xtype = dtype(0).real.dtype
    L = 2.1
    mesh = create_rectangle(
        MPI.COMM_WORLD, np.array([[0, 0], [L, 2.0]], dtype=xtype), [5, 3], dtype=xtype
    )
    el = element("Lagrange", mesh.basix_cell(), 1, shape=(), dtype=xtype)
    V = fem.functionspace(mesh, el)
    u = fem.Function(V, dtype=dtype)

    def expr0(x):
        return x[0] + 2.0 * x[1]

    u.interpolate(expr0)

    tol = 50 * np.finfo(xtype).resolution

    mesh.topology.create_connectivity(mesh.topology.dim - 1, mesh.topology.dim)
    exterior_facets = exterior_facet_indices(mesh.topology)
    submesh, entity_map, _, _ = create_submesh(mesh, mesh.topology.dim - 1, exterior_facets)
    sub_el = element(
        "Lagrange", submesh.basix_cell(), 2, shape=(submesh.geometry.dim,), dtype=xtype
    )
    u_sub = fem.Function(fem.functionspace(submesh, sub_el), dtype=dtype)

    def expr1(x):
        return (x[1] ** 2, -(x[0] ** 2))

    u_sub.interpolate(expr1)

    quadrature_points, _ = basix.make_quadrature(basix.CellType.interval, qdegree)
    quadrature_points = quadrature_points.astype(xtype)

    n_h = ufl.FacetNormal(mesh)

    def combined_expr(u, u_sub, n_h):
        return u * (ufl.dot(u_sub, n_h) + n_h[0] * u_sub[1])

    # Get integration entities and evaluate exact expression on exterior facets
    entities = fem.compute_integration_domains(
        fem.IntegralType.exterior_facet, mesh.topology, exterior_facets
    )

    # Evaluate submesh expression
    expr = combined_expr(u, u_sub, n_h)
    mesh.topology.create_connectivity(mesh.topology.dim - 1, mesh.topology.dim)
    expr = fem.Expression(expr, quadrature_points, dtype=dtype, entity_maps=[entity_map])
    values = expr.eval(mesh, entities.reshape(-1, 2))

    # Verify with standard evaluation of exact expression on exterior facets
    x = ufl.SpatialCoordinate(mesh)
    expr_exact = combined_expr(expr0(x), ufl.as_vector(expr1(x)), n_h)
    expr_exact = fem.Expression(expr_exact, quadrature_points, dtype=dtype)
    values_exact = expr_exact.eval(mesh, entities.reshape(-1, 2))
    np.testing.assert_allclose(values, values_exact, atol=tol)


@pytest.mark.parametrize("codim", [0, 1])
@pytest.mark.parametrize("degree", [1, 2])
@pytest.mark.parametrize("cell_type", [CellType.tetrahedron, CellType.hexahedron])
def test_submesh_argument_dof_transformations(cell_type, degree, codim):
    """An argument on a submesh gets the dof transformations of its own cells.

    Contracting the tabulated argument with a function's dofs must give the function,
    evaluated on the parent mesh's entities through the entity map.
    """
    # Create mesh and submesh of a subset of cells, or of all exterior facets
    rtype = default_real_type
    mesh = create_unit_cube(MPI.COMM_WORLD, 2, 2, 2, cell_type=cell_type, dtype=rtype)
    tdim = mesh.topology.dim
    mesh.topology.create_connectivity(tdim - 1, tdim)
    if codim == 0:
        parent_entities = locate_entities(mesh, tdim, lambda x: x[0] <= 0.5 + 1e-10)
    else:
        parent_entities = exterior_facet_indices(mesh.topology)
    submesh, entity_map, _, _ = create_submesh(mesh, tdim - codim, parent_entities)

    # Populate submesh function with random data
    V = functionspace(submesh, ("N1curl", degree))
    assert V.element.needs_dof_transformations
    u = Function(V, dtype=rtype)
    u.x.array[:] = np.random.default_rng(3).standard_normal(u.x.array.size)

    if codim == 0:
        # Integration entities are the cells, with points on the reference cell
        entities = parent_entities
        points, _ = basix.make_quadrature(mesh.basix_cell(), 2)
        expr = u
    else:
        # Extract integration entities as (cell, local_facet_index) pairs, and
        # get some integration points on the reference facet
        entities = fem.compute_integration_domains(
            fem.IntegralType.exterior_facet, mesh.topology, parent_entities
        ).reshape(-1, 2)
        facet_type = basix.cell.subentity_types(mesh.basix_cell())[tdim - 1][0]
        points, _ = basix.make_quadrature(facet_type, 2)
        expr = ufl.cross(ufl.FacetNormal(mesh), u)

    # Evaluate expression on parent mesh with submesh coefficient
    num_values = points.shape[0] * int(np.prod(expr.ufl_shape))
    values = Expression(expr, points, entity_maps=[entity_map], dtype=rtype).eval(mesh, entities)

    # Evaluate the same expression using a ufl.TestFunction,
    # which means that dof transformations are applied
    expr_arg = ufl.replace(expr, {u: ufl.TestFunction(V)})
    basis = Expression(expr_arg, points, entity_maps=[entity_map], dtype=rtype)
    basis_values = basis.eval(mesh, entities).reshape(
        len(entities), num_values, V.dofmap.dof_layout.num_dofs
    )

    # The submesh cell of each parent entity; entities follow the order of parent_entities
    cells = entity_map.sub_topology_to_topology(parent_entities, inverse=True)
    dofs = u.x.array[V.dofmap.list[cells]]
    contracted = np.einsum("evd,ed->ev", basis_values, dofs)
    tol = float(5e2 * np.finfo(rtype).resolution)

    np.testing.assert_allclose(contracted, values.reshape(len(entities), num_values), atol=tol)


@pytest.mark.parametrize(
    "dtype",
    [
        np.float64,
    ],
)
def test_skewed_quadrature(dtype) -> None:
    xtype = dtype(0).real.dtype
    L = 2.1
    mesh = create_rectangle(
        MPI.COMM_WORLD, np.array([[0, 0], [L, 2.0]], dtype=xtype), [5, 3], dtype=xtype
    )

    tol = 50 * np.finfo(xtype).resolution

    mesh.topology.create_connectivity(mesh.topology.dim - 1, mesh.topology.dim)
    exterior_facets = exterior_facet_indices(mesh.topology)

    submesh, entity_map, _, _ = create_submesh(mesh, mesh.topology.dim - 1, exterior_facets)
    sub_el = element(
        "Lagrange", submesh.basix_cell(), 2, shape=(submesh.geometry.dim,), dtype=xtype
    )
    u_sub = fem.Function(fem.functionspace(submesh, sub_el), dtype=dtype)

    def expr1(x):
        return (x[0], x[1])

    u_sub.interpolate(expr1)

    quadrature_points = np.array([[0.25], [0.92], [0.99]], dtype=xtype)

    # Get integration entities and evaluate exact expression on exterior facets
    entities = fem.compute_integration_domains(
        fem.IntegralType.exterior_facet, mesh.topology, exterior_facets
    )

    # Evaluate submesh expression
    expr_codim = u_sub + fem.Constant(mesh, 0.0) * ufl.SpatialCoordinate(mesh)
    mesh.topology.create_connectivity(mesh.topology.dim - 1, mesh.topology.dim)
    expr = fem.Expression(expr_codim, quadrature_points, dtype=dtype, entity_maps=[entity_map])
    values_codim = expr.eval(mesh, entities.reshape(-1, 2))

    # Verify with standard evaluation of exact expression on exterior facets
    x = ufl.SpatialCoordinate(mesh)
    expr_parent = ufl.as_vector(expr1(x))
    expr_parent = fem.Expression(expr_parent, quadrature_points, dtype=dtype)
    values_parent = expr_parent.eval(mesh, entities.reshape(-1, 2))

    np.testing.assert_allclose(values_codim, values_parent, atol=tol)


def compute_ridge_entities(mesh):
    """(cell, local ridge index) pairs for every owned ridge of ``mesh``."""
    tdim = mesh.topology.dim
    mesh.topology.create_entities(tdim - 2)
    mesh.topology.create_connectivity(tdim - 2, tdim)
    mesh.topology.create_connectivity(tdim, tdim - 2)
    ridges = np.arange(mesh.topology.index_map(tdim - 2).size_local, dtype=np.int32)
    entities = fem.compute_integration_domains(fem.IntegralType.ridge, mesh.topology, ridges)
    return ridges, entities.reshape(-1, 2)


def compute_vertex_entities(mesh):
    """(cell, local vertex index) pairs for every owned vertex of ``mesh``."""
    tdim = mesh.topology.dim
    mesh.topology.create_connectivity(0, tdim)
    mesh.topology.create_connectivity(tdim, 0)
    vertices = np.arange(mesh.topology.index_map(0).size_local, dtype=np.int32)
    integral_type = {
        1: fem.IntegralType.exterior_facet,
        2: fem.IntegralType.ridge,
        3: fem.IntegralType.peak,
    }[tdim]
    entities = fem.compute_integration_domains(integral_type, mesh.topology, vertices)
    return vertices, entities.reshape(-1, 2)


@pytest.mark.parametrize(
    "dtype",
    [
        np.float32,
        np.float64,
        pytest.param(np.complex64, marks=pytest.mark.xfail_win32_complex),
        pytest.param(np.complex128, marks=pytest.mark.xfail_win32_complex),
    ],
)
@pytest.mark.parametrize("tdim", [2, 3])
def test_ridge_expression(dtype, tdim):
    """Evaluate an Expression on the ridges of a 2D or 3D mesh.

    A ridge of a 3D mesh is an edge, so the evaluation points are given
    on the reference interval. A ridge of a 2D mesh is a vertex, which
    has no interior, so the points array has zero columns.
    """
    xtype = dtype(0).real.dtype
    if tdim == 3:
        mesh = create_unit_cube(MPI.COMM_WORLD, 3, 2, 2, dtype=xtype)
        # The cells are affine, so the midpoint of a ridge is the image
        # of the midpoint of the reference interval
        points = np.array([[0.5]], dtype=xtype)
    else:
        mesh = create_unit_square(MPI.COMM_WORLD, 3, 2, dtype=xtype)
        points = np.zeros((1, 0), dtype=xtype)

    ridges, entities = compute_ridge_entities(mesh)

    weights = np.array([1.0, 2.0, -3.0][:tdim], dtype=xtype)
    x = ufl.SpatialCoordinate(mesh)
    expr = Expression(ufl.dot(ufl.as_vector(weights), x), points, dtype=dtype)
    assert expr.entity_dim == tdim - 2
    values = expr.eval(mesh, entities)

    midpoints = compute_midpoints(mesh, tdim - 2, ridges)
    exact = midpoints[:, :tdim] @ weights
    np.testing.assert_allclose(
        values[:, 0], exact.astype(dtype), atol=50 * np.finfo(xtype).resolution
    )


@pytest.mark.parametrize(
    "dtype",
    [
        np.float32,
        np.float64,
        pytest.param(np.complex64, marks=pytest.mark.xfail_win32_complex),
        pytest.param(np.complex128, marks=pytest.mark.xfail_win32_complex),
    ],
)
@pytest.mark.parametrize("tdim", [2, 3])
def test_submesh_codim_two(dtype, tdim):
    """Evaluate a ridge Expression with a coefficient on a ridge submesh.

    The ridges of a 3D mesh are edges, so the submesh is a mesh of
    intervals. The ridges of a 2D mesh are vertices, so the submesh is a
    mesh of points, on which only degree 0 is defined.
    """
    xtype = dtype(0).real.dtype
    if tdim == 3:
        mesh = create_unit_cube(MPI.COMM_WORLD, 3, 2, 2, dtype=xtype)
        quadrature_points = np.array([[0.31], [0.77]], dtype=xtype)
        # A ridge is a straight line, so `expr1` restricted to it is
        # quadratic in the arc length and is captured exactly by P2
        sub_element = ("Lagrange", 2)
    else:
        mesh = create_unit_square(MPI.COMM_WORLD, 3, 2, dtype=xtype)
        quadrature_points = np.zeros((1, 0), dtype=xtype)
        sub_element = ("Lagrange", 0)

    ridges, entities = compute_ridge_entities(mesh)

    def expr0(x):
        return x[0] + 2.0 * x[1]

    def expr1(x):
        return x[1] ** 2 - x[0]

    u = Function(functionspace(mesh, ("Lagrange", 1)), dtype=dtype)
    u.interpolate(expr0)

    submesh, entity_map, _, _ = create_submesh(mesh, tdim - 2, ridges)
    u_sub = Function(functionspace(submesh, sub_element), dtype=dtype)
    u_sub.interpolate(expr1)

    expr = Expression(u * u_sub, quadrature_points, dtype=dtype, entity_maps=[entity_map])
    values = expr.eval(mesh, entities)

    x = ufl.SpatialCoordinate(mesh)
    expr_exact = Expression(expr0(x) * expr1(x), quadrature_points, dtype=dtype)
    values_exact = expr_exact.eval(mesh, entities)
    np.testing.assert_allclose(values, values_exact, atol=50 * np.finfo(xtype).resolution)


@pytest.mark.parametrize(
    "dtype",
    [
        np.float32,
        np.float64,
        pytest.param(np.complex64, marks=pytest.mark.xfail_win32_complex),
        pytest.param(np.complex128, marks=pytest.mark.xfail_win32_complex),
    ],
)
@pytest.mark.parametrize("tdim", [1, 2, 3])
def test_vertex_expression(dtype, tdim):
    """Evaluate an Expression at the vertices of a 1D, 2D or 3D mesh.

    Zero-dimensional points give a facet Expression in 1D, a ridge
    Expression in 2D and a peak Expression in 3D: a peak, of dimension
    ``tdim - 3``, only exists on a 3D mesh.
    """
    xtype = dtype(0).real.dtype
    if tdim == 1:
        mesh = create_unit_interval(MPI.COMM_WORLD, 4, dtype=xtype)
    elif tdim == 2:
        mesh = create_unit_square(MPI.COMM_WORLD, 3, 2, dtype=xtype)
    else:
        mesh = create_unit_cube(MPI.COMM_WORLD, 2, 2, 2, dtype=xtype)

    points = np.zeros((1, 0), dtype=xtype)
    x = ufl.SpatialCoordinate(mesh)
    expr = Expression(x[0], points, dtype=dtype)
    assert expr.entity_dim == 0

    vertices, entities = compute_vertex_entities(mesh)
    values = expr.eval(mesh, entities)

    exact = compute_midpoints(mesh, 0, vertices)[:, 0]
    np.testing.assert_allclose(
        values[:, 0], exact.astype(dtype), atol=50 * np.finfo(xtype).resolution
    )


@pytest.mark.parametrize(
    "dtype",
    [
        np.float32,
        np.float64,
        pytest.param(np.complex64, marks=pytest.mark.xfail_win32_complex),
        pytest.param(np.complex128, marks=pytest.mark.xfail_win32_complex),
    ],
)
def test_submesh_codim_three(dtype):
    """Evaluate a peak Expression with a coefficient on a peak submesh.

    The peaks of a 3D mesh are its vertices, so the submesh is a mesh of
    points, on which only degree 0 is defined.
    """
    xtype = dtype(0).real.dtype
    mesh = create_unit_cube(MPI.COMM_WORLD, 2, 3, 2, dtype=xtype)
    points = np.zeros((1, 0), dtype=xtype)
    vertices, entities = compute_vertex_entities(mesh)

    def expr0(x):
        return x[0] + 2.0 * x[1]

    def expr1(x):
        return x[1] ** 2 - x[0] * x[2]

    u = Function(functionspace(mesh, ("Lagrange", 1)), dtype=dtype)
    u.interpolate(expr0)

    submesh, entity_map, _, _ = create_submesh(mesh, 0, vertices)
    u_sub = Function(functionspace(submesh, ("Lagrange", 0)), dtype=dtype)
    u_sub.interpolate(expr1)

    expr = Expression(u * u_sub, points, dtype=dtype, entity_maps=[entity_map])
    assert expr.entity_dim == 0
    values = expr.eval(mesh, entities)

    x = ufl.SpatialCoordinate(mesh)
    expr_exact = Expression(expr0(x) * expr1(x), points, dtype=dtype)
    values_exact = expr_exact.eval(mesh, entities)
    np.testing.assert_allclose(values, values_exact, atol=50 * np.finfo(xtype).resolution)


@pytest.mark.parametrize(
    "dtype",
    [
        np.float32,
        np.float64,
        pytest.param(np.complex64, marks=pytest.mark.xfail_win32_complex),
        pytest.param(np.complex128, marks=pytest.mark.xfail_win32_complex),
    ],
)
@pytest.mark.parametrize("tdim", [2, 3])
def test_expression_invalid_entities(dtype, tdim):
    """Evaluating an Expression on entities of the wrong layout raises.

    Facets, ridges and peaks must be given as (cell, local entity index)
    pairs: a list of cells does not say which of the cell's entities to
    evaluate on.
    """
    xtype = dtype(0).real.dtype
    if tdim == 3:
        mesh = create_unit_cube(MPI.COMM_WORLD, 2, 2, 2, dtype=xtype)
    else:
        mesh = create_unit_square(MPI.COMM_WORLD, 2, 2, dtype=xtype)
    x = ufl.SpatialCoordinate(mesh)
    cells = np.arange(mesh.topology.index_map(tdim).size_local, dtype=np.int32)

    # Ridges, and for a 3D mesh also peaks
    for edim in range(tdim - 2, -1, -1):
        expr = Expression(x[0], np.full((1, edim), 0.5, dtype=xtype), dtype=dtype)
        with pytest.raises(ValueError, match="local entity index"):
            expr.eval(mesh, cells)

    # Pairs need exactly two columns
    expr = Expression(x[0], np.full((1, tdim - 1), 0.5, dtype=xtype), dtype=dtype)
    with pytest.raises(ValueError, match="entities must have shape"):
        expr.eval(mesh, np.zeros((cells.size, 3), dtype=np.int32))


@pytest.mark.parametrize(
    "dtype",
    [
        np.float32,
        np.float64,
        pytest.param(np.complex64, marks=pytest.mark.xfail_win32_complex),
        pytest.param(np.complex128, marks=pytest.mark.xfail_win32_complex),
    ],
)
def test_interpolate(dtype) -> None:
    xtype = dtype(0).real.dtype
    mesh = create_unit_square(MPI.COMM_WORLD, 4, 4, dtype=xtype)

    V = functionspace(mesh, ("P", 2))
    f = Function(V, dtype=dtype)
    f.interpolate(lambda x: x[0] ** 2 + 2.0 * x[1] ** 2)

    W = functionspace(mesh, ("DG", 1, (mesh.geometry.dim,)))
    points = W.element.interpolation_points

    u_ref = Function(W, dtype=dtype)
    u_ref.interpolate(Expression(ufl.grad(f), points, dtype=dtype))

    expr = Expression(ufl.interpolate(ufl.grad(f), W), points, dtype=dtype)
    assert expr.argument_space is None
    u = Function(W, dtype=dtype)
    u.interpolate(expr)

    np.testing.assert_allclose(u.x.array, u_ref.x.array, atol=50 * np.finfo(dtype).eps)
