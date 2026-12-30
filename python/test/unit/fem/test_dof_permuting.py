# Copyright (C) 2009-2024 Garth N. Wells, Matthew W. Scroggs and Jorgen S. Dokken
#
# This file is part of DOLFINx (https://www.fenicsproject.org)
#
# SPDX-License-Identifier:    LGPL-3.0-or-later
"""Unit tests for dofmap construction."""

import random
import sys

from mpi4py import MPI

import numpy as np
import pytest

import basix
import ufl
from basix.ufl import element, mixed_element
from dolfinx import default_real_type
from dolfinx.fem import Function, assemble_scalar, form, functionspace
from dolfinx.fem.element import finiteelement
from dolfinx.mesh import CellType, create_mesh, create_unit_cube


def randomly_oriented_cell(cell):
    """Randomly swap and reflect the axes of a tensor-product cell."""
    tdim = {4: 2, 8: 3}[len(cell)]
    vertices = np.reshape(cell, (2,) * tdim).transpose(random.sample(range(tdim), tdim))
    axes = [i for i in range(tdim) if random.random() < 0.5]
    return np.flip(vertices, axes).flatten().tolist()


def randomly_ordered_mesh(cell_type):
    """Create a randomly ordered mesh to use in the test."""
    random.seed(6)

    if cell_type == "triangle" or cell_type == "quadrilateral":
        gdim = 2
    elif cell_type == "tetrahedron" or cell_type == "hexahedron":
        gdim = 3
    else:
        raise ValueError(f"Unsupported {cell_type=}")

    domain = ufl.Mesh(element("Lagrange", cell_type, 1, shape=(gdim,), dtype=default_real_type))
    # Create a mesh
    if MPI.COMM_WORLD.rank == 0:
        N = 6
        if cell_type == "triangle" or cell_type == "quadrilateral":
            temp_points = np.array([[x / 2, y / 2] for y in range(N) for x in range(N)])
        elif cell_type == "tetrahedron" or cell_type == "hexahedron":
            temp_points = np.array(
                [[x / 2, y / 2, z / 2] for z in range(N) for y in range(N) for x in range(N)]
            )

        order = [i for i, j in enumerate(temp_points)]
        random.shuffle(order)
        points = np.zeros(temp_points.shape, dtype=default_real_type)
        for i, j in enumerate(order):
            points[j] = temp_points[i]

        if cell_type == "triangle":
            # Make triangle cells using the randomly ordered points
            cells = []
            for x in range(N - 1):
                for y in range(N - 1):
                    a = N * y + x
                    # Adds two triangle cells:
                    # a+N -- a+N+1
                    #  |   / |
                    #  |  /  |
                    #  | /   |
                    #  a --- a+1
                    for cell in [[a, a + 1, a + N + 1], [a, a + N + 1, a + N]]:
                        cells.append([order[i] for i in cell])

        elif cell_type == "quadrilateral":
            cells = []
            for x in range(N - 1):
                for y in range(N - 1):
                    a = N * y + x
                    cell = [order[i] for i in [a, a + 1, a + N, a + N + 1]]
                    cells.append(randomly_oriented_cell(cell))

        elif cell_type == "tetrahedron":
            cells = []
            for x in range(N - 1):
                for y in range(N - 1):
                    for z in range(N - 1):
                        a = N**2 * z + N * y + x
                        for c in [
                            [a + N, a + N**2 + 1, a, a + 1],
                            [a + N, a + N**2 + 1, a + 1, a + N + 1],
                            [a + N, a + N**2 + 1, a + N + 1, a + N**2 + N + 1],
                            [a + N, a + N**2 + 1, a + N**2 + N + 1, a + N**2 + N],
                            [a + N, a + N**2 + 1, a + N**2 + N, a + N**2],
                            [a + N, a + N**2 + 1, a + N**2, a],
                        ]:
                            cell = [order[i] for i in c]
                            cells.append(cell)

        elif cell_type == "hexahedron":
            cells = []
            for x in range(N - 1):
                for y in range(N - 1):
                    for z in range(N - 1):
                        a = N**2 * z + N * y + x
                        cell = [
                            order[i]
                            for i in [
                                a,
                                a + 1,
                                a + N,
                                a + N + 1,
                                a + N**2,
                                a + 1 + N**2,
                                a + N + N**2,
                                a + N + 1 + N**2,
                            ]
                        ]
                        cells.append(randomly_oriented_cell(cell))

        # On process 0, input mesh data and distribute to other
        # processes
        return create_mesh(MPI.COMM_WORLD, cells, domain, points)
    else:
        if cell_type == "triangle":
            return create_mesh(
                MPI.COMM_WORLD,
                np.ndarray((0, 3)),
                domain,
                np.ndarray((0, 2), dtype=default_real_type),
            )
        elif cell_type == "quadrilateral":
            return create_mesh(
                MPI.COMM_WORLD,
                np.ndarray((0, 4)),
                domain,
                np.ndarray((0, 2), dtype=default_real_type),
            )
        elif cell_type == "tetrahedron":
            return create_mesh(
                MPI.COMM_WORLD,
                np.ndarray((0, 4)),
                domain,
                np.ndarray((0, 3), dtype=default_real_type),
            )
        elif cell_type == "hexahedron":
            return create_mesh(
                MPI.COMM_WORLD,
                np.ndarray((0, 8)),
                domain,
                np.ndarray((0, 3), dtype=default_real_type),
            )
        else:
            raise ValueError(f"Unsupported {cell_type=}")


@pytest.mark.parametrize("space_type", [("P", 1), ("P", 2), ("P", 3), ("P", 4)])
@pytest.mark.parametrize("cell_type", ["triangle", "tetrahedron", "quadrilateral", "hexahedron"])
def test_dof_positions(cell_type, space_type) -> None:
    """Checks that dofs on shared triangle edges match up."""
    mesh = randomly_ordered_mesh(cell_type)

    if cell_type == "triangle":
        entities_per_cell = [3, 3, 1]
    elif cell_type == "quadrilateral":
        entities_per_cell = [4, 4, 1]
    elif cell_type == "tetrahedron":
        entities_per_cell = [4, 6, 4, 1]
    elif cell_type == "hexahedron":
        entities_per_cell = [8, 12, 6, 1]

    # Get coordinates of dofs and edges and check that they are the same
    # for each global dof number
    coord_dofs = mesh.geometry.dofmaps[0]
    x_g = mesh.geometry.x
    cmap = mesh.geometry.cmaps[0]
    tdim = mesh.topology.dim

    V = functionspace(mesh, space_type)
    entities = {i: {} for i in range(1, tdim)}
    for cell in range(coord_dofs.shape[0]):
        # Push coordinates forward
        X = V.element.interpolation_points
        xg = x_g[coord_dofs[cell], :tdim]
        x = cmap.push_forward(X, xg)

        dofs = V.dofmap.cell_dofs(cell)

        for entity_dim in range(1, tdim):
            entity_dofs_local = []
            for i in range(entities_per_cell[entity_dim]):
                entity_dofs_local += list(V.dofmap.dof_layout.entity_dofs(entity_dim, i))
            entity_dofs = [dofs[i] for i in entity_dofs_local]
            for i, j in zip(entity_dofs, x[entity_dofs_local], strict=True):
                if i in entities[entity_dim]:
                    assert np.allclose(j, entities[entity_dim][i], atol=1e-06)
                else:
                    entities[entity_dim][i] = j


@pytest.mark.parametrize(
    "cell_type, degree",
    [("triangle", 3), ("tetrahedron", 4), ("quadrilateral", 3), ("hexahedron", 3)],
)
def test_collapse_blocked_subspace(cell_type, degree) -> None:
    """A collapsed blocked sub-space matches the space created directly.

    The degrees are the lowest with several dofs in the interior of each
    edge and (in 3D) face, which need permuting.
    """
    mesh = randomly_ordered_mesh(cell_type)
    gdim = mesh.geometry.dim
    Pk = element("Lagrange", cell_type, degree, shape=(gdim,), dtype=default_real_type)
    P1 = element("Lagrange", cell_type, 1, dtype=default_real_type)
    W0 = functionspace(mesh, mixed_element([Pk, P1])).sub(0)
    V, dofs = W0.collapse()
    assert V.dofmap.bs == gdim

    def f(x):
        return np.sin(x[:gdim] + x[::-1][:gdim])

    v = Function(V)
    v.interpolate(f)
    u = Function(functionspace(mesh, Pk))
    u.interpolate(f)
    e = mesh.comm.allreduce(assemble_scalar(form(ufl.inner(v - u, v - u) * ufl.dx)), op=MPI.SUM)
    assert np.isclose(e, 0.0, atol=np.finfo(default_real_type).eps)

    # The map takes the collapsed dofs of each cell to its parent dofs
    cell_dofs = gdim * V.dofmap.list[:, :, np.newaxis] + np.arange(gdim)
    parent_dofs = dofs[0][cell_dofs].reshape(len(cell_dofs), -1)
    np.testing.assert_array_equal(parent_dofs, W0.dofmap.list)


def random_evaluation_mesh(cell_type, dtype=default_real_type):
    random.seed(6)

    if cell_type == "triangle" or cell_type == "quadrilateral":
        gdim = 2
    elif cell_type == "tetrahedron" or cell_type == "hexahedron":
        gdim = 3

    domain = ufl.Mesh(element("Lagrange", cell_type, 1, shape=(gdim,), dtype=dtype))
    if cell_type == "triangle":
        temp_points = np.array([[-1.0, -1.0], [0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=dtype)
        temp_cells = [[0, 1, 3], [1, 2, 3]]
    elif cell_type == "quadrilateral":
        temp_points = np.array(
            [[-1.0, -1.0], [0.0, 0.0], [1.0, 0.0], [-1.0, 1.0], [0.0, 1.0], [2.0, 2.0]],
            dtype=dtype,
        )
        temp_cells = [[0, 1, 3, 4], [1, 2, 4, 5]]
    elif cell_type == "tetrahedron":
        temp_points = np.array(
            [[-1.0, 0.0, -1.0], [0.0, 0.0, 0.0], [1.0, 0.0, 1.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            dtype=dtype,
        )
        temp_cells = [[0, 1, 3, 4], [1, 2, 3, 4]]
    elif cell_type == "hexahedron":
        temp_points = np.array(
            [
                [-1.0, 0.0, -1.0],
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 1.0],
                [-1.0, 1.0, 1.0],
                [0.0, 1.0, 0.0],
                [1.0, 1.0, 1.0],
                [-1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0],
                [1.0, 0.0, 2.0],
                [-1.0, 1.0, 2.0],
                [0.0, 1.0, 1.0],
                [1.0, 1.0, 2.0],
            ],
            dtype=dtype,
        )
        temp_cells = [[0, 1, 3, 4, 6, 7, 9, 10], [1, 2, 4, 5, 7, 8, 10, 11]]

    order = [i for i, j in enumerate(temp_points)]
    random.shuffle(order)
    points = np.zeros(temp_points.shape, dtype=dtype)
    for i, j in enumerate(order):
        points[j] = temp_points[i]

    cells = []
    for cell in temp_cells:
        # Randomly number the cell
        if cell_type == "triangle":
            cell_order = list(range(3))
            random.shuffle(cell_order)
        elif cell_type == "quadrilateral":
            connections = {0: [1, 2], 1: [0, 3], 2: [0, 3], 3: [1, 2]}
            start = random.choice(range(4))
            cell_order = [start]
            for i in range(2):
                diff = (
                    random.choice([i for i in connections[start] if i not in cell_order])
                    - cell_order[0]
                )
                cell_order += [c + diff for c in cell_order]
        elif cell_type == "tetrahedron":
            cell_order = list(range(4))
            random.shuffle(cell_order)
        elif cell_type == "hexahedron":
            connections = {
                0: [1, 2, 4],
                1: [0, 3, 5],
                2: [0, 3, 6],
                3: [1, 2, 7],
                4: [0, 5, 6],
                5: [1, 4, 7],
                6: [2, 4, 7],
                7: [3, 5, 6],
            }
            start = random.choice(range(8))
            cell_order = [start]
            for i in range(3):
                diff = (
                    random.choice([i for i in connections[start] if i not in cell_order])
                    - cell_order[0]
                )
                cell_order += [c + diff for c in cell_order]

        cells.append([order[cell[i]] for i in cell_order])
    return create_mesh(MPI.COMM_WORLD, np.array(cells), domain, points)


@pytest.mark.skip_in_parallel
@pytest.mark.parametrize(
    "cell_type,space_type",
    [(c, s) for c in ["triangle", "tetrahedron"] for s in ["P", "N1curl", "RT", "BDM", "N2curl"]]
    + [("quadrilateral", s) for s in ["Q", "S", "RTCE", "RTCF", "BDMCE", "BDMCF"]]
    + [("hexahedron", s) for s in ["Q", "S", "NCE", "NCF", "AAE", "AAF"]],
)
@pytest.mark.parametrize("space_order", range(1, 4))
def test_evaluation(cell_type, space_type, space_order) -> None:
    if cell_type == "hexahedron" and space_order > 3:
        pytest.skip("Skipping expensive test on hexahedron")

    random.seed(4)
    for repeat in range(10):
        mesh = random_evaluation_mesh(cell_type)
        V = functionspace(mesh, (space_type, space_order))
        dofs = [i for i in V.dofmap.cell_dofs(0) if i in V.dofmap.cell_dofs(1)]

        N = 5
        if cell_type == "tetrahedron":
            eval_points = np.array(
                [[0.0, i / N, j / N] for i in range(N + 1) for j in range(N + 1 - i)],
                dtype=default_real_type,
            )
        elif cell_type == "hexahedron":
            eval_points = np.array(
                [[0.0, i / N, j / N] for i in range(N + 1) for j in range(N + 1)],
                dtype=default_real_type,
            )
        else:
            eval_points = np.array(
                [[0.0, i / N, 0.0] for i in range(N + 1)], dtype=default_real_type
            )

        for d in dofs:
            v = Function(V)
            v.x.array[:] = [1 if i == d else 0 for i in range(v.x.index_map.size_local)]
            values0 = v.eval(eval_points, np.full(eval_points.shape[0], 0, dtype=np.int32))
            values1 = v.eval(eval_points, np.full(eval_points.shape[0], 1, dtype=np.int32))
            if len(eval_points) == 1:
                values0 = [values0]
                values1 = [values1]
            if space_type in ["RT", "BDM", "RTCF", "NCF", "BDMCF", "AAF"]:
                # Hdiv
                for i, j in zip(values0, values1, strict=True):
                    assert np.isclose(i[0], j[0], rtol=1.0e-5, atol=1.0e-3)
            elif space_type in ["N1curl", "N2curl", "RTCE", "NCE", "BDMCE", "AAE"]:
                # Hcurl
                for i, j in zip(values0, values1, strict=True):
                    assert np.allclose(i[1:], j[1:], rtol=1.0e-4, atol=1.0e-2)
            else:
                assert np.allclose(values0, values1, rtol=1.0e-6, atol=1.0e-4)


@pytest.mark.skip_in_parallel
@pytest.mark.parametrize(
    "cell_type,space_type",
    [(c, s) for c in ["triangle", "tetrahedron"] for s in ["P", "N1curl", "RT", "BDM", "N2curl"]]
    + [("quadrilateral", s) for s in ["Q", "S", "RTCE", "RTCF", "BDMCE", "BDMCF"]]
    + [("hexahedron", s) for s in ["Q", "S", "NCE", "NCF", "AAE", "AAF"]],
)
@pytest.mark.parametrize("space_order", range(1, 4))
@pytest.mark.parametrize(
    "dtype",
    [
        np.float32,
        pytest.param(
            np.complex64,
            marks=pytest.mark.xfail(
                sys.platform.startswith("win32"),
                raises=NotImplementedError,
                reason="missing _Complex",
            ),
        ),
        np.float64,
        pytest.param(
            np.complex128,
            marks=pytest.mark.xfail(
                sys.platform.startswith("win32"),
                raises=NotImplementedError,
                reason="missing _Complex",
            ),
        ),
    ],
)
def test_integral(cell_type, space_type, space_order, dtype) -> None:
    if cell_type == "hexahedron" and space_order >= 3:
        pytest.skip("Skipping expensive test on hexahedron")

    xdtype = dtype(0).real.dtype
    # Compared against an exact zero, so atol carries the check.
    atol = max(1.0e-6, 500 * np.finfo(dtype).eps)

    random.seed(4)
    for repeat in range(10):
        mesh = random_evaluation_mesh(cell_type, dtype=xdtype)
        V = functionspace(mesh, (space_type, space_order))
        gdim = mesh.geometry.dim
        Vvec = functionspace(mesh, ("P", 1, (gdim,)))
        dofs = [i for i in V.dofmap.cell_dofs(0) if i in V.dofmap.cell_dofs(1)]

        tdim = mesh.topology.dim
        for d in dofs:
            v = Function(V, dtype=dtype)
            v.x.array[:] = [1 if i == d else 0 for i, _ in enumerate(v.x.array[:])]
            if space_type in ["RT", "BDM", "RTCF", "NCF", "BDMCF", "AAF"]:
                # Hdiv
                def normal(x):
                    values = np.zeros((tdim, x.shape[1]))
                    values[0] = [1 for i in values[0]]
                    return values

                n = Function(Vvec, dtype=dtype)
                n.interpolate(normal)
                _form = ufl.inner(ufl.jump(v), n) * ufl.dS
            elif space_type in ["N1curl", "N2curl", "RTCE", "NCE", "BDMCE", "AAE"]:
                # Hcurl
                def tangent(x):
                    values = np.zeros((tdim, x.shape[1]))
                    values[1] = [1 for i in values[1]]
                    return values

                t = Function(Vvec, dtype=dtype)
                t.interpolate(tangent)
                _form = ufl.inner(ufl.jump(v), t) * ufl.dS
                if tdim == 3:

                    def tangent2(x):
                        values = np.zeros((3, x.shape[1]))
                        values[2] = [1 for i in values[2]]
                        return values

                    t2 = Function(Vvec, dtype=dtype)
                    t2.interpolate(tangent2)
                    _form += ufl.inner(ufl.jump(v), t2) * ufl.dS
            else:
                _form = ufl.jump(v) * ufl.dS

            value = assemble_scalar(form(_form, dtype=dtype))
            assert np.isclose(value, 0.0, rtol=1.0e-6, atol=atol)


@pytest.mark.parametrize(
    "data_types",
    [
        (np.float32, np.float32),
        (np.float64, np.float64),
        (np.float32, np.complex64),
        (np.float64, np.complex128),
    ],
)
@pytest.mark.parametrize("space_order", range(3, 5))
def test_permutation_wrappers(space_order, data_types) -> None:
    s_type, d_type = data_types
    domain = create_unit_cube(MPI.COMM_WORLD, 5, 3, 4, dtype=s_type)
    V = functionspace(domain, ("N1curl", space_order))
    u = Function(V, name="u", dtype=d_type)
    u.interpolate(lambda x: np.array([x[0], x[1], x[2]]))

    arr = u.x.array[V.dofmap.list]

    domain.topology.create_cell_permutations()
    cell_perm = domain.topology.get_cell_permutation_info()
    org_data = arr.copy()
    V.element.Tt_apply(arr.reshape(-1), cell_perm, 1)
    V.element.Tt_inv_apply(arr.reshape(-1), cell_perm, 1)
    eps = 100 * np.finfo(s_type).eps
    np.testing.assert_allclose(org_data.reshape(-1), arr.reshape(-1), atol=eps)


@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
@pytest.mark.parametrize("ttype", [0, 1, 2, 3])  # doftransform: standard/transpose/inverse/...
def test_mixed_element_dof_transformation_right(ttype, dtype) -> None:
    """Check a mixed element's right (post-)transformation is row-consistent.

    Each row of (block_size, ndofs) data must be transformed over its own
    column range, not a single contiguous span truncated by an earlier
    sub-element's offset. See
    ``dolfinx::fem::FiniteElement::dof_transformation_right_fn``.
    """
    # P1 Lagrange: DOF transformations are the identity, so its only role
    # here is to shift the Nedelec sub-element to a non-zero offset.
    lagrange = element(
        basix.ElementFamily.P,
        basix.CellType.triangle,
        1,
        lagrange_variant=basix.LagrangeVariant.gll_isaac,
    )
    # Nedelec (first kind), degree 2: two DOFs per edge, so the DOF
    # transformation is non-trivial (not merely a permutation).
    nedelec = element(
        basix.ElementFamily.N1E,
        basix.CellType.triangle,
        2,
        lagrange_variant=basix.LagrangeVariant.legendre,
    )
    # The transforming (Nedelec) sub-element is placed second, so it
    # sits at a non-zero DOF offset within the mixed element.
    ufl_e = mixed_element([lagrange, nedelec])
    elem = finiteelement(CellType.triangle, ufl_e, np.float64, gdim=2)
    assert elem.needs_dof_transformations

    ncols = elem.space_dimension
    nrows = 3
    A = np.arange(1, nrows * ncols + 1).astype(dtype)
    # Cell permutation with edges 0 and 1 reflected.
    cell_info = np.array([0b011], dtype=np.uint32)

    # dof_transformation_right_apply is deliberately not exposed on the
    # pure-Python FiniteElement wrapper, so it is called on the
    # underlying cpp object.
    e = elem._cpp_object

    # Reference: apply row-by-row, exclusively through the block_size == 1
    # path.
    expected = A.copy()
    for i in range(nrows):
        e.dof_transformation_right_apply(
            ttype, expected[i * ncols : (i + 1) * ncols], cell_info, 0, 1, False
        )

    B = A.copy()
    e.dof_transformation_right_apply(ttype, B, cell_info, 0, nrows, False)

    np.testing.assert_array_equal(B, expected)
    # The transformation is not a no-op for this cell permutation, so the
    # row-by-row/single-call agreement above isn't trivially satisfied.
    assert not np.array_equal(A, B)


@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
@pytest.mark.parametrize("ttype", [0, 1, 2, 3])
def test_mixed_element_dof_transformation_right_zero_offset(ttype, dtype) -> None:
    """As above, but with the transforming sub-element first, at offset 0.

    This is the case that the pre-fix sub-span slicing got right, so it
    serves as a control alongside the non-zero-offset case above.
    """
    lagrange = element(
        basix.ElementFamily.P,
        basix.CellType.triangle,
        1,
        lagrange_variant=basix.LagrangeVariant.gll_isaac,
    )
    nedelec = element(
        basix.ElementFamily.N1E,
        basix.CellType.triangle,
        2,
        lagrange_variant=basix.LagrangeVariant.legendre,
    )
    ufl_e = mixed_element([nedelec, lagrange])
    elem = finiteelement(CellType.triangle, ufl_e, np.float64, gdim=2)
    assert elem.needs_dof_transformations

    ncols = elem.space_dimension
    nrows = 3
    A = np.arange(1, nrows * ncols + 1).astype(dtype)
    cell_info = np.array([0b011], dtype=np.uint32)
    e = elem._cpp_object

    expected = A.copy()
    for i in range(nrows):
        e.dof_transformation_right_apply(
            ttype, expected[i * ncols : (i + 1) * ncols], cell_info, 0, 1, False
        )

    B = A.copy()
    e.dof_transformation_right_apply(ttype, B, cell_info, 0, nrows, False)

    np.testing.assert_array_equal(B, expected)


@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
@pytest.mark.parametrize("ttype", [0, 1, 2, 3])
def test_non_mixed_element_dof_transformation_right(ttype, dtype) -> None:
    """As above, but for the leaf (non-mixed) code path, for contrast."""
    ufl_e = element(
        basix.ElementFamily.N1E,
        basix.CellType.triangle,
        2,
        lagrange_variant=basix.LagrangeVariant.legendre,
    )
    elem = finiteelement(CellType.triangle, ufl_e, np.float64, gdim=2)
    assert elem.needs_dof_transformations

    ncols = elem.space_dimension
    nrows = 3
    A = np.arange(1, nrows * ncols + 1).astype(dtype)
    cell_info = np.array([0b011], dtype=np.uint32)
    e = elem._cpp_object

    expected = A.copy()
    for i in range(nrows):
        e.dof_transformation_right_apply(
            ttype, expected[i * ncols : (i + 1) * ncols], cell_info, 0, 1, False
        )

    B = A.copy()
    e.dof_transformation_right_apply(ttype, B, cell_info, 0, nrows, False)

    np.testing.assert_array_equal(B, expected)
