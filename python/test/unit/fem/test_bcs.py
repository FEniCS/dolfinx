# Copyright (C) 2020-2025 Joseph P. Dean, Massimiliano Leoni and Jørgen S. Dokken
#
# This file is part of DOLFINx (https://www.fenicsproject.org)
#
# SPDX-License-Identifier:    LGPL-3.0-or-later

from mpi4py import MPI

import numpy as np
import pytest

import ufl
from basix.ufl import element, mixed_element
from dolfinx import default_real_type, default_scalar_type, la
from dolfinx.fem import (
    Constant,
    Function,
    apply_lifting,
    assemble_matrix,
    assemble_vector,
    create_matrix,
    create_vector,
    dirichletbc,
    form,
    functionspace,
    locate_dofs_geometrical,
    locate_dofs_topological,
    pack_coefficients,
)
from dolfinx.mesh import (
    CellType,
    GhostMode,
    create_submesh,
    create_unit_cube,
    create_unit_square,
    exterior_facet_indices,
    locate_entities,
)
from ufl import dx, inner


def test_locate_dofs_geometrical() -> None:
    """Test that locate_dofs_geometrical, when passed two function
    spaces, returns the correct degrees of freedom in each space.
    """
    mesh = create_unit_square(MPI.COMM_WORLD, 4, 8)
    p0, p1 = 1, 2
    P0 = element("Lagrange", mesh.basix_cell(), p0, dtype=default_real_type)
    P1 = element("Lagrange", mesh.basix_cell(), p1, dtype=default_real_type)

    W = functionspace(mesh, mixed_element([P0, P1]))
    V = W.sub(0).collapse()[0]

    with pytest.raises(ValueError):
        locate_dofs_geometrical(W, lambda x: np.isclose(x.T, [0, 0, 0]).all(axis=1))

    dofs = locate_dofs_geometrical((W.sub(0), V), lambda x: np.isclose(x.T, [0, 0, 0]).all(axis=1))

    # Collect dofs (global indices) from all processes
    dofs0_global = W.sub(0).dofmap.index_map.local_to_global(dofs[0])
    dofs1_global = V.dofmap.index_map.local_to_global(dofs[1])
    all_dofs0 = set(np.concatenate(MPI.COMM_WORLD.allgather(dofs0_global)))
    all_dofs1 = set(np.concatenate(MPI.COMM_WORLD.allgather(dofs1_global)))

    # Check only one dof pair is found globally
    assert len(all_dofs0) == 1
    assert len(all_dofs1) == 1

    # On process with the dof pair
    if len(dofs) == 1:
        # Check correct dof returned in W
        coords_W = W.tabulate_dof_coordinates()
        assert np.isclose(coords_W[dofs[0][0]], [0, 0, 0]).all()
        # Check correct dof returned in V
        coords_V = V.tabulate_dof_coordinates()
        assert np.isclose(coords_V[dofs[0][1]], [0, 0, 0]).all()


def test_overlapping_bcs():
    """Test that, when boundaries condition overlap, the last provided
    boundary condition is applied.
    """
    n = 23
    mesh = create_unit_square(MPI.COMM_WORLD, n, n)
    V = functionspace(mesh, ("Lagrange", 1))
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    a = form(inner(u, v) * dx)
    L = form(inner(1, v) * dx)

    dofs_left = locate_dofs_geometrical(V, lambda x: x[0] < 1.0 / (2.0 * n))
    dofs_top = locate_dofs_geometrical(V, lambda x: x[1] > 1.0 - 1.0 / (2.0 * n))
    dof_corner = np.array(list(set(dofs_left).intersection(set(dofs_top))), dtype=np.int64)

    # Check only one dof pair is found globally
    assert len(set(np.concatenate(MPI.COMM_WORLD.allgather(dof_corner)))) == 1

    bcs = [
        dirichletbc(default_scalar_type(0), dofs_left, V),
        dirichletbc(default_scalar_type(123.456), dofs_top, V),
    ]

    A = create_matrix(a)
    b = create_vector(V, dtype=L.dtype)
    assemble_matrix(A, a, bcs=bcs)
    A.scatter_reverse()

    # Check the diagonal (only on the rank that owns the row)
    As = A.to_scipy(ghosted=True)
    d = As.diagonal()
    if len(dof_corner) > 0 and dof_corner[0] < V.dofmap.index_map.size_local:
        assert d[dof_corner[0]] == 1.0  # /NOSONAR

    b.array[:] = 0
    assemble_vector(b.array, L)
    apply_lifting(b.array, [a], [bcs])
    b.scatter_reverse(la.InsertMode.add)
    for bc in bcs:
        bc.set(b.array)
    b.scatter_forward()

    if len(dof_corner) > 0:
        assert b.array[dof_corner[0]] == default_real_type(123.456)


@pytest.mark.parametrize("bs", [1, 2])
@pytest.mark.parametrize("ghost_mode", [GhostMode.none, GhostMode.shared_facet])
def test_lifting_coefficients(bs, ghost_mode):
    """Test lifting against the unconstrained matrix.

    Few cells have a constrained dof, and each integral type has a
    coefficient that varies between cells, so using the coefficients of
    the wrong cell or facet is detected.
    """
    mesh = create_unit_square(MPI.COMM_WORLD, 6, 5, ghost_mode=ghost_mode, dtype=default_real_type)
    V = functionspace(mesh, ("Lagrange", 2, (bs,)))
    W = functionspace(mesh, ("Discontinuous Lagrange", 1))
    f = Function(W)
    f.interpolate(lambda x: 1 + x[0] + 3 * x[1] ** 2)

    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    a = f * inner(u, v) * dx + f**2 * inner(u, v) * ufl.ds
    if ghost_mode == GhostMode.shared_facet or mesh.comm.size == 1:
        a += f("+") * f("-") ** 2 * inner(ufl.jump(ufl.grad(u)), ufl.avg(ufl.grad(v))) * ufl.dS
    a = form(a)

    g = Function(V)
    g.interpolate(lambda x: np.stack([(i + 1) * (2 + x[1]) for i in range(bs)]))
    dofs = locate_dofs_geometrical(V, lambda x: np.isclose(x[0], 0))
    bc = dirichletbc(g, dofs)

    alpha = 0.5
    b = create_vector(V, dtype=a.dtype)
    apply_lifting(b.array, [a], [[bc]], alpha=alpha)
    b.scatter_reverse(la.InsertMode.add)

    # Reference: -alpha * A * g_bc, with A assembled without conditions.
    # The matrix can have more column ghosts than V.
    A = assemble_matrix(a)
    A.scatter_reverse()
    n = V.dofmap.index_map.size_local * V.dofmap.index_map_bs
    g_bc = la.vector(A.index_map(1), V.dofmap.index_map_bs, dtype=a.dtype)
    bc.set(g_bc.array[:n])
    g_bc.scatter_forward()
    b_ref = create_vector(V, dtype=a.dtype)
    A.mult(g_bc, b_ref)

    # Scale the tolerance by the largest entry, since entries that involve
    # cancellation have a rounding error relative to the terms summed
    b_max = mesh.comm.allreduce(np.abs(b_ref.array[:n]).max(initial=0), op=MPI.MAX)
    assert b_max > 0
    atol = 50 * np.finfo(default_real_type).eps * b_max
    np.testing.assert_allclose(b.array[:n], -alpha * b_ref.array[:n], rtol=0, atol=atol)


def test_lifting_packs_constrained_entities():
    """Test lifting that packs coefficients against pre-packed coefficients.

    Lifting without packed coefficients packs them for only the entities
    with a constrained dof. The coefficients include one with dof
    transformations, and one on a submesh that is missing from one side
    of some facets. The conditions are on one side of the domain, so in
    parallel some processes can have no constrained dofs.
    """
    msh = create_unit_cube(
        MPI.COMM_WORLD, 5, 3, 3, ghost_mode=GhostMode.shared_facet, dtype=default_real_type
    )
    tdim = msh.topology.dim
    msh.topology.create_connectivity(tdim - 1, tdim)

    # Submesh, whose boundary has facets with a constrained dof
    cells = locate_entities(msh, tdim, lambda x: x[1] <= 1 / 3 + 1e-6)
    submesh, entity_map = create_submesh(msh, tdim, cells)[:2]

    V = functionspace(msh, ("Lagrange", 2))
    f = Function(functionspace(msh, ("N1curl", 2)))
    f.interpolate(lambda x: np.stack([1 + x[1], x[2] - x[0], 2 + x[0] * x[1]]))
    h = Function(functionspace(submesh, ("Lagrange", 1)))
    h.interpolate(lambda x: 1 + x[0] + 2 * x[1])

    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    n = ufl.FacetNormal(msh)
    dx, ds, dS = (ufl.Measure(name, domain=msh) for name in ("dx", "ds", "dS"))
    a = inner(f, f) * inner(u, v) * dx + inner(f, n) * inner(u, v) * ds
    a += ufl.avg(f[0]) * inner(ufl.jump(u.dx(0)), ufl.avg(v)) * dS
    a += (h("+") + 2 * h("-")) * inner(ufl.avg(u), ufl.avg(v)) * dS
    a = form(a, entity_maps=[entity_map])

    g = Function(V)
    g.interpolate(lambda x: 2 + x[1])
    bc = dirichletbc(g, locate_dofs_geometrical(V, lambda x: np.isclose(x[0], 0)))

    b, b_packed = create_vector(V, dtype=a.dtype), create_vector(V, dtype=a.dtype)
    apply_lifting(b.array, [a], [[bc]])
    apply_lifting(b_packed.array, [a], [[bc]], coeffs=[pack_coefficients(a)])
    b_max = msh.comm.allreduce(np.abs(b.array).max(), op=MPI.MAX)
    assert b_max > 0
    np.testing.assert_array_equal(b.array, b_packed.array)


def test_constant_bc_constructions():
    """Test construction from constant values."""
    msh = create_unit_square(MPI.COMM_WORLD, 4, 4, dtype=default_real_type)
    gdim = msh.geometry.dim
    V0 = functionspace(msh, ("Lagrange", 1))
    V1 = functionspace(msh, ("Lagrange", 1, (gdim,)))
    V2 = functionspace(msh, ("Lagrange", 1, (gdim, gdim)))

    tdim = msh.topology.dim
    msh.topology.create_connectivity(tdim - 1, tdim)
    boundary_facets = exterior_facet_indices(msh.topology)
    boundary_dofs0 = locate_dofs_topological(V0, tdim - 1, boundary_facets)
    boundary_dofs1 = locate_dofs_topological(V1, tdim - 1, boundary_facets)
    boundary_dofs2 = locate_dofs_topological(V2, tdim - 1, boundary_facets)

    if default_real_type == np.float64:
        dtype = np.complex128
    else:
        dtype = np.complex64

    bc0 = dirichletbc(dtype(1.0 + 2.2j), boundary_dofs0, V0)
    assert bc0.g.value.dtype == dtype
    assert bc0.g.value.shape == tuple()
    assert bc0.g.value == dtype(1.0 + 2.2j)

    bc1 = dirichletbc(np.array([1.0 + 2.2j, 3.0 + 2.2j], dtype=dtype), boundary_dofs1, V1)
    assert bc1.g.value.dtype == dtype
    assert bc1.g.value.shape == (tdim,)
    assert (bc1.g.value == [dtype(1.0 + 2.2j), dtype(3.0 + 2.2j)]).all()

    bc2 = dirichletbc(
        np.array([[1.0, 3.0], [3.0, -2.0]], dtype=default_real_type), boundary_dofs2, V2
    )
    assert bc2.g.value.dtype == default_real_type
    assert bc2.g.value.shape == (tdim, tdim)
    assert (bc2.g.value == [[1.0, 3.0], [3.0, -2.0]]).all()


@pytest.mark.parametrize(
    "mesh_factory",
    [
        (create_unit_square, (MPI.COMM_WORLD, 4, 4)),
        (create_unit_square, (MPI.COMM_WORLD, 8, 8, CellType.quadrilateral)),
        (create_unit_cube, (MPI.COMM_WORLD, 3, 3, 3)),
        (create_unit_cube, (MPI.COMM_WORLD, 3, 3, 3, CellType.hexahedron)),
    ],
)
def test_constant_bc(mesh_factory) -> None:
    """Test that setting a dirichletbc with a constant yields the same
    result as setting it with a function.
    """
    func, args = mesh_factory
    mesh = func(*args)
    V = functionspace(mesh, ("Lagrange", 1))
    c = default_scalar_type(2)
    tdim = mesh.topology.dim
    mesh.topology.create_connectivity(tdim - 1, tdim)
    boundary_facets = exterior_facet_indices(mesh.topology)
    boundary_dofs = locate_dofs_topological(V, tdim - 1, boundary_facets)

    u_bc = Function(V)
    u_bc.x.array[:] = c

    bc_f = dirichletbc(u_bc, boundary_dofs)
    bc_c = dirichletbc(c, boundary_dofs, V)

    u_f = Function(V)
    bc_f.set(u_f.x.array)

    u_c = Function(V)
    bc_c.set(u_c.x.array)
    assert np.allclose(u_f.x.array, u_c.x.array)


@pytest.mark.parametrize(
    "mesh_factory",
    [
        (create_unit_square, (MPI.COMM_WORLD, 4, 4)),
        (create_unit_square, (MPI.COMM_WORLD, 8, 8, CellType.quadrilateral)),
        (create_unit_cube, (MPI.COMM_WORLD, 3, 3, 3)),
        (create_unit_cube, (MPI.COMM_WORLD, 3, 3, 3, CellType.hexahedron)),
    ],
)
def test_vector_constant_bc(mesh_factory) -> None:
    """Test that setting a dirichletbc with a vector valued constant
    yields the same result as setting it with a function.
    """
    func, args = mesh_factory
    mesh = func(*args)
    tdim = mesh.topology.dim
    gdim = mesh.geometry.dim
    V = functionspace(mesh, ("Lagrange", 1, (gdim,)))
    assert V.num_sub_spaces == gdim
    c = np.arange(1, mesh.geometry.dim + 1, dtype=default_scalar_type)
    mesh.topology.create_connectivity(tdim - 1, tdim)
    boundary_facets = exterior_facet_indices(mesh.topology)

    # Set using sub-functions
    Vs = [V.sub(i).collapse()[0] for i in range(V.num_sub_spaces)]
    boundary_dofs = [
        locate_dofs_topological((V.sub(i), Vs[i]), tdim - 1, boundary_facets)
        for i in range(len(Vs))
    ]
    u_bcs = [Function(Vs[i]) for i in range(len(Vs))]
    bcs_f = []
    for i, u in enumerate(u_bcs):
        u_bcs[i].x.array[:] = c[i]
        bcs_f.append(dirichletbc(u_bcs[i], boundary_dofs[i], V.sub(i)))
    u_f = Function(V)
    for bc in bcs_f:
        bc.set(u_f.x.array)

    # Set using constant
    boundary_dofs = locate_dofs_topological(V, tdim - 1, boundary_facets)
    bc_c = dirichletbc(c, boundary_dofs, V)
    u_c = Function(V)
    u_c.x.array[:] = 0.0
    bc_c.set(u_c.x.array)

    assert np.allclose(u_f.x.array, u_c.x.array)


@pytest.mark.parametrize(
    "mesh_factory",
    [
        (create_unit_square, (MPI.COMM_WORLD, 4, 4)),
        (create_unit_square, (MPI.COMM_WORLD, 8, 8, CellType.quadrilateral)),
        (create_unit_cube, (MPI.COMM_WORLD, 3, 3, 3)),
        (create_unit_cube, (MPI.COMM_WORLD, 3, 3, 3, CellType.hexahedron)),
    ],
)
def test_sub_constant_bc(mesh_factory) -> None:
    """Test that setting a dirichletbc with on a component of a vector
    valued function yields the same result as setting it with a
    function.
    """
    func, args = mesh_factory
    mesh = func(*args)
    gdim = mesh.geometry.dim
    V = functionspace(mesh, ("Lagrange", 1, (gdim,)))
    c = Constant(mesh, default_scalar_type(3.14))
    tdim = mesh.topology.dim
    mesh.topology.create_connectivity(tdim - 1, tdim)
    boundary_facets = exterior_facet_indices(mesh.topology)

    for i in range(V.num_sub_spaces):
        Vi = V.sub(i).collapse()[0]
        u_bci = Function(Vi)
        u_bci.x.array[:] = default_scalar_type(c.value)

        boundary_dofsi = locate_dofs_topological((V.sub(i), Vi), tdim - 1, boundary_facets)
        bc_fi = dirichletbc(u_bci, boundary_dofsi, V.sub(i))
        boundary_dofs = locate_dofs_topological(V.sub(i), tdim - 1, boundary_facets)
        bc_c = dirichletbc(c, boundary_dofs, V.sub(i))

        u_f = Function(V)
        bc_fi.set(u_f.x.array)
        u_c = Function(V)
        bc_c.set(u_c.x.array)
        assert np.allclose(u_f.x.array, u_c.x.array)


@pytest.mark.parametrize(
    "mesh_factory",
    [
        (create_unit_square, (MPI.COMM_WORLD, 4, 4)),
        (create_unit_square, (MPI.COMM_WORLD, 8, 8, CellType.quadrilateral)),
        (create_unit_cube, (MPI.COMM_WORLD, 3, 3, 3)),
        (create_unit_cube, (MPI.COMM_WORLD, 3, 3, 3, CellType.hexahedron)),
    ],
)
def test_mixed_constant_bc(mesh_factory) -> None:
    """Test that setting a dirichletbc with on a component of a mixed
    function yields the same result as setting it with a function.
    """
    func, args = mesh_factory
    mesh = func(*args)
    tdim = mesh.topology.dim
    mesh.topology.create_connectivity(tdim - 1, tdim)
    boundary_facets = exterior_facet_indices(mesh.topology)
    TH = mixed_element(
        [
            element("Lagrange", mesh.basix_cell(), 1, dtype=default_real_type),
            element("Lagrange", mesh.basix_cell(), 2, dtype=default_real_type),
        ]
    )
    W = functionspace(mesh, TH)
    u = Function(W)

    bc_val = default_scalar_type(3)
    c = Constant(mesh, bc_val)
    u_func = Function(W)
    for i in range(2):
        u_func.x.array[:] = 0
        u.x.array[:] = 0

        # Apply BC to scalar component of a mixed space using a Constant
        dofs = locate_dofs_topological(W.sub(i), tdim - 1, boundary_facets)
        bc = dirichletbc(c, dofs, W.sub(i))
        bc.set(u.x.array)

        # Apply BC to scalar component of a mixed space using a Function
        ubc = u.sub(i).collapse()
        ubc.interpolate(lambda x: np.full(x.shape[1], bc_val))
        dofs_both = locate_dofs_topological(
            (W.sub(i), ubc.function_space), tdim - 1, boundary_facets
        )
        bc_func = dirichletbc(ubc, dofs_both, W.sub(i))
        bc_func.set(u_func.x.array)

        # Check that both approaches yield the same vector
        assert np.allclose(u.x.array, u_func.x.array)


def test_mixed_blocked_constant():
    """Check that mixed space with blocked component cannot have
    Dirichlet BC based on a vector valued Constant.
    """
    mesh = create_unit_square(MPI.COMM_WORLD, 4, 4)
    tdim = mesh.topology.dim
    mesh.topology.create_connectivity(tdim - 1, tdim)
    boundary_facets = exterior_facet_indices(mesh.topology)

    TH = mixed_element(
        [
            element("Lagrange", mesh.basix_cell(), 1, dtype=default_real_type),
            element(
                "Lagrange",
                mesh.basix_cell(),
                2,
                shape=(mesh.geometry.dim,),
                dtype=default_real_type,
            ),
        ]
    )
    W = functionspace(mesh, TH)
    u = Function(W)
    c0 = default_scalar_type(3)
    dofs0 = locate_dofs_topological(W.sub(0), tdim - 1, boundary_facets)
    bc0 = dirichletbc(c0, dofs0, W.sub(0))
    bc0.set(u.x.array)

    # Apply BC to scalar component of a mixed space using a Function
    ubc = u.sub(0).collapse()
    ubc.interpolate(lambda x: np.full(x.shape[1], c0))
    dofs_both = locate_dofs_topological((W.sub(0), ubc.function_space), tdim - 1, boundary_facets)
    bc_func = dirichletbc(ubc, dofs_both, W.sub(0))
    u_func = Function(W)
    bc_func.set(u_func.x.array)
    assert np.allclose(u.x.array, u_func.x.array)

    # Check that vector space throws error
    c1 = default_scalar_type((5, 7))
    with pytest.raises(ValueError):
        dofs1 = locate_dofs_topological(W.sub(1), tdim - 1, boundary_facets)
        dirichletbc(c1, dofs1, W.sub(1))


@pytest.mark.parametrize("shape", [(), (2,), (3, 2)])
def test_blocked_dof_ownership(shape) -> None:
    """Test that dof ownership is correctly handled for blocked function spaces."""
    mesh = create_unit_square(MPI.COMM_WORLD, 4, 4)
    V = functionspace(mesh, ("Lagrange", 1, shape))
    u_bc = Function(V)

    tdim = mesh.topology.dim
    mesh.topology.create_connectivity(tdim - 1, tdim)
    boundary_facets = exterior_facet_indices(mesh.topology)
    boundary_dofs = locate_dofs_topological(V, tdim - 1, boundary_facets)

    # Test full space BC
    bc = dirichletbc(u_bc, boundary_dofs)
    unrolled_dofs, num_owned = bc.dof_indices()

    num_owned_blocked = V.dofmap.index_map.size_local
    bs = V.dofmap.index_map_bs
    owned_input_dofs = boundary_dofs[boundary_dofs < num_owned_blocked]

    assert len(owned_input_dofs) * bs == num_owned
    assert len(unrolled_dofs) == len(boundary_dofs) * bs

    # Test subspace BC for tensor spaces
    if len(shape) > 1:
        V0, _ = V.sub(0).collapse()
        boundary_dofs = locate_dofs_topological((V.sub(0), V0), tdim - 1, boundary_facets)
        bc_sub = dirichletbc(u_bc, boundary_dofs, V)
        unrolled_dofs_sub, num_owned_sub = bc_sub.dof_indices()

        # Check number of unrolled owned dofs in the full non-collapsed space
        boundary_dofs_V = boundary_dofs[0]
        owned_sub_dofs = boundary_dofs_V[boundary_dofs_V < num_owned_blocked * bs]
        assert len(owned_sub_dofs) == num_owned_sub
        assert len(unrolled_dofs_sub) == len(boundary_dofs_V)


def test_bc_index_out_of_range() -> None:
    mesh = create_unit_square(MPI.COMM_WORLD, 4, 4)
    mesh.topology.create_connectivity(mesh.topology.dim - 1, mesh.topology.dim)
    facet_map = mesh.topology.index_map(mesh.topology.dim - 1)
    num_facets_on_proc = facet_map.size_local + facet_map.num_ghosts
    facets = np.arange(num_facets_on_proc + 1, dtype=np.int32)
    V = functionspace(mesh, ("Lagrange", 1))
    with pytest.raises(
        IndexError, match=r".*is larger than the number of entities on this process.*"
    ):
        locate_dofs_topological(V, mesh.topology.dim - 1, facets)
