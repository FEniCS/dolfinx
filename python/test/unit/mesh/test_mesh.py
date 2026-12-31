# Copyright (C) 2006-2026 Anders Logg and Garth N. Wells
#
# This file is part of DOLFINx (https://www.fenicsproject.org)
#
# SPDX-License-Identifier:    LGPL-3.0-or-later

import math
import sys
import typing
import weakref

from mpi4py import MPI

import numpy as np
import pytest

import basix
import dolfinx
import ufl
from basix.ufl import element
from dolfinx import default_real_type, graph
from dolfinx import mesh as _mesh
from dolfinx.fem import (
    assemble_scalar,
    coordinate_element,
    form,
    functionspace,
    interpolate_geometry,
)
from dolfinx.mesh import (
    CellType,
    DiagonalType,
    GhostMode,
    cell_num_entities,
    cell_num_vertices,
    compute_entity_permutations,
    create_box,
    create_interval,
    create_point_mesh,
    create_rectangle,
    create_submesh,
    create_unit_cube,
    create_unit_interval,
    create_unit_square,
    entities_to_geometry,
    exterior_facet_indices,
    extract_cells_from_entities,
    is_simplex,
    locate_entities,
    locate_entities_boundary,
    transfer_meshtags_to_submesh,
)


def test_ufl_cargo_does_not_keep_mesh_wrapper_alive() -> None:
    """Test that UFL cargo does not create a reference cycle."""
    msh = create_unit_square(MPI.COMM_SELF, 2, 2)
    domain = msh.ufl_domain()
    assert domain is not None

    mesh_ref = weakref.ref(msh)
    assert domain.ufl_cargo() is msh._cpp_object

    del msh
    assert mesh_ref() is None

    recovered_mesh = _mesh._mesh_from_ufl_domain(domain)
    assert recovered_mesh.ufl_domain() is domain
    assert domain.ufl_cargo() is recovered_mesh._cpp_object
    assert recovered_mesh.topology.index_map(recovered_mesh.topology.dim).size_local == 8


def test_ufl_cargo_outlives_mesh_and_domain() -> None:
    """Test that cargo attribute access works once the wrappers are gone."""
    msh = create_unit_square(MPI.COMM_SELF, 2, 2)
    domain = msh.ufl_domain()
    assert domain is not None
    cargo = domain.ufl_cargo()

    # The cargo holds the C++ mesh, so it stays usable after both the
    # Python mesh wrapper and the UFL domain are released
    del msh, domain
    assert cargo.comm.size == 1
    assert cargo.topology.index_map(cargo.topology.dim).size_local == 8

    assert not hasattr(cargo, "not_a_mesh_attribute")


def submesh_topology_test(mesh, submesh, entity_map, vertex_map, entity_dim):
    submesh_cell_imap = submesh.topology.index_map(entity_dim)
    submesh_c_to_v = submesh.topology.connectivity(entity_dim, 0)
    assert (submesh_cell_imap.size_local + submesh_cell_imap.num_ghosts) == submesh_c_to_v.num_nodes

    # Check that creating entities / creating connectivity doesn't cause
    # a segmentation fault
    for i in range(submesh.topology.dim):
        submesh.topology.create_entities(i)
        submesh.topology.create_connectivity(i, 0)

    num_ents = submesh_cell_imap.size_local + submesh_cell_imap.num_ghosts
    submesh_to_mesh = entity_map.sub_topology_to_topology(
        np.arange(num_ents, dtype=np.int32), inverse=False
    )

    submesh_vertex_imap = submesh.topology.index_map(0)
    num_verts = submesh_vertex_imap.size_local + submesh_vertex_imap.num_ghosts
    submesh_to_mesh_vertex = vertex_map.sub_topology_to_topology(
        np.arange(num_verts, dtype=np.int32), inverse=False
    )
    # Some processes might not own or ghost entities
    if len(submesh_to_mesh) > 0:
        mesh.topology.create_connectivity(entity_dim, 0)
        mesh_e_to_v = mesh.topology.connectivity(entity_dim, 0)
        submesh.topology.create_connectivity(entity_dim, 0)
        submesh_e_to_v = submesh.topology.connectivity(entity_dim, 0)
        for submesh_entity in range(len(submesh_to_mesh)):
            submesh_entity_vertices = submesh_e_to_v.links(submesh_entity)
            # The submesh is created such that entities is the map from the
            # submesh entity to the mesh entity
            mesh_entity = submesh_to_mesh[submesh_entity]
            mesh_entity_vertices = mesh_e_to_v.links(mesh_entity)
            for i in range(len(submesh_entity_vertices)):
                assert submesh_to_mesh_vertex[submesh_entity_vertices[i]] == mesh_entity_vertices[i]
    else:
        assert submesh.topology.index_map(entity_dim).size_local == 0


def submesh_geometry_test(mesh, submesh, entity_map, geom_map, entity_dim):
    submesh_geom_index_map = submesh.geometry.index_map()
    assert (
        submesh_geom_index_map.size_local + submesh_geom_index_map.num_ghosts
        == submesh.geometry.x.shape[0]
    )

    submesh_cell_imap = submesh.topology.index_map(entity_dim)
    num_ents = submesh_cell_imap.size_local + submesh_cell_imap.num_ghosts
    submesh_to_mesh = entity_map.sub_topology_to_topology(
        np.arange(num_ents, dtype=np.int32), inverse=False
    )
    # Some processes might not own or ghost entities
    if len(submesh_to_mesh) > 0:
        assert mesh.geometry.dim == submesh.geometry.dim

        mesh.topology.create_cell_permutations()
        e_to_g = entities_to_geometry(mesh, entity_dim, np.array(submesh_to_mesh), True)
        for submesh_entity in range(len(submesh_to_mesh)):
            submesh_x_dofs = submesh.geometry.dofmaps[0][submesh_entity]
            # e_to_g[i] gets the mesh x_dofs of entities[i], which should
            # correspond to the x_dofs of cell i in the submesh
            mesh_x_dofs = e_to_g[submesh_entity]
            for i in range(len(submesh_x_dofs)):
                assert mesh_x_dofs[i] == geom_map[submesh_x_dofs[i]]
                assert np.allclose(
                    mesh.geometry.x[mesh_x_dofs[i]], submesh.geometry.x[submesh_x_dofs[i]]
                )


@pytest.mark.parametrize("cell_type", [_mesh.CellType.triangle, _mesh.CellType.quadrilateral])
def test_empty_entities_to_geometry(cell_type) -> None:
    """Test entities_to_geometry with empty entity list."""
    mesh = _mesh.create_unit_square(MPI.COMM_WORLD, 10, 12, cell_type=cell_type)

    mesh.topology.create_connectivity(0, mesh.topology.dim)
    mesh.topology.create_cell_permutations()
    e_to_g = entities_to_geometry(mesh, 0, np.array([], dtype=np.int32), True)
    assert e_to_g.shape == (0, 1)
    e_to_g = entities_to_geometry(mesh, mesh.topology.dim, np.array([], dtype=np.int32), True)
    assert e_to_g.shape == (0, cell_num_vertices(cell_type))


@pytest.mark.parametrize("permute", [False, True])
@pytest.mark.parametrize("cell_type", [_mesh.CellType.tetrahedron, _mesh.CellType.hexahedron])
def test_threaded_entities_to_geometry(cell_type, permute) -> None:
    """Threaded entities_to_geometry matches the single-threaded result."""
    mesh = _mesh.create_unit_cube(MPI.COMM_WORLD, 3, 2, 4, cell_type=cell_type)
    tdim = mesh.topology.dim
    mesh.topology.create_cell_permutations()
    for dim in range(tdim + 1):
        mesh.topology.create_connectivity(dim, tdim)
        mesh.topology.create_connectivity(tdim, dim)
        imap = mesh.topology.index_map(dim)
        entities = np.arange(imap.size_local + imap.num_ghosts, dtype=np.int32)

        # Uneven chunks, and more threads than entities
        for e in (entities, entities[::-1].copy(), entities[:2]):
            ref = entities_to_geometry(mesh, dim, e, permute)
            for num_threads in (2, 3, 8):
                assert np.array_equal(ref, entities_to_geometry(mesh, dim, e, permute, num_threads))

    with pytest.raises(ValueError):
        entities_to_geometry(mesh, tdim, entities, permute, 0)


def mesh_1d(dtype):
    """Create 1D mesh with degenerate cell."""
    mesh1d = create_unit_interval(MPI.COMM_WORLD, 4, dtype=dtype)
    i1 = np.where((np.isclose(mesh1d.geometry.x, (0.75, 0.0, 0.0))).all(axis=1))[0][0]
    i2 = np.where((np.isclose(mesh1d.geometry.x, (1.0, 0.0, 0.0))).all(axis=1))[0][0]
    mesh1d.geometry.x[i2] = mesh1d.geometry.x[i1]
    return mesh1d


def mesh_2d(dtype):
    """Create 2D mesh with one equilateral triangle."""
    mesh2d = create_rectangle(
        MPI.COMM_WORLD,
        [np.array([0.0, 0.0]), np.array([1.0, 1.0])],
        [1, 1],
        CellType.triangle,
        dtype,
        GhostMode.none,
        graph.partitioner(),
        DiagonalType.left,
    )
    i1 = np.where((np.isclose(mesh2d.geometry.x, (1.0, 1.0, 0.0))).all(axis=1))[0][0]
    mesh2d.geometry.x[i1, :2] += 0.5 * (math.sqrt(3.0) - 1.0)
    return mesh2d


@pytest.fixture
def mesh3d(dtype=np.float64):
    """Create 3D mesh with regular tetrahedron and degenerate cells."""
    mesh3d = create_unit_cube(MPI.COMM_WORLD, 1, 1, 1, dtype=dtype)
    i1 = np.where((np.isclose(mesh3d.geometry.x, (0.0, 1.0, 0.0))).all(axis=1))[0][0]
    i2 = np.where((np.isclose(mesh3d.geometry.x, (1.0, 1.0, 1.0))).all(axis=1))[0][0]
    mesh3d.geometry.x[i1][0] = 1.0
    mesh3d.geometry.x[i2][1] = 0.0
    return mesh3d


def mesh_3d(dtype):
    """Create 3D mesh with regular tetrahedron and degenerate cells."""
    mesh3d = create_unit_cube(MPI.COMM_WORLD, 1, 1, 1, dtype=dtype)
    i1 = np.where((np.isclose(mesh3d.geometry.x, (0.0, 1.0, 0.0))).all(axis=1))[0][0]
    i2 = np.where((np.isclose(mesh3d.geometry.x, (1.0, 1.0, 1.0))).all(axis=1))[0][0]
    mesh3d.geometry.x[i1][0] = 1.0
    mesh3d.geometry.x[i2][1] = 0.0
    return mesh3d


@pytest.fixture
def c0(mesh3d):
    """Original tetrahedron from create_unit_cube(MPI.COMM_WORLD, 1, 1, 1)."""
    return mesh3d, mesh3d.topology.dim, 0


@pytest.fixture
def c1(mesh3d):
    # Degenerate cell
    return mesh3d, mesh3d.topology.dim, 1


@pytest.fixture
def c5(mesh3d):
    # Regular tetrahedron with edge sqrt(2)
    return mesh3d, mesh3d.topology.dim, 5


@pytest.fixture
def interval():
    return create_interval(MPI.COMM_WORLD, 18, [0.0, 1.0])


@pytest.fixture
def square():
    return create_unit_square(MPI.COMM_WORLD, 5, 5)


@pytest.fixture
def rectangle():
    return create_rectangle(
        MPI.COMM_WORLD,
        [np.array([0.0, 0.0]), np.array([2.0, 2.0])],
        [5, 5],
        CellType.triangle,
        np.float64,
        GhostMode.none,
    )


@pytest.fixture
def cube():
    return create_unit_cube(MPI.COMM_WORLD, 3, 3, 3)


@pytest.fixture
def box():
    return create_box(
        MPI.COMM_WORLD,
        [np.array([0, 0, 0]), np.array([2, 2, 2])],
        [2, 2, 5],
        CellType.tetrahedron,
        np.float64,
        GhostMode.none,
    )


@pytest.fixture
def mesh():
    return create_unit_square(MPI.COMM_WORLD, 3, 3)


def new_comm(comm):
    new_group = comm.group.Incl([0])
    new_comm = comm.Create_group(new_group)
    return new_comm


def test_UFLCell(interval, square, rectangle, cube, box) -> None:
    import ufl

    assert ufl.interval == interval.ufl_cell()
    assert ufl.triangle == square.ufl_cell()
    assert ufl.triangle == rectangle.ufl_cell()
    assert ufl.tetrahedron == cube.ufl_cell()
    assert ufl.tetrahedron == box.ufl_cell()


def test_UFLDomain(interval, square, rectangle, cube, box) -> None:
    def _check_ufl_domain(mesh):
        domain = mesh.ufl_domain()
        assert mesh.geometry.dim == domain.geometric_dimension
        assert mesh.topology.dim == domain.topological_dimension
        assert mesh.ufl_cell() == domain.ufl_cell()

    _check_ufl_domain(interval)
    _check_ufl_domain(square)
    _check_ufl_domain(rectangle)
    _check_ufl_domain(cube)
    _check_ufl_domain(box)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("comm", [MPI.COMM_SELF, MPI.COMM_WORLD])
def test_create_unit_square(comm, dtype) -> None:
    """Create mesh of unit square."""
    mesh = create_unit_square(comm, 5, 7, dtype=dtype)
    assert mesh.topology.index_map(0).size_global == 48
    assert mesh.topology.index_map(2).size_global == 70
    assert mesh.geometry.dim == 2
    assert mesh.comm.allreduce(mesh.topology.index_map(0).size_local, MPI.SUM) == 48
    assert mesh.geometry.x.dtype == dtype


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("comm", [MPI.COMM_SELF, MPI.COMM_WORLD])
def test_create_unit_cube(comm, dtype) -> None:
    """Create mesh of unit cube."""
    mesh = create_unit_cube(comm, 5, 7, 9, dtype=dtype)
    assert mesh.topology.index_map(0).size_global == 480
    assert mesh.topology.index_map(3).size_global == 1890
    assert mesh.geometry.dim == 3
    assert mesh.comm.allreduce(mesh.topology.index_map(0).size_local, MPI.SUM) == 480
    assert mesh.geometry.x.dtype == dtype


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("comm", [MPI.COMM_SELF, MPI.COMM_WORLD])
def test_create_unit_square_quads(comm, dtype) -> None:
    mesh = create_unit_square(comm, 5, 7, CellType.quadrilateral, dtype=dtype)
    assert mesh.topology.index_map(0).size_global == 48
    assert mesh.topology.index_map(2).size_global == 35
    assert mesh.geometry.dim == 2
    assert mesh.comm.allreduce(mesh.topology.index_map(0).size_local, MPI.SUM) == 48
    assert mesh.geometry.x.dtype == dtype


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("comm", [MPI.COMM_SELF, MPI.COMM_WORLD])
def test_create_unit_square_hex(comm, dtype) -> None:
    mesh = create_unit_cube(comm, 5, 7, 9, CellType.hexahedron, dtype=dtype)
    assert mesh.topology.index_map(0).size_global == 480
    assert mesh.topology.index_map(3).size_global == 315
    assert mesh.geometry.dim == 3
    assert mesh.comm.allreduce(mesh.topology.index_map(0).size_local, MPI.SUM) == 480
    assert mesh.geometry.x.dtype == dtype


def test_create_box_prism() -> None:
    mesh = create_box(
        MPI.COMM_WORLD,
        [[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]],
        [2, 3, 4],
        CellType.prism,
        np.float64,
        GhostMode.none,
    )
    assert mesh.topology.index_map(0).size_global == 60
    assert mesh.topology.index_map(3).size_global == 48


@pytest.mark.parametrize("gdim", [1, 2, 3])
def test_create_interval_gdim(gdim) -> None:
    """Interval mesh embedded in gdim-dimensional space has correct tdim and gdim."""
    mesh = create_interval(MPI.COMM_WORLD, 6, [0.0, 1.0], gdim=gdim)
    assert mesh.topology.dim == 1
    assert mesh.geometry.dim == gdim
    domain = mesh.ufl_domain()
    assert domain is not None
    assert domain.ufl_coordinate_element().reference_value_shape == (gdim,)


@pytest.mark.parametrize("cell_type", [CellType.triangle, CellType.quadrilateral])
@pytest.mark.parametrize("gdim", [2, 3])
def test_create_rectangle_gdim(gdim, cell_type) -> None:
    """Rectangle mesh embedded in gdim-dimensional space has correct tdim and gdim."""
    mesh = create_rectangle(MPI.COMM_WORLD, [[0.0, 0.0], [1.0, 1.0]], [4, 4], cell_type, gdim=gdim)
    assert mesh.topology.dim == 2
    assert mesh.geometry.dim == gdim
    domain = mesh.ufl_domain()
    assert domain is not None
    assert domain.ufl_coordinate_element().reference_value_shape == (gdim,)


@pytest.mark.skip_in_parallel
def test_get_coordinates() -> None:
    """Get coordinates of vertices."""
    mesh = create_unit_square(MPI.COMM_WORLD, 5, 5)
    assert len(mesh.geometry.x) == 36


@pytest.mark.skip_in_parallel
def test_cell_h(c0, c1, c5) -> None:
    for c in [c0, c1, c5]:
        c[0].topology.create_connectivity(c[1], c[1])
        assert c[0].h(c[1], np.array([c[2]]))


@pytest.mark.parametrize("num_threads", [1, 2])
def test_cell_h_prism(num_threads) -> None:
    N = 3
    mesh = create_unit_cube(MPI.COMM_WORLD, N, N, N, cell_type=CellType.prism)
    tdim = mesh.topology.dim
    mesh.topology.create_connectivity(tdim, tdim)
    num_cells = mesh.topology.index_map(tdim).size_local
    cells = np.arange(num_cells, dtype=np.int32)
    h = mesh.h(tdim, cells, num_threads)
    assert np.allclose(h, np.sqrt(3 / (N**2)))


@pytest.mark.parametrize("num_threads", [1, 2])
@pytest.mark.parametrize("ct", [CellType.hexahedron, CellType.tetrahedron])
def test_facet_h(ct, num_threads) -> None:
    N = 3
    mesh = create_unit_cube(MPI.COMM_WORLD, N, N, N, ct)
    left_facets = locate_entities_boundary(
        mesh, mesh.topology.dim - 1, lambda x: np.isclose(x[0], 0)
    )
    h = mesh.h(mesh.topology.dim - 1, left_facets, num_threads)
    assert np.allclose(h, np.sqrt(2 / (N**2)))


@pytest.mark.parametrize("ct", [CellType.triangle, CellType.quadrilateral])
def test_threaded_entity_geometry(ct) -> None:
    """Threaded h, midpoints and normals match the single-threaded result."""
    mesh = create_unit_square(MPI.COMM_WORLD, 7, 5, ct)
    tdim = mesh.topology.dim
    mesh.topology.create_connectivity(tdim, tdim)
    cells = np.arange(mesh.topology.index_map(tdim).size_local, dtype=np.int32)

    def compute(entities, num_threads):
        return (
            mesh.h(tdim, entities, num_threads),
            _mesh.compute_midpoints(mesh, tdim, entities, num_threads),
            _mesh.cell_normals(mesh, tdim, entities, num_threads),
        )

    # Uneven chunks, and more threads than entities
    for entities in (cells, cells[:2]):
        ref = compute(entities, 1)
        for num_threads in (2, 3, 8):
            for a, b in zip(ref, compute(entities, num_threads), strict=True):
                assert np.array_equal(a, b)

    with pytest.raises(ValueError):
        mesh.h(tdim, cells, 0)
    with pytest.raises(ValueError):
        _mesh.compute_midpoints(mesh, tdim, cells, 0)
    with pytest.raises(ValueError):
        _mesh.cell_normals(mesh, tdim, cells, 0)


@pytest.fixture(params=["dir1_fixture", "dir2_fixture"])
def dirname(request):
    return request.getfixturevalue(request.param)


@pytest.mark.skip_in_parallel
@pytest.mark.parametrize("num_threads", [1, 2])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize(
    "_mesh,hmin,hmax",
    [
        #  (mesh_1d, 0.0, 0.25),
        (mesh_2d, math.sqrt(2.0), math.sqrt(2.0)),
        (mesh_3d, math.sqrt(2.0), math.sqrt(2.0)),
    ],
)
def test_hmin_hmax(_mesh, dtype, hmin, hmax, num_threads) -> None:
    mesh = _mesh(dtype)
    tdim = mesh.topology.dim
    mesh.topology.create_connectivity(tdim, tdim)
    num_cells = mesh.topology.index_map(tdim).size_local
    h = mesh.h(tdim, np.arange(num_cells), num_threads)
    assert h.min() == pytest.approx(hmin)
    assert h.max() == pytest.approx(hmax)


# - Facilities to run tests on combination of meshes


mesh_factories = [
    (create_unit_interval, (MPI.COMM_WORLD, 18)),
    (create_unit_square, (MPI.COMM_WORLD, 4, 4)),
    (create_unit_cube, (MPI.COMM_WORLD, 2, 2, 2)),
    (create_unit_square, (MPI.COMM_WORLD, 4, 4, CellType.quadrilateral)),
    (create_unit_cube, (MPI.COMM_WORLD, 2, 2, 2, CellType.hexahedron)),
    # FIXME: Add mechanism for testing meshes coming from IO
]


@pytest.mark.parametrize("ghost_mode", [GhostMode.none, GhostMode.shared_facet])
@pytest.mark.parametrize("mesh_factory", mesh_factories)
def xtest_mesh_topology_against_basix(mesh_factory, ghost_mode):
    """Test that mesh cells have topology matching to Basix reference
    cell they were created from.
    """
    func, args = mesh_factory
    mesh = func(*args)
    if not is_simplex(mesh.topology.cell_type):
        return

    # Create basix cell
    cell_name = mesh.topology.cell_type.name
    basix_celltype = getattr(basix.CellType, cell_name)

    map = mesh.topology.index_map(mesh.topology.dim)
    num_cells = map.size_local + map.num_ghosts
    for i in range(num_cells):
        # Get indices of cell vertices
        vertex_global_indices = mesh.topology.connectivity(mesh.topology.dim, 0).links(i)

        # Loop over all dimensions of reference cell topology
        for d, d_topology in enumerate(basix.topology(basix_celltype)):
            # Get entities of dimension d on the cell
            entities = mesh.topology.connectivity(mesh.topology.dim, d).links(i)
            if len(entities) == 0:  # Fixup for highest dimension
                entities = (i,)

            # Loop over all entities of fixed dimension d
            for entity_index, entity_topology in enumerate(d_topology):
                # Check that entity vertices map to cell vertices in
                # correct order
                vertices = mesh.topology.connectivity(d, 0).links(entities[entity_index])
                vertices_dolfin = np.sort(vertices)
                vertices2 = np.sort(vertex_global_indices[np.array(entity_topology)])
                assert all(vertices2 == vertices_dolfin)


def xtest_mesh_topology_lifetime():
    """Check that lifetime of Mesh.topology is bound to underlying mesh object."""
    mesh = create_unit_square(MPI.COMM_WORLD, 4, 4)
    rc = sys.getrefcount(mesh)
    topology = mesh.topology
    assert sys.getrefcount(mesh) == rc + 1
    del topology
    assert sys.getrefcount(mesh) == rc


@pytest.mark.skip_in_parallel
def test_small_mesh() -> None:
    mesh3d = create_unit_cube(MPI.COMM_WORLD, 1, 1, 1)
    gdim = mesh3d.geometry.dim
    assert mesh3d.topology.index_map(gdim).size_global == 6

    mesh2d = create_unit_square(MPI.COMM_WORLD, 1, 1)
    gdim = mesh2d.geometry.dim
    assert mesh2d.topology.index_map(gdim).size_global == 2

    # mesh1d = create_unit_interval(MPI.COMM_WORLD, 2)
    # gdim = mesh1d.geometry.dim
    # assert mesh1d.topology.index_map(gdim).size_global == 2


def test_unit_hex_mesh_assemble() -> None:
    mesh = create_unit_cube(MPI.COMM_WORLD, 6, 7, 5, CellType.hexahedron)
    vol = assemble_scalar(form(1 * ufl.dx(mesh)))
    vol = mesh.comm.allreduce(vol, MPI.SUM)
    assert vol == pytest.approx(1, rel=1e-5, abs=1.0e-4)


def boundary_0(x):
    lr = np.isclose(x[0], 0.0) | np.isclose(x[0], 1.0)
    tb = np.isclose(x[1], 0.0) | np.isclose(x[1], 1.0)
    return lr | tb


def boundary_1(x):
    return np.isclose(x[0], 1.0) | np.isclose(x[1], 1.0)


def boundary_2(x):
    return np.isclose(x[1], 1) & (x[0] >= 0.5)


# TODO Test that submesh of full mesh is a copy of the mesh
@pytest.mark.parametrize("d", [1, 2, 3])
@pytest.mark.parametrize("n", [3, 6])
@pytest.mark.parametrize("codim", [0, 1, 2])
@pytest.mark.parametrize("marker", [lambda x: x[0] >= 0.5, lambda x: x[0] >= -1])
@pytest.mark.parametrize("ghost_mode", [GhostMode.none, GhostMode.shared_facet])
@pytest.mark.parametrize("simplex", [True, False])
def test_submesh_full(d, n, codim, marker, ghost_mode, simplex) -> None:
    if d == 1:
        mesh = create_unit_interval(MPI.COMM_WORLD, n, ghost_mode=ghost_mode)
    elif d == 2:
        ct = CellType.triangle if simplex else CellType.quadrilateral
        mesh = create_unit_square(MPI.COMM_WORLD, n, n, ghost_mode=ghost_mode, cell_type=ct)
    else:
        ct = CellType.tetrahedron if simplex else CellType.hexahedron
        mesh = create_unit_cube(MPI.COMM_WORLD, n, n, n, ghost_mode=ghost_mode, cell_type=ct)

    edim = max(mesh.topology.dim - codim, 0)
    entities = locate_entities(mesh, edim, marker)
    submesh, entity_map, vertex_map, geom_map = create_submesh(mesh, edim, entities)
    assert submesh.topology.dim == edim
    submesh_topology_test(mesh, submesh, entity_map, vertex_map, edim)
    submesh_geometry_test(mesh, submesh, entity_map, geom_map, edim)


@pytest.mark.parametrize("d", [1, 2, 3])
@pytest.mark.parametrize("n", [3, 6])
@pytest.mark.parametrize("boundary", [boundary_0, boundary_1, boundary_2])
@pytest.mark.parametrize("ghost_mode", [GhostMode.none, GhostMode.shared_facet])
def test_submesh_boundary(d, n, boundary, ghost_mode) -> None:
    if d == 1:
        mesh = create_unit_interval(MPI.COMM_WORLD, n, ghost_mode=ghost_mode)
    elif d == 2:
        mesh = create_unit_square(MPI.COMM_WORLD, n, n, ghost_mode=ghost_mode)
    else:
        mesh = create_unit_cube(MPI.COMM_WORLD, n, n, n, ghost_mode=ghost_mode)
    edim = mesh.topology.dim - 1
    entities = locate_entities_boundary(mesh, edim, boundary)
    submesh, entity_map, vertex_map, geom_map = create_submesh(mesh, edim, entities)
    submesh_topology_test(mesh, submesh, entity_map, vertex_map, edim)
    submesh_geometry_test(mesh, submesh, entity_map, geom_map, edim)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_empty_rank_mesh(dtype) -> None:
    """Construction of mesh where some ranks are empty."""
    comm = MPI.COMM_WORLD
    cell_type = CellType.triangle
    tdim = 2
    domain = ufl.Mesh(element("Lagrange", cell_type.name, 1, shape=(2,), dtype=dtype))

    def partitioner(comm, nparts, dual_graph, cell_weights, edge_weights, ghosting):
        """Leave cells on the current rank,."""
        dest = np.full(len(cells), comm.rank, dtype=np.int32)
        return graph.adjacencylist(dest)

    if comm.rank == 0:
        cells = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
        x = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=dtype)
    else:
        cells = np.empty((0, 3), dtype=np.int64)
        x = np.empty((0, 2), dtype=dtype)

    mesh = _mesh.create_mesh(comm, cells, domain, x, partitioner)
    assert mesh.geometry.x.dtype == dtype
    topology = mesh.topology

    # Check number of vertices
    vmap = topology.index_map(0)
    assert vmap.size_local == x.shape[0]
    assert vmap.num_ghosts == 0

    # Check number of cells
    cmap = topology.index_map(tdim)
    assert cmap.size_local == cells.shape[0]
    assert cmap.num_ghosts == 0

    # Check number of edges
    topology.create_entities(1)
    emap = topology.index_map(1)

    e_to_v = topology.connectivity(1, 0)

    assert emap.num_ghosts == 0
    if comm.rank == 0:
        assert emap.size_local == 5
        assert e_to_v.num_nodes == 5
        assert len(e_to_v.array) == 10
    else:
        assert emap.size_local == 0
        assert len(e_to_v.array) == 0
        assert e_to_v.num_nodes == 0

    # Test creating and getting permutations doesn't throw an error
    mesh.topology.create_cell_permutations()
    mesh.topology.get_cell_permutation_info()

    tdim = mesh.topology.dim
    for dim in range(tdim):
        mesh.topology.create_entity_permutations(dim)
        perms = mesh.topology.get_entity_permutations(dim)
        num_cells = (
            mesh.topology.index_map(tdim).size_local + mesh.topology.index_map(tdim).num_ghosts
        )
        num_entities = cell_num_entities(cell_type, dim)
        # Vertices have no orientation, so their permutations are empty
        expected = 0 if dim == 0 else num_cells * num_entities
        assert perms.shape == (expected,)

    # A dimension must be computed before it can be read
    with pytest.raises(RuntimeError):
        create_unit_square(MPI.COMM_WORLD, 2, 2).topology.get_entity_permutations(1)

    # A cell is not a sub-entity of itself
    with pytest.raises(ValueError):
        mesh.topology.create_entity_permutations(tdim)


def test_original_index() -> None:
    nx = 7
    mesh = create_unit_cube(MPI.COMM_WORLD, nx, nx, nx, ghost_mode=GhostMode.none)
    s = sum(mesh.topology.original_cell_index)
    s = MPI.COMM_WORLD.allreduce(s, MPI.SUM)
    assert s == (nx**3 * 6 * (nx**3 * 6 - 1) // 2)


@pytest.mark.skip_in_parallel
def test_create_mesh_cell_reordering() -> None:
    """Test a Python callback for cell reordering."""
    cells = np.array([[0, 1, 2], [1, 3, 2]], dtype=np.int64)
    x = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    domain = ufl.Mesh(element("Lagrange", "triangle", 1, shape=(2,)))
    graph_sizes = []

    def reorder(dual_graph):
        graph_sizes.append(dual_graph.num_nodes)
        return np.arange(dual_graph.num_nodes - 1, -1, -1, dtype=np.int32)

    msh = _mesh.create_mesh(MPI.COMM_SELF, cells, domain, x, reorder_fn=reorder)
    assert graph_sizes == [2]
    assert np.array_equal(msh.topology.original_cell_index, [1, 0])


@pytest.mark.skip_in_parallel
def test_create_mesh_cell_reordering_exception() -> None:
    """Test that an exception from a cell reordering callback keeps its type."""
    cells = np.array([[0, 1, 2], [1, 3, 2]], dtype=np.int64)
    x = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    domain = ufl.Mesh(element("Lagrange", "triangle", 1, shape=(2,)))

    def reorder(dual_graph):
        raise ValueError("reordering callback failed")

    with pytest.raises(ValueError, match="reordering callback failed"):
        _mesh.create_mesh(MPI.COMM_SELF, cells, domain, x, reorder_fn=reorder)


def test_create_mesh_blocked_element() -> None:
    """Check that a blocked coordinate element can be passed directly."""
    comm = MPI.COMM_WORLD
    if comm.rank == 0:
        cells = np.array([[0, 1, 2], [1, 3, 2]], dtype=np.int64)
        x = np.array([[0, 0], [1, 0], [0, 1], [1, 1]], dtype=default_real_type)
    else:
        cells = np.empty((0, 3), dtype=np.int64)
        x = np.empty((0, 2), dtype=default_real_type)
    e = element("Lagrange", "triangle", 1, shape=(2,), dtype=default_real_type)
    msh = _mesh.create_mesh(comm, cells, e, x)
    domain = msh.ufl_domain()
    assert domain is not None
    assert domain.ufl_coordinate_element() == e
    cell_map = msh.topology.index_map(2)
    assert cell_map is not None
    assert cell_map.size_global == 2


@pytest.mark.skip_in_parallel
def test_create_mesh_unreferenced_nodes() -> None:
    """Nodes that no cell references are dropped from the geometry."""
    cells = np.array([[0, 1, 2], [1, 4, 2]], dtype=np.int64)
    # Nodes 3 and 5 are not referenced by any cell
    x = np.array(
        [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.5, 0.5], [1.0, 1.0], [9.0, 9.0]],
        dtype=default_real_type,
    )
    domain = ufl.Mesh(element("Lagrange", "triangle", 1, shape=(2,), dtype=default_real_type))
    msh = _mesh.create_mesh(MPI.COMM_SELF, cells, domain, x)

    # The geometry holds the referenced nodes only, renumbered
    # contiguously, and records the input index of each of them
    assert msh.geometry.x.shape[0] == 4
    assert msh.geometry.index_map().size_global == 4
    igi = np.asarray(msh.geometry.input_global_indices)
    assert sorted(igi) == [0, 1, 2, 4]
    np.testing.assert_allclose(msh.geometry.x[:, :2], x[igi])


@pytest.mark.skip_in_parallel
@pytest.mark.skipif(
    not dolfinx.common.has_debug_wrappers, reason="Out-of-range node index check is debug-only"
)
def test_create_mesh_node_index_out_of_range() -> None:
    """A cell node index beyond the end of the node array is rejected."""
    cells = np.array([[0, 1, 7]], dtype=np.int64)
    x = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=default_real_type)
    domain = ufl.Mesh(element("Lagrange", "triangle", 1, shape=(2,), dtype=default_real_type))
    with pytest.raises(IndexError, match="outside the global row range"):
        _mesh.create_mesh(MPI.COMM_SELF, cells, domain, x)


@pytest.mark.skip_in_parallel
def test_topology_connectivity_dimension_types():
    """Dimensions may be any integer type, but the forms cannot be mixed."""
    msh = create_unit_square(MPI.COMM_WORLD, 3, 3)
    msh.topology.create_connectivity(2, 0)
    c = msh.topology.connectivity(2, 0)
    for d0, d1 in [(np.int32(2), 0), (2, np.int64(0)), (np.int32(2), np.int64(0))]:
        assert np.array_equal(msh.topology.connectivity(d0, d1).array, c.array)
    with pytest.raises(TypeError):
        msh.topology.connectivity((2, 0), 0)
    with pytest.raises(TypeError):
        msh.topology.connectivity(2, (0, 0))


def test_wrappers_compare_equal() -> None:
    """Wrappers built around the same C++ object compare equal."""
    msh = create_unit_square(MPI.COMM_WORLD, 3, 3)
    msh.topology.create_connectivity(2, 0)

    # Each access rebuilds the wrapper, so these are independent objects
    # around the same underlying C++ object.
    c0, c1 = msh.topology.connectivity(2, 0), msh.topology.connectivity(2, 0)
    assert c0 == c1
    geom0, geom1 = msh.geometry, msh.geometry
    assert geom0 == geom1

    # A MeshTags wraps the mesh topology in a separate Topology object
    tdim = msh.topology.dim
    entities = np.arange(msh.topology.index_map(tdim).size_local, dtype=np.int32)
    mt = _mesh.meshtags(msh, tdim, entities, np.ones_like(entities))
    assert mt.topology == msh.topology

    V = functionspace(msh, ("Lagrange", 1))
    dof_layout0, dof_layout1 = V.dofmap.dof_layout, V.dofmap.dof_layout
    assert dof_layout0 == dof_layout1


def test_create_mesh_default_cell_reordering() -> None:
    """Test default reverse Cuthill-McKee cell reordering."""
    cells = np.array([[0, 1, 2], [1, 3, 2]], dtype=np.int64)
    x = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    domain = ufl.Mesh(element("Lagrange", "triangle", 1, shape=(2,)))

    msh_default = _mesh.create_mesh(MPI.COMM_SELF, cells, domain, x)
    msh_rcm = _mesh.create_mesh(MPI.COMM_SELF, cells, domain, x, reorder_fn=graph.reorder_rcm)

    assert np.array_equal(
        msh_default.topology.original_cell_index, msh_rcm.topology.original_cell_index
    )


@pytest.mark.skip_in_parallel
@pytest.mark.parametrize("num_threads", [1, 3])
@pytest.mark.parametrize("degree", [1, 2])
def test_create_mesh_unordered_cells(degree, num_threads) -> None:
    """Test mesh creation from cells in random order.

    The mesh is large enough for the cells to be sorted before the
    default reordering.
    """
    e = element("Lagrange", "triangle", degree, shape=(2,), dtype=default_real_type)
    msh0 = create_unit_square(MPI.COMM_SELF, 128, 128, dtype=default_real_type)
    msh0 = interpolate_geometry(
        msh0, coordinate_element(CellType.triangle, degree, dtype=default_real_type)
    )
    x = msh0.geometry.x[:, :2]
    cells = np.random.default_rng(0).permutation(msh0.geometry.dofmaps[0]).astype(np.int64)

    def check(msh):
        original_cells = msh.topology.original_cell_index
        assert np.array_equal(np.sort(original_cells), np.arange(len(cells)))
        nodes = msh.geometry.input_global_indices
        assert np.array_equal(nodes[msh.geometry.dofmaps[0]], cells[original_cells])
        assert np.array_equal(msh.geometry.x[:, :2], x[nodes])

    msh = _mesh.create_mesh(MPI.COMM_SELF, cells, e, x, num_threads=num_threads)
    check(msh)

    # A user-provided function is given the cells in the input order
    msh = _mesh.create_mesh(
        MPI.COMM_SELF,
        cells,
        e,
        x,
        num_threads=num_threads,
        reorder_fn=lambda g: np.arange(g.num_nodes, dtype=np.int32),
    )
    check(msh)
    assert np.array_equal(msh.topology.original_cell_index, np.arange(len(cells)))


@pytest.mark.parametrize("ghost_mode", [GhostMode.none, GhostMode.shared_facet])
@pytest.mark.parametrize("on_root", [True, False])
@pytest.mark.parametrize("degree", [1, 2])
def test_create_mesh_unordered_cells_parallel(degree, on_root, ghost_mode) -> None:
    """Test distribution of a mesh with cells in random order.

    The mesh is large enough for cells to be moved before partitioning.
    """
    comm = MPI.COMM_WORLD
    e = element("Lagrange", "triangle", degree, shape=(2,), dtype=default_real_type)
    msh0 = create_unit_square(MPI.COMM_SELF, 128, 128, dtype=default_real_type)
    msh0 = interpolate_geometry(
        msh0, coordinate_element(CellType.triangle, degree, dtype=default_real_type)
    )
    x = msh0.geometry.x[:, :2]
    cells = np.random.default_rng(0).permutation(msh0.geometry.dofmaps[0]).astype(np.int64)

    def local(v):
        if on_root:
            return v if comm.rank == 0 else v[:0]
        return np.array_split(v, comm.size)[comm.rank]

    def check(msh):
        # Cells (including ghosts) match the input
        original_cells = msh.topology.original_cell_index
        nodes = msh.geometry.input_global_indices
        assert np.array_equal(nodes[msh.geometry.dofmaps[0]], cells[original_cells])
        assert np.array_equal(msh.geometry.x[:, :2], x[nodes])

        # Each cell is owned by one rank
        num_owned = msh.topology.index_map(2).size_local
        owned = np.concatenate(comm.allgather(original_cells[:num_owned]))
        assert np.array_equal(np.sort(owned), np.arange(len(cells)))

    check(_mesh.create_mesh(comm, local(cells), e, local(x), ghost_mode=ghost_mode))

    # A user-provided partitioner is given the cells in the input order
    default = graph.partitioner()
    num_nodes = []

    def partitioner(comm, nparts, g, node_weights, edge_weights, ghosting):
        num_nodes.append(g.num_nodes)
        return default(comm, nparts, g, node_weights, edge_weights, ghosting)

    check(
        _mesh.create_mesh(
            comm, local(cells), e, local(x), partitioner=partitioner, ghost_mode=ghost_mode
        )
    )
    assert num_nodes == [len(local(cells))]


@pytest.mark.skip_in_parallel
def test_dual_graph_unordered_cells() -> None:
    """Test that the dual graph is numbered by the input cell order."""
    msh = create_unit_square(MPI.COMM_SELF, 128, 128)
    cells = np.array(msh.geometry.dofmaps[0], dtype=np.int64)
    p = np.random.default_rng(0).permutation(len(cells))

    def build(c):
        return _mesh.build_dual_graph(MPI.COMM_SELF, CellType.triangle, graph.adjacencylist(c))

    g0, g1 = build(cells), build(cells[p])
    assert g0.num_nodes == g1.num_nodes
    for i, c in enumerate(p):
        assert set(p[g1.links(i)]) == set(g0.links(c))


@pytest.mark.skip_in_parallel
def test_create_mesh_sfc_reordering() -> None:
    """Test a built-in space-filling-curve cell reordering."""
    cells = np.array([[1, 3, 2], [0, 1, 2]], dtype=np.int64)
    x = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    domain = ufl.Mesh(element("Lagrange", "triangle", 1, shape=(2,)))

    for reorder_sfc in (graph.reorder_morton, graph.reorder_hilbert):
        msh = _mesh.create_mesh(MPI.COMM_SELF, cells, domain, x, reorder_fn=reorder_sfc)
        assert np.array_equal(msh.topology.original_cell_index, [1, 0])


def compute_num_boundary_facets(mesh):
    """Compute the total number of boundary facets in the mesh."""
    # Create facets and facet cell connectivity
    tdim = mesh.topology.dim
    mesh.topology.create_entities(tdim - 1)
    mesh.topology.create_connectivity(tdim - 1, tdim)

    # Compute number of owned facets on the boundary
    num_owned_boundary_facets = len(exterior_facet_indices(mesh.topology))

    # Sum the number of boundary facets owned by each process to get the
    # total number in the mesh
    num_boundary_facets = mesh.comm.allreduce(num_owned_boundary_facets, op=MPI.SUM)

    return num_boundary_facets


@pytest.mark.parametrize("n", [2, 5])
@pytest.mark.parametrize("d", [2, 3])
@pytest.mark.parametrize("ghost_mode", [GhostMode.none, GhostMode.shared_facet])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_boundary_facets(n, d, ghost_mode, dtype) -> None:
    """Test that the correct number of boundary facets are computed."""
    if d == 2:
        mesh = create_unit_square(MPI.COMM_WORLD, n, n, ghost_mode=ghost_mode, dtype=dtype)
        exd_num_boundary_facets = 4 * n
    else:
        mesh = create_unit_cube(MPI.COMM_WORLD, n, n, n, ghost_mode=ghost_mode, dtype=dtype)
        exd_num_boundary_facets = 6 * n**2 * 2

    assert compute_num_boundary_facets(mesh) == exd_num_boundary_facets


@pytest.mark.parametrize("n", [3, 5])
@pytest.mark.parametrize("d", [2, 3])
@pytest.mark.parametrize("ghost_mode", [GhostMode.none, GhostMode.shared_facet])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_submesh_codim_0_boundary_facets(n, d, ghost_mode, dtype):
    """Test that the correct number of boundary facets are computed
    for a submesh of codim 0.
    """
    if d == 2:
        mesh_1 = create_rectangle(
            MPI.COMM_WORLD, ((0.0, 0.0), (2.0, 1.0)), (2 * n, n), ghost_mode=ghost_mode, dtype=dtype
        )
        expected_num_boundary_facets = 4 * n
    else:
        mesh_1 = create_box(
            MPI.COMM_WORLD,
            ((0.0, 0.0, 0.0), (2.0, 1.0, 1.0)),
            (2 * n, n, n),
            ghost_mode=ghost_mode,
            dtype=dtype,
        )
        expected_num_boundary_facets = 6 * n**2 * 2

    # Create submesh of half of the rectangle / box mesh to get unit
    # square / cube mesh
    edim = mesh_1.topology.dim
    entities = locate_entities(mesh_1, edim, lambda x: x[0] <= 1.0)
    submesh = create_submesh(mesh_1, edim, entities)[0]
    assert compute_num_boundary_facets(submesh) == expected_num_boundary_facets


@pytest.mark.parametrize("n", [2, 5])
@pytest.mark.parametrize("ghost_mode", [GhostMode.none, GhostMode.shared_facet])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_submesh_codim_1_boundary_facets(n, ghost_mode, dtype) -> None:
    """Test that the correct number of boundary facets are computed
    for a submesh of codim 1.
    """
    mesh = create_unit_cube(MPI.COMM_WORLD, n, n, n, ghost_mode=ghost_mode, dtype=dtype)
    edim = mesh.topology.dim - 1
    entities = locate_entities_boundary(mesh, edim, lambda x: np.isclose(x[2], 0.0))
    submesh = create_submesh(mesh, edim, entities)[0]
    expected_num_boundary_facets = 4 * n
    assert compute_num_boundary_facets(submesh) == expected_num_boundary_facets


@pytest.mark.parametrize("cell_type", ["quadrilateral", "hexahedron"])
def test_coordinate_element_rejects_integral_moments(cell_type):
    """Geometry coefficients are node coordinates, so integral moment DOFs are rejected."""
    e = element(basix.ElementFamily.serendipity, cell_type, 2)
    with pytest.raises(ValueError, match="point evaluations"):
        coordinate_element(e.basix_element)
    with pytest.raises(ValueError, match="point evaluations"):
        coordinate_element(
            _mesh.to_type(cell_type), 2, basix.LagrangeVariant.legendre, discontinuous=True
        )


@pytest.mark.skip_in_parallel
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_mesh_create_cmap(dtype):
    shape = "triangle"
    degree = 1

    x = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 1.0]], dtype=dtype)
    cells = [[0, 1, 2]]

    # ufl.Mesh case
    domain = ufl.Mesh(element("Lagrange", shape, degree, shape=(2,), dtype=dtype))
    msh = _mesh.create_mesh(MPI.COMM_WORLD, cells, domain, x)
    assert msh.geometry.cmaps[0].dim == 3
    assert msh.ufl_domain().ufl_coordinate_element().reference_value_shape == (2,)

    # basix.ufl.element
    domain = element("Lagrange", shape, degree, shape=(2,), dtype=dtype)
    msh = _mesh.create_mesh(MPI.COMM_WORLD, cells, domain, x)
    assert msh.geometry.cmaps[0].dim == 3
    assert msh.ufl_domain().ufl_coordinate_element().reference_value_shape == (2,)

    # basix.finite_element
    domain = basix.create_element(basix.ElementFamily.P, basix.CellType[shape], degree, dtype=dtype)
    msh = _mesh.create_mesh(MPI.COMM_WORLD, cells, domain, x)
    assert msh.geometry.cmaps[0].dim == 3
    assert msh.ufl_domain().ufl_coordinate_element().reference_value_shape == (2,)

    # cpp.fem.CoordinateElement
    e = basix.create_element(basix.ElementFamily.P, basix.CellType[shape], degree, dtype=dtype)
    domain = coordinate_element(e)
    msh = _mesh.create_mesh(MPI.COMM_WORLD, cells, domain, x)
    assert msh.geometry.cmaps[0].dim == 3
    assert msh.ufl_domain() is None


avail_partitioners: list[typing.Callable[..., dolfinx.mesh.PartitioningFunc]] = []
if dolfinx.has_ptscotch:
    avail_partitioners.append(graph.partitioner_scotch)
if dolfinx.has_kahip:
    avail_partitioners.append(graph.partitioner_kahip)
if dolfinx.has_parmetis:
    avail_partitioners.append(graph.partitioner_parmetis)


@pytest.mark.parametrize("partitioner", avail_partitioners)
def test_mesh_single_process_distribution(partitioner):
    comm = MPI.COMM_WORLD

    if comm.rank == 0:
        #    2
        #  / |
        # 0--1
        cells = np.array([[0, 1], [1, 2], [2, 0]], dtype=np.int32)
        x = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float64)
    else:
        cells = np.zeros((0, 2), dtype=np.int32)
        x = np.zeros((0, 3), dtype=np.float64)

    element = ufl.Mesh(basix.ufl.element("Lagrange", "interval", 1, shape=(3,)))
    mesh = _mesh.create_mesh(
        MPI.COMM_WORLD,
        cells,
        element,
        x,
        partitioner=partitioner(),
        ghost_mode=dolfinx.mesh.GhostMode.shared_facet,
    )

    assert mesh.topology.index_map(0).size_global == 3
    assert mesh.topology.index_map(1).size_global == 3

    for conn in ((0, 1), (1, 0)):
        mesh.topology.create_connectivity(*conn)
        adj = mesh.topology.connectivity(*conn)
        for i in range(adj.num_nodes):
            assert adj.links(i).size == 2


@pytest.mark.parametrize(
    "cell_type, n", [(CellType.tetrahedron, 12), (CellType.hexahedron, 21), (CellType.prism, 17)]
)
@pytest.mark.parametrize("reverse", [False, True])
def test_create_connectivity_num_threads(cell_type: CellType, n: int, reverse: bool) -> None:
    """Connectivity must not depend on the number of threads."""
    # At least 8192 cells, so that the loops over entities are split
    # into several sub-ranges. Edge-to-facet is computed differently if
    # facet-to-edge exists, so the pairs are created in both orders.
    pairs = [(0, 3), (1, 3), (2, 3), (0, 1), (0, 2), (2, 1), (1, 2), (3, 3)]
    order = pairs[::-1] if reverse else pairs

    def connectivity(num_threads: int) -> list[graph.AdjacencyList]:
        # Partitioners may not be deterministic, so use one rank per mesh
        topology = create_unit_cube(MPI.COMM_SELF, n, n, n, cell_type).topology
        for d0, d1 in order:
            topology.create_connectivity(d0, d1, num_threads=num_threads)
        types = topology.entity_types
        return [
            topology.connectivity((d0, i0), (d1, i1))
            for d0, d1 in pairs
            for i0 in range(len(types[d0]))
            for i1 in range(len(types[d1]))
        ]

    c_ref = connectivity(1)
    for num_threads in (2, 3, 7, 64):
        for c, c1 in zip(connectivity(num_threads), c_ref, strict=True):
            np.testing.assert_array_equal(c.array, c1.array)
            np.testing.assert_array_equal(c.offsets, c1.offsets)

    topology = create_unit_cube(MPI.COMM_WORLD, 2, 2, 2).topology
    with pytest.raises(ValueError, match="num_threads must be >= 1"):
        topology.create_connectivity(0, 3, num_threads=0)


@pytest.mark.parametrize("num_threads", [1, 4])
def test_facet_edges_high_valence_vertex(num_threads: int) -> None:
    """Facet-to-edge connectivity is correct around a vertex with many edges."""
    # Tetrahedra around the axis from vertex 0 to the apex, so that
    # vertex 0 is the lower vertex of many edges
    n = 200
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    rim = np.stack([np.cos(t), np.sin(t), np.zeros(n)], axis=1)
    x = np.vstack([[0.0, 0.0, 0.0], rim, [0.0, 0.0, 1.0]]).astype(default_real_type)
    cells = np.array([[0, 1 + i, 1 + (i + 1) % n, n + 1] for i in range(n)], dtype=np.int64)
    domain = ufl.Mesh(element("Lagrange", "tetrahedron", 1, shape=(3,), dtype=default_real_type))
    topology = _mesh.create_mesh(MPI.COMM_SELF, cells, domain, x).topology
    for d0, d1 in ((2, 0), (1, 0), (2, 1)):
        topology.create_connectivity(d0, d1, num_threads=num_threads)
    c20, c21, c10 = (topology.connectivity(*p) for p in ((2, 0), (2, 1), (1, 0)))
    assert np.bincount(c10.array).max() >= n
    for f in range(c21.num_nodes):
        fv = c20.links(f)
        # Local edge i of a triangle is opposite vertex i
        for i, e in enumerate(c21.links(f)):
            assert set(c10.links(e)) == set(np.delete(fv, i))


def test_create_submesh_empty_on_some_ranks() -> None:
    """create_submesh must not deadlock when some ranks have zero entities."""
    mesh = create_unit_square(MPI.COMM_WORLD, 8, 8)
    tdim = mesh.topology.dim
    if MPI.COMM_WORLD.rank == 0:
        num_local = mesh.topology.index_map(tdim).size_local
        entities = np.arange(num_local, dtype=np.int32)
    else:
        entities = np.empty(0, dtype=np.int32)
    submesh, _entity_map, _vertex_map, _node_map = create_submesh(mesh, tdim, entities)
    if MPI.COMM_WORLD.rank != 0:
        assert submesh.topology.index_map(tdim).size_local == 0


@pytest.mark.parametrize("codim", [0, 1, 2, 3])
def test_transfer_to_submesh(codim):
    mesh = create_unit_cube(MPI.COMM_WORLD, 8, 4, 5)
    tdim = mesh.topology.dim
    assert tdim - codim >= 0
    entities = locate_entities(mesh, tdim - codim, lambda x: x[0] >= 0.5)
    submesh, entity_map, vertex_map, _node_map = create_submesh(mesh, tdim - codim, entities)

    def marker1(x):
        return x[1] <= 0.5

    def marker2(x):
        return x[2] < 0.5

    for i in range(submesh.topology.dim + 1):
        mesh.topology.create_entities(i)
        pe_map = mesh.topology.index_map(i)
        num_parent_entities = pe_map.size_local + pe_map.num_ghosts
        values = np.zeros(num_parent_entities, dtype=np.int32)
        values[locate_entities(mesh, i, marker1)] = 1
        values[locate_entities(mesh, i, marker2)] = 2
        et_indices = np.flatnonzero(values)
        et_values = values[et_indices]
        et = dolfinx.mesh.meshtags(mesh, i, et_indices, et_values)

        sub_et = transfer_meshtags_to_submesh(et, submesh, entity_map, vertex_map)
        ref_one = locate_entities(submesh, i, marker1)
        ref_two = np.sort(locate_entities(submesh, i, marker2))
        ref_one = np.setdiff1d(ref_one, ref_two, assume_unique=True)

        marked1 = sub_et.find(1)
        marked2 = sub_et.find(2)
        np.testing.assert_allclose(marked1, ref_one)
        np.testing.assert_allclose(marked2, ref_two)


@pytest.mark.parametrize("codim", [0, 1])
def test_extract_cells_from_entities(codim):
    """Map integration entities of a mesh to the cells of a submesh."""
    mesh = create_unit_cube(MPI.COMM_WORLD, 3, 2, 2)
    tdim = mesh.topology.dim
    mesh.topology.create_connectivity(tdim - 1, tdim)
    if codim == 0:
        # Integration entities are cells
        parent_entities = locate_entities(mesh, tdim, lambda x: x[0] <= 0.5)
        entities = parent_entities
        cells = entities
    else:
        # Integration entities are (cell, local facet index) pairs
        parent_entities = exterior_facet_indices(mesh.topology)
        entities = dolfinx.fem.compute_integration_domains(
            dolfinx.fem.IntegralType.exterior_facet, mesh.topology, parent_entities
        ).reshape(-1, 2)
        cells = entities[:, 0]
    submesh, entity_map, _, _ = create_submesh(mesh, tdim - codim, parent_entities)

    # On the same topology, the cell of each entity
    same_cells = extract_cells_from_entities(mesh.topology, mesh.topology, entities)
    np.testing.assert_array_equal(same_cells, cells)

    # On the submesh, the submesh cell of each entity
    sub_cells = extract_cells_from_entities(submesh.topology, mesh.topology, entities, entity_map)
    np.testing.assert_array_equal(
        sub_cells, entity_map.sub_topology_to_topology(parent_entities, inverse=True)
    )
    assert np.all(sub_cells >= 0)

    # An entity map is required between different topologies
    with pytest.raises(ValueError, match="entity map is required"):
        extract_cells_from_entities(submesh.topology, mesh.topology, entities)

    if codim == 1:
        # Cells of a facet submesh have no single cell in the parent mesh
        sub_imap = submesh.topology.index_map(tdim - 1)
        submesh_cells = np.arange(sub_imap.size_local + sub_imap.num_ghosts, dtype=np.int32)
        with pytest.raises(ValueError, match="Cannot map cells"):
            extract_cells_from_entities(mesh.topology, submesh.topology, submesh_cells, entity_map)


@pytest.mark.parametrize("gdim", [1, 2, 3])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_point_mesh(gdim, dtype) -> None:
    rng = np.random.default_rng(12)
    num_points = 10
    x = rng.random((num_points, gdim), dtype=dtype)
    mesh = create_point_mesh(MPI.COMM_WORLD, x)
    assert mesh.comm.size == MPI.COMM_WORLD.size
    assert mesh.topology.dim == 0
    assert mesh.geometry.dim == gdim
    assert mesh.topology.index_map(0).size_global == MPI.COMM_WORLD.size * num_points
    assert mesh.topology.index_map(0).size_local == num_points


def _unit_mesh(cell_type):
    """Small unit mesh of the given cell type."""
    if cell_type == CellType.interval:
        return create_unit_interval(MPI.COMM_WORLD, 4)
    elif cell_type in (CellType.triangle, CellType.quadrilateral):
        return create_unit_square(MPI.COMM_WORLD, 3, 3, cell_type=cell_type)
    else:
        return create_unit_cube(MPI.COMM_WORLD, 2, 2, 2, cell_type=cell_type)


@pytest.mark.parametrize(
    "cell_type",
    [
        CellType.interval,
        CellType.triangle,
        CellType.quadrilateral,
        CellType.tetrahedron,
        CellType.hexahedron,
        CellType.prism,
    ],
)
@pytest.mark.parametrize("num_threads", [1, 4])
def test_cell_permutations(cell_type, num_threads) -> None:
    """Check the packed layout without creating mesh edges or faces."""
    topology = _unit_mesh(cell_type).topology
    tdim = topology.dim

    # Index maps also handle prisms, whose facets have two types.
    for dim in range(1, tdim):
        assert topology.index_maps(dim) == []

    topology.create_cell_permutations(num_threads)
    info = topology.get_cell_permutation_info()
    cell_map = topology.index_map(tdim)
    assert len(info) == cell_map.size_local + cell_map.num_ghosts
    if tdim > 1:
        assert info.any()
    else:
        assert not info.any()
    for dim in range(1, tdim):
        assert topology.index_maps(dim) == []

    # Three bits per face, then one per edge, in cell-local entity order.
    offset = 0
    for dim in range(tdim - 1, 0, -1):
        topology.create_entity_permutations(dim)
        num_entities = cell_num_entities(cell_type, dim)
        perms = topology.get_entity_permutations(dim).reshape(-1, num_entities)
        bits = 3 if dim == 2 else 1
        shifts = offset + bits * np.arange(num_entities, dtype=np.uint32)
        assert np.array_equal((info[:, None] >> shifts) & ((1 << bits) - 1), perms)
        offset += bits * num_entities
        assert topology.index_maps(dim) == []


def test_entity_permutations_do_not_create_entities() -> None:
    """Unpack without edges, including empty ranks when running with MPI."""
    msh = create_unit_square(MPI.COMM_WORLD, 1, 1)
    msh.topology.create_entity_permutations(1)
    assert msh.topology.index_maps(1) == []
    msh.topology.get_entity_permutations(1)


def test_entity_permutations_are_computed_per_dimension() -> None:
    """Computing one dimension must not compute any other."""
    msh = create_unit_cube(MPI.COMM_WORLD, 2, 2, 2)
    topology = msh.topology

    topology.create_entity_permutations(1)
    topology.get_entity_permutations(1)
    with pytest.raises(RuntimeError):
        topology.get_entity_permutations(2)

    topology.create_entity_permutations(2)
    topology.get_entity_permutations(2)


@pytest.mark.parametrize("degree", [1, 2, 3])
def test_facet_assembly_computes_only_facet_permutations(degree) -> None:
    """Facet assembly computes face permutations, with edges needed only for DOFs."""
    msh = create_unit_cube(MPI.COMM_WORLD, 2, 2, 2)
    V = dolfinx.fem.functionspace(msh, ("Lagrange", degree))
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    a = dolfinx.fem.form(ufl.inner(ufl.avg(u), ufl.avg(v)) * ufl.dS)
    assert a._cpp_object.needs_facet_permutations

    dolfinx.fem.assemble_matrix(a)

    msh.topology.get_entity_permutations(2)
    with pytest.raises(RuntimeError):
        msh.topology.get_entity_permutations(1)

    # The integral itself creates the facets it integrates over, and the
    # permutations create nothing. The edges appear only once the element
    # has dofs on them, which is what builds them.
    assert msh.topology.index_maps(2) != []
    assert (msh.topology.index_maps(1) != []) == (degree > 1)

    # The face permutations are unpacked from the packed cell info, so it
    # exists whatever the element needs. It costs one integer per cell
    # and no mesh entities.
    assert not V.element.needs_dof_transformations
    msh.topology.get_cell_permutation_info()


def test_cell_assembly_computes_only_cell_permutations() -> None:
    """Dof transformations need the packed cell info, but no sub-entities.

    The packed cell info is no longer computed as a side effect of, or
    alongside, the permutations of a cell's sub-entities.
    """
    msh = create_unit_cube(MPI.COMM_WORLD, 2, 2, 2)
    V = dolfinx.fem.functionspace(msh, ("N1curl", 1))
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    assert V.element.needs_dof_transformations

    a = dolfinx.fem.form(ufl.inner(u, v) * ufl.dx)
    assert not a._cpp_object.needs_facet_permutations
    dolfinx.fem.assemble_matrix(a)

    msh.topology.get_cell_permutation_info()
    for dim in (1, 2):
        with pytest.raises(RuntimeError):
            msh.topology.get_entity_permutations(dim)


@pytest.mark.parametrize("cell_type", [CellType.triangle, CellType.tetrahedron])
def test_entity_permutations_unpacked_from_cell_info(cell_type):
    """Unpacked permutations equal those measured from the mesh entities."""
    # A single mesh is used since two meshes need not be partitioned identically.
    mesh = _unit_mesh(cell_type)
    mesh.topology.create_cell_permutations()

    for dim in range(1, mesh.topology.dim):
        mesh.topology.create_entities(dim)
        mesh.topology.create_entity_permutations(dim)
        computed = compute_entity_permutations(mesh.topology, dim)
        assert np.array_equal(computed, mesh.topology.get_entity_permutations(dim))


@pytest.mark.parametrize("dtype", [np.int32, np.complex128])
def test_unsupported_geometry_dtype(dtype) -> None:
    with pytest.raises(TypeError, match="Unsupported mesh geometry float type"):
        create_unit_interval(MPI.COMM_WORLD, 2, dtype=dtype)
    with pytest.raises(TypeError, match="Unsupported mesh geometry float type"):
        create_unit_square(MPI.COMM_WORLD, 2, 2, dtype=dtype)
    with pytest.raises(TypeError, match="Unsupported mesh geometry float type"):
        create_unit_cube(MPI.COMM_WORLD, 2, 2, 2, dtype=dtype)
    with pytest.raises(TypeError, match="Unsupported dtype for mesh"):
        create_point_mesh(MPI.COMM_WORLD, np.zeros((2, 3), dtype=dtype))
