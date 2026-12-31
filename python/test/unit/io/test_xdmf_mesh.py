# Copyright (C) 2012-2020 Garth N. Wells and Jørgen S. Dokken
#
# This file is part of DOLFINx (https://www.fenicsproject.org)
#
# SPDX-License-Identifier:    LGPL-3.0-or-later

from pathlib import Path

from mpi4py import MPI

import numpy as np
import pytest

import basix.ufl
import dolfinx
import ufl
from dolfinx import default_real_type, fem, has_hdf5

if not has_hdf5:
    pytest.skip("DOLFINx built without HDF5 support", allow_module_level=True)

from dolfinx.io import FileMode, XDMFFile
from dolfinx.io.gmsh import cell_perm_array, ufl_mesh
from dolfinx.io.utils import _serendipity_coordinate_element
from dolfinx.mesh import (
    CellType,
    GhostMode,
    cell_dim,
    compute_midpoints,
    create_mesh,
    create_submesh,
    create_unit_cube,
    create_unit_interval,
    create_unit_square,
    locate_entities,
    to_type,
)

pytestmark = pytest.mark.hdf5

# Supported XDMF file encoding
if MPI.COMM_WORLD.size > 1:
    encodings = [XDMFFile.Encoding.HDF5]
else:
    encodings = [XDMFFile.Encoding.HDF5, XDMFFile.Encoding.ASCII]

celltypes_2D = [CellType.triangle, CellType.quadrilateral]
celltypes_3D = [CellType.tetrahedron, CellType.hexahedron]


def mesh_factory(tdim, n, ghost_mode=GhostMode.shared_facet, dtype=default_real_type):
    if tdim == 1:
        return create_unit_interval(MPI.COMM_WORLD, n, ghost_mode=ghost_mode, dtype=dtype)
    elif tdim == 2:
        return create_unit_square(MPI.COMM_WORLD, n, n, ghost_mode=ghost_mode, dtype=dtype)
    elif tdim == 3:
        return create_unit_cube(MPI.COMM_WORLD, n, n, n, ghost_mode=ghost_mode, dtype=dtype)
    else:
        raise ValueError(f"Unsupported {tdim=}")


def test_file_mode_enum(tempdir) -> None:
    """Use the type-safe file mode for an XDMF round trip."""
    filename = Path(tempdir, "file_mode.xdmf")
    mesh = create_unit_square(MPI.COMM_WORLD, 2, 2)
    with XDMFFile(mesh.comm, filename, FileMode.write) as file:
        file.write_mesh(mesh)
    with XDMFFile(mesh.comm, filename, FileMode.read) as file:
        assert file.read_cell_type("mesh") == (CellType.triangle, 1)


@pytest.mark.skipif(default_real_type != np.float64, reason="float32 not supported yet")
@pytest.mark.parametrize("encoding", encodings)
def test_save_and_load_1d_mesh(tempdir, encoding) -> None:
    filename = Path(tempdir, "mesh.xdmf")
    mesh = create_unit_interval(MPI.COMM_WORLD, 32)
    with XDMFFile(mesh.comm, filename, "w", encoding=encoding) as file:
        file.write_mesh(mesh)
    with XDMFFile(MPI.COMM_WORLD, filename, "r", encoding=encoding) as file:
        mesh2 = file.read_mesh()
    assert mesh.topology.index_map(0).size_global == mesh2.topology.index_map(0).size_global
    assert (
        mesh.topology.index_map(mesh.topology.dim).size_global
        == mesh2.topology.index_map(mesh.topology.dim).size_global
    )


@pytest.mark.skipif(default_real_type != np.float64, reason="float32 not supported yet")
@pytest.mark.parametrize("cell_type", celltypes_2D)
@pytest.mark.parametrize("encoding", encodings)
def test_save_and_load_2d_mesh(tempdir, encoding, cell_type) -> None:
    filename = Path(tempdir, "mesh.xdmf")
    mesh = create_unit_square(MPI.COMM_WORLD, 12, 12, cell_type)
    mesh.name = "square"

    with XDMFFile(mesh.comm, filename, "w", encoding=encoding) as file:
        file.write_mesh(mesh)

    with XDMFFile(MPI.COMM_WORLD, filename, "r", encoding=encoding) as file:
        mesh2 = file.read_mesh(name="square")

    assert mesh2.name == mesh.name
    topology, topology2 = mesh.topology, mesh2.topology
    assert topology.index_map(0).size_global == topology2.index_map(0).size_global
    assert (
        topology.index_map(topology.dim).size_global
        == topology2.index_map(topology.dim).size_global
    )


@pytest.mark.skipif(default_real_type != np.float64, reason="float32 not supported yet")
@pytest.mark.parametrize("cell_type", celltypes_3D)
@pytest.mark.parametrize("encoding", encodings)
def test_save_and_load_3d_mesh(tempdir, encoding, cell_type) -> None:
    filename = Path(tempdir, "mesh.xdmf")
    mesh = create_unit_cube(MPI.COMM_WORLD, 12, 12, 8, cell_type)
    with XDMFFile(mesh.comm, filename, "w", encoding=encoding) as file:
        file.write_mesh(mesh)

    with XDMFFile(MPI.COMM_WORLD, filename, "r", encoding=encoding) as file:
        mesh2 = file.read_mesh()

    topology, topology2 = mesh.topology, mesh2.topology
    assert topology.index_map(0).size_global == topology2.index_map(0).size_global
    assert (
        topology.index_map(topology.dim).size_global
        == topology2.index_map(topology.dim).size_global
    )


@pytest.mark.parametrize("num_threads", [1, 4])
def test_read_write_num_threads(tempdir, num_threads) -> None:
    filename = Path(tempdir, "mesh_num_threads.xdmf")
    mesh = create_unit_cube(MPI.COMM_WORLD, 4, 4, 4)
    with XDMFFile(mesh.comm, filename, "w") as file:
        file.write_mesh(mesh)

    with XDMFFile(MPI.COMM_WORLD, filename, "r") as file:
        mesh_1 = file.read_mesh(num_threads=1)
    with XDMFFile(MPI.COMM_WORLD, filename, "r") as file:
        mesh_n = file.read_mesh(num_threads=num_threads)

    for m in (mesh_1, mesh_n):
        assert (
            m.topology.index_map(m.topology.dim).size_global
            == mesh.topology.index_map(mesh.topology.dim).size_global
        )
        assert m.topology.index_map(0).size_global == mesh.topology.index_map(0).size_global

    vol_1 = mesh_1.comm.allreduce(
        dolfinx.fem.assemble_scalar(
            dolfinx.fem.form(1 * ufl.dx(domain=mesh_1), dtype=mesh_1.geometry.x.dtype)
        ),
        op=MPI.SUM,
    )
    vol_n = mesh_n.comm.allreduce(
        dolfinx.fem.assemble_scalar(
            dolfinx.fem.form(1 * ufl.dx(domain=mesh_n), dtype=mesh_n.geometry.x.dtype)
        ),
        op=MPI.SUM,
    )
    assert np.isclose(vol_1, vol_n)


@pytest.mark.skipif(default_real_type != np.float64, reason="float32 not supported yet")
@pytest.mark.parametrize("encoding", encodings)
def test_read_write_p2_mesh(tempdir, encoding):
    try:
        import gmsh
    except ImportError:
        pytest.skip()
    if MPI.COMM_WORLD.rank == 0:
        gmsh.initialize()
        model = gmsh.model()
        model.add("test_read_write_p2_mesh")
        model.setCurrent("test_read_write_p2_mesh")

        model.occ.addSphere(0, 0, 0, 1, tag=1)
        gmsh.option.setNumber("Mesh.CharacteristicLengthMin", 0.3)
        gmsh.option.setNumber("Mesh.CharacteristicLengthMax", 0.4)
        model.occ.synchronize()
        model.mesh.generate(3)
        model.mesh.setOrder(2)

        idx, points, _ = model.mesh.getNodes()
        points = points.reshape(-1, 3)
        idx -= 1
        srt = np.argsort(idx)
        assert np.all(idx[srt] == np.arange(len(idx)))
        x = points[srt]

        element_types, _element_tags, node_tags = model.mesh.getElements(dim=3)
        (
            _name,
            _dim,
            _order,
            num_nodes,
            _local_coords,
            _num_first_order_nodes,
        ) = model.mesh.getElementProperties(element_types[0])
        cells = node_tags[0].reshape(-1, num_nodes) - 1
        num_nodes, gmsh_cell_id = MPI.COMM_WORLD.bcast(
            [cells.shape[1], model.mesh.getElementType("tetrahedron", 2)], root=0
        )
        gmsh.finalize()
    else:
        num_nodes, gmsh_cell_id = MPI.COMM_WORLD.bcast([None, None], root=0)
        cells, x = np.empty([0, num_nodes]), np.empty([0, 3])

    domain = ufl_mesh(gmsh_cell_id, 3, dtype=default_real_type)
    cell_type = to_type(str(domain.ufl_cell()))
    cells = cells[:, cell_perm_array(cell_type, cells.shape[1])].copy()

    mesh = create_mesh(MPI.COMM_WORLD, cells, domain, x)

    filename = Path(tempdir, "tet10_mesh.xdmf")
    with XDMFFile(mesh.comm, filename, "w", encoding=encoding) as xdmf:
        xdmf.write_mesh(mesh)
    with XDMFFile(mesh.comm, filename, "r", encoding=encoding) as xdmf:
        mesh2 = xdmf.read_mesh()

    topology, topology2 = mesh.topology, mesh2.topology
    assert topology.index_map(0).size_global == topology2.index_map(0).size_global
    assert (
        topology.index_map(topology.dim).size_global
        == topology2.index_map(topology.dim).size_global
    )


def _serendipity_mesh(comm, cell_type):
    """Build a degree-2 serendipity mesh from a linear one.

    A serendipity cell has a node on each vertex and each edge and none
    inside, so the geometry is the linear one plus the edge midpoints.
    The coordinate element evaluates at the edge midpoints rather than
    taking Basix's edge moments, so the coefficients are node coordinates.
    """
    gdim = cell_dim(cell_type)
    e = basix.ufl.blocked_element(
        _serendipity_coordinate_element(cell_type, default_real_type), shape=(gdim,)
    )

    if comm.rank == 0:
        if gdim == 2:
            msh = create_unit_square(MPI.COMM_SELF, 4, 5, cell_type=cell_type)
        else:
            msh = create_unit_cube(MPI.COMM_SELF, 2, 3, 2, cell_type=cell_type)
        tdim = msh.topology.dim
        # Gives both directions, which compute_midpoints needs
        msh.topology.create_connectivity(1, tdim)
        x = msh.geometry.x
        midpoints = compute_midpoints(
            msh, 1, np.arange(msh.topology.index_map(1).size_local, dtype=np.int32)
        )
        vertices = msh.geometry.dofmaps[0]
        edges = msh.topology.connectivity(tdim, 1).array.reshape(vertices.shape[0], -1)
        cells = np.hstack([vertices, edges + x.shape[0]]).astype(np.int64)
        nodes = np.vstack([x, midpoints])[:, :gdim]
    else:
        cells = np.empty((0, e.basix_element.dim), dtype=np.int64)
        nodes = np.empty((0, gdim), dtype=default_real_type)

    return create_mesh(comm, cells, e, nodes)


@pytest.mark.skipif(default_real_type != np.float64, reason="float32 not supported yet")
@pytest.mark.parametrize("cell_type", [CellType.quadrilateral, CellType.hexahedron])
@pytest.mark.parametrize("encoding", encodings)
def test_read_write_serendipity_mesh(tempdir, encoding, cell_type) -> None:
    """A degree-2 serendipity geometry survives a round-trip.

    Its node count belongs to no Lagrange element, so the layout needs
    its own entry in the VTK node ordering map that XDMF uses.
    """
    msh = _serendipity_mesh(MPI.COMM_WORLD, cell_type)

    filename = Path(tempdir, f"serendipity_{cell_type.name}.xdmf")
    with XDMFFile(msh.comm, filename, "w", encoding=encoding) as file:
        file.write_mesh(msh)
    with XDMFFile(msh.comm, filename, "r", encoding=encoding) as file:
        msh2 = file.read_mesh()

    assert msh2.geometry.dofmaps[0].shape[1] == msh.geometry.dofmaps[0].shape[1]
    for dim in (0, msh.topology.dim):
        assert msh2.topology.index_map(dim).size_global == msh.topology.index_map(dim).size_global

    # The midpoints lie on straight edges, so the cells are undistorted
    # and the measure is still that of the unit square/cube. A mismatched
    # node ordering curves them and changes it.
    for m in (msh, msh2):
        volume = m.comm.allreduce(fem.assemble_scalar(fem.form(1.0 * ufl.dx(domain=m))), op=MPI.SUM)
        assert np.isclose(volume, 1.0)


@pytest.mark.parametrize("d", [2, 3])
@pytest.mark.parametrize("n", [2, 5])
@pytest.mark.parametrize("codim", [0, 1])
@pytest.mark.parametrize("ghost_mode", [GhostMode.none, GhostMode.shared_facet])
@pytest.mark.parametrize("encoding", encodings)
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_submesh(tempdir, d, n, codim, ghost_mode, encoding, dtype) -> None:
    mesh = mesh_factory(d, n, ghost_mode, dtype=dtype)
    edim = d - codim
    entities = locate_entities(mesh, edim, lambda x: x[0] > 0.4999)
    submesh = create_submesh(mesh, edim, entities)[0]

    # Check writing the mesh doesn't cause a segmentation fault
    filename = Path(tempdir, "submesh.xdmf")
    with XDMFFile(mesh.comm, filename, "w", encoding=encoding) as xdmf:
        xdmf.write_mesh(submesh)
