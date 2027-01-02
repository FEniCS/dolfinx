# Copyright (C) 2012-2027 Garth N. Wells and Jørgen S. Dokken
#
# This file is part of DOLFINx (https://www.fenicsproject.org)
#
# SPDX-License-Identifier:    LGPL-3.0-or-later

from pathlib import Path

from mpi4py import MPI

import numpy as np
import pytest

import basix.ufl
import ufl
from dolfinx import default_real_type, fem, has_hdf5

if not has_hdf5:
    pytest.skip("DOLFINx built without HDF5 support", allow_module_level=True)

from dolfinx.io import XDMFFile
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
)

pytestmark = pytest.mark.hdf5

# Supported XDMF file encoding
if MPI.COMM_WORLD.size > 1:
    encodings = [XDMFFile.Encoding.HDF5]
else:
    encodings = [XDMFFile.Encoding.HDF5, XDMFFile.Encoding.ASCII]

cell_types = [
    CellType.interval,
    CellType.triangle,
    CellType.quadrilateral,
    CellType.tetrahedron,
    CellType.hexahedron,
]


def unit_mesh(cell_type, degree=1, n=4, ghost_mode=GhostMode.shared_facet, dtype=default_real_type):
    """Create a unit interval, square or cube with geometry of given degree."""
    comm = MPI.COMM_WORLD
    match cell_dim(cell_type):
        case 1:
            msh = create_unit_interval(comm, n, ghost_mode=ghost_mode, dtype=dtype)
        case 2:
            msh = create_unit_square(comm, n, n, cell_type, ghost_mode=ghost_mode, dtype=dtype)
        case _:
            msh = create_unit_cube(comm, n, n, n, cell_type, ghost_mode=ghost_mode, dtype=dtype)
    if degree == 1:
        return msh
    variant = basix.LagrangeVariant.equispaced
    return fem.interpolate_geometry(
        msh, fem.coordinate_element(cell_type, degree, variant, dtype=dtype)
    )


def serendipity_mesh(comm, cell_type):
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
@pytest.mark.parametrize(
    "cell_type, geometry",
    [(c, g) for c in cell_types for g in ("P1", "P2")]
    + [(CellType.quadrilateral, "S2"), (CellType.hexahedron, "S2")],
)
@pytest.mark.parametrize("encoding", encodings)
def test_mesh_round_trip(tempdir, encoding, cell_type, geometry) -> None:
    """A mesh is unchanged by writing and reading.

    Covers each supported cell type with linear (P1), quadratic (P2) and
    quadratic serendipity (S2) geometry.
    """
    if geometry == "S2":
        msh = serendipity_mesh(MPI.COMM_WORLD, cell_type)
    else:
        msh = unit_mesh(cell_type, degree=int(geometry[1]))
    msh.name = "domain"

    # Curve the cells, so that the integral below depends on node ordering
    x = msh.geometry.x
    x[:, 0] += 0.1 * np.sum(x**2, axis=1)

    filename = Path(tempdir, "mesh.xdmf")
    with XDMFFile(msh.comm, filename, "w", encoding=encoding) as file:
        file.write_mesh(msh)

    def integral(m):
        f = ufl.SpatialCoordinate(m)[0] ** 2 * ufl.dx
        return m.comm.allreduce(fem.assemble_scalar(fem.form(f)), op=MPI.SUM)

    for num_threads in (1, 4):
        with XDMFFile(msh.comm, filename, "r", encoding=encoding) as file:
            msh_in = file.read_mesh(name="domain", num_threads=num_threads)

        assert msh_in.name == msh.name
        assert msh_in.topology.cell_type == cell_type
        assert msh_in.geometry.dofmaps[0].shape[1] == msh.geometry.dofmaps[0].shape[1]
        assert msh_in.geometry.index_map().size_global == msh.geometry.index_map().size_global
        for dim in (0, msh.topology.dim):
            size = msh.topology.index_map(dim).size_global
            assert msh_in.topology.index_map(dim).size_global == size
        assert np.isclose(integral(msh_in), integral(msh))


@pytest.mark.parametrize("cell_type", [CellType.triangle, CellType.tetrahedron])
@pytest.mark.parametrize("codim", [0, 1])
@pytest.mark.parametrize("ghost_mode", [GhostMode.none, GhostMode.shared_facet])
def test_submesh(tempdir, cell_type, codim, ghost_mode) -> None:
    """A submesh can be written, including when some ranks have no cells."""
    msh = unit_mesh(cell_type, n=2, ghost_mode=ghost_mode)
    edim = msh.topology.dim - codim
    entities = locate_entities(msh, edim, lambda x: x[0] > 0.4999)
    submesh = create_submesh(msh, edim, entities)[0]
    with XDMFFile(msh.comm, Path(tempdir, "submesh.xdmf"), "w") as file:
        file.write_mesh(submesh)


@pytest.mark.parametrize(
    "cell_type", [CellType.triangle, CellType.quadrilateral, CellType.tetrahedron]
)
def test_write_cubic_mesh(tempdir, cell_type) -> None:
    """Cubic cells are rejected, and the file can still be used afterwards."""
    filename = Path(tempdir, "mesh.xdmf")
    with XDMFFile(MPI.COMM_WORLD, filename, "w") as file:
        with pytest.raises(ValueError, match="not supported"):
            file.write_mesh(unit_mesh(cell_type, 3))
        file.write_mesh(unit_mesh(cell_type, 1))
    with XDMFFile(MPI.COMM_WORLD, filename, "r") as file:
        assert file.read_cell_type() == (cell_type, 1)


@pytest.mark.parametrize("degree", [1, 2])
@pytest.mark.parametrize("cell_type", cell_types)
def test_write_function(tempdir, cell_type, degree) -> None:
    """Nodal and cell-wise constant functions of each rank can be written."""
    msh = unit_mesh(cell_type, degree)
    gdim = msh.geometry.dim
    with XDMFFile(msh.comm, Path(tempdir, "u.xdmf"), "w") as file:
        file.write_mesh(msh)
        for family, k in (("Lagrange", degree), ("Discontinuous Lagrange", 0)):
            for shape in ((), (gdim,), (gdim, gdim)):
                u = fem.Function(fem.functionspace(msh, (family, k, shape)))
                u.name = f"u_{k}_{len(shape)}"
                file.write_function(u)


@pytest.mark.parametrize("encoding", encodings)
@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
def test_write_function_series(tempdir, encoding, dtype) -> None:
    """Time steps can be written, and appended after re-opening the file."""
    msh = unit_mesh(CellType.triangle, 1, dtype=np.real(dtype(0)).dtype)
    u = fem.Function(fem.functionspace(msh, ("Lagrange", 1, (2, 2))), name="u", dtype=dtype)
    v = fem.Function(fem.functionspace(msh, ("Discontinuous Lagrange", 0)), name="v", dtype=dtype)
    filename = Path(tempdir, "u.xdmf")
    with XDMFFile(msh.comm, filename, "w", encoding=encoding) as file:
        file.write_mesh(msh)
        for t in (0.1, 0.2):
            file.write_function(u, t)
            file.write_function(v, t)
    with XDMFFile(msh.comm, filename, "a", encoding=encoding) as file:
        file.write_function(u, 0.3)
        file.write_function(v, 0.3)


@pytest.mark.parametrize(
    "mesh_degree, element",
    [
        (1, ("Lagrange", 2)),
        (2, ("Lagrange", 1)),
        (1, ("Discontinuous Lagrange", 1)),
        (1, ("RT", 1)),
    ],
)
def test_write_unsupported_function(tempdir, mesh_degree, element) -> None:
    """Functions whose dofs are not the mesh nodes are rejected."""
    msh = unit_mesh(CellType.triangle, mesh_degree)
    u = fem.Function(fem.functionspace(msh, element))
    with XDMFFile(msh.comm, Path(tempdir, "u.xdmf"), "w") as file:
        file.write_mesh(msh)
        with pytest.raises(ValueError):
            file.write_function(u)
