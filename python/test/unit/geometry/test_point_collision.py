from mpi4py import MPI

import numpy as np
import pytest

import basix.ufl
import dolfinx
import ufl


@pytest.mark.skip_in_parallel  # Skip in parallel as there is only one cell
@pytest.mark.parametrize("find_closest_cell", [True, False])
def test_determine_point_ownership(find_closest_cell) -> None:
    comm = MPI.COMM_WORLD

    # Define mesh consiting of a single tetrahedron
    rank = comm.rank
    if rank == 0:
        points = np.array(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64
        )

        cells = np.array([[0, 1, 2, 3]], dtype=np.int64)
    else:
        points = np.empty((0, 3), dtype=np.float64)
        cells = np.empty((0, 4), dtype=np.int64)
    coord_element = basix.ufl.element("Lagrange", "tetrahedron", 1, shape=(3,))
    ufl_mesh = ufl.Mesh(coord_element)
    mesh = dolfinx.mesh.create_mesh(comm, cells=cells, e=ufl_mesh, x=points)

    # Define points, for which collisions with the mesh will be detected
    if comm.rank == 0:
        points_ext = np.array(
            [
                [0.25, 0.25, 0.25],  # Point inside the mesh
                [0.5, 0.5, 0.5],  # Point outside the mesh, but inside the bounding box
                [1.5, 0.5, 0.5],  # Point outside the bounding box
            ],
            dtype=np.float64,
        )
    else:
        points_ext = np.empty((0, 3), dtype=np.float64)

    # Check, which rank contains the point, if any does
    point_owner_ship_data = dolfinx.geometry.determine_point_ownership(
        mesh, points_ext, padding=0.0, find_closest_cell=find_closest_cell
    )

    dest_cells = point_owner_ship_data.dest_cells
    src_owner = point_owner_ship_data.src_owner

    num_cells = mesh.geometry.dofmaps[0].shape[0]
    if num_cells > 0:
        if find_closest_cell:
            assert len(dest_cells) == 2
        else:
            assert len(dest_cells) == 1

    if rank == 0:
        if find_closest_cell:
            assert len(np.flatnonzero(src_owner != -1)) == 2
            assert src_owner[2] == -1
        else:
            assert len(np.flatnonzero(src_owner != -1)) == 1
            assert src_owner[2] == -1


@pytest.mark.parametrize("scale", [1e3, 1.0, 1e-3])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_determine_point_ownership_scale(dtype, scale) -> None:
    """Cell midpoints are located in their own cell at any mesh scale."""
    msh = dolfinx.mesh.create_unit_square(MPI.COMM_SELF, 32, 32, dtype=dtype)
    msh.geometry.x[:] *= scale
    num_cells = msh.topology.index_map(msh.topology.dim).size_local
    x = msh.geometry.x
    midpoints = x[msh.geometry.dofmaps[0]].mean(axis=1).astype(dtype)
    data = dolfinx.geometry.determine_point_ownership(msh, midpoints, 0.0)
    np.testing.assert_array_equal(data.dest_cells, np.arange(num_cells))


@pytest.mark.parametrize("aspect", [1.0, 1e-2, 1e-4])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize(
    "cell_type", [dolfinx.mesh.CellType.quadrilateral, dolfinx.mesh.CellType.hexahedron]
)
def test_determine_point_ownership_thin_cells(cell_type, dtype, aspect) -> None:
    """Facet midpoints of thin cells are owned without the closest-cell fallback.

    The mesh of [0, 1]^(d-1) x [0, aspect] has axis-aligned cells of
    aspect ratio 1/aspect, as in a boundary layer. Every facet midpoint
    lies on one or two cells, so must be found inside one of them.
    """
    comm = MPI.COMM_WORLD
    if cell_type == dolfinx.mesh.CellType.quadrilateral:
        n = 16
        msh = dolfinx.mesh.create_rectangle(
            comm, [[0, 0], [1, aspect]], [n, n], cell_type, dtype=dtype
        )
    else:
        n = 6
        msh = dolfinx.mesh.create_box(
            comm, [[0, 0, 0], [1, 1, aspect]], [n, n, n], cell_type, dtype=dtype
        )
    tdim = msh.topology.dim
    msh.topology.create_connectivity(tdim - 1, tdim)
    num_facets = msh.topology.index_map(tdim - 1).size_local
    facets = np.arange(num_facets, dtype=np.int32)
    midpoints = dolfinx.mesh.compute_midpoints(msh, tdim - 1, facets).astype(dtype)
    data = dolfinx.geometry.determine_point_ownership(
        msh, midpoints, 0.1 * aspect / n, find_closest_cell=False
    )
    assert np.all(data.src_owner >= 0)
