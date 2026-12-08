# Copyright (C) 2024-2025 Chris Richardson and Jørgen S. Dokken
# Copyright (C) 2026 Garth N. Wells
#
# This file is part of DOLFINx (https://www.fenicsproject.org)
#
# SPDX-License-Identifier:    LGPL-3.0-or-later
"""Support for VTKHDF5 file format."""

from pathlib import Path

from mpi4py import MPI as _MPI

import numpy as np
import numpy.typing as npt

import basix.ufl
import ufl
from dolfinx import cpp as _cpp

if not _cpp.common.has_hdf5:
    raise ImportError("DOLFINx has not been built with HDF5 support.")

from dolfinx.cpp.io import (
    read_vtkhdf_mesh_float32,
    read_vtkhdf_mesh_float64,
    write_vtkhdf_data,
    write_vtkhdf_mesh,
)
from dolfinx.io.utils import _serendipity_coordinate_element
from dolfinx.mesh import CellType, Mesh

__all__ = ["cell_perm_array", "read_mesh", "write_cell_data", "write_mesh", "write_point_data"]


def read_mesh(
    comm: _MPI.Comm,
    filename: str | Path,
    dtype: npt.DTypeLike = np.float64,
    gdim: int = 3,
    max_facet_to_cell_links: int = 2,
    num_threads: int = 1,
) -> Mesh:
    """Read a mesh from a VTKHDF format file.

    Note:
        Changing `max_facet_to_cell_links` from the default value should
        only be required when working on branching manifolds. Changing this
        value on non-branching meshes will only result in a slower mesh
        partitioning and creation.

    Args:
        comm: An MPI communicator.
        filename: File to read from.
        dtype: Scalar type of mesh geometry (need not match dtype in
            file).
        gdim: Geometric dimension of the mesh.
        max_facet_to_cell_links: Maximum number of cells that can be
            linked to a facet.
        num_threads: Number of threads to use to build mesh. Must be
            greater than 0.
    """
    mesh_cpp: _cpp.mesh.Mesh_float32 | _cpp.mesh.Mesh_float64
    if dtype == np.float64:
        mesh_cpp = read_vtkhdf_mesh_float64(
            comm, str(filename), gdim, max_facet_to_cell_links, num_threads
        )
    elif dtype == np.float32:
        mesh_cpp = read_vtkhdf_mesh_float32(
            comm, str(filename), gdim, max_facet_to_cell_links, num_threads
        )
    else:
        raise ValueError(f"Unsupported mesh geometry dtype: {dtype}.")

    cell_types = mesh_cpp.topology.entity_types[-1]
    if len(cell_types) > 1:
        # FIXME: not yet defined for mixed topology
        domain = None
    else:
        cmap = mesh_cpp.geometry.cmaps[0]
        num_nodes = cmap.dim
        if (cell_types[0] == CellType.quadrilateral and num_nodes == 8) or (
            cell_types[0] == CellType.hexahedron and num_nodes == 20
        ):
            element = basix.ufl.blocked_element(
                _serendipity_coordinate_element(cell_types[0], mesh_cpp.geometry.x.dtype),
                shape=(mesh_cpp.geometry.dim,),
            )
        else:
            element = basix.ufl.element(
                "Lagrange",
                cell_types[0].name,
                cmap.degree,
                basix.LagrangeVariant(cmap.variant),
                shape=(mesh_cpp.geometry.dim,),
                dtype=mesh_cpp.geometry.x.dtype,
            )
        domain = ufl.Mesh(element)
    return Mesh(mesh_cpp, domain)


def write_mesh(filename: str | Path, mesh: Mesh) -> None:
    """Write a mesh to file in VTKHDF format.

    Args:
        filename: File to write to.
        mesh: Mesh.
    """
    write_vtkhdf_mesh(filename, mesh._cpp_object)


def write_point_data(filename: str | Path, mesh: Mesh, data: npt.NDArray, time: float) -> None:
    """Write data at vertices of the mesh.

    Args:
        filename: File to write to.
        mesh: Mesh.
        data: Data at the points of the mesh, local to each process.
        time: Timestamp.
    """
    write_vtkhdf_data("Point", filename, mesh._cpp_object, data, time)  # type: ignore[call-overload]


def write_cell_data(filename: str | Path, mesh: Mesh, data: npt.NDArray, time: float) -> None:
    """Write data at cells of the mesh.

    Args:
        filename: File to write to.
        mesh: Mesh.
        data: Data at the cells of the mesh, local to each process.
        time: Timestamp.
    """
    write_vtkhdf_data("Cell", filename, mesh._cpp_object, data, time)  # type: ignore[call-overload]


def cell_perm_array(cell_type: CellType, num_nodes: int) -> npt.NDArray[np.uint16]:
    """Array for permuting VTK ordering to DOLFINx ordering.

    Args:
        cell_type: DOLFINx cell type.
        num_nodes: Number of nodes in the cell.

    Returns:
        An array ``p`` such that ``a_dolfinx[i] = a_vtk[p[i]]``.

    """
    return _cpp.io.perm_vtk(cell_type, num_nodes)
