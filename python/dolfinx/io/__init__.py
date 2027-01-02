# Copyright (C) 2022 Jørgen S. Dokken
#
# This file is part of DOLFINx (https://www.fenicsproject.org)
#
# SPDX-License-Identifier:    LGPL-3.0-or-later
"""Tools for file input/output (IO)."""

from dolfinx.common import has_adios2, has_hdf5
from dolfinx.io import gmsh
from dolfinx.io.utils import FileMode, VTKFile, distribute_entity_data

__all__ = ["FileMode", "VTKFile", "distribute_entity_data", "gmsh"]

if has_hdf5:
    # XDMFFile and VTKHDF support require HDF5
    from dolfinx.io import vtkhdf
    from dolfinx.io.utils import XDMFFile

    __all__ += ["XDMFFile", "vtkhdf"]

if has_adios2:
    # VTXWriter requires ADIOS2
    from dolfinx.io.utils import VTXMeshPolicy, VTXWriter

    __all__ += ["VTXMeshPolicy", "VTXWriter"]
