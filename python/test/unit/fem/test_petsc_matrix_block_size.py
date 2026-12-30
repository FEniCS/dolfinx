# Copyright (C) 2026 Garth N. Wells
#
# This file is part of DOLFINx (https://www.fenicsproject.org)
#
# SPDX-License-Identifier:    LGPL-3.0-or-later
"""Unit tests for assembly into PETSc matrices with various block sizes."""

from mpi4py import MPI

import numpy as np
import pytest

import ufl
from dolfinx.fem import form, functionspace
from dolfinx.mesh import create_unit_square


@pytest.mark.petsc4py
class TestPETScMatrixBlockSize:
    """Test assembly where the matrix and form block sizes differ."""

    @pytest.mark.parametrize("bs0, bs1", [(1, 1), (2, 2), (3, 3), (2, 1), (1, 2)])
    def test_blocked_form_unit_block_size_matrix(self, bs0, bs1):
        """Test assembly of a blocked form into a block size 1 matrix."""
        from petsc4py import PETSc

        from dolfinx.fem.petsc import assemble_matrix, create_matrix

        mesh = create_unit_square(MPI.COMM_WORLD, 5, 4)
        V0 = functionspace(mesh, ("Lagrange", 1, (bs0,)))
        V1 = functionspace(mesh, ("Lagrange", 1, (bs1,)))
        v, u = ufl.TestFunction(V0), ufl.TrialFunction(V1)
        c = ufl.as_matrix([[i + 2 * j + 1 for j in range(bs1)] for i in range(bs0)])
        a = form(ufl.inner(c * u, v) * ufl.dx, dtype=PETSc.ScalarType)

        # A 1x1 block form gives a matrix with block size 1
        A = create_matrix([[a]])
        assert A.getBlockSizes() == (1, 1)
        assemble_matrix(A, a)
        A.assemble()

        # Matrix with the block sizes of the form
        B = assemble_matrix(a)
        B.assemble()
        norm = B.norm()
        assert norm > 0
        B.axpy(-1.0, A, structure=PETSc.Mat.Structure.DIFFERENT_NONZERO_PATTERN)
        eps = np.finfo(PETSc.RealType).eps
        assert B.norm() <= 100 * eps * norm

        A.destroy()
        B.destroy()
