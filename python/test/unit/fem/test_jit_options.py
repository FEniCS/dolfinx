# Copyright (C) 2026 Garth N. Wells
#
# This file is part of DOLFINx (https://www.fenicsproject.org)
#
# SPDX-License-Identifier:    LGPL-3.0-or-later
"""Unit tests for the JIT options."""

import sys

from mpi4py import MPI

import numpy as np

import ufl
from dolfinx import fem
from dolfinx.jit import DOLFINX_DEFAULT_JIT_OPTIONS
from dolfinx.mesh import create_unit_cube


def test_default_compile_args(tempdir):
    """The compiler accepts the default flags, and they preserve results.

    CI overrides the default flags to compile faster, so other tests do
    not use them.
    """
    mesh = create_unit_cube(MPI.COMM_WORLD, 2, 2, 2, dtype=np.float64)
    V = fem.functionspace(mesh, ("Lagrange", 2))
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    a = (ufl.inner(ufl.grad(u), ufl.grad(v)) + ufl.inner(u, v)) * ufl.dx

    default, _ = DOLFINX_DEFAULT_JIT_OPTIONS["cffi_extra_compile_args"]
    unoptimised = ["/Od"] if sys.platform.startswith("win32") else ["-O0"]
    A, A_ref = (
        fem.assemble_matrix(
            fem.form(
                a,
                dtype=np.float64,
                jit_options={"cffi_extra_compile_args": args, "cache_dir": tempdir},
            )
        ).data
        for args in (default, unoptimised)
    )
    # Fused multiply-add changes the rounding
    np.testing.assert_allclose(A, A_ref, rtol=0, atol=1e-12 * np.abs(A_ref).max())
