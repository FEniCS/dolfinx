"""Unit tests for assembly with kernels generated and compiled as C++."""

# Copyright (C) 2026 Garth N. Wells
#
# This file is part of DOLFINx (https://www.fenicsproject.org)
#
# SPDX-License-Identifier:    LGPL-3.0-or-later

import sys
from pathlib import Path

from mpi4py import MPI

import numpy as np
import pytest

import ufl
from dolfinx import fem, la
from dolfinx.mesh import create_unit_square

complex_mark = pytest.mark.skipif(
    sys.platform.startswith("win32"),
    reason="Complex kernels are always C++ on Windows, so there is no C to compare with",
)


@pytest.mark.parametrize(
    "dtype",
    [
        np.float32,
        np.float64,
        pytest.param(np.complex64, marks=complex_mark),
        pytest.param(np.complex128, marks=complex_mark),
    ],
)
def test_cpp_kernels(dtype, tempdir) -> None:
    """Forms assembled with C and C++ kernels agree."""
    mesh = create_unit_square(MPI.COMM_WORLD, 5, 4, dtype=dtype(0).real.dtype)
    V = fem.functionspace(mesh, ("Lagrange", 2))
    f = fem.Function(V, dtype=dtype)
    f.interpolate(lambda x: 1 + x[0] + x[1] ** 2)
    k = fem.Constant(mesh, dtype(2 + 1j if np.issubdtype(dtype, np.complexfloating) else 2))

    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    n = ufl.FacetNormal(mesh)
    a = k * ufl.exp(f) * ufl.inner(ufl.grad(u), ufl.grad(v)) * ufl.dx
    a += ufl.inner(ufl.jump(u), ufl.avg(v)) * ufl.dS
    L = ufl.inner(ufl.sqrt(f), v) * ufl.dx + ufl.inner(ufl.dot(ufl.grad(f), n), v) * ufl.ds

    # An empty cache, so that the kernels are compiled here
    cache_dir = Path(tempdir)
    jit_options = {"cache_dir": cache_dir, "timeout": 60}

    def assemble(language):
        options = {"language": language}
        a_form, L_form = fem.form(
            [a, L], dtype=dtype, form_compiler_options=options, jit_options=jit_options
        )
        A = fem.assemble_matrix(a_form)
        A.scatter_reverse()
        b = fem.assemble_vector(L_form)
        b.scatter_reverse(la.InsertMode.add)
        return A.data, b.array

    A0, b0 = assemble("C")
    assert len(list(cache_dir.glob("*.cpp"))) == 0
    A1, b1 = assemble("C++")
    assert len(list(cache_dir.glob("*.cpp"))) == 2
    assert np.linalg.norm(A0) > 0 and np.linalg.norm(b0) > 0
    tol = 100 * np.finfo(dtype).eps
    np.testing.assert_allclose(A1, A0, rtol=0, atol=tol * np.abs(A0).max())
    np.testing.assert_allclose(b1, b0, rtol=0, atol=tol * np.abs(b0).max())
