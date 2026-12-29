# Copyright (C) 2026 Garth N. Wells
#
# This file is part of DOLFINx (https://www.fenicsproject.org)
#
# SPDX-License-Identifier:    LGPL-3.0-or-later
"""Tests for the lazily loaded PETSc C-function bindings in la.petsc."""

import pytest

pytest.importorskip("petsc4py")

_NAMES = ["cffi_utils", "ctypes_utils", "numba_utils"]


@pytest.mark.petsc4py
@pytest.mark.parametrize("name", _NAMES)
def test_la_petsc_kernel_bindings(name):
    """Each binding class is an attribute of la.petsc and listed by dir."""
    import dolfinx.la.petsc

    assert isinstance(getattr(dolfinx.la.petsc, name), type)
    assert name in dolfinx.la.petsc.__all__
    assert name in dir(dolfinx.la.petsc)


@pytest.mark.petsc4py
def test_la_petsc_ctypes_bindings():
    """The ctypes bindings resolve without Numba."""
    from dolfinx.la.petsc import ctypes_utils

    assert ctypes_utils.MatSetValuesLocal.argtypes is not None
    assert ctypes_utils.MatSetValuesBlockedLocal.argtypes is not None


@pytest.mark.petsc4py
def test_la_petsc_cffi_bindings():
    """The CFFI bindings resolve for the configured PETSc scalar types."""
    from dolfinx.la.petsc import cffi_utils

    assert callable(cffi_utils.MatSetValuesLocal)
    assert callable(cffi_utils.MatSetValuesBlockedLocal)


@pytest.mark.petsc4py
def test_la_petsc_unknown_attribute():
    """Names that la.petsc does not define still raise."""
    import dolfinx.la.petsc

    with pytest.raises(AttributeError):
        getattr(dolfinx.la.petsc, "not_a_name")
