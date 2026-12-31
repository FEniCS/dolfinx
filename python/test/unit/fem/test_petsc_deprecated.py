# Copyright (C) 2026 Garth N. Wells
#
# This file is part of DOLFINx (https://www.fenicsproject.org)
#
# SPDX-License-Identifier:    LGPL-3.0-or-later
"""Tests for deprecated names in fem.petsc."""

import pytest

pytest.importorskip("petsc4py")


@pytest.mark.petsc4py
@pytest.mark.parametrize("name", ["cffi_utils", "ctypes_utils", "numba_utils"])
def test_fem_petsc_kernel_bindings_deprecated(name):
    """The old dolfinx.fem.petsc names warn and forward to la.petsc."""
    import dolfinx.fem.petsc
    import dolfinx.la.petsc

    with pytest.warns(DeprecationWarning, match=f"dolfinx.la.petsc.{name}"):
        alias = getattr(dolfinx.fem.petsc, name)
    assert alias is getattr(dolfinx.la.petsc, name)


@pytest.mark.petsc4py
def test_fem_petsc_unknown_attribute():
    """Names that were never in dolfinx.fem.petsc still raise."""
    import dolfinx.fem.petsc

    with pytest.raises(AttributeError):
        getattr(dolfinx.fem.petsc, "not_a_name")
