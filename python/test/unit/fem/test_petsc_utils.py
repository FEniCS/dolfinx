# Copyright (C) 2026 Garth N. Wells
#
# This file is part of DOLFINx (https://www.fenicsproject.org)
#
# SPDX-License-Identifier:    LGPL-3.0-or-later
"""Tests for the PETSc C-function bindings moved out of fem.petsc."""

import pytest

pytest.importorskip("petsc4py")


@pytest.mark.parametrize("name", ["cffi_utils", "ctypes_utils", "numba_utils"])
def test_fem_petsc_utils_deprecated(name):
    """The old dolfinx.fem.petsc names warn and forward to petsc_utils."""
    import dolfinx.fem.petsc
    import dolfinx.petsc_utils

    with pytest.warns(DeprecationWarning, match=f"dolfinx.petsc_utils.{name}"):
        alias = getattr(dolfinx.fem.petsc, name)
    assert alias is getattr(dolfinx.petsc_utils, name)


def test_fem_petsc_unknown_attribute():
    """Names that were never in dolfinx.fem.petsc still raise."""
    import dolfinx.fem.petsc

    with pytest.raises(AttributeError):
        getattr(dolfinx.fem.petsc, "not_a_name")
