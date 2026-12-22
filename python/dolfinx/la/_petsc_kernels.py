# Copyright (C) 2018-2026 Garth N. Wells, Nathan Sime and Jørgen S. Dokken
#
# This file is part of DOLFINx (https://www.fenicsproject.org)
#
# SPDX-License-Identifier:    LGPL-3.0-or-later
"""Bindings to PETSc C functions for use in compiled kernels.

The classes in this module expose PETSc functions, such as
``MatSetValuesLocal``, through Numba, ctypes and CFFI, for calling from
just-in-time compiled code, e.g. custom assemblers.

Private: the classes are public as attributes of
:mod:`dolfinx.la.petsc`, which imports this module on first access
because the class bodies load the PETSc library.
"""

import ctypes as _ctypes

from petsc4py import PETSc

import numpy as np

import dolfinx
from dolfinx.log import LogLevel, log

if not dolfinx.has_petsc4py:
    raise RuntimeError("DOLFINx has not been built with petsc4py support.")

__all__ = ["cffi_utils", "ctypes_utils", "numba_utils"]


# Symbols resolve through petsc4py's extension module, which links the
# PETSc library
_PETSC_LIB = PETSc.__file__


class numba_utils:
    """Utility attributes for working with Numba and PETSc.

    These attributes are convenience functions for calling PETSc C
    functions from within Numba functions.

    Note:
        `Numba <https://numba.pydata.org/>`_ must be available
        to use these utilities.

    Examples:
        A typical use of these utility functions is::

            import numpy as np
            import numpy.typing as npt
            def set_vals(A: int,
                         m: int, rows: npt.NDArray[PETSc.IntType],
                         n: int, cols: npt.NDArray[PETSc.IntType],
                         data: npt.NDArray[PETSc.ScalarType], mode: int):
                MatSetValuesLocal(A, m, rows.ctypes, n, cols.ctypes,
                                  data.ctypes, mode)
    """

    try:
        import llvmlite.binding as _llvmlite_binding
        import numba as _numba
        import numba.core.types as _numba_types
        import numba.core.typing as _numba_typing

        _llvmlite_binding.load_library_permanently(_PETSC_LIB)

        _int = _numba.from_dtype(PETSc.IntType)
        _scalar = _numba.from_dtype(PETSc.ScalarType)
        _int_ptr = _numba_types.CPointer(_int)
        _scalar_ptr = _numba_types.CPointer(_scalar)
        _MatSetValues_sig = _numba_typing.signature(
            _numba_types.intc,
            _numba_types.uintp,
            _int,
            _int_ptr,
            _int,
            _int_ptr,
            _scalar_ptr,
            _numba_types.intc,
        )
        MatSetValuesLocal = _numba_types.ExternalFunction("MatSetValuesLocal", _MatSetValues_sig)
        """See PETSc `MatSetValuesLocal
        <https://petsc.org/release/manualpages/Mat/MatSetValuesLocal>`_
        documentation."""

        MatSetValuesBlockedLocal = _numba_types.ExternalFunction(
            "MatSetValuesBlockedLocal", _MatSetValues_sig
        )
        """See PETSc `MatSetValuesBlockedLocal
        <https://petsc.org/release/manualpages/Mat/MatSetValuesBlockedLocal>`_
        documentation."""
    except ImportError:
        # numba/llvmlite not installed; numba bindings unavailable
        pass


class ctypes_utils:
    """Utility attributes for working with ctypes and PETSc.

    These attributes are convenience functions for calling PETSc C
    functions, typically from within Numba functions.

    Examples:
        A typical use of these utility functions is::

            import numpy as np
            import numpy.typing as npt
            def set_vals(A: int,
                         m: int, rows: npt.NDArray[PETSc.IntType],
                         n: int, cols: npt.NDArray[PETSc.IntType],
                         data: npt.NDArray[PETSc.ScalarType], mode: int):
                MatSetValuesLocal(A, m, rows.ctypes, n, cols.ctypes,
                                  data.ctypes, mode)
    """

    _lib_ctypes = _ctypes.cdll.LoadLibrary(_PETSC_LIB)

    # Note: ctypes does not have complex types, hence we use void* for
    # scalar data
    _int = np.ctypeslib.as_ctypes_type(PETSc.IntType)
    _MatSetValues_argtypes = [
        _ctypes.c_void_p,
        _int,
        _ctypes.POINTER(_int),
        _int,
        _ctypes.POINTER(_int),
        _ctypes.c_void_p,
        _ctypes.c_int,
    ]

    MatSetValuesLocal = _lib_ctypes.MatSetValuesLocal
    """See PETSc `MatSetValuesLocal
    <https://petsc.org/release/manualpages/Mat/MatSetValuesLocal>`_
    documentation."""
    MatSetValuesLocal.argtypes = _MatSetValues_argtypes

    MatSetValuesBlockedLocal = _lib_ctypes.MatSetValuesBlockedLocal
    """See PETSc `MatSetValuesBlockedLocal
    <https://petsc.org/release/manualpages/Mat/MatSetValuesBlockedLocal>`_
    documentation."""
    MatSetValuesBlockedLocal.argtypes = _MatSetValues_argtypes


class cffi_utils:
    """Utility attributes for working with CFFI (ABI mode) and Numba.

    Registers Numba's complex types with CFFI.

    If PETSc is available, CFFI convenience functions for calling PETSc C
    functions are also created. These are typically called from within
    Numba functions.

    Note:
        `CFFI <https://cffi.readthedocs.io/>`_ and  `Numba
        <https://numba.pydata.org/>`_ must be available to use these
        utilities.

    Examples:
        A typical use of these utility functions is::

            import numpy as np
            import numpy.typing as npt
            def set_vals(A: int,
                         m: int, rows: npt.NDArray[PETSc.IntType],
                         n: int, cols: npt.NDArray[PETSc.IntType],
                         data: npt.NDArray[PETSc.ScalarType], mode: int):
                MatSetValuesLocal(A, m, ffi.from_buffer(rows), n,
                                  ffi.from_buffer(cols),
                                  ffi.from_buffer(data), mode)
    """

    import cffi as _cffi

    _ffi = _cffi.FFI()

    try:
        import numba as _numba
        import numba.core.typing.cffi_utils as _cffi_support

        # Register complex types
        _cffi_support.register_type(_ffi.typeof("float _Complex"), _numba.types.complex64)
        _cffi_support.register_type(_ffi.typeof("double _Complex"), _numba.types.complex128)

    except KeyError:
        # complex types already registered with numba/cffi
        pass
    except ImportError:
        log(
            LogLevel.DEBUG,
            "Could not import numba, so cffi/numba complex types were not registered.",
        )

    try:
        _lib_cffi = _ffi.dlopen(_PETSC_LIB)

        _CTYPES = {
            np.int32: "int32_t",
            np.int64: "int64_t",
            np.float32: "float",
            np.float64: "double",
            np.complex64: "float _Complex",
            np.complex128: "double _Complex",
            np.longlong: "long long",
        }

        _c_int_t = _CTYPES[PETSc.IntType]  # type: ignore
        _c_scalar_t = _CTYPES[PETSc.ScalarType]  # type: ignore
        _MatSetValues_params = (
            f"(void* mat, {_c_int_t} nrow, const {_c_int_t}* irow, {_c_int_t} ncol,"
            f" const {_c_int_t}* icol, const {_c_scalar_t}* y, int addv)"
        )
        _ffi.cdef(
            f"int MatSetValuesLocal{_MatSetValues_params};\n"
            f"int MatSetValuesBlockedLocal{_MatSetValues_params};"
        )

        MatSetValuesLocal = _lib_cffi.MatSetValuesLocal
        """See PETSc `MatSetValuesLocal
        <https://petsc.org/release/manualpages/Mat/MatSetValuesLocal>`_
        documentation."""

        MatSetValuesBlockedLocal = _lib_cffi.MatSetValuesBlockedLocal
        """See PETSc `MatSetValuesBlockedLocal
        <https://petsc.org/release/manualpages/Mat/MatSetValuesBlockedLocal>`_
        documentation."""
    except KeyError:
        # PETSc scalar/index type has no corresponding C type in _CTYPES
        pass
