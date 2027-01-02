# Copyright (C) 2017-2026 Jack S. Hale, Chris N. Richardson
# and Garth N. Wells
#
# This file is part of DOLFINx (https://www.fenicsproject.org)
#
# SPDX-License-Identifier:    LGPL-3.0-or-later
"""Just-in-time (JIT) compilation using FFCx."""

import builtins
import ctypes
import functools
import json
import os
import sys
import sysconfig
import typing
from collections.abc import Callable
from pathlib import Path

from mpi4py import MPI

import numpy as np

import ffcx
import ffcx.codegeneration.jit
import ufl.core.expr

__all__ = ["ffcx_jit", "get_options", "mpi_jit_decorator"]

_JITOptionValue = Path | bool | int | list[str] | None

DOLFINX_DEFAULT_JIT_OPTIONS: dict[str, tuple[_JITOptionValue, str]] = {
    "cache_dir": (
        os.getenv("XDG_CACHE_HOME", default=Path.home().joinpath(".cache")) / Path("fenics"),
        "Path for storing DOLFINx JIT cache. "
        "Default prefix ~/.cache/ can be changed using XDG_CACHE_HOME environment variable.",
    ),
    "cffi_debug": (False, "CFFI debug mode"),
    "cffi_verbose": (False, "CFFI verbose mode"),
    "cffi_libraries": (None, "Extra libraries to link"),
    "timeout": (10, "Timeout for JIT compilation"),
}


def _default_compile_args() -> list[str]:
    """Return default compiler flags that permit FMA instructions.

    The x86-64 baseline has no fused multiply-add (FMA) instructions, so
    on x86-64 the flags also target the CPU of the machine.
    """
    if sys.platform.startswith("win32"):
        args = ["-O2", "-fp:contract"]
        # MSVC has no equivalent of -march=native, so check for AVX2.
        # -arch:AVX2 also enables FMA. The check is false on Arm64, where
        # FMA is in the baseline.
        PF_AVX2_INSTRUCTIONS_AVAILABLE = 40
        if ctypes.windll.kernel32.IsProcessorFeaturePresent(PF_AVX2_INSTRUCTIONS_AVAILABLE):
            args.append("-arch:AVX2")
        return args

    # Contraction must be requested because GCC disables it for ISO C,
    # e.g. -std=c17.
    args = ["-O2", "-g0", "-ffp-contract=fast"]
    # Exclude other platforms: Arm64 has FMA in the baseline, and
    # -march=native fails for macOS universal2 builds and with GCC on
    # POWER.
    if sysconfig.get_platform().endswith("x86_64"):
        args.append("-march=native")
    return args


DOLFINX_DEFAULT_JIT_OPTIONS["cffi_extra_compile_args"] = (
    _default_compile_args(),
    "Extra compiler arguments to pass to CFFI",
)


def mpi_jit_decorator(
    local_jit: Callable[..., typing.Any], *args: typing.Any, **kwargs: typing.Any
) -> Callable[..., typing.Any]:
    """A decorator for jit compilation.

    Use this function as a decorator to any jit compiler function. In a
    parallel run, this function will first call the jit compilation
    function on the first process. When this is done, and the module is
    in the cache, it will call the jit compiler on the remaining
    processes, which will then use the cached module.
    """

    @functools.wraps(local_jit)
    def mpi_jit(comm: MPI.Intracomm, *args: typing.Any, **kwargs: typing.Any) -> typing.Any:
        # Just call JIT compiler when running in with one rank
        if comm.size == 1:
            return local_jit(*args, **kwargs)

        # Remove possibility of unbound variables
        output = None
        status: int | None = 1  # assume failure
        error: Exception | None = None

        # Compile on rank 0
        is_root = comm.rank == 0
        if is_root:
            try:
                output = local_jit(*args, **kwargs)
                status = 0
            except Exception as e:
                error = e
        else:
            status = None  # placeholder for bcast

        status = comm.bcast(status, root=0)
        if status != 0:
            # Broadcast type name and message, not the exception (may
            # not be picklable), so every rank raises the same type.
            error_type_name, error_str = comm.bcast(
                (type(error).__name__, str(error)) if is_root else None, root=0
            )
            error_type = getattr(builtins, error_type_name, RuntimeError)
            if is_root:
                raise error_type(f"Failed JIT compilation of form: {error_str}") from error
            else:
                raise error_type("JIT compilation failed on rank 0.")

        # Load cache on all other ranks
        if not is_root:
            try:
                status_local = 0
                output = local_jit(*args, **kwargs)
            except Exception as e:
                status_local = 1
                print(f"JIT cache load failed on rank {comm.rank}: {e}", flush=True)
        else:
            status_local = 0  # root already succeeded

        any_fail = comm.allreduce(status_local, op=MPI.MAX)
        if any_fail:
            raise RuntimeError("JIT cache load failed on at least one rank.")

        return output

    # Return the decorated jit function
    return mpi_jit


@functools.cache
def _load_options() -> tuple[dict, dict]:
    """Loads options from JSON files."""
    user_config_file = os.getenv("XDG_CONFIG_HOME", default=Path.home().joinpath(".config")) / Path(
        "dolfinx", "dolfinx_jit_options.json"
    )
    try:
        with open(user_config_file) as f:
            user_options = json.load(f)
    except FileNotFoundError:
        user_options = dict()

    pwd_config_file = Path.cwd().joinpath("dolfinx_jit_options.json")
    try:
        with open(pwd_config_file) as f:
            pwd_options = json.load(f)
    except FileNotFoundError:
        pwd_options = dict()

    return (user_options, pwd_options)


def get_options(priority_options: dict | None = None) -> dict:
    """Return a copy of the merged JIT option values for DOLFINx.

    Args:
        priority_options: Take priority over all other option values
            (see notes).

    Returns:
        dict: Merged option values.

    Note:
        See :func:`ffcx_jit` for user facing documentation.

    """
    options = dict()
    for param, (value, _) in DOLFINX_DEFAULT_JIT_OPTIONS.items():
        options[param] = value

    # NOTE: _load_options uses functools.lru_cache
    user_options, pwd_options = _load_options()

    options.update(user_options)
    options.update(pwd_options)
    if priority_options is not None:
        options.update(priority_options)

    options["cache_dir"] = Path(str(options["cache_dir"])).expanduser()

    return options


@mpi_jit_decorator
def ffcx_jit(
    ufl_object: typing.Any,
    form_compiler_options: dict | None = None,
    jit_options: dict | None = None,
) -> tuple[typing.Any, typing.Any, typing.Any]:
    """Compile UFL object with FFCx and CFFI.

    Args:
        ufl_object: Object to compile, e.g. ``ufl.Form``.
        form_compiler_options: Options used in FFCx compilation of
            this form. Execute ``print(ffcx.options.FFCX_DEFAULT_OPTIONS)``
            to see all available options. Takes priority over all other
            option values.
        jit_options: Options used in CFFI JIT compilation of code
            generated by FFCx. Execute
            ``print(dolfinx.jit.DOLFINX_DEFAULT_JIT_OPTIONS)`` to see all
            available options. The values in the ``jit_options``
            argument take priority over all other option values.

    Returns:
        A three-tuple containing the compiled object, module and a tuple
        containing the header and implementation code.

    Priority ordering of options controlling DOLFINx JIT
    compilation from highest to lowest is:

    -  ``jit_options`` (API, recommended),
    -  ``$PWD/dolfinx_jit_options.json`` (local options),
    -  ``$XDG_CONFIG_HOME/dolfinx/dolfinx_jit_options.json``
       (user options),
    -  default ``DOLFINX_DEFAULT_JIT_OPTIONS`` dictionary in
       :mod:`dolfinx.jit`.

    Priority ordering of options controlling FFCx from highest to
    lowest is:

    -  ``form_compiler_options`` (API, recommended),
    -  ``$PWD/ffcx_options.json`` (local options),
    -  ``$XDG_CONFIG_HOME/ffcx/ffcx_options.json`` (user options),
    -  ``FFCX_DEFAULT_OPTIONS`` in ``ffcx.options``.

    ``$XDG_CONFIG_HOME`` is ``~/.config/`` if the environment variable is
    not set.

    On Windows, the FFCx option ``language`` is changed from ``"C"`` to
    ``"C++"`` for complex scalar types, because the Microsoft compiler
    does not support the C99 complex types.

    For example, ``dolfinx_jit_options.json`` could contain:

    Example::

        { "cffi_extra_compile_args":
            ["-O2", "-march=native", "-ffp-contract=fast"],
          "cffi_verbose": true }

    Note::
        On x86-64, the default compiler flags target the CPU of the
        machine that compiles the kernel. Machines with different CPUs
        can share a JIT cache, as the cache distinguishes kernels that
        target different CPUs. In an MPI job on nodes with different
        CPUs, each kernel is compiled once per type of CPU, and
        compilation that takes longer than ``timeout`` can fail. Replace
        ``-march=native`` by a target that all nodes support, e.g.
        ``-march=x86-64-v3``, to compile each kernel once.

    Note::
        The contents of the ``dolfinx_options.json`` files are cached
        on the first call. Subsequent calls to this function use this
        cache.
    """
    p_ffcx = ffcx.get_options(form_compiler_options)
    p_jit = get_options(jit_options)

    # MSVC does not support the C99 complex types
    if (
        sys.platform.startswith("win32")
        and p_ffcx["language"] == "C"
        and np.issubdtype(p_ffcx["scalar_type"], np.complexfloating)
    ):
        p_ffcx["language"] = "C++"

    # Switch on type and compile, returning cffi object
    if isinstance(ufl_object, ufl.Form):
        r = ffcx.codegeneration.jit.compile_forms([ufl_object], options=p_ffcx, **p_jit)
    elif isinstance(ufl_object, tuple) and isinstance(ufl_object[0], ufl.core.expr.Expr):
        r = ffcx.codegeneration.jit.compile_expressions([ufl_object], options=p_ffcx, **p_jit)
    else:
        raise TypeError(type(ufl_object))

    return (r[0][0], r[1], r[2])
