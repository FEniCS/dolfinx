# Copyright (C) 2013-2026 Johan Hake, Jan Blechta, Garth N. Wells,
# Jack S. Hale and Jørgen S. Dokken
#
# This file is part of DOLFINx (https://www.fenicsproject.org)
#
# SPDX-License-Identifier:    LGPL-3.0-or-later
"""Utility functions for finite element computations."""

from __future__ import annotations

import typing

import numpy as np
import numpy.typing as npt

import basix
import basix.ufl
import ufl
from dolfinx import cpp as _cpp
from dolfinx.cpp.fem import build_sparsity_pattern as _build_sparsity_pattern
from dolfinx.cpp.fem import compute_integration_domains as _compute_integration_domains
from dolfinx.cpp.fem import create_interpolation_data as _create_interpolation_data
from dolfinx.cpp.fem import create_sparsity_pattern as _create_sparsity_pattern
from dolfinx.cpp.fem import discrete_curl as _discrete_curl
from dolfinx.cpp.fem import discrete_gradient as _discrete_gradient
from dolfinx.cpp.fem import evaluate_basis_functions as _evaluate_basis_functions
from dolfinx.cpp.fem import interpolation_matrix as _interpolation_matrix
from dolfinx.fem.element import CoordinateElement
from dolfinx.fem.function import FunctionSpace
from dolfinx.geometry import PointOwnershipData as _PointOwnershipData
from dolfinx.la import MatrixCSR as _MatrixCSR
from dolfinx.la import SparsityPattern as _SparsityPattern

if typing.TYPE_CHECKING:
    # 'dolfinx.la.SparsityPattern' is spelled out in the annotations
    # below because a bare 'SparsityPattern' is ambiguous in the
    # generated docs, matching 'dolfinx.cpp.la.SparsityPattern' too.
    # 'dolfinx.la' itself is not imported here: 'dolfinx.mesh' below
    # already binds the 'dolfinx' package name, and 'dolfinx/__init__.py'
    # imports 'la', so 'dolfinx.la.SparsityPattern' resolves without a
    # second, conflicting import style for the same module.
    import dolfinx.mesh
    from dolfinx.cpp.fem import IntegralType as IntegralType


def create_sparsity_pattern(a: dolfinx.fem.forms.Form) -> dolfinx.la.SparsityPattern:
    """Create a sparsity pattern from a bilinear form.

    Args:
        a: Bilinear form to build a sparsity pattern for.

    Returns:
        Sparsity pattern for the form ``a``.

    Note:
        The pattern is not finalised, i.e. the caller is responsible for
        calling :meth:`SparsityPattern.finalize
        <dolfinx.la.SparsityPattern.finalize>`.
    """
    return _SparsityPattern(_create_sparsity_pattern(a._cpp_object))


def build_sparsity_pattern(pattern: dolfinx.la.SparsityPattern, a: dolfinx.fem.forms.Form) -> None:
    """Build a sparsity pattern from a bilinear form.

    Args:
        pattern: The sparsity pattern to add to. The form's local dof
            indices are inserted as block indices of its input index maps.
        a: Bilinear form to build a sparsity pattern for.

    Raises:
        ValueError: If an argument space is a subspace of a blocked
            space whose index map is an input index map of ``pattern``.

    Note:
        The pattern is not finalised, i.e. the caller is responsible for
        calling :meth:`SparsityPattern.finalize
        <dolfinx.la.SparsityPattern.finalize>`.
    """
    _build_sparsity_pattern(pattern._cpp_object, a._cpp_object)


def create_interpolation_data(
    V_to: FunctionSpace,
    V_from: FunctionSpace,
    cells: npt.NDArray[np.int32],
    padding: float = 1e-14,
    allow_extrapolation: bool = True,
) -> _PointOwnershipData:
    """Generate data for interpolating functions on different meshes.

    Args:
        V_to: Function space to interpolate into.
        V_from: Function space to interpolate from.
        cells: Indices of the cells associated with `V_to` on which to
            interpolate into.
        padding: Absolute padding applied to the bounding box of each
            cell in `V_from`'s mesh before searching for candidate
            cells. Increasing ``padding`` increases the number of
            cells considered as candidates for an interpolation point;
            it does not by itself decide whether a point with no
            actually-containing cell is assigned an owner, which is
            controlled by ``allow_extrapolation``.
        allow_extrapolation: If ``True`` (default), a point from
            `V_to`'s mesh not actually contained in any candidate cell
            of `V_from`'s mesh is instead assigned the candidate cell
            closest to it (relevant e.g. if the two meshes do not fully
            overlap). If ``False``, such points are left unowned.

    Returns:
        Data needed to interpolation functions defined on function
        spaces on the meshes.
    """
    match V_to.mesh._cpp_object.geometry, V_to.element._cpp_object, V_from.mesh._cpp_object:
        case (
            _cpp.mesh.Geometry_float32() as geometry0,
            _cpp.fem.FiniteElement_float32() as element0,
            _cpp.mesh.Mesh_float32() as mesh1,
        ):
            return _PointOwnershipData(
                _create_interpolation_data(
                    geometry0, element0, mesh1, cells, padding, allow_extrapolation
                )
            )
        case (
            _cpp.mesh.Geometry_float64() as geometry0,
            _cpp.fem.FiniteElement_float64() as element0,
            _cpp.mesh.Mesh_float64() as mesh1,
        ):
            return _PointOwnershipData(
                _create_interpolation_data(
                    geometry0, element0, mesh1, cells, padding, allow_extrapolation
                )
            )
        case _:
            raise TypeError(
                "create_interpolation_data requires V_to and V_from to have the same dtype."
            )


def evaluate_basis_functions(
    V: FunctionSpace,
    x: npt.ArrayLike,
    cells: npt.ArrayLike,
    tol: float = 1e-6,
    maxit: int = 15,
) -> npt.NDArray[np.floating]:
    """Evaluate basis functions at physical points in the supplied cells.

    Basis values are pushed forward to the physical cell. Entry
    ``[p, j, :]`` of the returned array holds the value at point ``p`` of
    the basis function for dof ``V.dofmap.cell_dofs(cells[p])[j]``. For a
    blocked space, the function evaluates the basis of one block.

    Note:
        ``V`` must not be a mixed or quadrature space. For a mixed space,
        evaluate each subspace.

    Args:
        V: Function space on a mesh with a single cell type.
        x: Physical coordinates with shape ``(num_points, 3)``, or
            ``(3,)`` for one point. Evaluation uses the first
            ``V.mesh.geometry.dim`` entries of each point.
        cells: Local cell indices, one per point. Owned and ghost cell
            indices are accepted. A single index is valid for one point.
            A negative index gives zero basis values for that point.
        tol: Threshold for the norm of the Newton update in reference
            coordinates, used for non-affine pull-backs.
        maxit: Maximum Newton iterations per point for non-affine
            pull-backs.

    Returns:
        An array in the mesh geometry dtype with shape ``(num_points,
        num_basis_functions, value_size)``. The last two axes index the
        basis functions and physical value components of one block.

    Raises:
        ValueError: If ``x`` or ``cells`` has the wrong shape, if they
            hold different numbers of points, or if ``V`` is a mixed or
            quadrature space.
        IndexError: If a cell index is out of range for the mesh.
        RuntimeError: If a non-affine pull-back fails to converge.
    """
    _x = np.asarray(x, dtype=V.mesh.geometry.x.dtype)
    if _x.ndim >= 3:
        raise ValueError("x must be a 1D or 2D array of points.")
    _x = (
        _x.reshape(-1, 3)
        if _x.size == 0
        else np.reshape(_x, (_x.shape[0] if _x.ndim == 2 else 1, -1))
    )
    if _x.shape[1] != 3:
        raise ValueError("Coordinate(s) for basis evaluation must have length 3.")
    _cells = np.asarray(cells, dtype=np.int32)
    if _cells.ndim >= 2:
        raise ValueError("cells must be a 1D array of cell indices.")
    _cells = np.reshape(_cells, _cells.shape[0] if _cells.ndim == 1 else 1)
    if V.element.needs_dof_transformations:
        V.mesh.topology.create_cell_permutations()
    return _evaluate_basis_functions(V._cpp_object, _x, _cells, tol, maxit)


def discrete_curl(V0: FunctionSpace, V1: FunctionSpace) -> _MatrixCSR:
    """Assemble a discrete curl operator.

    The discrete curl operator interpolates the curl of H(curl) finite
    element function into a H(div) space.

    Args:
        V0: H1(curl) space to interpolate the curl from.
        V1: H(div) space to interpolate into.

    Returns:
        Discrete curl operator.
    """
    match V0._cpp_object, V1._cpp_object:
        case (
            _cpp.fem.FunctionSpace_float32() as cpp_V0,
            _cpp.fem.FunctionSpace_float32() as cpp_V1,
        ):
            return _MatrixCSR(_discrete_curl(cpp_V0, cpp_V1))
        case (
            _cpp.fem.FunctionSpace_float64() as cpp_V0,
            _cpp.fem.FunctionSpace_float64() as cpp_V1,
        ):
            return _MatrixCSR(_discrete_curl(cpp_V0, cpp_V1))
        case _:
            raise TypeError("discrete_curl requires V0 and V1 to have the same dtype.")


def discrete_gradient(space0: FunctionSpace, space1: FunctionSpace) -> _MatrixCSR:
    """Assemble a discrete gradient operator.

    The discrete gradient operator interpolates the gradient of a H1
    finite element function into a H(curl) space. It is assumed that the
    H1 space uses an identity map and the H(curl) space uses a covariant
    Piola map.

    Args:
        space0: H1 space to interpolate the gradient from.
        space1: H(curl) space to interpolate into.

    Returns:
        Discrete gradient operator.
    """
    match space0._cpp_object, space1._cpp_object:
        case (
            _cpp.fem.FunctionSpace_float32() as cpp_space0,
            _cpp.fem.FunctionSpace_float32() as cpp_space1,
        ):
            return _MatrixCSR(_discrete_gradient(cpp_space0, cpp_space1))
        case (
            _cpp.fem.FunctionSpace_float64() as cpp_space0,
            _cpp.fem.FunctionSpace_float64() as cpp_space1,
        ):
            return _MatrixCSR(_discrete_gradient(cpp_space0, cpp_space1))
        case _:
            raise TypeError("discrete_gradient requires space0 and space1 to have the same dtype.")


def interpolation_matrix(space0: FunctionSpace, space1: FunctionSpace) -> _MatrixCSR:
    """Create interpolation matrix between spaces on the same mesh.

    Args:
        space0: space to interpolate from.
        space1: space to interpolate into.

    Returns:
        Interpolation matrix.

    Note:
        The returned matrix is not finalised, i.e. ghost values are not
        accumulated.
    """
    match space0._cpp_object, space1._cpp_object:
        case (
            _cpp.fem.FunctionSpace_float32() as cpp0,
            _cpp.fem.FunctionSpace_float32() as cpp1,
        ):
            return _MatrixCSR(_interpolation_matrix(cpp0, cpp1))
        case (
            _cpp.fem.FunctionSpace_float64() as cpp0,
            _cpp.fem.FunctionSpace_float64() as cpp1,
        ):
            return _MatrixCSR(_interpolation_matrix(cpp0, cpp1))
        case _:
            raise TypeError(
                "interpolation_matrix requires space0 and space1 to have the same dtype."
            )


def compute_integration_domains(
    integral_type: IntegralType,
    topology: dolfinx.mesh.Topology,
    entities: np.ndarray,
) -> npt.NDArray[np.int32]:
    """Compute the integration data of a list of entities.

    For each owned entity in ``entities``, the data is

    - ``IntegralType.cell``: the cell,
    - ``IntegralType.interior_facet``: ``(cell0, local_facet0, cell1,
      local_facet1)`` for the two cells of the facet,
    - ``IntegralType.exterior_facet``, ``IntegralType.ridge`` and
      ``IntegralType.vertex``: ``(cell, local_entity)`` for the first
      cell of the entity.

    Cell and entity indices are local to the process. ``local_facet``
    and ``local_entity`` are the index of the entity among the entities
    of the cell. Ghost entities are skipped, and for
    ``IntegralType.interior_facet`` so are facets with one cell. The
    data is typically passed as ``subdomains`` to
    {py:func}`dolfinx.fem.create_form`.

    Args:
        integral_type: Integral type.
        topology: Mesh topology.
        entities: Indices (local to the process) of the cells, facets,
            ridges or vertices to integrate over, depending on
            ``integral_type``.

    Returns:
        Flattened integration data of the owned entities, in the order
        of ``entities``.

    Raises:
        RuntimeError: If the entity-to-cell or cell-to-entity
            connectivity of ``topology`` has not been computed, for any
            ``integral_type`` except ``IntegralType.cell``.
        ValueError: For ``IntegralType.interior_facet``, if an owned
            facet with one cell is shared with another process, i.e. the
            mesh was not created with the shared-facet ghost mode.
    """
    return _compute_integration_domains(integral_type, topology._cpp_object, entities)


def interpolate_geometry(
    msh: dolfinx.mesh.Mesh, cmap: CoordinateElement, num_threads: int = 1
) -> dolfinx.mesh.Mesh:
    """From a mesh create a mesh with geometry interpolated into cmap.

    Useful for creating a higher-order mesh from a lower-order one for
    computation, or vice-versa, for IO.

    If ``cmap`` is discontinuous, the new geometry is discontinuous: each
    cell has its own coordinate nodes, which are not shared with
    neighbouring cells, so cell geometries can be moved independently of
    each other. This is required, e.g., for periodic meshes.

    Note:
        The topology is shared between ``msh`` and the returned mesh.

    Note:
        A discontinuous geometry has no coordinate degrees-of-freedom
        associated with the sub-entities of a cell, so functions that
        extract the geometry of a sub-entity, e.g.
        :func:`dolfinx.mesh.entities_to_geometry`, do not support it.

    Args:
        msh: Input mesh.
        cmap: Coordinate element for the new geometry.
        num_threads: Number of threads to use to create the new geometry
            dofmap. Must be >= 1. The new coordinates are computed on
            one thread.

    Returns:
        A new mesh with geometry in ``cmap``.
    """
    import dolfinx.mesh as _mesh  # lazy to avoid circular import

    new_msh: _cpp.mesh.Mesh_float32 | _cpp.mesh.Mesh_float64
    match msh._cpp_object, cmap._cpp_object:
        case (
            _cpp.mesh.Mesh_float32() as cpp_msh,
            _cpp.fem.CoordinateElement_float32() as cpp_cmap,
        ):
            new_msh = _cpp.fem.interpolate_geometry(cpp_msh, cpp_cmap, num_threads)
        case (
            _cpp.mesh.Mesh_float64() as cpp_msh,
            _cpp.fem.CoordinateElement_float64() as cpp_cmap,
        ):
            new_msh = _cpp.fem.interpolate_geometry(cpp_msh, cpp_cmap, num_threads)
        case _:
            raise TypeError("interpolate_geometry requires msh and cmap to have the same dtype.")
    new_cmap = new_msh.geometry.cmaps[0]
    domain = ufl.Mesh(
        basix.ufl.element(
            "Lagrange",
            _mesh.to_string(new_msh.topology.cell_type),
            new_cmap.degree,
            basix.LagrangeVariant(new_cmap.variant),
            discontinuous=new_cmap.is_discontinuous,
            shape=(new_msh.geometry.dim,),
            dtype=new_msh.geometry.x.dtype,
        )
    )
    return _mesh.Mesh(new_msh, domain)
