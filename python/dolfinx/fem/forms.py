# Copyright (C) 2017-2026 Chris N. Richardson, Garth N. Wells,
# Michal Habera, Jørgen S. Dokken, Jack S. Hale and Jose Fernandez
#
# This file is part of DOLFINx (https://www.fenicsproject.org)
#
# SPDX-License-Identifier:    LGPL-3.0-or-later
"""Finite element forms."""

from __future__ import annotations

import collections
import types
import typing
from collections.abc import Sequence
from dataclasses import dataclass

from mpi4py import MPI

import numpy as np
import numpy.typing as npt

import ffcx
import ufl.algorithms
from dolfinx import cpp as _cpp
from dolfinx import default_scalar_type, jit
from dolfinx.fem import IntegralType
from dolfinx.fem.function import Constant, Function, FunctionSpace
from dolfinx.typing import Scalar

if typing.TYPE_CHECKING:
    # import dolfinx.mesh just when doing type checking to avoid
    # circular import
    from dolfinx.mesh import EntityMap as _EntityMap
    from dolfinx.mesh import Mesh, MeshTags


class Form(typing.Generic[Scalar]):
    """A finite element form."""

    # Matched-precision built-ins (geometry == real scalar part). Public:
    # extend with additional (scalar, geometry) dtype pairs as needed.
    cpp_types: typing.ClassVar[
        dict[
            tuple[np.dtype, np.dtype],
            type[_cpp.fem.Form_float32]
            | type[_cpp.fem.Form_float64]
            | type[_cpp.fem.Form_complex64]
            | type[_cpp.fem.Form_complex128],
        ]
    ] = {
        (np.dtype(np.float32), np.dtype(np.float32)): _cpp.fem.Form_float32,
        (np.dtype(np.float64), np.dtype(np.float64)): _cpp.fem.Form_float64,
        (np.dtype(np.complex64), np.dtype(np.float32)): _cpp.fem.Form_complex64,
        (np.dtype(np.complex128), np.dtype(np.float64)): _cpp.fem.Form_complex128,
    }
    _cpp_object: (
        _cpp.fem.Form_complex64
        | _cpp.fem.Form_complex128
        | _cpp.fem.Form_float32
        | _cpp.fem.Form_float64
    )
    _mesh: Mesh
    _spaces: tuple[FunctionSpace, ...]
    _code: str | list[str] | None

    def __init__(
        self,
        form: _cpp.fem.Form_complex64
        | _cpp.fem.Form_complex128
        | _cpp.fem.Form_float32
        | _cpp.fem.Form_float64,
        msh: Mesh,
        spaces: list[FunctionSpace],
        ufcx_form: typing.Any = None,
        code: str | list[str] | None = None,
        module: types.ModuleType | list[types.ModuleType] | None = None,
    ):
        """Initialize a finite element form.

        Note:
            Forms should normally be constructed using :func:`form` and
            not using this class initialiser. This class is combined
            with different base classes that depend on the scalar type
            used in the Form.

        Args:
            form: Compiled form object.
            msh: Mesh that form is defined on.
            spaces: Function spaces that the form arguments are defined
                on, one per argument.
            ufcx_form: UFCx form.
            code: Form C++ code.
            module: CFFI module.
        """
        self._cpp_object = form
        self._mesh = msh
        self._spaces = tuple(spaces)
        self._code = code
        self._ufcx_form = ufcx_form
        self._module = module

    @property
    def ufcx_form(self) -> typing.Any:
        """The compiled ufcx_form object."""
        return self._ufcx_form

    @property
    def code(self) -> str | list[str] | None:
        """C code strings."""
        return self._code

    @property
    def module(self) -> types.ModuleType | list[types.ModuleType] | None:
        """The CFFI module."""
        return self._module

    @property
    def rank(self) -> int:
        """Rank of this form."""
        return self._cpp_object.rank

    @property
    def function_spaces(self) -> tuple[FunctionSpace, ...]:
        """Function spaces on which this form is defined."""
        return self._spaces

    @property
    def dtype(self) -> np.dtype:
        """Scalar type of this form."""
        return np.dtype(self._cpp_object.dtype)

    @property
    def mesh(self) -> Mesh:
        """Mesh on which this form is defined."""
        return self._mesh

    @property
    def integral_types(self) -> set[IntegralType]:
        """Integral types in the form."""
        return self._cpp_object.integral_types

    def num_integrals(self, integral_type: IntegralType, kernel_index: int) -> int:
        """Number of integrals of a given type for a specific cell type.

        Args:
            integral_type: The type of integral to count.
            kernel_index: In the case of mixed topology, we have a kernel
                per cell type. For single-cell type meshes, this is zero.
        """
        return self._cpp_object.num_integrals(integral_type, kernel_index)


def get_integration_domains(
    integral_type: IntegralType,
    subdomain: MeshTags | list[tuple[int, np.ndarray]] | None,
    subdomain_ids: list[int],
) -> list[tuple[int, np.ndarray]]:
    """Get integration domains from subdomain data.

    The subdomain data is a MeshTags object consisting of markers, or
    ``None``. If it is ``None``, we do not pack any integration
    entities. Integration domains are defined as a list of tuples, where
    each input ``subdomain_ids`` is mapped to an array of integration
    entities, where an integration entity for a cell integral is the
    list of cells. For an exterior facet integral each integration
    entity is a tuple ``(cell_index, local_facet_index)``. For an
    interior facet integral each integration entity is a tuple
    ``(cell_index0, local_facet_index0, cell_index1,
    local_facet_index1)``. Where the first cell-facet pair is the
    ``'+'`` restriction, the second the ``'-'`` restriction.

    Args:
        integral_type: The type of integral to pack integration
            entities for.
        subdomain: A MeshTag with markers or manually specified
            integration domains.
        subdomain_ids: List of ids to integrate over.

    Returns:
        A list of entities to integrate over. For cell integrals, this is a
        list of cells. For exterior facet integrals, this is a list of
        (cell, local_facet) pairs. For interior facet integrals, this is a
        list of (cell0, local_facet0, cell1, local_facet1) tuples.
    """
    if subdomain is None:
        return []
    else:
        domains = []
        if not isinstance(subdomain, list):
            topology = subdomain.topology
            tdim = topology.dim
            # Only assigned when needed below, but declared unconditionally
            # so the type checker can see it is always bound.
            exterior_facets = np.empty(0, dtype=np.int32)
            if integral_type in (IntegralType.exterior_facet, IntegralType.interior_facet):
                topology.create_connectivity(tdim - 1, tdim)
                topology.create_connectivity(tdim, tdim - 1)

            if integral_type is IntegralType.ridge:
                topology.create_connectivity(tdim - 2, tdim)
                topology.create_connectivity(tdim, tdim - 2)

            if integral_type is IntegralType.peak:
                topology.create_connectivity(tdim - 3, tdim)
                topology.create_connectivity(tdim, tdim - 3)

            # Special handling for exterior facets, compared to other
            # one-sided entity integrals
            if integral_type is IntegralType.exterior_facet:
                exterior_facets = _cpp.mesh.exterior_facet_indices(topology._cpp_object)

            # Compute integration domains only for each subdomain id in
            # the integrals. If a process has no integral entities,
            # insert an empty array.
            for id in subdomain_ids:
                entities = subdomain.find(id)
                if integral_type is IntegralType.exterior_facet:
                    # Compute intersection of tag an exterior facets
                    entities = np.intersect1d(entities, exterior_facets)

                integration_entities = _cpp.fem.compute_integration_domains(
                    integral_type,
                    topology._cpp_object,
                    entities,
                )
                domains.append((id, integration_entities))
            return [(s[0], np.array(s[1])) for s in domains]
        else:
            return [(s[0], np.array(s[1])) for s in sorted(subdomain)]


def form_cpp_class(
    dtype: npt.DTypeLike,
) -> (
    type[_cpp.fem.Form_float32]
    | type[_cpp.fem.Form_float64]
    | type[_cpp.fem.Form_complex64]
    | type[_cpp.fem.Form_complex128]
):
    """Look up the wrapped C++ ``Form`` class for a given scalar type.

    DOLFINx's C++ ``Form`` is templated on the scalar type and, for
    complex scalars, on the geometry (coordinate) type. This resolves
    ``dtype`` to the matching entry in :attr:`Form.cpp_types`, using
    matched precision between the scalar and geometry types, e.g.
    ``np.complex64`` maps to the class with ``np.float32`` geometry
    and ``np.complex128`` to the class with ``np.float64`` geometry.

    Args:
        dtype: Scalar type of the required form class, e.g.
            ``np.float64`` or ``np.complex128``.

    Returns:
        Wrapped C++ form class matching ``dtype``.

    Raises:
        KeyError: If ``dtype`` is not one of the supported scalar
            types (``np.float32``, ``np.float64``, ``np.complex64``,
            ``np.complex128``).

    Note:
        This function is for advanced usage, typically when writing
        custom kernels using Numba or C.
    """
    # Geometry is the real part of the scalar type (matched precision).
    scalar_dtype = np.dtype(dtype)
    return Form.cpp_types[scalar_dtype, scalar_dtype.type(0).real.dtype]


_ufl_to_dolfinx_domain = {
    "cell": IntegralType.cell,
    "exterior_facet": IntegralType.exterior_facet,
    "interior_facet": IntegralType.interior_facet,
    "ridge": IntegralType.ridge,
    "peak": IntegralType.peak,
}


def _check_single_valued_on_ridges_and_peaks(
    form: ufl.Form, entity_maps: Sequence[_cpp.mesh.EntityMap]
) -> None:
    """Reject ridge/peak integrals that are not well defined.

    Computed integration entities (no subdomain data, a
    :class:`MeshTags <dolfinx.mesh.MeshTags>`, or the ``"everywhere"``
    integral) pair each ridge/peak with the first cell attached to it.
    The integrand must then be single-valued on the entity, see
    :func:`ufl.algorithms.check_single_valued`. A submesh of the
    integration domain with the same topological dimension may not hold
    that cell, so any quantity on it is multi-valued.

    Explicit ``(cell, local_entity)`` integration entities with an
    integer subdomain id fix the cell and are not checked.

    Args:
        form: UFL form to check.
        entity_maps: Entity maps passed with the form.

    Raises:
        ValueError: If a ridge/peak integral over computed integration
            entities has an integrand that is not single-valued on them.
    """
    from dolfinx.mesh import _mesh_from_ufl_domain

    for integral_type, codim in (("ridge", 2), ("peak", 3)):
        for integral in form.integrals_by_type(integral_type):
            # Explicit (cell, local_entity) pairs fix the cell. The
            # "everywhere" integral uses computed entities even when
            # explicit ones are given for other ids.
            fixed_cells = (
                isinstance(integral.subdomain_data(), list)
                and integral.subdomain_id() != "everywhere"
            )
            if fixed_cells:
                continue
            domain = integral.ufl_domain()
            tdim = domain.topological_dimension
            topology = _mesh_from_ufl_domain(domain).topology._cpp_object
            partial_domains = []
            for d in ufl.domain.extract_domains(integral.integrand()):
                if not isinstance(d, ufl.Mesh) or d == domain:
                    continue
                # Cells of d map one-to-one to cells of the integration
                # mesh
                same_dim = d.topological_dimension == tdim
                # d is a submesh of the integration mesh, so it may lack
                # the cell an entity is paired with
                d_topology = _mesh_from_ufl_domain(d).topology._cpp_object
                is_submesh = any(
                    emap.topology is topology and emap.sub_topology is d_topology
                    for emap in entity_maps
                )
                if same_dim and is_submesh:
                    partial_domains.append(d)
            try:
                ufl.algorithms.check_single_valued(
                    integral.integrand(), tdim - codim, partial_domains
                )
            except ValueError as e:
                raise ValueError(
                    f"In a '{integral_type}' integral: {e} Pass explicit (cell, local_entity) "
                    "integration entities as subdomain data, with an integer subdomain id, to "
                    "fix the cell."
                ) from None


def mixed_topology_form(
    forms: Sequence[ufl.Form],
    dtype: npt.DTypeLike = default_scalar_type,
    form_compiler_options: dict | None = None,
    jit_options: dict | None = None,
    jit_comm: MPI.Intracomm | None = None,
    entity_maps: Sequence[_EntityMap] | None = None,
) -> Form:
    """Create a mixed-topology from an array of Forms.

    # FIXME: This function is a temporary hack for mixed-topology
    meshes. # It is needed because UFL does not know about
    mixed-topology meshes, # so we need to pass a list of forms for each
    cell type.

    Args:
        forms: A list of UFL forms. Each form should be the same, just
            defined on different cell types.
        dtype: Scalar type to use for the compiled form.
        form_compiler_options: See :func:`ffcx_jit <dolfinx.jit.ffcx_jit>`
        jit_options: See :func:`ffcx_jit <dolfinx.jit.ffcx_jit>`.
        jit_comm: MPI communicator used when compiling the form. If
          ``None``, then ``form.mesh.comm``.
        entity_maps: If any trial functions, test functions, or
            coefficients in the form are not defined over the same mesh
            as the integration domain (the domain associated with the
            measure), `entity_maps` must be supplied. For each mesh in
            the form, there should be an entity map relating entities in
            that mesh to the integration domain mesh.

    Returns:
        Compiled finite element Form.
    """
    if form_compiler_options is None:
        form_compiler_options = dict()

    form_compiler_options["scalar_type"] = dtype

    # Extract subdomain data from UFL form
    sd = next(iter(forms)).subdomain_data()
    (domain,) = list(sd.keys())  # Assuming single domain

    # Check that subdomain data for each integral type is the same
    for data in sd.get(domain).values():
        if not all(d is data[0] for d in data if d is not None):
            raise ValueError("Subdomain data must be the same for each integral type.")

    for form in forms:
        _check_single_valued_on_ridges_and_peaks(form, [])

    from dolfinx.mesh import _mesh_from_ufl_domain

    msh = _mesh_from_ufl_domain(domain)
    comm = msh.comm if jit_comm is None else jit_comm

    # Geometry type is fixed by the mesh.
    ftype = Form.cpp_types[np.dtype(dtype), msh.geometry.x.dtype]

    ufcx_forms = []
    modules = []
    codes = []
    for form in forms:
        ufcx_form, module, code = jit.ffcx_jit(
            comm,
            form,
            form_compiler_options=form_compiler_options,
            jit_options=jit_options,
        )
        ufcx_forms.append(ufcx_form)
        modules.append(module)
        codes.append(code)

    # In a mixed-topology mesh, each form has the same function space,
    # so we can extract it from any of them
    spaces = [arg.ufl_function_space() for arg in form.arguments()]

    # TODO coeffs, constants, subdomains, entity_maps
    f = ftype(
        [
            int(module.ffi.cast("uintptr_t", module.ffi.addressof(ufcx_form)))
            for ufcx_form, module in zip(ufcx_forms, modules, strict=True)
        ],
        [V._cpp_object for V in spaces],
        [],
        [],
        {},
        [],
        typing.cast(typing.Any, msh._cpp_object),
    )
    return Form(f, msh, spaces, ufcx_forms, codes, modules)


@typing.overload
def form(
    form: None,
    dtype: npt.DTypeLike = default_scalar_type,
    form_compiler_options: dict | None = None,
    jit_options: dict | None = None,
    jit_comm: MPI.Intracomm | None = None,
    entity_maps: Sequence[_EntityMap] | None = None,
) -> None: ...
@typing.overload
def form(
    form: ufl.Form | ufl.ZeroBaseForm,
    dtype: npt.DTypeLike = default_scalar_type,
    form_compiler_options: dict | None = None,
    jit_options: dict | None = None,
    jit_comm: MPI.Intracomm | None = None,
    entity_maps: Sequence[_EntityMap] | None = None,
) -> Form: ...
@typing.overload
def form(
    form: Sequence[ufl.Form | ufl.ZeroBaseForm | None],
    dtype: npt.DTypeLike = default_scalar_type,
    form_compiler_options: dict | None = None,
    jit_options: dict | None = None,
    jit_comm: MPI.Intracomm | None = None,
    entity_maps: Sequence[_EntityMap] | None = None,
) -> list[Form | None]: ...
@typing.overload
def form(
    form: Sequence[Sequence[ufl.Form | ufl.ZeroBaseForm | None]],
    dtype: npt.DTypeLike = default_scalar_type,
    form_compiler_options: dict | None = None,
    jit_options: dict | None = None,
    jit_comm: MPI.Intracomm | None = None,
    entity_maps: Sequence[_EntityMap] | None = None,
) -> list[list[Form | None]]: ...
def form(
    form: ufl.Form
    | ufl.ZeroBaseForm
    | Sequence[ufl.Form | ufl.ZeroBaseForm | None]
    | Sequence[Sequence[ufl.Form | ufl.ZeroBaseForm | None]]
    | None,
    dtype: npt.DTypeLike = default_scalar_type,
    form_compiler_options: dict | None = None,
    jit_options: dict | None = None,
    jit_comm: MPI.Intracomm | None = None,
    entity_maps: Sequence[_EntityMap] | None = None,
) -> Form | list[Form | None] | list[list[Form | None]] | None:
    """Create a Form or list of Forms.

    Args:
        form: A UFL form, or a nested sequence of UFL forms (e.g. for
            a block form). Any entry may be ``None``, e.g. to indicate
            a zero block in a block form; each ``None`` entry is
            returned as ``None`` in the corresponding position of the
            result, rather than being compiled.
        dtype: Scalar type to use for the compiled form.
        form_compiler_options: See :func:`ffcx_jit <dolfinx.jit.ffcx_jit>`
        jit_options: See :func:`ffcx_jit <dolfinx.jit.ffcx_jit>`.
        jit_comm: MPI communicator used when compiling the form. If
          `None`, then `form.mesh.comm`.
        entity_maps: If any trial functions, test functions, or
            coefficients in the form are not defined over the same mesh
            as the integration domain (the domain associated with the
            measure), `entity_maps` must be supplied. For each mesh in
            the form, there should be an entity map relating entities in
            that mesh to the integration domain mesh.

    Returns:
        Compiled finite element Form.

    Raises:
        ValueError: If a ridge (``dr``) or peak (``dp``) integral whose
            integration entities are computed automatically (from a
            :class:`MeshTags <dolfinx.mesh.MeshTags>` or no subdomain
            data) has an argument or coefficient that is not
            single-valued on the integration entities, i.e. not in an
            H1-conforming space. Each ridge/peak is then evaluated in
            one arbitrary attached cell. Pass explicit ``(cell,
            local_entity)`` integration entities as subdomain data to
            fix the cell instead.

    Note:
        This function is responsible for the compilation of a UFL form
        (using FFCx) and attaching coefficients and domains specific
        data to the underlying C++ form. It dynamically create a
        :class:`Form` instance with an appropriate base class for the
        scalar type, e.g. :func:`_cpp.fem.Form_float64`.
    """
    if form_compiler_options is None:
        form_compiler_options = dict()

    form_compiler_options["scalar_type"] = dtype

    if entity_maps is None:
        _entity_maps = []
    else:
        _entity_maps = [entity_map._cpp_object for entity_map in entity_maps]

    def _form(form: ufl.Form) -> Form:
        """Compile a single UFL form."""
        # Extract subdomain data from UFL form
        sd = form.subdomain_data()
        (domain,) = list(sd.keys())  # Assuming single domain

        # Check that subdomain data for each integral type is the same
        for data in sd.get(domain).values():
            if not all(d is data[0] for d in data if d is not None):
                raise ValueError("Subdomain data must be the same for each integral type.")

        _check_single_valued_on_ridges_and_peaks(form, _entity_maps)

        from dolfinx.mesh import _mesh_from_ufl_domain

        msh = _mesh_from_ufl_domain(domain)
        comm = msh.comm if jit_comm is None else jit_comm

        # Geometry type is fixed by the mesh
        ftype = Form.cpp_types[np.dtype(dtype), msh.geometry.x.dtype]

        ufcx_form, module, code = jit.ffcx_jit(
            comm, form, form_compiler_options=form_compiler_options, jit_options=jit_options
        )

        # For each argument in form extract its function space
        spaces = [arg.ufl_function_space() for arg in form.arguments()]
        part = form_compiler_options.get("part", "full")
        if part == "diagonal":
            spaces = [spaces[0]]

        # Prepare coefficients data. For every coefficient in form take
        # its C++ object.
        original_coeffs = form.coefficients()
        coeffs = [
            original_coeffs[ufcx_form.original_coefficient_positions[i]]._cpp_object
            for i in range(ufcx_form.num_coefficients)
        ]
        constants = [c._cpp_object for c in form.constants()]

        # Extract subdomain ids from ufcx_form
        subdomain_ids: dict[str, list[int]] = {type: [] for type in sd.get(domain).keys()}
        integral_offsets = [
            ufcx_form.form_integral_offsets[i] for i in range(len(IntegralType) + 1)
        ]
        for i in range(len(integral_offsets) - 1):
            integral_type = IntegralType(i)
            for j in range(integral_offsets[i], integral_offsets[i + 1]):
                subdomain_ids[integral_type.name].append(ufcx_form.form_integral_ids[j])

        # Subdomain markers (possibly empty list for some integral types)
        subdomains = {
            _ufl_to_dolfinx_domain[key]: get_integration_domains(
                _ufl_to_dolfinx_domain[key], subdomain_data[0], subdomain_ids[key]
            )
            for (key, subdomain_data) in sd.get(domain).items()
        }

        f = ftype(
            [int(module.ffi.cast("uintptr_t", module.ffi.addressof(ufcx_form)))],
            [V._cpp_object for V in spaces],
            coeffs,
            constants,
            subdomains,
            _entity_maps,
            typing.cast(typing.Any, msh._cpp_object),
        )
        return Form(f, msh, spaces, ufcx_form, code, module)

    def _zero_form(form: ufl.ZeroBaseForm) -> Form:
        """Compile a single 'zero' UFL form.

        I.e. a form with no integrals.
        """
        spaces = [arg.ufl_function_space() for arg in form.arguments()]
        assert len(spaces) > 0
        msh = spaces[0].mesh

        # Geometry type is fixed by the mesh.
        ftype = Form.cpp_types[np.dtype(dtype), msh.geometry.x.dtype]

        f = ftype(
            spaces=[V._cpp_object for V in spaces],
            integrals={},
            coefficients=[],
            constants=[],
            need_permutation_data=False,
            entity_maps=_entity_maps,
            mesh=msh._cpp_object,
        )
        return Form(f, msh, spaces)

    def _create_form(
        form: ufl.Form
        | ufl.ZeroBaseForm
        | Sequence[ufl.Form | ufl.ZeroBaseForm | None]
        | Sequence[Sequence[ufl.Form | ufl.ZeroBaseForm | None]]
        | None,
    ) -> typing.Any:
        """Recursively convert ufl.Forms to dolfinx.fem.Form.

        Args:
            form: UFL form or list of UFL forms to extract DOLFINx forms
                from.

        Returns:
            A ``dolfinx.fem.Form`` or a list of ``dolfinx.fem.Form``.
        """
        if isinstance(form, ufl.Form):
            return _form(form)
        elif isinstance(form, ufl.ZeroBaseForm):
            return _zero_form(form)
        elif isinstance(form, collections.abc.Iterable):
            return list(map(lambda sub_form: _create_form(sub_form), form))
        else:
            return form

    return typing.cast(
        "Form | list[Form | None] | list[list[Form | None]] | None", _create_form(form)
    )


@typing.overload
def extract_function_spaces(forms: Form, index: None = None) -> FunctionSpace | None: ...
@typing.overload
def extract_function_spaces(
    forms: Sequence[Form | None], index: None = None
) -> list[FunctionSpace | None]: ...
@typing.overload
def extract_function_spaces(
    forms: Sequence[Sequence[Form | None]], index: int = 0
) -> list[FunctionSpace | None]: ...
def extract_function_spaces(
    forms: Form | Sequence[Form | None] | Sequence[Sequence[Form | None]], index: int | None = None
) -> FunctionSpace | list[FunctionSpace | None] | None:
    """Extract common function spaces from an array of forms.

    If ``forms`` is a list of linear forms, this function returns of list
    of the corresponding test function spaces. If ``forms`` is a 2D
    array of bilinear forms, for ``index=0`` the list of common test
    function spaces for each row is returned, and if ``index=1`` the
    common trial function spaces for each column are returned.

    Args:
        forms: A list of forms or a 2D array of forms.
        index: For a 2D array of bilinear forms, selects whether the
            common test function space of each row (``index=0``) or
            the common trial function space of each column
            (``index=1``) is extracted. Must be ``None`` (the
            default) for a single form or a 1D sequence of linear
            forms.

    Returns:
        List of function spaces.
    """
    _forms = np.array(forms)
    if _forms.ndim == 0:
        if index is not None:
            raise ValueError("index must be None for a single form.")
        form: Form = _forms.tolist()
        return form.function_spaces[0] if form is not None else None
    elif _forms.ndim == 1:
        if index is not None:
            raise ValueError("index must be None for a 1D array of forms.")
        for form in _forms:
            if form is not None and form.rank != 1:
                raise ValueError("Expected a linear form.")
        return [form.function_spaces[0] if form is not None else None for form in _forms]
    elif _forms.ndim == 2:
        if index not in (0, 1):
            raise ValueError("index must be 0 or 1 for a 2D array of forms.")
        extract_spaces = np.vectorize(
            lambda form: form.function_spaces[index] if form is not None else None
        )
        V = extract_spaces(_forms)

        def unique_spaces(V: npt.NDArray[np.object_]) -> npt.NDArray[np.object_]:
            # Pick spaces from first column
            V0 = V[:, 0]

            # Iterate over each column
            for col in range(1, V.shape[1]):
                # Iterate over entry in column, updating if current
                # space is None, or where both spaces are not None check
                # that they are the same
                for row in range(V.shape[0]):
                    if V0[row] is None and V[row, col] is not None:
                        V0[row] = V[row, col]
                    elif V0[row] is not None and V[row, col] is not None:
                        if V0[row] is not V[row, col]:
                            raise ValueError("Cannot extract unique function spaces.")
            return V0

        return list(unique_spaces(V if index == 0 else V.transpose()))

    raise ValueError("Unsupported array of forms")


@dataclass
class CompiledForm:
    """Compiled UFL form without associated DOLFINx data."""

    ufl_form: ufl.Form  # The original ufl form
    ufcx_form: typing.Any  # The compiled form
    module: typing.Any  #  The module
    code: str  # The source code
    dtype: npt.DTypeLike  # data type used for the `ufcx_form`


def compile_form(
    comm: MPI.Intracomm,
    form: ufl.Form,
    form_compiler_options: dict | None = None,
    jit_options: dict | None = None,
) -> CompiledForm:
    """Compile UFL form without associated DOLFINx data.

    Args:
        comm: The MPI communicator used when compiling the form
        form: The UFL form to compile
        form_compiler_options: See :func:`ffcx_jit <dolfinx.jit.ffcx_jit>`
        jit_options: See :func:`ffcx_jit <dolfinx.jit.ffcx_jit>`.
    """
    if form_compiler_options is None:
        form_compiler_options = {"scalar_type": default_scalar_type}
    p_ffcx = ffcx.get_options(form_compiler_options)
    p_jit = jit.get_options(jit_options)
    ufcx_form, module, code = jit.ffcx_jit(comm, form, p_ffcx, p_jit)
    scalar_type: npt.DTypeLike = typing.cast(npt.DTypeLike, p_ffcx["scalar_type"])
    return CompiledForm(form, ufcx_form, module, code, scalar_type)


def form_cpp_creator(
    dtype: npt.DTypeLike,
) -> (
    typing.Callable[..., _cpp.fem.Form_float32]
    | typing.Callable[..., _cpp.fem.Form_float64]
    | typing.Callable[..., _cpp.fem.Form_complex64]
    | typing.Callable[..., _cpp.fem.Form_complex128]
):
    """A wrapped C++ constructor for a form with a specified scalar type.

    Args:
        dtype: Scalar type of the required form class.

    Returns:
        Wrapped C++ form class of the requested type.

    Note:
        This function is for advanced usage, typically when writing
        custom kernels using Numba or C.
    """
    if np.issubdtype(dtype, np.float32):
        return _cpp.fem.create_form_float32
    elif np.issubdtype(dtype, np.float64):
        return _cpp.fem.create_form_float64
    elif np.issubdtype(dtype, np.complex64):
        return _cpp.fem.create_form_complex64
    elif np.issubdtype(dtype, np.complex128):
        return _cpp.fem.create_form_complex128
    else:
        raise TypeError(f"Type {dtype} not supported.")


def create_form(
    form: CompiledForm,
    V: list[FunctionSpace],
    msh: Mesh,
    subdomains: dict[IntegralType, list[tuple[int, np.ndarray]]],
    coefficient_map: dict[ufl.Coefficient, Function],
    constant_map: dict[ufl.Constant, Constant],
    entity_maps: Sequence[_EntityMap] | None = None,
) -> Form:
    """Create a Form object from a data-independent compiled form.

    Args:
        form: Compiled ufl form,
        V: List of function spaces associated with the form. Should
            match the number of arguments in the form.
        msh: Mesh to associate form with.
        subdomains: A map from integral type to a list of pairs, where
            each pair corresponds to a subdomain id and the set of
            integration entities to integrate over. Can be computed with
            {py:func}`dolfinx.fem.compute_integration_domains`.
        coefficient_map: Map from UFL coefficient to function with data.
        constant_map: Map from UFL constant to constant with data.
            to the integration domain ``msh``. The value of the map is
            an array of integers, where the i-th entry is the entity in
            the key mesh.
        entity_maps: Entity maps to support cases where forms involve
            sub-meshes.

    Return:
        A Form object.

    Raises:
        KeyError: A coefficient or constant is missing from its map.
    """
    if entity_maps is None:
        _entity_maps = []
    else:
        _entity_maps = [entity_map._cpp_object for entity_map in entity_maps]

    _subdomain_data = subdomains.copy()
    for _, idomain in _subdomain_data.items():
        idomain.sort(key=lambda x: x[0])

    # Extract all coefficients of the compiled form in correct order
    coefficients = {}
    original_coefficients = ufl.algorithms.extract_coefficients(form.ufl_form)
    num_coefficients = form.ufcx_form.num_coefficients
    for c in range(num_coefficients):
        original_index = form.ufcx_form.original_coefficient_positions[c]
        original_coeff = original_coefficients[original_index]
        try:
            coefficients[f"w{c}"] = coefficient_map[original_coeff]._cpp_object
        except KeyError as err:
            raise KeyError(f"Missing coefficient {original_coeff}") from err

    # Extract all constants of the compiled form in correct order
    # NOTE: Constants are not eliminated
    original_constants = ufl.algorithms.analysis.extract_constants(form.ufl_form)
    num_constants = form.ufcx_form.num_constants
    if num_constants != len(original_constants):
        raise RuntimeError(
            f"Number of constants in compiled form ({num_constants}) does not "
            f"match the original form ({len(original_constants)})."
        )
    constants = {}
    for counter, constant in enumerate(original_constants):
        try:
            mapped_constant = constant_map[constant]
            constants[f"c{counter}"] = mapped_constant._cpp_object
        except KeyError as err:
            raise KeyError(f"Missing constant {constant}") from err

    ftype = form_cpp_creator(form.dtype)
    f = ftype(
        int(form.module.ffi.cast("uintptr_t", form.module.ffi.addressof(form.ufcx_form))),
        [fs._cpp_object for fs in V],
        coefficients,
        constants,
        _subdomain_data,
        _entity_maps,
        msh._cpp_object,
    )
    return Form(f, msh, list(V), form.ufcx_form, form.code)


def _derive_univariate_residual(
    F: ufl.Form,
    u: Function,
    du: ufl.Argument | None = None,
) -> ufl.Form:
    if du is None:
        du = ufl.TestFunction(u.function_space)
    return typing.cast(ufl.Form, ufl.derivative(F, u, du))


def _derive_block_residual(
    F: ufl.Form,
    u: Sequence[Function],
    du: Sequence[ufl.Argument] | None = None,
) -> Sequence[ufl.Form]:
    if du is None:
        du = ufl.TestFunctions(ufl.MixedFunctionSpace(*(u_i.function_space for u_i in u)))
    return typing.cast(Sequence[ufl.Form], ufl.extract_blocks(ufl.derivative(F, u, du)))


def _derive_univariate_jacobian(
    F: ufl.Form,
    u: Function,
    du: ufl.Argument | None = None,
) -> ufl.Form:
    if du is None:
        du = ufl.TrialFunction(u.function_space)
    return typing.cast(ufl.Form, ufl.derivative(F, u, du))


def _derive_block_jacobian(
    F: Sequence[ufl.Form],
    u: Sequence[Function],
    du: Sequence[ufl.Argument] | None = None,
) -> Sequence[Sequence[ufl.Form]]:
    if not isinstance(u, Sequence):
        raise ValueError("When F is a sequence, u must be a sequence")
    if du is None:
        du = [ufl.TrialFunction(u_i.function_space) for u_i in u]
    elif not isinstance(du, Sequence) or not len(u) == len(du):
        raise ValueError(
            "When F is a list of N forms, du must be a sequence containing N functions"
        )
    return [[ufl.derivative(F_i, u_j, du_j) for u_j, du_j in zip(u, du, strict=True)] for F_i in F]


@typing.overload
def derivative_block(F: ufl.Form, u: Function, du: ufl.Argument | None = None) -> ufl.Form: ...
@typing.overload
def derivative_block(
    F: Sequence[ufl.Form],
    u: Sequence[Function],
    du: Sequence[ufl.Argument] | None = None,
) -> Sequence[Sequence[ufl.Form]]: ...
@typing.overload
def derivative_block(
    F: ufl.Form, u: Sequence[Function], du: Sequence[ufl.Argument] | None = None
) -> Sequence[ufl.Form]: ...
def derivative_block(
    F: ufl.Form | Sequence[ufl.Form],
    u: Function | Sequence[Function],
    du: ufl.Argument | Sequence[ufl.Argument] | None = None,
) -> ufl.Form | Sequence[ufl.Form] | Sequence[Sequence[ufl.Form]]:
    """Return the UFL derivative of a form or list of forms.

    This is commonly used to derive a block residual from a functional, or
    to derive a block Jacobian from a block residual.

    Four cases are supported:

    1. ``F`` is a rank-zero ``ufl.Form``, and ``u`` is a ``ufl.Function``.
       Returns a ``ufl.Form`` representing the residual

       .. math::

           R = \\frac{\\partial F}{\\partial u}[\\delta u].

       This is equivalent to calling :func:`ufl.derivative` directly.

    2. ``F`` is a rank-zero ``ufl.Form``, and ``u`` is a list of
       ``ufl.Function``. Returns a list of ``ufl.Form`` representing the
       block residual :math:`R`, with

       .. math::

           R_i = \\frac{\\partial F}{\\partial u_i}[\\delta u_i],

       where :math:`\\delta u_i` is a test subfunction of the mixed
       space defined by ``u``. This is equivalent to calling
       :func:`ufl.extract_blocks` on the result from
       :func:`ufl.derivative`.

    3. ``F`` is a rank-one ``ufl.Form``, and ``u`` is a ``ufl.Function``.
       Returns a ``ufl.Form`` representing the Jacobian

       .. math::

           J = \\frac{\\partial F}{\\partial u}[\\delta u].

       This is equivalent to calling :func:`ufl.derivative` directly.

    4. ``F`` is a list of rank-one ``ufl.Form``, and ``u`` is a list of
       ``ufl.Function``. Returns a list of lists representing the block
       Jacobian :math:`J`, with

       .. math::

           J_{ij} = \\frac{\\partial F_i}{\\partial u_j}[\\delta u_j]

       using :func:`ufl.derivative` called component-wise.

    Args:
        F: UFL form(s) to be derived.
        u: Function(s) with respect to the derivative is computed.
        du: UFL argument(s) representing the direction of the derivative.
    """  # noqa: D301
    if isinstance(F, ufl.Form) and not F.arguments():
        if isinstance(u, Function):
            if du is not None and not isinstance(du, ufl.Argument):
                raise ValueError("du must be a ufl.Argument when u is a ufl.Function.")
            return _derive_univariate_residual(F, u, du)
        elif isinstance(u, Sequence):
            if du is not None and not isinstance(du, Sequence):
                raise ValueError("du must be a sequence of ufl.Argument when u is a sequence.")
            return _derive_block_residual(F, u, du)
        else:
            raise ValueError("u must be either a ufl.Function or a sequence of ufl.Function")
    elif isinstance(F, ufl.Form) and len(F.arguments()) == 1:
        if not isinstance(u, Function):
            raise ValueError("u must be a ufl.Function when F is a rank-one form.")
        if du is not None and not isinstance(du, ufl.Argument):
            raise ValueError("du must be a ufl.Argument when F is a rank-one form.")
        return _derive_univariate_jacobian(F, u, du)
    elif isinstance(F, Sequence):
        if not isinstance(u, Sequence):
            raise ValueError("u must be a sequence of ufl.Function when F is a sequence.")
        if du is not None and not isinstance(du, Sequence):
            raise ValueError("du must be a sequence of ufl.Argument when F is a sequence.")
        return _derive_block_jacobian(F, u, du)
    else:
        raise ValueError(
            "F must be either a UFL form (with rank zero or one), or a sequence of "
            "rank-one UFL forms."
        )
