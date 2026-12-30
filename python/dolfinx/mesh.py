# Copyright (C) 2017-2026 Chris N. Richardson, Garth N. Wells, Jørgen S.
# Dokken, Paul T. Kühner and Jack S. Hale
#
# This file is part of DOLFINx (https://www.fenicsproject.org)
#
# SPDX-License-Identifier:    LGPL-3.0-or-later
"""Creation, refining and marking of meshes."""

from __future__ import annotations

import typing
import warnings
from collections.abc import Callable, Sequence
from functools import cached_property, wraps

from mpi4py import MPI as _MPI

import numpy as np
import numpy.typing as npt

import basix
import basix.ufl
import ufl
from dolfinx import cpp as _cpp
from dolfinx import default_real_type
from dolfinx._wrapper import cached as _cached
from dolfinx.common import IndexMap as _IndexMap
from dolfinx.common import index_map as _index_map
from dolfinx.cpp.mesh import (
    CellType,
    DiagonalType,
    GhostMode,
    cell_dim,
    cell_entity_type,
    cell_num_entities,
    cell_num_vertices,
    is_simplex,
    to_string,
    to_type,
)
from dolfinx.cpp.refinement import (
    IdentityPartitionerPlaceholder,
    RefinementOption,
)
from dolfinx.cpp.refinement import mark_equidistribution as _mark_equidistribution
from dolfinx.cpp.refinement import mark_maximum as _mark_maximum
from dolfinx.cpp.refinement import uniform_refine as _uniform_refine
from dolfinx.fem import CoordinateElement as _CoordinateElement
from dolfinx.fem.element import _coordinate_element_from_basix
from dolfinx.graph import AdjacencyList, GeometricPartitioner, GraphPartitioner, HybridPartitioner
from dolfinx.typing import Real

__all__ = [
    "CellType",
    "DiagonalType",
    "EntityMap",
    "Geometry",
    "GhostMode",
    "IdentityPartitionerPlaceholder",
    "Mesh",
    "MeshTags",
    "RefinementOption",
    "Topology",
    "build_dual_graph",
    "cell_dim",
    "cell_entity_type",
    "cell_normals",
    "cell_num_entities",
    "cell_num_vertices",
    "compute_cell_centroids",
    "compute_cell_orientations",
    "compute_entity_permutations",
    "compute_incident_entities",
    "compute_midpoints",
    "create_box",
    "create_geometric_cell_partitioner",
    "create_geometry",
    "create_hybrid_cell_partitioner",
    "create_interval",
    "create_mesh",
    "create_point_mesh",
    "create_rectangle",
    "create_submesh",
    "create_unit_cube",
    "create_unit_interval",
    "create_unit_square",
    "entities_to_geometry",
    "exterior_facet_indices",
    "extract_cells_from_entities",
    "is_simplex",
    "locate_entities",
    "locate_entities_boundary",
    "mark_equidistribution",
    "mark_maximum",
    "meshtags",
    "meshtags_from_entities",
    "refine",
    "to_string",
    "to_type",
    "transfer_meshtag",
    "transfer_meshtags_to_submesh",
    "uniform_refine",
]

PartitioningFunc = typing.Callable[
    [
        _MPI.Comm,
        int,
        AdjacencyList[np.int64],
        npt.NDArray[np.int32] | None,
        npt.NDArray[np.int32] | None,
        bool,
    ],
    AdjacencyList[np.int32],
]

# float64 to match the C++ span<double> interface. Unlike
# PartitioningFunc/HybridPartitioningFunc, the return is a plain
# destination rank per node, not an AdjacencyList: a geometric
# partitioner never ghosts.
GeometricPartitioningFunc = typing.Callable[
    [_MPI.Comm, int, npt.NDArray[np.float64], npt.NDArray[np.int32] | None],
    npt.NDArray[np.int32],
]
HybridPartitioningFunc = typing.Callable[
    [
        _MPI.Comm,
        int,
        AdjacencyList[np.int64],
        npt.NDArray[np.float64],
        npt.NDArray[np.int32] | None,
        npt.NDArray[np.int32] | None,
        bool,
    ],
    AdjacencyList[np.int32],
]

_Partitioner = PartitioningFunc | GraphPartitioner | GeometricPartitioner | HybridPartitioner
_MeshPartitioner = _Partitioner | tuple[_Partitioner, npt.NDArray[np.int32] | None] | None

# Refinement re-distributes using the dual graph of the refined mesh
# only, so it accepts a graph partitioner but not a geometric or hybrid
# one: it has no cell positions to pass to them.
_RefinePartitioner = PartitioningFunc | GraphPartitioner

# A cell reordering function receives the local cell dual graph and
# returns the new index of each cell.
CellReorderFunc = typing.Callable[[AdjacencyList[np.int32]], npt.NDArray[np.int32]]


def create_geometric_cell_partitioner(
    part: GeometricPartitioningFunc,
) -> GeometricPartitioner:
    """Create a function to partition a mesh using cell positions.

    ``part`` is called by :func:`create_mesh` with each cell's centroid
    (mean of its vertex positions), letting position-based partitioners
    be used where :func:`create_mesh` otherwise expects graph edges.

    The returned partitioner has no access to the dual graph, so it
    never ghosts: the mesh always has ``GhostMode.none`` regardless of
    what was requested. Use :func:`create_hybrid_cell_partitioner` if
    the partitioner also needs the dual graph, e.g. to support ghosting.

    ``part`` also receives optional node weights, matching
    :data:`PartitioningFunc`; :func:`create_mesh` supplies its
    ``cell_weights`` as the node weights. Not every geometric
    partitioner honours these, e.g. ``partitioner_parmetis_geom`` raises
    if given anything other than ``None``.

    Args:
        part: A custom geometric graph partitioning function. The
            built-in geometric partitioners (``dolfinx.graph``'s
            ``partition_morton``, ``partition_hilbert`` and
            ``partitioner_parmetis_geom``) already return a
            :class:`~dolfinx.graph.GeometricPartitioner` and do not
            need to be wrapped.

    Return:
        Partitioning function, for use as :func:`create_mesh`'s
        ``partitioner`` argument.
    """
    return GeometricPartitioner(_cpp.graph.create_geometric_cell_partitioner(part))


def create_hybrid_cell_partitioner(
    part: HybridPartitioningFunc,
) -> HybridPartitioner:
    """Create a function to partition a mesh using a hybrid partitioner.

    Unlike :func:`create_geometric_cell_partitioner`, the dual graph is
    always computed and passed to ``part`` along with cell positions,
    regardless of ghost mode. Use this when the partitioner needs graph
    edges for the partitioning decision itself, not only to determine
    ghost cells.

    The dual graph (its ``max_facet_to_cell_links`` and ``num_threads``)
    is controlled at call time by :func:`create_mesh`'s matching
    arguments, rather than fixed when the partitioner is created.

    ``part`` also receives optional node and edge weights, matching
    :data:`PartitioningFunc`; :func:`create_mesh` supplies its
    ``cell_weights`` as the node weights and always passes ``None`` for
    edge weights, since it has no way to compute them.

    Args:
        part: A custom hybrid graph partitioning function. ParMETIS's
            built-in hybrid partitioner (``dolfinx.graph``'s
            ``partitioner_parmetis_hybrid``, i.e. ParMETIS `GeomKway`)
            already returns a :class:`~dolfinx.graph.HybridPartitioner`
            and does not need to be wrapped.

    Return:
        Partitioning function, for use as :func:`create_mesh`'s
        ``partitioner`` argument.
    """
    return HybridPartitioner(_cpp.graph.create_hybrid_cell_partitioner(_wrap_partitioner(part)))


def build_dual_graph(
    comm: _MPI.Comm,
    cell_types: CellType | Sequence[CellType],
    cells: AdjacencyList[np.int64] | Sequence[npt.NDArray[np.int64]],
    max_facet_to_cell_links: int | None = None,
    num_threads: int = 1,
) -> AdjacencyList[np.int64]:
    """Build the dual graph of a mesh, i.e. the cell-to-cell graph.

    Two cells are connected in the dual graph if they share a facet.

    Args:
        comm: MPI communicator that ``cells`` is distributed over.
        cell_types: Cell type, or the cell types of a mixed-topology
            mesh.
        cells: Cells, using global vertex indices. For a single cell
            type, an adjacency list of the cell vertices; for a
            mixed-topology mesh, one array of cell vertices per cell
            type.
        max_facet_to_cell_links: Maximum number of cells that a facet
            may connect. If ``None``, no limit is applied.
        num_threads: Number of CPU threads to use. Must be >= 1.

    Returns:
        The dual graph, with the local cells as nodes.
    """
    # The C++ function is overloaded on the single/mixed cell-type
    # forms, so dispatch on 'cell_types' rather than passing a union.
    if isinstance(cell_types, CellType):
        if not isinstance(cells, AdjacencyList):
            raise TypeError("'cells' must be an AdjacencyList for a single cell type.")
        graph = _cpp.mesh.build_dual_graph(
            comm,
            cell_types,
            cells._cpp_object,  # type: ignore[arg-type]
            max_facet_to_cell_links,
            num_threads,
        )
    else:
        if isinstance(cells, AdjacencyList):
            raise TypeError("'cells' must be one array per cell type for a mixed-topology mesh.")
        graph = _cpp.mesh.build_dual_graph(
            comm, cell_types, cells, max_facet_to_cell_links, num_threads
        )
    return AdjacencyList(graph)


def compute_cell_centroids(
    comm: _MPI.Comm,
    cell_types: Sequence[CellType],
    cells: Sequence[npt.NDArray[np.int64]],
    commg: _MPI.Comm,
    x: npt.NDArray[np.floating],
) -> npt.NDArray[np.float64]:
    """Compute the centroid of each cell from its vertex positions.

    :func:`create_mesh` performs this computation internally before
    calling a partitioner created by
    :func:`create_geometric_cell_partitioner` or
    :func:`create_hybrid_cell_partitioner`. Use it directly to call such
    a partitioner without going through :func:`create_mesh`.

    Args:
        comm: MPI communicator that ``cells`` is distributed over.
        cell_types: Cell types in the mesh.
        cells: Cells of each cell type, using global vertex indices, as
            accepted by :func:`create_mesh`.
        commg: MPI communicator that ``x`` is distributed over.
        x: Geometry ('node') coordinates, distributed over ``commg``.

    Returns:
        Cell centroids, with shape ``(num_cells, gdim)``, with the cells
        of each cell type concatenated in the order they appear in
        ``cells``.
    """
    return _cpp.mesh.compute_cell_centroids(
        comm, cell_types, cells, commg, np.ascontiguousarray(x, dtype=np.float64)
    )


class Topology:
    """Topology for a :class:`dolfinx.mesh.Mesh`."""

    _cpp_object: _cpp.mesh.Topology
    _wrappers: dict[int, tuple[typing.Any, typing.Any]]

    def __init__(self, topology: _cpp.mesh.Topology):
        """Initialize a topology from a C++ topology.

        Args:
            topology: The C++ topology object

        Note:
            Topology objects should usually be constructed with
            ``dolfinx.cpp.mesh.create_topology`` and not this class
            initializer.
        """
        self._cpp_object = topology
        self._wrappers = {}

    def __eq__(self, other: object) -> bool:
        """Check that two wrappers hold the same topology."""
        if not isinstance(other, Topology):
            return NotImplemented
        return self._cpp_object == other._cpp_object

    def __hash__(self) -> int:
        """Hash of the wrapped topology."""
        return hash(self._cpp_object)

    def cell_name(self) -> str:
        """String representation of the cell-type of the topology."""
        return to_string(self._cpp_object.cell_type)

    def connectivity(
        self, d0: int | tuple[int, int], d1: int | tuple[int, int]
    ) -> AdjacencyList[np.int32]:
        """Return connectivity.

        Connectivity from entities of dimension ``d0`` to entities of
        dimension ``d1``. For a mixed-topology mesh, a dimension is
        given as a ``(dimension, entity type index)`` pair.

        Args:
            d0: Dimension of entity one is mapping from.
            d1: Dimension of entity one is mapping to.
        """
        # The C++ method is overloaded on the single/mixed-topology
        # forms. The two calls below are identical at runtime, but the
        # isinstance test narrows the argument types so that each picks
        # the matching overload of the generated stub. Test for a pair
        # rather than for an int, so that a dimension given as e.g. a
        # NumPy integer is still treated as a dimension.
        if isinstance(d0, tuple):
            if not isinstance(d1, tuple):
                raise TypeError("'d0' and 'd1' must both be a dimension or both be a pair.")
            conn = self._cpp_object.connectivity(d0, d1)
        else:
            if isinstance(d1, tuple):
                raise TypeError("'d0' and 'd1' must both be a dimension or both be a pair.")
            conn = self._cpp_object.connectivity(d0, d1)
        if conn is not None:
            return _cached(self._wrappers, AdjacencyList, conn)
        else:
            raise RuntimeError(
                f"Connectivity between dimension {d0} and {d1} has not been computed.",
                f"Please call `dolfinx.mesh.Topology.create_connectivity({d0}, {d1})` first.",
            )

    @property
    def comm(self) -> _MPI.Comm:
        """Return the MPI communicator associated with the topology."""
        return self._cpp_object.comm

    def create_connectivity(self, d0: int, d1: int, num_threads: int = 1) -> None:
        """Build entity connectivity ``d0 -> d1``.

        Entities of dimension ``d0`` and ``d1`` are created if they do
        not exist.

        Args:
            d0: Dimension of entities connectivity is from.
            d1: Dimension of entities connectivity is to.
            num_threads: Number of threads to use. Must be >= 1. The
                result does not depend on it.
        """
        self._cpp_object.create_connectivity(d0, d1, num_threads)

    def create_entities(self, dim: int, num_threads: int = 1) -> bool:
        """Create entities of given topological dimension.

        Args:
            dim: Topological dimension of entities to create.
            num_threads: Number of threads to use. Must be >= 1.

        Returns:
            ``True` is entities are created, ``False`` is if entities
            already existed.
        """
        return self._cpp_object.create_entities(dim, num_threads)

    def create_entity_permutations(self, dim: int, num_threads: int = 1) -> None:
        """Compute permutations of cell-local entities of a dimension.

        A permutation records how an entity is oriented as seen from a
        cell, relative to a low-to-high ordering of the entity's global
        vertex indices. It is passed to FFCx kernels as
        ``quadrature_permutation``, so that cells sharing an entity
        agree on the order of the quadrature points on it. Which
        dimension is needed is a property of the integral, not of the
        element: an interior facet integral needs ``tdim - 1``, a ridge
        integral ``tdim - 2``.

        See also :meth:`~dolfinx.mesh.Topology.create_cell_permutations`,
        which packs the orientations of all of a cell's sub-entities into
        one integer per cell, for correcting element DOFs rather than
        quadrature points.

        Not collective. Unpacked from the cell permutations (computed
        if absent); creates no entities.

        Args:
            dim: Topological dimension of the entities, e.g. ``tdim - 1``
                for facets. Must satisfy ``0 <= dim < tdim``.
            num_threads: Number of threads to use. Must be >= 1.
        """
        self._cpp_object.create_entity_permutations(dim, num_threads)

    def create_cell_permutations(self, num_threads: int = 1) -> None:
        """Compute the packed per-cell permutation info.

        Encodes, for each cell, the orientation of every sub-entity of
        that cell relative to a low-to-high ordering of global vertex
        indices, packed into one 32-bit integer per cell. See
        :meth:`~dolfinx.mesh.Topology.get_cell_permutation_info` for the
        bit layout.

        Required by elements whose DOF transformations are not the
        identity. Where those transformations are permutations, e.g.
        higher-order Lagrange, the correction is applied once to the
        dofmap when it is built. Otherwise, e.g. N1curl and
        Raviart-Thomas, it is applied to the element tensor on each cell
        at assembly time; those are the elements for which
        :attr:`dolfinx.fem.FiniteElement.needs_dof_transformations` is
        ``True``.

        Not collective. The orientations follow from the global indices
        of a cell's own vertices, so no mesh entities are created.

        Args:
            num_threads: Number of threads to use. Must be >= 1.
        """
        self._cpp_object.create_cell_permutations(num_threads)

    @property
    def dim(self) -> int:
        """Return the topological dimension of the mesh."""
        return self._cpp_object.dim

    @property
    def entity_types(self) -> list[list[CellType]]:
        """Entity types in the topology for all topological dimensions."""
        return self._cpp_object.entity_types

    def get_cell_permutation_info(self) -> npt.NDArray[np.uint32]:
        """Get permutation information.

        The returned data is used for packing coefficients and
        assembling of tensors. The bits of each integer encodes the
        number of reflections and permutations for each sub-entity of
        the cell to be able to map it to the reference element. On a
        surface, four further bits mark the facets whose
        degrees-of-freedom are negated (see :meth:`facet_orientations`).

        Raises:
            RuntimeError: If
                :meth:`~dolfinx.mesh.Topology.create_cell_permutations`
                has not been called, including on a rank that holds no
                cells.
        """
        return self._cpp_object.get_cell_permutation_info()

    def create_facet_orientations(self) -> None:
        """Sign the facets on which two cells disagree on the normal.

        On a manifold, elements mapped by the contravariant Piola map
        (e.g. Raviart-Thomas, Brezzi-Douglas-Marini) are conforming only
        across facets whose two cells agree on the normal, which the
        vertex order of each cell fixes. Where they disagree, one cell
        negates its degrees-of-freedom on that facet; only these have a
        non-zero normal trace there. Cells are not reordered. As each
        facet is treated on its own, surfaces that cannot be oriented,
        such as a Möbius strip, work too.

        Such spaces on a manifold can only be created after this call
        (see :meth:`has_facet_orientations`); Lagrange and Nédélec spaces
        do not need it. The signs are read with
        :meth:`facet_orientations`.

        Warning:
            Changing the signs after creating such spaces invalidates
            existing :class:`dolfinx.fem.Function` data on them, as
            their degrees-of-freedom are not corrected.

        Note:
            Collective.

        Raises:
            ValueError: If the topological dimension is not 2.
            RuntimeError: If an edge is shared by more than two cells.
                On every rank in Developer and Debug builds, otherwise
                only on the ranks holding such an edge, while the others
                return.
        """
        self._cpp_object.create_facet_orientations()

    def facet_orientations(self) -> npt.NDArray[np.int8]:
        """Get the sign carried by each facet of each cell.

        See :meth:`create_facet_orientations`. Which of a facet's two
        cells carries the sign, and how many facets are signed, follow
        from the global numbering and so depend on the partitioning. The
        space they define, and so the solution, does not.

        Returns:
            For each owned and ghost cell and each of its facets, in
            cell-local facet order and flattened row-wise, ``-1`` if the
            degrees-of-freedom on that facet are negated and ``1``
            otherwise. All ``1`` before :meth:`create_facet_orientations`
            has been called. Signed facets do not mean the surface cannot
            be oriented: a sphere with arbitrary vertex orders has many.

        Raises:
            ValueError: If the topological dimension is not 2.
            RuntimeError: If the cell permutations have not been created
                (see :meth:`create_cell_permutations`).
        """
        return self._cpp_object.facet_orientations()

    def has_facet_orientations(self) -> bool:
        """Check if the facet signs have been computed.

        A space whose basis depends on the facet signs, e.g.
        Raviart-Thomas on a manifold, can only be created once they have
        (see :meth:`create_facet_orientations`).
        """
        return self._cpp_object.has_facet_orientations()

    def get_entity_permutations(self, dim: int) -> npt.NDArray[np.uint8]:
        """Get the permutation integer for entities of a dimension.

        The bits of each integer describe the number of rotations and
        reflections to apply to an entity to map between the entity as
        seen by a cell of the mesh and the corresponding entity on the
        reference element. The data has the shape ``(num_cells,
        num_entities_per_cell)``, flattened row-wise. The number of
        cells includes potential ghost cells.

        Args:
            dim: Topological dimension of the entities, e.g. ``tdim - 1``
                for facets.

        Note:
            :func:`create_entity_permutations` must be called with the
            same ``dim`` first.
        """
        return self._cpp_object.get_entity_permutations(dim)

    def index_map(self, dim: int) -> _IndexMap:
        """Index map for the parallel distribution of the mesh entities.

        Args:
            dim: Topological dimension.

        Returns:
            Index map for the entities of dimension ``dim``.
        """
        return _cached(self._wrappers, _IndexMap, self._cpp_object.index_map(dim))

    def index_maps(self, dim: int) -> list[_IndexMap]:
        """Index maps for parallel distribution of the mesh entities.

        Args:
            dim: Topological dimension of the entities.

        Returns:
            Index maps for the entities of dimension ``dim``. May be
            empty if not yet computed.
        """
        return [_cached(self._wrappers, _IndexMap, m) for m in self._cpp_object.index_maps(dim)]

    def interprocess_facets(self) -> npt.NDArray[np.int32]:
        """List of inter-process facets.

        Empty if facet topology has not been computed.
        """
        return self._cpp_object.interprocess_facets()

    @property
    def original_cell_index(self) -> npt.NDArray[np.int64]:
        """Original cell index."""
        return self._cpp_object.original_cell_index

    @property
    def cell_type(self) -> CellType:
        """Get the cell type of the topology."""
        return self._cpp_object.cell_type


class Geometry(typing.Generic[Real]):
    """The geometry of a :class:`dolfinx.mesh.Mesh`."""

    _cpp_object: _cpp.mesh.Geometry_float32 | _cpp.mesh.Geometry_float64
    _wrappers: dict[int, tuple[typing.Any, typing.Any]]

    def __init__(self, geometry: _cpp.mesh.Geometry_float32 | _cpp.mesh.Geometry_float64):
        """Initialize a geometry from a C++ geometry.

        Args:
            geometry: The C++ geometry object.

        Note:
            Geometry objects should usually be constructed with the
            :func:`create_geometry` and not using this class
            initializer. This class is combined with different base
            classes that depend on the scalar type used in the Geometry.
        """
        self._cpp_object = geometry
        self._wrappers = {}

    def __eq__(self, other: object) -> bool:
        """Check that two wrappers hold the same geometry."""
        if not isinstance(other, Geometry):
            return NotImplemented
        return self._cpp_object == other._cpp_object

    def __hash__(self) -> int:
        """Hash of the wrapped geometry."""
        return hash(self._cpp_object)

    @cached_property
    def cmaps(self) -> tuple[_CoordinateElement, ...]:
        """The coordinate maps, one per cell type."""
        return tuple(_CoordinateElement(cm) for cm in self._cpp_object.cmaps)

    @property
    def cmap(self) -> _CoordinateElement:
        """The coordinate map (deprecated, use ``cmaps[0]``)."""
        warnings.warn(
            "cmap is deprecated. Use cmaps[0] instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.cmaps[0]

    @property
    def dim(self) -> int:
        """Dimension of the Euclidean coordinate system."""
        return self._cpp_object.dim

    @property
    def dofmaps(self) -> list[npt.NDArray[np.int32]]:
        """The geometry dofmaps, one per cell type."""
        return self._cpp_object.dofmaps

    @property
    def dofmap(self) -> npt.NDArray[np.int32]:
        """Dofmap for the geometry (deprecated, use ``dofmaps[0]``).

        Shape is ``(num_cells, dofs_per_cell)``.
        """
        warnings.warn(
            "dofmap is deprecated. Use dofmaps[0] instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.dofmaps[0]

    def index_map(self) -> _IndexMap:
        """Index map for the geometry points (nodes) distribution."""
        return _cached(self._wrappers, _IndexMap, self._cpp_object.index_map())

    @property
    def input_global_indices(self) -> npt.NDArray[np.int64]:
        """Global input indices of the geometry nodes."""
        return self._cpp_object.input_global_indices

    @property
    def x(self) -> npt.NDArray[Real]:
        """Geometry coordinate points.

        Shape is ``shape=(num_points, 3)``.
        """
        return self._cpp_object.x  # type: ignore[return-value]


class Mesh(typing.Generic[Real]):
    """A mesh."""

    _mesh: _cpp.mesh.Mesh_float32 | _cpp.mesh.Mesh_float64
    _ufl_domain: ufl.Mesh | None

    def __init__(
        self,
        msh: _cpp.mesh.Mesh_float32 | _cpp.mesh.Mesh_float64,
        domain: ufl.Mesh | None,
    ):
        """Initialize mesh from a C++ mesh.

        Args:
            msh: A C++ mesh object.
            domain: A UFL domain.

        Note:
            Mesh objects should usually be constructed using
            :func:`create_mesh` and not using this class initializer.
            This class is combined with different base classes that
            depend on the scalar type used in the Mesh.
        """
        self._cpp_object = msh
        self._ufl_domain = domain
        if self._ufl_domain is not None:
            self._ufl_domain._ufl_cargo = self._cpp_object

    @property
    def comm(self) -> _MPI.Comm:
        """MPI communicator associated with the mesh."""
        return self._cpp_object.comm

    @property
    def name(self) -> str:
        """Name of the mesh."""
        return self._cpp_object.name

    @name.setter
    def name(self, value: str) -> None:
        self._cpp_object.name = value

    def ufl_cell(self) -> ufl.Cell:
        """Return the UFL cell type.

        Note:
            This method is required for UFL compatibility.
        """
        return ufl.Cell(self.topology.cell_name())

    def ufl_domain(self) -> ufl.Mesh | None:
        """Return the ufl domain corresponding to the mesh.

        Returns:
            The UFL domain. Is ``None`` if the domain has not been set.

        Note:
            This method is required for UFL compatibility.
        """
        return self._ufl_domain

    def basix_cell(self) -> basix.CellType:
        """Return the Basix cell type."""
        return typing.cast(basix.CellType, getattr(basix.CellType, self.topology.cell_name()))

    def h(
        self, dim: int, entities: npt.NDArray[np.int32], num_threads: int = 1
    ) -> npt.NDArray[Real]:
        """Geometric size measure of cell entities.

        Args:
            dim: Topological dimension of the entities to compute the
                size measure of.
            entities: Indices of entities of dimension ``dim`` to
                compute size measure of.
            num_threads: Number of threads to use. Must be >= 1.

        Returns:
            Size measure for each requested entity.
        """
        return _cpp.mesh.h(  # type: ignore[return-value]
            self._cpp_object, entities, dim, num_threads
        )

    @cached_property
    def topology(self) -> Topology:
        """Mesh topology."""
        return Topology(self._cpp_object.topology)

    @cached_property
    def geometry(self) -> Geometry[Real]:
        """Mesh geometry."""
        return Geometry(self._cpp_object.geometry)


def _mesh_from_ufl_domain(domain: ufl.Mesh) -> Mesh:
    """Return the Python mesh associated with a UFL domain."""
    cargo = domain.ufl_cargo()
    if isinstance(cargo, Mesh):
        return cargo
    if isinstance(cargo, _cpp.mesh.Mesh_float32 | _cpp.mesh.Mesh_float64):
        return Mesh(cargo, domain)
    raise TypeError("Expecting to find a Mesh in the UFL domain.")


class MeshTags:
    """Mesh tags associate data (markers) with some mesh entities."""

    _cpp_object: (
        _cpp.mesh.MeshTags_int8
        | _cpp.mesh.MeshTags_int32
        | _cpp.mesh.MeshTags_int64
        | _cpp.mesh.MeshTags_float64
    )

    def __init__(
        self,
        meshtags: _cpp.mesh.MeshTags_int8
        | _cpp.mesh.MeshTags_int32
        | _cpp.mesh.MeshTags_int64
        | _cpp.mesh.MeshTags_float64,
    ):
        """Initialize tags from a C++ MeshTags object.

        Args:
            meshtags: C++ mesh tags object.

        Note:
            MeshTags objects should not usually be created using this
            initializer directly.

            A Python mesh is passed to the initializer as it may have
            UFL data attached that is not attached the C + + Mesh that is
            associated with the C + + ``meshtags`` object. If `mesh` is
            passed, ``mesh`` and ``meshtags`` must share the same C + +
            mesh.
        """
        self._cpp_object = meshtags

    def ufl_id(self) -> int:
        """Identiftying integer used by UFL."""
        return id(self)

    @cached_property
    def topology(self) -> Topology:
        """Mesh topology with which the tags are associated."""
        return Topology(self._cpp_object.topology)

    @property
    def dim(self) -> int:
        """Topological dimension of the tagged entities."""
        return self._cpp_object.dim

    @property
    def indices(self) -> npt.NDArray[np.int32]:
        """Indices of tagged mesh entities."""
        return self._cpp_object.indices

    @property
    def values(self) -> npt.NDArray[np.int8 | np.int32 | np.int64 | np.float64]:
        """Values associated with tagged mesh entities."""
        return self._cpp_object.values

    @property
    def name(self) -> str:
        """Name of the mesh tags object."""
        return self._cpp_object.name

    @name.setter
    def name(self, value: str) -> None:
        self._cpp_object.name = value

    def find(self, value: int | float) -> npt.NDArray[np.int32]:
        """Get a list of all entity indices with a given value.

        Args:
            value: Tag value to search for.

        Returns:
            Indices of entities with tag ``value``.
        """
        return self._cpp_object.find(value)  # type: ignore[arg-type]


class EntityMap:
    """Bidirectional map between entities in two topologies."""

    def __init__(self, entity_map: _cpp.mesh.EntityMap):
        """Initialise an entity map from a C++ `EntityMap` object.

        Note:
            `EntityMap` objects should not usually be created using this
            initializer directly.

        Args:
            entity_map: A C++ `EntityMap` object.
        """
        self._cpp_object = entity_map

    def sub_topology_to_topology(
        self, entities: npt.NDArray[np.int32], inverse: bool
    ) -> npt.NDArray[np.int32]:
        """Map entities between the sub-topology and the parent topology.

        If `inverse` is False, this function maps a list of
        `self.dim()`-dimensional entities from `self.sub_topology()` to
        the corresponding entities in `self.topology()`. If `inverse` is
        True, it performs the inverse mapping from `self.topology()` to
        `self.sub_topology()`. Entities that do not exist in the
        sub-topology are marked as -1.

        Note:
            If `inverse` is `True`, this function recomputes the inverse
            map on every call (it is not cached), which may be expensive
            if called repeatedly.

        Args:
            entities:
                A list of entity indices in the source topology.
            inverse:
                If False, maps from `self.sub_topology()` to
                `self.topology()`. If True, maps from `self.topology()`
                to `self.sub_topology()`.

        Returns:
            A list of mapped entity indices. Entities that don't exist
            in the target topology are marked as -1.
        """
        return self._cpp_object.sub_topology_to_topology(entities, inverse)

    @property
    def dim(self) -> int:
        """Topological dimension of the entities."""
        return self._cpp_object.dim

    @cached_property
    def topology(self) -> Topology:
        """The topology."""
        return Topology(self._cpp_object.topology)

    @cached_property
    def sub_topology(self) -> Topology:
        """The sub-topology."""
        return Topology(self._cpp_object.sub_topology)


def entity_map(
    topology: Topology,
    sub_topology: Topology,
    dim: int,
    sub_topology_to_topology: npt.NDArray[np.int32],
) -> EntityMap:
    """Create a bidirectional map between (sub) topologies.

    The map relates entities of dimension `dim` in `topology` and
    `sub_topology`.

    Args:
        topology: A topology.
        sub_topology: Topology of another mesh. This must be a
            "sub-topology" of `topology` i.e. every entity in
            `sub_topology` must also exist in `topology`.
        dim: The dimension of the entities
        sub_topology_to_topology: A list of entities in `topology` where
            `sub_topology_to_topology[i]` is the index in `topology`
            corresponding to entity `i` in `sub_topology`.
    """
    return EntityMap(
        _cpp.mesh.EntityMap(
            topology._cpp_object, sub_topology._cpp_object, dim, sub_topology_to_topology
        )
    )


def extract_cells_from_entities(
    topology_c: Topology,
    topology: Topology,
    entities: npt.NDArray[np.int32],
    entity_map: EntityMap | None = None,
) -> npt.NDArray[np.int32]:
    """Map integration entities of a topology to cells of a related one.

    Note:
        For ``(cell, local entity index)`` pairs and a lower-dimensional
        ``topology_c``, the connectivity of ``topology`` from its cells
        to entities of dimension ``topology_c.dim`` must have been
        computed.

    Args:
        topology_c: Topology to extract cell indices on.
        topology: Topology that ``entities`` belong to.
        entities: Integration entities. Either a list of cells of
            ``topology``, or an array of shape ``(num_entities, 2)`` of
            ``(cell, local entity index)`` pairs.
        entity_map: Map between ``topology`` and ``topology_c``.
            Required if ``topology_c`` is not ``topology``.

    Returns:
        Cell of ``topology_c`` for each of ``entities``, or -1 if there
        is none.
    """
    return _cpp.mesh.extract_cells_from_entities(
        topology_c._cpp_object,
        topology._cpp_object,
        entities,
        None if entity_map is None else entity_map._cpp_object,
    )


def compute_entity_permutations(
    topology: Topology, dim: int, num_threads: int = 1
) -> npt.NDArray[np.uint8]:
    """Compute the permutation of each cell-local entity of a dimension.

    Unlike :meth:`~dolfinx.mesh.Topology.create_entity_permutations`,
    the result is not stored on the topology, and it is always computed
    from the entities, never unpacked from the cell permutation info.
    The entities of dimension ``dim`` must already exist.

    Args:
        topology: The topology.
        dim: Topological dimension of the entities.
        num_threads: Number of threads to use.

    Returns:
        Permutation of each cell-local entity, flattened row-wise.
    """
    return _cpp.mesh.compute_entity_permutations(topology._cpp_object, dim, num_threads)


def compute_incident_entities(
    topology: Topology, entities: npt.NDArray[np.int32], d0: int, d1: int
) -> npt.NDArray[np.int32]:
    """Compute incident entities.

    Computes entities of dimension ``d1`` connected to ``entities`` of
    dimension ``d0``.

    Args:
        topology: The topology.
        entities: List of entities of dimension ``d0``.
        d0: Topological dimension.
        d1: Topological dimension to map to.

    Returns:
        Incident entity indices.
    """
    return _cpp.mesh.compute_incident_entities(topology._cpp_object, entities, d0, d1)


def compute_midpoints(
    msh: Mesh[Real], dim: int, entities: npt.NDArray[np.int32], num_threads: int = 1
) -> npt.NDArray[Real]:
    """Compute the midpoints of a set of mesh entities.

    Args:
        msh: The mesh.
        dim: Topological dimension of the mesh entities to consider.
        entities: Indices of entities in ``mesh`` to consider.
        num_threads: Number of threads to use. Must be >= 1.

    Returns:
        Midpoints of the entities, shape ``(num_entities, 3)``.
    """
    return _cpp.mesh.compute_midpoints(  # type: ignore[return-value]
        msh._cpp_object, dim, entities, num_threads
    )


def locate_entities(msh: Mesh, dim: int, marker: Callable) -> np.ndarray:
    """Compute mesh entities satisfying a geometric marking function.

    Args:
        msh: Mesh to locate entities on.
        dim: Topological dimension of the mesh entities to consider.
        marker: A function that takes an array of points ``x`` with
            shape ``(gdim, num_points)`` and returns an array of
            booleans of length ``num_points``, evaluating to `True` for
            entities to be located.

    Returns:
        Indices (local to the process) of marked mesh entities.
    """
    return _cpp.mesh.locate_entities(msh._cpp_object, dim, marker)


def locate_entities_boundary(msh: Mesh, dim: int, marker: Callable) -> np.ndarray:
    """Mesh entities connected to a boundary facet a geometric condition.

    Compute indices of all mesh entities that are attached to an owned
    boundary facet and evaluate to true for the provided geometric
    marking function. An entity is considered marked if the marker
    function evaluates to true for all of its vertices.

    For vertices and edges, in parallel this function will not
    necessarily mark all entities that are on the exterior boundary. For
    example, it is possible for a process to have a vertex that lies on
    the boundary without any of the attached facets being a boundary
    facet. When used to find degrees-of-freedom, e.g. using
    :func:`dolfinx.fem.locate_dofs_topological`, the function that uses
    the data returned by this function must typically perform some
    parallel communication.

    Args:
        msh: Mesh to locate boundary entities on.
        dim: Topological dimension of the mesh entities to consider
        marker: Function that takes an array of points ``x`` with shape
            ``(gdim, num_points)`` and returns an array of booleans of
            length ``num_points``, evaluating to ``True`` for entities
            to be located.

    Returns:
        Indices (local to the process) of marked mesh entities.
    """
    return _cpp.mesh.locate_entities_boundary(msh._cpp_object, dim, marker)


def transfer_meshtag(
    meshtag: MeshTags,
    msh1: Mesh,
    parent_cell: npt.NDArray[np.int32],
    parent_facet: npt.NDArray[np.int8] | None = None,
) -> MeshTags:
    """Create cell mesh tags on a refined mesh from parent mesh tags.

    Args:
        meshtag: Mesh tags on the coarse, parent mesh.
        msh1: The refined mesh.
        parent_cell: Index of the parent cell for each cell in the
            refined mesh.
        parent_facet: Index of the local parent facet for each cell
            in the refined mesh. Only required for transfer tags on
            facets.

    Returns:
        Mesh tags on the refined mesh.
    """
    if not isinstance(meshtag._cpp_object, _cpp.mesh.MeshTags_int32):
        raise TypeError("transfer_meshtag only supports MeshTags with int32 values.")

    if meshtag.dim == meshtag.topology.dim:
        mt = _cpp.refinement.transfer_cell_meshtag(
            meshtag._cpp_object, msh1.topology._cpp_object, parent_cell
        )
        return MeshTags(mt)
    elif meshtag.dim == meshtag.topology.dim - 1:
        if parent_facet is None:
            raise ValueError("parent_facet is required for transferring facet tags.")
        mt = _cpp.refinement.transfer_facet_meshtag(
            meshtag._cpp_object, msh1.topology._cpp_object, parent_cell, parent_facet
        )
        return MeshTags(mt)
    else:
        raise ValueError("MeshTag transfer is supported on cells or facets.")


def uniform_refine(
    msh: Mesh,
    partitioner: _RefinePartitioner | None = None,
    ghost_mode: GhostMode = GhostMode.none,
) -> Mesh:
    """Uniformly refine a mesh.

    Note:
        Using the default partitioner for the refined mesh, the refined
        mesh will **not** include ghosts cells (cells connected by facet
        to an owned cells) even if the parent mesh is ghosted. The
        refined cells will be on the same process as the parent cell.

    Args:
        msh: Mesh from which to create the refined mesh.
        partitioner: Partitioner to distribute the refined mesh.
            If ``None`` is passed (default) no redistribution will happen.
        ghost_mode: Ghost mode of the refined mesh, passed to
            ``partitioner``. Has no effect if ``partitioner`` is ``None``.

    Returns:
        The refined mesh.
    """
    _cpp_mesh = _uniform_refine(msh._cpp_object, _wrap_partitioner(partitioner), ghost_mode)
    if msh._ufl_domain is None:
        # A mixed-topology mesh has no UFL domain to carry over.
        return Mesh(_cpp_mesh, None)
    # Create new ufl domain as it will carry a reference to the C++ mesh
    # in the ufl_cargo
    ufl_domain = ufl.Mesh(msh._ufl_domain.ufl_coordinate_element())
    return Mesh(_cpp_mesh, ufl_domain)


def refine(
    msh: Mesh,
    edges: np.ndarray | None = None,
    partitioner: _RefinePartitioner | IdentityPartitionerPlaceholder | None = (
        IdentityPartitionerPlaceholder()
    ),
    option: RefinementOption = RefinementOption.parent_cell,
    ghost_mode: GhostMode = GhostMode.none,
) -> tuple[Mesh, npt.NDArray[np.int32] | None, npt.NDArray[np.int8] | None]:
    """Refine a mesh.

    Note:
        Using the `None` partitioner for the refined mesh, the refined mesh
        will **not** include ghosts cells (cells connected by facet to an
        owned cells) even if the parent mesh is ghosted. The refined cells
        will be on the same process as the parent cell.

    Args:
        msh: Mesh from which to create the refined mesh.
        edges: Indices of edges to split during refinement. If ``None``,
            mesh refinement is uniform.
        partitioner: Partitioner to distribute the refined mesh. If a
            :py:class:`IdentityPartitionerPlaceholder` is passed (default)
            no redistribution is performed, i.e. refined cells remain on
            the same process as the parent cell, and the refined mesh
            always includes ghost cells. If a custom partitioner is
            passed, it will be used for distributing the refined mesh. If
            ``None`` is passed no redistribution will happen.
        option: Controls whether parent cells and/or parent facets are
            computed. Must include parent cells if ``partitioner`` is an
            :py:class:`IdentityPartitionerPlaceholder` (default).
        ghost_mode: Ghost mode used in the mesh partitioning, passed to
            ``partitioner`` at call time if it is a callable. Has no
            effect if ``partitioner`` is an
            :py:class:`IdentityPartitionerPlaceholder`.

    Returns:
       Refined mesh, (optional) parent cells, (optional) parent facets.
       The parent data is in the order of the refined cells before
       distribution, not the order of the cells in the refined mesh. The
       two are related by ``original_cell_index`` of the refined mesh
       topology.
    """
    mesh1, parent_cell, parent_facet = _cpp.refinement.refine(
        msh._cpp_object, edges, _wrap_partitioner(partitioner), option, ghost_mode
    )
    if msh._ufl_domain is None:
        raise ValueError("Cannot refine a mesh without a UFL domain.")
    # Create a new UFL domain to associate with the refined mesh.
    ufl_domain = ufl.Mesh(msh._ufl_domain.ufl_coordinate_element())
    return Mesh(mesh1, ufl_domain), parent_cell, parent_facet


@typing.overload
def _wrap_partitioner(fn: None) -> None: ...


@typing.overload
def _wrap_partitioner(fn: Callable) -> Callable: ...


@typing.overload
def _wrap_partitioner(fn: IdentityPartitionerPlaceholder) -> IdentityPartitionerPlaceholder: ...


def _wrap_partitioner(
    fn: Callable | IdentityPartitionerPlaceholder | None,
) -> Callable | IdentityPartitionerPlaceholder | None:
    """Adapt Python graphs and unwrap native partitioner handles."""
    if isinstance(fn, (GraphPartitioner, GeometricPartitioner, HybridPartitioner)):
        return fn._cpp_object

    if fn is None or isinstance(
        fn,
        (
            _cpp.graph.GraphPartitioner,
            _cpp.graph.GeometricPartitioner,
            _cpp.graph.HybridPartitioner,
            IdentityPartitionerPlaceholder,
        ),
    ):
        return fn

    @wraps(fn)
    def _wrapped(comm, nparts, local_graph, *args):
        dest = fn(comm, nparts, AdjacencyList(local_graph), *args)
        return dest._cpp_object if isinstance(dest, AdjacencyList) else dest

    return _wrapped


def _get_mesh_partitioner(
    comm: _MPI.Comm, partitioner: _MeshPartitioner
) -> tuple[Callable | None, npt.NDArray[np.int32] | None]:
    """Get a cell partitioner and optional cell weights."""
    partitioner_fn: Callable | None
    if partitioner is None:
        partitioner_fn = _cpp.graph.partitioner() if comm.size > 1 else None
        return partitioner_fn, None
    if isinstance(partitioner, tuple):
        if len(partitioner) != 2:
            raise ValueError("partitioner tuple must have two entries.")
        partitioner_fn, cell_weights = partitioner
        if partitioner_fn is None:
            raise ValueError("The partitioner in the tuple must not be None.")
        return _wrap_partitioner(partitioner_fn), cell_weights
    return _wrap_partitioner(partitioner), None


def mark_maximum(
    values: npt.NDArray[Real],
    index_map: _IndexMap,
    theta: float,
) -> npt.NDArray[np.int32]:
    r"""Return local indices of values exceeding a fraction of the max.

    Computes the maximum :math:`\max_j v_j` of ``values`` over the locally
    owned entries on every rank of ``index_map``'s communicator, and
    returns the local indices :math:`i` satisfying
    :math:`v_i > \theta \max_j v_j`. This is commonly referred to as
    'maximum marking' in the adaptive finite element literature.

    Note:
        Ghost entries of ``values`` must be up to date, i.e.
        ``scatter_forward`` must have been called since the owned entries
        were last modified.

        :math:`\theta = 1` marks nothing, since no entry can strictly
        exceed the true maximum. :math:`\theta = 0` is rejected, since the
        threshold would be 0 and the criterion would degenerate to marking
        every entry with a positive value.

    Args:
        values: Values, often with each entry associated with a mesh
            entity, e.g. an error indicator.
        index_map: Index map describing the parallel layout of ``values``.
        theta: Cut-off parameter, :math:`0 < \theta \leq 1`.

    Returns:
        Local indices, ascending and including ghosts, of the entries
        satisfying :math:`v_i > \theta \max_j v_j`.
    """
    return _mark_maximum(values, index_map._cpp_object, theta)


def mark_equidistribution(
    values: npt.NDArray[Real],
    index_map: _IndexMap,
    theta: float,
) -> npt.NDArray[np.int32]:
    r"""Return local indices of values exceeding a fraction of the mean.

    Computes the mean :math:`\frac{1}{N} \sum_j v_j` of ``values``
    :math:`v` over the locally owned entries on every rank of
    ``index_map``'s communicator, where :math:`N` is the global number of
    entries, and returns the local indices :math:`i` satisfying
    :math:`v_i > \frac{\theta^2}{N} \sum_j v_j`.

    Each entry is expected to hold a squared error indicator,
    :math:`v_i = \eta_i^2`, so that :math:`\frac{1}{N} \sum_j v_j` is the
    mean square (MS) :math:`\|\eta\|_2^2 / N` of the indicators and the
    criterion reads :math:`\eta_i^2 > \theta^2 \|\eta\|_2^2 / N`. This is
    commonly referred to as 'equidistribution marking' in the adaptive
    finite element literature.

    Note:
        Ghost entries of ``values`` must be up to date, i.e.
        ``scatter_forward`` must have been called since the owned entries
        were last modified.

        :math:`\theta = 0` is rejected, since the
        threshold would be 0 and the criterion would degenerate to marking
        every entry with a positive value.

    Args:
        values: Values, often with each entry associated with a mesh
            entity, e.g. a squared error indicator :math:`\eta_i^2`.
        index_map: Index map describing the parallel layout of ``values``.
        theta: Cut-off parameter, :math:`0 < \theta \leq 1`.

    Returns:
        Local indices, ascending and including ghosts, of the entries
        satisfying :math:`v_i > \frac{\theta^2}{N} \sum_j v_j`.
    """
    return _mark_equidistribution(values, index_map._cpp_object, theta)


def _wrap_cell_reorder(
    reorder_fn: CellReorderFunc | _cpp.graph.GeometricReorderer | None,
) -> Callable | _cpp.graph.GeometricReorderer | None:
    """Adapt a cell reordering callable to the C++ calling convention.

    C++ calls the reordering function with a C++ adjacency list, so a
    Python callable is wrapped to receive an
    :class:`~dolfinx.graph.AdjacencyList`. A geometric reorderer is an
    opaque C++ handle that is called with cell centroids rather than the
    dual graph, and is passed through unchanged.
    """
    if reorder_fn is None or isinstance(reorder_fn, _cpp.graph.GeometricReorderer):
        return reorder_fn

    def reorder(dual_graph: _cpp.graph.AdjacencyList_int32) -> npt.NDArray[np.int32]:
        return reorder_fn(AdjacencyList(dual_graph))

    return reorder


def _create_mesh_coordinate_element(
    e: ufl.Mesh
    | basix.finite_element.FiniteElement
    | basix.ufl._BasixElement
    | basix.ufl._BlockedElement
    | _CoordinateElement,
    gdim: int,
) -> tuple[_CoordinateElement, ufl.Mesh | None]:
    """Create a coordinate element and UFL domain from a mesh element."""
    if isinstance(e, ufl.domain.Mesh):
        e_ufl = typing.cast(basix.ufl._ElementBase, e.ufl_coordinate_element())
        return _coordinate_element_from_basix(e_ufl.basix_element), e
    if isinstance(e, basix.finite_element.FiniteElement):
        cmap = _coordinate_element_from_basix(e)
        e_ufl = basix.ufl.blocked_element(basix.ufl._BasixElement(e), shape=(gdim,))
        domain = ufl.Mesh(e_ufl)
        assert domain.geometric_dimension == gdim
        return cmap, domain
    if isinstance(e, ufl.finiteelement.AbstractFiniteElement):
        cmap = _coordinate_element_from_basix(e.basix_element)
        domain = ufl.Mesh(e)
        assert domain.geometric_dimension == gdim
        return cmap, domain
    if isinstance(e, _CoordinateElement):
        return e, None
    raise TypeError(f"Unsupported element type {type(e)}.")


def create_mesh(
    comm: _MPI.Comm,
    cells: npt.NDArray[np.int64],
    e: ufl.Mesh
    | basix.finite_element.FiniteElement
    | basix.ufl._BasixElement
    | basix.ufl._BlockedElement
    | _CoordinateElement,
    x: npt.NDArray[np.floating],
    partitioner: _MeshPartitioner = None,
    ghost_mode: GhostMode = GhostMode.none,
    max_facet_to_cell_links: int = 2,
    num_threads: int = 1,
    reorder_fn: CellReorderFunc | _cpp.graph.GeometricReorderer | None = None,
) -> Mesh:
    """Create a mesh from topology and geometry arrays.

    Args:
        comm: MPI communicator to define the mesh on.
        cells: Cells of the mesh. ``cells[i]`` are the 'nodes' of
            cell ``i``.
        e: UFL mesh or coordinate element. The mesh scalar type is
            determined by the scalar type of ``e``.
        x: Mesh geometry ('node' coordinates), with shape
            ``(num_nodes, gdim)``.
        partitioner: ``None``, a partitioner function, or a pair
            ``(partitioner, cell_weights)``. Cell weights may be ``None``
            or an array of weights associated with each cell in ``cells``.
        ghost_mode: Ghost mode used in the mesh partitioning, passed to
            ``partitioner`` at call time.
        max_facet_to_cell_links: Maximum number of cells a facet can
            be connected to.
        num_threads: Number of threads to use to build mesh. Must be
            greater than 0.
        reorder_fn: A graph reordering callable receives the local cell
            dual graph as an :class:`~dolfinx.graph.AdjacencyList`. The
            built-in ``graph.reorder_morton`` and
            ``graph.reorder_hilbert`` receive local cell centroids. Both
            return an array mapping each cell index to its new index. If
            ``None`` (default), reverse Cuthill-McKee ordering is used.

    Note:
        If required, the coordinates ``x`` will be cast to the same
        scalar type as the domain/element ``e``.

    Returns:
        A mesh.
    """
    partitioner_fn, cell_weights = _get_mesh_partitioner(comm, partitioner)

    x = np.asarray(x, order="C")
    if x.ndim == 1:
        gdim = 1
    else:
        gdim = x.shape[1]

    cmap, domain = _create_mesh_coordinate_element(e, gdim)

    x = np.asarray(x, dtype=cmap.dtype, order="C")
    cells = np.asarray(cells, dtype=np.int64, order="C")
    if cell_weights is not None:
        cell_weights = np.asarray(cell_weights, dtype=np.int32, order="C")
    msh: _cpp.mesh.Mesh_float32 | _cpp.mesh.Mesh_float64 = _cpp.mesh.create_mesh(
        comm=comm,
        cells=cells,
        element=cmap._cpp_object,
        x=x,
        partitioner=partitioner_fn,
        ghost_mode=ghost_mode,
        max_facet_to_cell_links=max_facet_to_cell_links,
        num_threads=num_threads,
        cell_weights=cell_weights,
        reorder_fn=_wrap_cell_reorder(reorder_fn),
    )

    return Mesh(msh, domain)


def create_submesh(
    msh: Mesh, dim: int, entities: npt.NDArray[np.int32]
) -> tuple[Mesh, EntityMap, EntityMap, npt.NDArray[np.int32]]:
    """Create a mesh with specified entities from another mesh.

    Args:
        msh: Mesh to create the sub-mesh from.
        dim: Topological dimension of the entities in ``msh`` to include
            in the sub-mesh.
        entities: Indices of entities in ``msh`` to include in the
            sub-mesh.

    Returns:
        The (1) sub mesh, (2) entity map, (3) vertex map, and (4) node
        map (geometry). Each of the maps maps a local index of the sub mesh
        to a local index of ``msh``.
    """
    submsh, entity_map, vertex_map, geom_map = _cpp.mesh.create_submesh(
        msh._cpp_object, dim, entities
    )
    submsh_domain = ufl.Mesh(
        basix.ufl.element(
            "Lagrange",
            to_string(submsh.topology.cell_type),
            submsh.geometry.cmaps[0].degree,
            basix.LagrangeVariant(submsh.geometry.cmaps[0].variant),
            shape=(submsh.geometry.dim,),
            dtype=submsh.geometry.x.dtype,
        )
    )
    return (Mesh(submsh, submsh_domain), EntityMap(entity_map), EntityMap(vertex_map), geom_map)


def meshtags(
    msh: Mesh,
    dim: int,
    entities: npt.NDArray[np.int32],
    values: np.ndarray | int | float,
    name: str = "mesh_tags",
) -> MeshTags:
    """Create mesh tags that associate data with a subset of mesh entities.

    Args:
        msh: The mesh.
        dim: Topological dimension of the mesh entity.
        entities: Indices(local to process) of entities to associate
            values with . The array must be sorted and must not contain
            duplicates.
        values: The corresponding value for each entity.
        name: Name of the meshtags.

    Returns:
        A mesh tags object.

    Note:
        The type of the returned MeshTags is inferred from the type of
        ``values``.
    """
    if isinstance(values, int):
        if not (np.iinfo(np.int32).min <= values <= np.iinfo(np.int32).max):
            raise ValueError("Tag value is out of range for int32.")
        values = np.full(entities.shape, values, dtype=np.int32)
    elif isinstance(values, float):
        values = np.full(entities.shape, values, dtype=np.double)

    values = np.asarray(values)
    ftype: (
        type[_cpp.mesh.MeshTags_int8]
        | type[_cpp.mesh.MeshTags_int32]
        | type[_cpp.mesh.MeshTags_int64]
        | type[_cpp.mesh.MeshTags_float64]
    )
    if values.dtype == np.int8:
        ftype = _cpp.mesh.MeshTags_int8
    elif values.dtype == np.int32:
        ftype = _cpp.mesh.MeshTags_int32
    elif values.dtype == np.int64:
        ftype = _cpp.mesh.MeshTags_int64
    elif values.dtype == np.float64:
        ftype = _cpp.mesh.MeshTags_float64
    else:
        raise TypeError(f"Type {values.dtype} not supported.")

    return MeshTags(
        ftype(msh.topology._cpp_object, dim, np.asarray(entities, dtype=np.int32), values, name)
    )


def meshtags_from_entities(
    msh: Mesh,
    dim: int,
    entities: AdjacencyList,
    values: npt.NDArray[typing.Any],
    name: str = "mesh_tags",
) -> MeshTags:
    """Create mesh tags that associate data with a subset of mesh entities.

    The entities are defined by their vertices.

    Args:
        msh: The mesh.
        dim: Topological dimension of the mesh entity.
        entities: Entities to associated values with, with entities
            defined by their vertices.
        values: The corresponding value for each entity.
        name: Name of the meshtags.

    Returns:
        A mesh tags object.

    Note:
        The type of the returned MeshTags is inferred from the type of
        ``values``.
    """
    if isinstance(values, int):
        if not np.can_cast(values, np.int32):
            raise ValueError("Tag value is out of range for int32.")
        values = np.full(entities.num_nodes, values, dtype=np.int32)
    elif isinstance(values, float):
        values = np.full(entities.num_nodes, values, dtype=np.double)
    values = np.asarray(values)
    return MeshTags(
        _cpp.mesh.create_meshtags(msh.topology._cpp_object, dim, entities._cpp_object, values, name)  # type: ignore[arg-type]
    )


def create_interval(
    comm: _MPI.Comm,
    nx: int,
    points: npt.ArrayLike,
    dtype: npt.DTypeLike = default_real_type,
    ghost_mode: GhostMode = GhostMode.shared_facet,
    partitioner: _Partitioner | None = None,
    gdim: int = 1,
) -> Mesh:
    """Create an interval mesh.

    Args:
        comm: MPI communicator.
        nx: Number of cells.
        points: Coordinates of the end points.
        dtype: Float type for the mesh geometry(``numpy.float32``
            or ``numpy.float64``).
        ghost_mode: Ghost mode used in the mesh partitioning. Options
            are ``GhostMode.none`` and ``GhostMode.shared_facet``.
        partitioner: Partitioning function to use for determining the
            parallel distribution of cells across MPI ranks.
        gdim: Geometric dimension. The interval lies along the first
            coordinate axis; remaining components are zero.

    Returns:
        An interval mesh.
    """
    if not (np.issubdtype(dtype, np.float32) or np.issubdtype(dtype, np.float64)):
        raise TypeError(f"Unsupported mesh geometry float type: {dtype}")
    partitioner_fn = _wrap_partitioner(partitioner)
    if partitioner_fn is None and comm.size > 1:
        partitioner_fn = _cpp.graph.partitioner()
    domain = ufl.Mesh(
        basix.ufl.element(
            "Lagrange",
            "interval",
            1,
            lagrange_variant=basix.LagrangeVariant.unset,
            shape=(gdim,),
            dtype=dtype,
        )
    )
    msh: _cpp.mesh.Mesh_float32 | _cpp.mesh.Mesh_float64
    if np.issubdtype(dtype, np.float32):
        msh = _cpp.mesh.create_interval_float32(comm, nx, points, ghost_mode, partitioner_fn, gdim)  # type: ignore[arg-type]
    else:
        msh = _cpp.mesh.create_interval_float64(comm, nx, points, ghost_mode, partitioner_fn, gdim)  # type: ignore[arg-type]

    return Mesh(msh, domain)


def create_unit_interval(
    comm: _MPI.Comm,
    nx: int,
    dtype: npt.DTypeLike = default_real_type,
    ghost_mode: GhostMode = GhostMode.shared_facet,
    partitioner: _Partitioner | None = None,
    gdim: int = 1,
) -> Mesh:
    """Create a mesh on the unit interval.

    Args:
        comm: MPI communicator.
        nx: Number of cells.
        dtype: Float type for the mesh geometry(``numpy.float32``
            or ``numpy.float64``).
        ghost_mode: Ghost mode used in the mesh partitioning. Options
            are ``GhostMode.none`` and ``GhostMode.shared_facet``.
        partitioner: Partitioning function to use for determining the
            parallel distribution of cells across MPI ranks.
        gdim: Geometric dimension. The interval lies along the first
            coordinate axis; remaining components are zero.

    Returns:
        A unit interval mesh with end points at 0 and 1.
    """
    return create_interval(
        comm, nx, [0.0, 1.0], dtype=dtype, ghost_mode=ghost_mode, partitioner=partitioner, gdim=gdim
    )


def create_rectangle(
    comm: _MPI.Comm,
    points: npt.ArrayLike,
    n: Sequence[int],
    cell_type: CellType = CellType.triangle,
    dtype: npt.DTypeLike = default_real_type,
    ghost_mode: GhostMode = GhostMode.shared_facet,
    partitioner: _Partitioner | None = None,
    diagonal: DiagonalType = DiagonalType.right,
    gdim: int = 2,
) -> Mesh:
    """Create a rectangle mesh.

    Args:
        comm: MPI communicator.
        points: Coordinates of the lower - left and upper - right
            corners of the rectangle.
        n: Number of cells in each direction.
        cell_type: Mesh cell type.
        dtype: Float type for the mesh geometry(``numpy.float32``
            or ``numpy.float64``)
        ghost_mode: Ghost mode used in the mesh partitioning.
        partitioner: Function that computes the parallel distribution of
            cells across MPI ranks.
        diagonal: Direction of diagonal of triangular meshes.
            See :class:`DiagonalType` for available options.
        gdim: Geometric dimension. The rectangle lies in the first 2
            coordinate axes; remaining components are zero.

    Returns:
        A mesh of a rectangle.
    """
    if not (np.issubdtype(dtype, np.float32) or np.issubdtype(dtype, np.float64)):
        raise TypeError(f"Unsupported mesh geometry float type: {dtype}")
    partitioner_fn = _wrap_partitioner(partitioner)
    if partitioner_fn is None and comm.size > 1:
        partitioner_fn = _cpp.graph.partitioner()
    domain = ufl.Mesh(
        basix.ufl.element(
            "Lagrange",
            cell_type.name,
            1,
            lagrange_variant=basix.LagrangeVariant.unset,
            shape=(gdim,),
            dtype=dtype,
        )
    )
    msh: _cpp.mesh.Mesh_float32 | _cpp.mesh.Mesh_float64
    if np.issubdtype(dtype, np.float32):
        msh = _cpp.mesh.create_rectangle_float32(
            comm,
            points,  # type: ignore[arg-type]
            n,
            cell_type,
            partitioner_fn,
            diagonal,
            gdim,
            ghost_mode,
        )
    else:
        msh = _cpp.mesh.create_rectangle_float64(
            comm,
            points,  # type: ignore[arg-type]
            n,
            cell_type,
            partitioner_fn,
            diagonal,
            gdim,
            ghost_mode,
        )

    return Mesh(msh, domain)


def create_unit_square(
    comm: _MPI.Comm,
    nx: int,
    ny: int,
    cell_type: CellType = CellType.triangle,
    dtype: npt.DTypeLike = default_real_type,
    ghost_mode: GhostMode = GhostMode.shared_facet,
    partitioner: _Partitioner | None = None,
    diagonal: DiagonalType = DiagonalType.right,
    gdim: int = 2,
) -> Mesh:
    """Create a mesh of a unit square.

    Args:
        comm: MPI communicator.
        nx: Number of cells in the "x" direction.
        ny: Number of cells in the "y" direction.
        cell_type: Mesh cell type.
        dtype: Float type for the mesh geometry(``numpy.float32``
            or ``numpy.float64``).
        ghost_mode: Ghost mode used in the mesh partitioning.
        partitioner: Function that computes the parallel distribution of
            cells across MPI ranks.
        diagonal:
            Direction of diagonal. See :class:`DiagonalType` for
            available options.
        gdim: Geometric dimension. The square lies in the first 2
            coordinate axes; remaining components are zero.

    Returns:
        A mesh of a square with corners at ``(0, 0)`` and ``(1, 1)``.
    """
    return create_rectangle(
        comm,
        [np.array([0.0, 0.0]), np.array([1.0, 1.0])],
        (nx, ny),
        cell_type,
        dtype=dtype,
        ghost_mode=ghost_mode,
        partitioner=partitioner,
        diagonal=diagonal,
        gdim=gdim,
    )


def create_box(
    comm: _MPI.Comm,
    points: list[npt.ArrayLike],
    n: Sequence[int],
    cell_type: CellType = CellType.tetrahedron,
    dtype: npt.DTypeLike = default_real_type,
    ghost_mode: GhostMode = GhostMode.shared_facet,
    partitioner: _Partitioner | None = None,
) -> Mesh:
    """Create a box mesh.

    Args:
        comm: MPI communicator.
        points: Coordinates of the 'lower-left' and 'upper-right'
            corners of the box.
        n: List of cells in each direction
        cell_type: The cell type.
        dtype: Float type for the mesh geometry(``numpy.float32``
            or ``numpy.float64``).
        ghost_mode: The ghost mode used in the mesh partitioning.
        partitioner: Function that computes the parallel distribution of
            cells across MPI ranks.

    Returns:
        A mesh of a box domain.
    """
    if not (np.issubdtype(dtype, np.float32) or np.issubdtype(dtype, np.float64)):
        raise TypeError(f"Unsupported mesh geometry float type: {dtype}")
    partitioner_fn = _wrap_partitioner(partitioner)
    if partitioner_fn is None and comm.size > 1:
        partitioner_fn = _cpp.graph.partitioner()
    domain = ufl.Mesh(
        basix.ufl.element(
            "Lagrange",
            cell_type.name,
            1,
            lagrange_variant=basix.LagrangeVariant.unset,
            shape=(3,),
            dtype=dtype,
        )
    )
    msh: _cpp.mesh.Mesh_float32 | _cpp.mesh.Mesh_float64
    if np.issubdtype(dtype, np.float32):
        msh = _cpp.mesh.create_box_float32(comm, points, n, cell_type, partitioner_fn, ghost_mode)  # type: ignore[arg-type]
    else:
        msh = _cpp.mesh.create_box_float64(comm, points, n, cell_type, partitioner_fn, ghost_mode)  # type: ignore[arg-type]

    return Mesh(msh, domain)


def create_unit_cube(
    comm: _MPI.Comm,
    nx: int,
    ny: int,
    nz: int,
    cell_type: CellType = CellType.tetrahedron,
    dtype: npt.DTypeLike = default_real_type,
    ghost_mode: GhostMode = GhostMode.shared_facet,
    partitioner: _Partitioner | None = None,
) -> Mesh:
    """Create a mesh of a unit cube.

    Args:
        comm: MPI communicator.
        nx: Number of cells in "x" direction.
        ny: Number of cells in "y" direction.
        nz: Number of cells in "z" direction.
        cell_type: Mesh cell type
        dtype: Float type for the mesh geometry(``numpy.float32``
            or ``numpy.float64``).
        ghost_mode: Ghost mode used in the mesh partitioning.
        partitioner: Function that computes the parallel distribution of
            cells across MPI ranks.

    Returns:
        A mesh of an axis-aligned unit cube with corners at ``(0, 0, 0)``
        and ``(1, 1, 1)``.
    """
    return create_box(
        comm,
        [np.array([0.0, 0.0, 0.0]), np.array([1.0, 1.0, 1.0])],
        (nx, ny, nz),
        cell_type,
        dtype,
        ghost_mode,
        partitioner,
    )


def entities_to_geometry(
    msh: Mesh,
    dim: int,
    entities: npt.NDArray[np.int32],
    permute: bool = False,
    num_threads: int = 1,
) -> npt.NDArray[np.int32]:
    """Geometric DOFs associated with the closure of given mesh entities.

    Args:
        msh: The mesh.
        dim: Topological dimension of the entities of interest.
        entities: Entity indices (local to the process).
        permute: Permute the DOFs such that they are consistent with the
            orientation of `dim`-dimensional mesh entities. This
            requires `create_cell_permutations` to be called first.
        num_threads: Number of threads to use. Must be >= 1.

    Returns:
        The geometric DOFs associated with the closure of the entities
        in `entities`.
    """
    return _cpp.mesh.entities_to_geometry(msh._cpp_object, dim, entities, permute, num_threads)


def cell_normals(
    msh: Mesh[Real], dim: int, entities: npt.NDArray[np.int32], num_threads: int = 1
) -> npt.NDArray[Real]:
    """Compute the normal to a set of mesh entities.

    Args:
        msh: The mesh.
        dim: Topological dimension of the entities.
        entities: Entity indices (local to the process).
        num_threads: Number of threads to use. Must be >= 1.

    Returns:
        Normal vectors, ``shape=(len(entities), 3)``.
    """
    return _cpp.mesh.cell_normals(  # type: ignore[return-value]
        msh._cpp_object, dim, entities, num_threads
    )


def compute_cell_orientations(topology: Topology) -> npt.NDArray[np.int8]:
    """Compute a consistent orientation of the cells of a surface mesh.

    The normal of a cell on a surface, e.g. :class:`ufl.CellNormal`,
    follows the order of its vertices, so neighbouring cells may point
    to opposite sides. This returns, for each cell, the sign that makes
    them agree.

    Cells connected through shared edges form a surface; cells meeting
    only at a vertex are not connected. Each surface is oriented by its
    cell with the lowest global index (which gets ``1``), so the
    orientation is partition dependent.

    A consistent normal, e.g. for the surface curl
    ``rot(w) = dot(n, curl(w))`` of a vector field ``w``, is then

    .. code-block:: python

        o = compute_cell_orientations(msh.topology)
        Q = dolfinx.fem.functionspace(msh, ("DG", 0))
        o_h = dolfinx.fem.Function(Q)
        o_h.x.array[Q.dofmap.list[:, 0]] = o
        n = o_h * ufl.CellNormal(msh)

    Warning:
        The values are in local cell order. The degrees-of-freedom of a
        piecewise constant space are not guaranteed to follow that
        order, as the dofmap may be reordered. Assign the values
        through its dofmap, as above, rather than with
        ``o_h.x.array[:] = o``.

    Note:
        Collective. Creates the edges, the cell-to-edge connectivity and
        the edge permutations if not already created.

    Args:
        topology: Topology of a mesh of triangles or quadrilaterals.

    Returns:
        For each owned and ghost cell, in local cell order, ``1`` if its
        vertex order agrees with the orientation of its surface and
        ``-1`` otherwise.

    Raises:
        ValueError: If the topological dimension is not 2.
        RuntimeError: If the surface cannot be oriented, e.g. a Möbius
            strip, or an edge is shared by more than two cells.
    """
    # Checked before creating connectivities, which would be wasted or
    # fail on a mesh that is not a surface. C++ raises the same error.
    if topology.dim != 2:
        raise ValueError(
            "Cell orientations need a surface mesh (topological dimension 2), "
            f"not dimension {topology.dim}."
        )
    topology.create_connectivity(2, 1)
    topology.create_entity_permutations(1)
    return _cpp.mesh.compute_cell_orientations(topology._cpp_object)


def exterior_facet_indices(topology: Topology) -> npt.NDArray[np.int32]:
    """Compute the indices of exterior facets that are owned by the caller.

    An exterior facet (co-dimension 1) is one that is connected globally
    to only one cell (co-dimension 0).

    Note:
        This is a collective operation that should be called on all
        processes.

    Args:
        topology: The topology

    Returns:
        Sorted list of owned facet indices that are exterior facets of
        the mesh.
    """
    return _cpp.mesh.exterior_facet_indices(topology._cpp_object)


def create_geometry(
    index_map: _IndexMap,
    dofmap: npt.NDArray[np.int32],
    element: _CoordinateElement,
    x: np.ndarray,
    input_global_indices: npt.NDArray[np.int64],
) -> Geometry:
    """Create a Geometry object.

    Args:
        index_map: Index map describing the layout of the geometry
            points (nodes).
        dofmap: The geometry (point) dofmap. For a cell, it gives the
            row in the point coordinates ``x`` of each local geometry
            node. ``shape=(num_cells, num_dofs_per_cell)``.
        element: Element that describes the cell geometry map.
        x: The point coordinates. The shape is
            ``(num_points, geometric_dimension).``
        input_global_indices: The 'global' input index of each point,
            commonly from a mesh input file.
    """
    if x.dtype not in (np.float32, np.float64):
        raise TypeError(f"Unknown floating type for geometry, got: {x.dtype}")
    if (dtype := np.dtype(element.dtype)) != x.dtype:
        raise ValueError(f"Mismatch in x dtype ({x.dtype}) and coordinate element ({dtype})")

    cpp_element = element._cpp_object
    if isinstance(cpp_element, _cpp.fem.CoordinateElement_float64):
        return Geometry(
            _cpp.mesh.Geometry_float64(
                index_map._cpp_object, dofmap, cpp_element, x, input_global_indices
            )
        )
    elif isinstance(cpp_element, _cpp.fem.CoordinateElement_float32):
        return Geometry(
            _cpp.mesh.Geometry_float32(
                index_map._cpp_object, dofmap, cpp_element, x, input_global_indices
            )
        )
    else:
        raise TypeError(f"Unknown floating type for coordinate element, got: {dtype}")


def transfer_meshtags_to_submesh(
    entity_tag: MeshTags,
    submesh: Mesh,
    cell_to_parent: EntityMap,
    vertex_to_parent: EntityMap,
) -> MeshTags:
    """Transfer a ``entity_tag`` from a parent mesh to a ``submesh``.

    The ``cell_to_parent``/``vertex_to_parent`` order matches the
    ``(entity_map, vertex_map)`` order that :func:`create_submesh`
    returns, so its result can be unpacked and passed straight through.

    Args:
        entity_tag: Tag to transfer
        submesh: Submesh to transfer tag to
        cell_to_parent: Mapping from submesh cells to parent entities
        vertex_to_parent: Mapping from submesh vertices to parent
            mesh vertices
    Returns:
        The transferred meshtags object on the submesh.
    """
    dim = entity_tag.dim
    sub_tdim = submesh.topology.dim
    if dim > sub_tdim:
        raise ValueError(
            f"Cannot transfer meshtags of dimension {dim} to submesh with topological "
            f"dimension {sub_tdim}."
        )

    submesh.topology.create_connectivity(sub_tdim, sub_tdim)
    submesh.topology.create_connectivity(entity_tag.dim, 0)
    submesh.topology.create_connectivity(sub_tdim, entity_tag.dim)
    entity_tag.topology.create_connectivity(dim, 0)
    entity_tag.topology.create_connectivity(dim, sub_tdim)
    dtype = entity_tag.values.dtype
    ftype: Callable[..., typing.Any]
    if dtype == np.int32:
        ftype = _cpp.mesh.transfer_meshtags_to_submesh_int32
    elif dtype == np.int64:
        ftype = _cpp.mesh.transfer_meshtags_to_submesh_int64
    elif dtype == np.float64:
        ftype = _cpp.mesh.transfer_meshtags_to_submesh_float64
    else:
        raise TypeError(f"MeshTags with dtype {dtype} not supported for transfer to submesh.")
    cpp_tag = ftype(
        entity_tag._cpp_object,  # type: ignore[arg-type]
        submesh.topology._cpp_object,
        cell_to_parent._cpp_object,
        vertex_to_parent._cpp_object,
    )
    return MeshTags(cpp_tag)


def create_point_mesh(comm: _MPI.Comm, points: npt.NDArray[np.float32 | np.float64]) -> Mesh:
    """Create a mesh consisting of points only.

    Note:
        No points are shared between processes.

    Args:
        comm: MPI communicator to create the mesh on.
        points: Points local to the process in the mesh.
    """
    if points.dtype not in (np.float32, np.float64):
        raise TypeError(f"Unsupported dtype for mesh {points.dtype}")

    # Create topology which only has a 0->0 connectivity and dim 0 entities
    cells = np.arange(points.shape[0], dtype=np.int32).reshape(-1, 1)
    num_nodes_local = cells.shape[0]
    imap = _index_map(comm, num_nodes_local)
    local_range = imap.local_range[0]
    igi = np.arange(num_nodes_local, dtype=np.int64) + local_range
    topology = _cpp.mesh.Topology(
        cell_type=_cpp.mesh.CellType.point,
        vertex_map=imap._cpp_object,
        cell_map=imap._cpp_object,
        cells=_cpp.graph.AdjacencyList_int32(cells),
        original_index=igi,
    )

    e = basix.ufl.element("Lagrange", "point", 0, shape=(points.shape[1],), dtype=points.dtype)
    c_el = _coordinate_element_from_basix(e.basix_element)
    geometry = create_geometry(imap, cells, c_el, points, igi)

    cpp_mesh: _cpp.mesh.Mesh_float32 | _cpp.mesh.Mesh_float64
    cpp_geometry = geometry._cpp_object
    if isinstance(cpp_geometry, _cpp.mesh.Geometry_float64):
        cpp_mesh = _cpp.mesh.Mesh_float64(comm, topology, cpp_geometry)
    elif isinstance(cpp_geometry, _cpp.mesh.Geometry_float32):
        cpp_mesh = _cpp.mesh.Mesh_float32(comm, topology, cpp_geometry)
    else:
        raise TypeError(f"Unsupported dtype for mesh {points.dtype}")

    return Mesh(cpp_mesh, domain=ufl.Mesh(e))
