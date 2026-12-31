# Copyright (C) 2022-2026 Jørgen S. Dokken, Henrik N. T. Finsberg and
# Paul T. Kühner and Garth N. Wells
#
# This file is part of DOLFINx (https://www.fenicsproject.org)
#
# SPDX-License-Identifier:    LGPL-3.0-or-later
"""Tools to extract data from Gmsh models."""

import typing
from pathlib import Path

from mpi4py import MPI as _MPI

import numpy as np
import numpy.typing as npt

import basix
import basix.ufl
import ufl
from dolfinx import cpp as _cpp
from dolfinx import default_real_type
from dolfinx.fem import coordinate_element
from dolfinx.graph import adjacencylist
from dolfinx.io.utils import distribute_entity_data
from dolfinx.mesh import (
    CellType,
    GhostMode,
    Mesh,
    MeshTags,
    _Partitioner,
    _wrap_partitioner,
    create_mesh,
    meshtags_from_entities,
)

__all__ = [
    "MeshData",
    "PhysicalGroup",
    "TopologyDict",
    "cell_perm_array",
    "extract_geometry",
    "extract_topology_and_markers",
    "model_to_mesh",
    "read_from_msh",
    "ufl_mesh",
]


class TopologyDict(typing.TypedDict):
    """TypedDict for storing the topology of the marked cell.

    Args:
        topology: 2D array containing the topology of the marked cell.
        cell_data: List with the corresponding markers.

    Note:
        The TypedDict is only used for type hinting, and does not
        enforce the structure of the dictionary, but rather provides
        a hint to the user and the type checker.
    """

    topology: npt.NDArray[
        np.integer
    ]  # cell->node connectivity, shape (num_cells, num_nodes_per_cell)
    cell_data: npt.NDArray[np.integer]  # cell tags, shape (num_cells,)
    entity_tags: npt.NDArray[np.integer]  # GMSH cell indices, shape (num_cells,)


# Map from Gmsh cell type identifier (integer) to DOLFINx cell type and
# degree https://gmsh.info//doc/texinfo/gmsh.html#MSH-file-format
_gmsh_to_cells = {
    1: ("interval", 1),
    2: ("triangle", 1),
    3: ("quadrilateral", 1),
    4: ("tetrahedron", 1),
    5: ("hexahedron", 1),
    6: ("prism", 1),
    7: ("pyramid", 1),
    8: ("interval", 2),
    9: ("triangle", 2),
    10: ("quadrilateral", 2),
    11: ("tetrahedron", 2),
    12: ("hexahedron", 2),
    13: ("prism", 2),
    14: ("pyramid", 2),
    15: ("point", 0),
    21: ("triangle", 3),
    23: ("triangle", 4),
    25: ("triangle", 5),
    26: ("interval", 3),
    27: ("interval", 4),
    28: ("interval", 5),
    29: ("tetrahedron", 3),
    30: ("tetrahedron", 4),
    31: ("tetrahedron", 5),
    36: ("quadrilateral", 3),
    37: ("quadrilateral", 4),
    38: ("quadrilateral", 5),
    42: ("triangle", 6),
    43: ("triangle", 7),
    44: ("triangle", 8),
    45: ("triangle", 9),
    46: ("triangle", 10),
    47: ("quadrilateral", 6),
    48: ("quadrilateral", 7),
    49: ("quadrilateral", 8),
    50: ("quadrilateral", 9),
    51: ("quadrilateral", 10),
    62: ("interval", 6),
    63: ("interval", 7),
    64: ("interval", 8),
    65: ("interval", 9),
    66: ("interval", 10),
    71: ("tetrahedron", 6),
    72: ("tetrahedron", 7),
    73: ("tetrahedron", 8),
    74: ("tetrahedron", 9),
    75: ("tetrahedron", 10),
    90: ("prism", 3),
    91: ("prism", 4),
    92: ("hexahedron", 3),
    93: ("hexahedron", 4),
    94: ("hexahedron", 5),
    95: ("hexahedron", 6),
    96: ("hexahedron", 7),
    97: ("hexahedron", 8),
    98: ("hexahedron", 9),
    106: ("prism", 5),
    107: ("prism", 6),
    108: ("prism", 7),
    109: ("prism", 8),
    110: ("prism", 9),
    118: ("pyramid", 3),
    119: ("pyramid", 4),
    120: ("pyramid", 5),
    121: ("pyramid", 6),
    122: ("pyramid", 7),
    123: ("pyramid", 8),
    124: ("pyramid", 9),
}


class PhysicalGroup(typing.NamedTuple):
    """Physical group info.

    Args:
        dim: dimension of the physical group
        tag: tag of the physical group
    """

    dim: int
    tag: int


class MeshData(typing.NamedTuple):
    """Data for representing a mesh and associated tags.

    Args:
        mesh: Mesh.
        cell_tags: MeshTags for cells.
        facet_tags: MeshTags for facets (codim 1).
        ridge_tags: MeshTags for ridges (codim 2).
        peak_tags: MeshTags for peaks (codim 3).
        physical_groups: Physical groups in the mesh, where the key
            is the physical name and the value is a tuple with the
            dimension and tag.
    """

    mesh: Mesh
    cell_tags: MeshTags | None
    facet_tags: MeshTags | None
    ridge_tags: MeshTags | None
    peak_tags: MeshTags | None
    physical_groups: dict[str, PhysicalGroup]


def ufl_mesh(gmsh_cell: int, gdim: int, dtype: npt.DTypeLike) -> ufl.Mesh:
    """Create UFL mesh from Gmsh cell identifier and geometric dimension.

    See https://gmsh.info//doc/texinfo/gmsh.html#MSH-file-format.

    Args:
        gmsh_cell: Gmsh cell identifier.
        gdim: Geometric dimension of the mesh.
        dtype: Data-type used for the mesh coordinates.

    Returns:
        UFL Mesh using Lagrange elements (equispaced) of the
        corresponding DOLFINx cell.

    """
    try:
        shape, degree = _gmsh_to_cells[gmsh_cell]
    except KeyError as e:
        print(f"Unknown cell type {gmsh_cell}.")
        raise e
    cell = ufl.Cell(shape)
    element = basix.ufl.element(
        basix.ElementFamily.P,
        cell.cellname,
        degree,
        basix.LagrangeVariant.equispaced,
        shape=(gdim,),
        dtype=dtype,
    )
    return ufl.Mesh(element)


def cell_perm_array(cell_type: CellType, num_nodes: int) -> npt.NDArray[np.uint16]:
    """Array for permuting Gmsh ordering to DOLFINx ordering.

    Args:
        cell_type: DOLFINx cell type.
        num_nodes: Number of nodes in the cell.

    Returns:
        An array ``p`` such that ``a_dolfinx[i] = a_gmsh[p[i]]``.

    """
    return _cpp.io.perm_gmsh(cell_type, num_nodes)


def extract_topology_and_markers(
    model: typing.Any, name: str | None = None
) -> tuple[dict[int, TopologyDict], dict[str, PhysicalGroup]]:
    """Extract entities with a physical marker in the Gmsh model.

    Returns a nested dictionary where the first key is the gmsh MSH
    element type integer. Each element type present in the model
    contains the cell topology of the elements and corresponding
    markers.

    Args:
        model: Gmsh model.
        name: Name of the gmsh model. If not set the current
            model will be used.

    Returns:
        A tuple ``(topologies, physical_groups)``, where ``topologies`` is
        a nested dictionary where each key corresponds to a gmsh cell type.
        Each cell type found in the mesh has a 2D array containing the
        topology of the marked cell and a list with the corresponding
        markers. ``physical_groups`` is a dictionary where the key is the
        physical name and the value is a tuple with the dimension and tag.

    """
    if name is not None:
        model.setCurrent(name)

    # Get the physical groups from gmsh in the form [(dim1, tag1),
    # (dim1, tag2), (dim2, tag3),...]
    phys_grps = model.getPhysicalGroups()
    topologies: dict[int, TopologyDict] = {}
    # Create a dictionary with the physical groups where the key is the
    # physical name and the value is a tuple with the dimension and tag
    physical_groups: dict[str, PhysicalGroup] = {}
    for dim, tag in phys_grps:
        # Get the entities of dimension `dim`, dim=0 -> Points, dim=1 -
        # >Lines, dim=2 -> Triangles/Quadrilaterals, etc.
        entities = model.getEntitiesForPhysicalGroup(dim, tag)
        for entity in entities:
            # Get cell type, list of cells with given tag and topology
            # of tagged cells NOTE: Assumes that each entity only have
            # one cell-type,
            # i.e. facets of prisms and pyramid meshes are not supported
            (entity_types, entity_tags, entity_topologies) = model.mesh.getElements(dim, tag=entity)

            for entity_type, entity_tag, entity_topology in zip(
                entity_types, entity_tags, entity_topologies, strict=True
            ):
                if len(entity_tag) == 0:
                    continue

                # Array of shape (num_elements, num_nodes_per_element)
                # containing the topology of the elements on this entity.
                # The node count is taken from the data rather than from
                # Gmsh: getElementProperties has no reference element for
                # some higher-degree types, the cubic prism among them.
                # NOTE: Gmsh indexing starts at one, so subtract 1 from
                # each node to get zero-based numbering
                topology = entity_topology.reshape(len(entity_tag), -1) - 1

                # Create marker array of length of number of tagged cells
                marker = np.full_like(entity_tag, tag)

                if entity_type in topologies.keys():
                    topologies[entity_type]["topology"] = np.concatenate(
                        (topologies[entity_type]["topology"], topology), axis=0
                    )
                    topologies[entity_type]["cell_data"] = np.hstack(
                        [topologies[entity_type]["cell_data"], marker]
                    )
                    topologies[entity_type]["entity_tags"] = np.hstack(
                        [topologies[entity_type]["entity_tags"], entity_tag]
                    )
                else:
                    topologies[entity_type] = {
                        "topology": topology,
                        "cell_data": marker,
                        "entity_tags": entity_tag,
                    }
        physical_groups[model.getPhysicalName(dim, tag)] = PhysicalGroup(dim, tag)

    return topologies, physical_groups


def extract_geometry(model: typing.Any, name: str | None = None) -> npt.NDArray[np.float64]:
    """Extract the mesh geometry from a Gmsh model.

    Returns an array of shape ``(num_nodes, 3)``, where the i-th row
    corresponds to the i-th node in the mesh.

    Args:
        model: Gmsh model
        name: Name of the Gmsh model. If not set the current
            model will be used.

    Returns:
        The mesh geometry as an array of shape ``(num_nodes, 3)``.

    """
    if name is not None:
        model.setCurrent(name)

    # Get the unique tag and coordinates for nodes in mesh
    indices, points, _ = model.mesh.getNodes()
    points = points.reshape(-1, 3)

    # Gmsh indices starts at 1. We therefore subtract one to use
    # zero-based numbering
    indices -= 1

    # In some cases, Gmsh does not return the points in the same
    # order as their unique node index. We therefore sort nodes in
    # geometry according to the unique index
    perm_sort = np.argsort(indices)
    if not np.all(indices[perm_sort] == np.arange(len(indices))):
        raise RuntimeError("Gmsh model node indices are not contiguous.")
    return typing.cast(npt.NDArray[np.float64], points[perm_sort])


def model_to_mesh(
    model: typing.Any,
    comm: _MPI.Comm,
    rank: int,
    gdim: int = 3,
    partitioner: _Partitioner | None = None,
    dtype: npt.DTypeLike = default_real_type,
    max_facet_to_cell_links: int = 2,
    ghost_mode: GhostMode = GhostMode.none,
) -> MeshData:
    """Create a Mesh from a Gmsh model.

    Creates a :class:`dolfinx.mesh.Mesh` from the physical entities of
    the highest topological dimension in the Gmsh model. In parallel,
    the gmsh model is processed on one MPI rank, and the
    :class:`dolfinx.mesh.Mesh` is distributed across ranks.

    Args:
        model: Gmsh model.
        comm: MPI communicator to use for mesh creation.
        rank: MPI rank that the Gmsh model is initialized on.
        gdim: Geometric dimension of the mesh.
        partitioner: Function that computes the parallel
            distribution of cells across MPI ranks.
        dtype: Data-type used for the mesh coordinates
        max_facet_to_cell_links: Maximum number of cells a facet can
            be connected to.
        ghost_mode: Ghost mode used in the mesh partitioning, passed to
            ``partitioner`` at call time.

    Returns:
        MeshData with mesh and tags of corresponding entities by
        codimension. Codimension 0 is the cell tags, codimension 1 is the
        facet tags, codimension 2 is the ridge tags and codimension 3 is
        the peak tags as well as a lookup table from the physical groups by
        name to integer.

    Note:
        For performance, this function should only be called once for
        large problems. For reuse, it is recommended to save the mesh
        and corresponding tags using :class:`dolfinx.io.XDMFFile` after
        creation for efficient access.
    """
    valid_mesh = None
    x = np.empty((0, gdim), dtype=dtype)
    topologies: dict[int, TopologyDict] = {}
    physical_groups: dict[str, PhysicalGroup] = {}
    if comm.rank == rank:
        if model is None:
            raise ValueError("Gmsh model is None on rank responsible for mesh creation.")
        # Get mesh geometry and mesh topology for each element
        x = extract_geometry(model)
        topologies, physical_groups = extract_topology_and_markers(model)
        valid_mesh = len(physical_groups) > 0

        # Extract Gmsh entity (cell) id, topological dimension and number
        # of nodes which is used to create an appropriate coordinate
        # element, and separate higher topological entities from lower
        # topological entities (e.g. facets, ridges and peaks).
        num_unique_entities = len(topologies.keys())
        element_ids = np.zeros(num_unique_entities, dtype=np.int32)
        entity_tdim = np.zeros(num_unique_entities, dtype=np.int32)
        num_nodes_per_element = np.zeros(num_unique_entities, dtype=np.int32)
        for i, (element, element_data) in enumerate(topologies.items()):
            if element in _gmsh_to_cells:
                shape, _ = _gmsh_to_cells[element]
                dim = _cpp.mesh.cell_dim(_cpp.mesh.to_type(shape))
            else:
                _, dim, _, _, _, _ = model.mesh.getElementProperties(element)
            element_ids[i] = element
            entity_tdim[i] = dim
            num_nodes_per_element[i] = element_data["topology"].shape[1]

        # Broadcast information to all other ranks
        entity_tdim, element_ids, num_nodes_per_element = comm.bcast(
            (entity_tdim, element_ids, num_nodes_per_element), root=rank
        )
    else:
        entity_tdim, element_ids, num_nodes_per_element = comm.bcast((None, None, None), root=rank)

    valid_mesh = comm.bcast(valid_mesh, root=rank)
    if not valid_mesh:
        raise ValueError("No 'physical groups' in gmsh mesh. Cannot continue.")

    # Sort elements by descending dimension
    perm_sort = np.argsort(entity_tdim)[::-1]

    # Extract topological dimension of the highest topological entity
    tdim = int(entity_tdim[perm_sort[0]])
    # Check that all cells are tagged once
    error_msg = ""
    if comm.rank == rank:
        _elementTypes, _elementTags, _nodeTags = model.mesh.getElements(dim=tdim, tag=-1)

        for eTypes, eTags in zip(_elementTypes, _elementTags, strict=True):
            if eTypes not in topologies.keys():
                error_msg += f"All cells are expected to be tagged once; none found for {eTypes}"

            num_cells_tagged = len(topologies[eTypes]["entity_tags"])
            if (num_cells := len(eTags)) != num_cells_tagged:
                error_msg = (
                    "All cells are expected to be tagged once;"
                    + f"found: {num_cells_tagged}, expected: {num_cells}"
                )
            num_cells_tagged_once = len(np.unique(topologies[eTypes]["entity_tags"]))
            if num_cells_tagged != num_cells_tagged_once:
                error_msg = "All cells are expected to be tagged once, found duplicates"

    error_msg = comm.bcast(error_msg, root=rank)
    if error_msg != "":
        raise ValueError(error_msg)

    # Extract entity -> node connectivity for all cells and sub-entities
    # marked in the GMSH model
    meshtags: dict[int, list[tuple[int, npt.NDArray[np.int64], npt.NDArray[np.int32]]]] = {}
    for position in perm_sort:
        codim = tdim - entity_tdim[position]
        if codim not in meshtags.keys():
            meshtags[codim] = []
        gmsh_entity_id = element_ids[position]
        if comm.rank == rank:
            marked_entities = np.asarray(topologies[gmsh_entity_id]["topology"], dtype=np.int64)
            entity_values = np.asarray(topologies[gmsh_entity_id]["cell_data"], dtype=np.int32)
            meshtags[codim].append((gmsh_entity_id, marked_entities, entity_values))
        else:
            # Any other process than input rank does not have any entities
            marked_entities = np.empty((0, num_nodes_per_element[position]), dtype=np.int64)
            entity_values = np.empty((0,), dtype=np.int32)
            meshtags[codim].append((gmsh_entity_id, marked_entities, entity_values))

    # Create a UFL Mesh object for the GMSH element with the highest
    # topological dimension
    ufl_domains = []
    cell_connectivities = []
    for gmsh_id, cell_tags, _cell_values in meshtags[0]:
        ufl_domain = ufl_mesh(gmsh_id, gdim, dtype=dtype)
        ufl_element = typing.cast(basix.ufl._ElementBase, ufl_domain.ufl_coordinate_element())
        num_nodes = ufl_element.basix_element.dim

        # Get cell->node connectivity and  permute to FEniCS ordering
        gmsh_cell_perm = cell_perm_array(_cpp.mesh.to_type(str(ufl_domain.ufl_cell())), num_nodes)
        cell_connectivity = cell_tags[:, gmsh_cell_perm].reshape(-1)
        cell_connectivities.append(cell_connectivity)
        ufl_domains.append(ufl_domain)

    # Create a distributed mesh, where mesh nodes are only distributed from
    # the input rank
    if len(ufl_domains) > 1:
        cmaps = []
        for ufl_domain in ufl_domains:
            ufl_element = typing.cast(basix.ufl._ElementBase, ufl_domain.ufl_coordinate_element())
            basix_ct = ufl_element.basix_element.cell_type
            dolfinx_ct = _cpp.mesh.to_type(basix_ct.name)
            cmaps.append(
                coordinate_element(
                    dolfinx_ct,
                    ufl_element.degree,
                    variant=basix.LagrangeVariant.equispaced,
                    dtype=dtype,
                )._cpp_object
            )
        # The mixed topology constructor is not great at the moment
        cpp_mesh = _cpp.mesh._create_mixed_mesh(
            comm,
            cell_connectivities,
            cmaps,
            x[:, :gdim].astype(dtype).copy(),
            _wrap_partitioner(partitioner),
            ghost_mode,
            max_facet_to_cell_links,
            1,
            cell_weights=None,
            reorder_fn=None,
        )
        mesh = Mesh(cpp_mesh, None)

    else:
        ufl_domain = ufl_domains[0]
        ufl_element = typing.cast(basix.ufl._ElementBase, ufl_domain.ufl_coordinate_element())
        num_nodes = ufl_element.basix_element.dim
        mesh = create_mesh(
            comm,
            cell_connectivities[0].reshape(-1, num_nodes),
            ufl_domains[0],
            x[:, :gdim].astype(dtype, copy=False),
            partitioner,
            ghost_mode=ghost_mode,
            max_facet_to_cell_links=max_facet_to_cell_links,
        )
    if tdim != mesh.topology.dim:
        raise ValueError(f"{mesh.topology.dim=} does not match Gmsh model dimension {tdim}")

    # Create MeshTags for all sub entities
    topology = mesh.topology
    codim_to_name = {0: "cell", 1: "facet", 2: "ridge", 3: "peak"}
    dolfinx_meshtags: dict[str, MeshTags | None] = {}
    for codim in [0, 1, 2, 3]:
        key = f"{codim_to_name[codim]}_tags"
        meshtag_data = meshtags.get(codim, None)
        if meshtag_data is None or len(meshtag_data) > 1:
            # Skip if entity is not tagged
            # Skip on mixed topology for now, as we don't have a public API
            dolfinx_meshtags[key] = None
            continue

        if codim == 1 and topology.cell_type in (CellType.prism, CellType.pyramid):
            raise ValueError(f"Unsupported facet tag for type {topology.cell_type}")

        # Distribute entity data [[e0_v0, e0_v1, ...], [e1_v0, e1_v1, ...],
        # ...] which is made in global input indices to local indices on
        # the owning process
        (_gmsh_id, marked_entities, entity_values) = meshtag_data[0]
        local_entities, local_values = distribute_entity_data(
            mesh, tdim - codim, marked_entities, entity_values
        )
        # Create MeshTags object from the local entities
        mesh.topology.create_connectivity(tdim - codim, tdim)
        adj = adjacencylist(local_entities)
        et = meshtags_from_entities(
            mesh, tdim - codim, adj, local_values.astype(np.int32, copy=False), name=key
        )

        dolfinx_meshtags[key] = et

    # Broadcast physical groups (string to integer mapping) to all ranks
    if comm.rank == rank:
        physical_groups = comm.bcast(physical_groups, root=rank)
    else:
        physical_groups = comm.bcast(None, root=rank)

    return MeshData(mesh, physical_groups=physical_groups, **dolfinx_meshtags)


def read_from_msh(
    filename: str | Path,
    comm: _MPI.Comm,
    rank: int = 0,
    gdim: int = 3,
    partitioner: _Partitioner | None = None,
    ghost_mode: GhostMode = GhostMode.none,
) -> MeshData:
    """Read a Gmsh .msh file and return a mesh and cell facet markers.

    Note:
        This function requires the Gmsh Python module.

    Args:
        filename: Name of ``.msh`` file.
        comm: MPI communicator to create the mesh on.
        rank: Rank of ``comm`` responsible for reading the ``.msh``
            file.
        gdim: Geometric dimension of the mesh.
        partitioner: Function that computes the parallel
            distribution of cells across MPI ranks.
        ghost_mode: Ghost mode used in the mesh partitioning.

    Returns:
        Meshdata with mesh, cell tags, facet tags, edge tags,
        vertex tags and physical groups.

    """
    try:
        import gmsh
    except ModuleNotFoundError as err:
        # Python 3.11+ adds the add_note method to exceptions
        # e.add_note("Gmsh must be installed to import dolfinx.io.gmsh")
        raise ModuleNotFoundError(
            "No module named 'gmsh': dolfinx.io.gmsh.read_from_msh requires Gmsh.", name="gmsh"
        ) from err

    if comm.rank == rank:
        gmsh.initialize()
        gmsh.model.add("Mesh from file")
        gmsh.merge(str(filename))
        msh = model_to_mesh(
            gmsh.model, comm, rank, gdim=gdim, partitioner=partitioner, ghost_mode=ghost_mode
        )
        gmsh.finalize()
        return msh
    else:
        return model_to_mesh(
            gmsh.model, comm, rank, gdim=gdim, partitioner=partitioner, ghost_mode=ghost_mode
        )
