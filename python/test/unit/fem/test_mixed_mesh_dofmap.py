from typing import cast

from mpi4py import MPI

import numpy as np
import pytest

import basix
import ufl
from basix.ufl import element
from dolfinx.cpp.fem import FiniteElement_float64, FunctionSpace_float64
from dolfinx.cpp.mesh import Mesh_float64, create_geometry, create_topology, locate_entities
from dolfinx.fem import FunctionSpace, coordinate_element, create_dofmaps, locate_dofs_topological
from dolfinx.fem.element import finiteelement
from dolfinx.log import LogLevel, set_log_level
from dolfinx.mesh import CellType, Mesh, Topology


def create_element_dofmap(mesh, cell_types, degree):
    elements = [
        finiteelement(ct, basix.ufl.element("P", ct, degree), np.float64, mesh.geometry.dim)
        for ct in cell_types
    ]
    dofmaps = create_dofmaps(mesh.comm, Topology(mesh.topology), elements)
    return (elements, dofmaps)


def test_dofmap_mixed_topology():
    rank = MPI.COMM_WORLD.Get_rank()

    # Two triangles and one quadrilateral
    tri = [0, 1, 4, 0, 3, 4]
    quad = [1, 4, 2, 5]
    # cells with global indexing
    cells = [
        np.array([t + 3 * rank for t in tri], dtype=np.int64),
        np.array([q + 3 * rank for q in quad], dtype=np.int64),
    ]
    orig_index = [
        np.array([3 * rank, 1 + 3 * rank], dtype=np.int64),
        np.array([2 + 3 * rank], dtype=np.int64),
    ]
    # No ghosting
    ghost_owners = [np.array([], dtype=np.int32), np.array([], dtype=np.int32)]
    # All vertices are on boundary
    boundary_vertices = np.array([3 * rank + i for i in range(6)], dtype=np.int64)

    topology = create_topology(
        MPI.COMM_WORLD,
        [CellType.triangle, CellType.quadrilateral],
        cells,
        orig_index,
        ghost_owners,
        boundary_vertices,
        1,
    )
    # Create dofmaps for Geometry
    tri = coordinate_element(CellType.triangle, 1)
    quad = coordinate_element(CellType.quadrilateral, 1)
    nodes = np.arange(6, dtype=np.int64) + 3 * rank
    xdofs = np.array([0, 1, 4, 0, 3, 4, 1, 4, 2, 5], dtype=np.int64) + 3 * rank
    x = np.array(
        [[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [0.0, 1.0], [1.0, 1.0], [2.0, 1.0]], dtype=np.float64
    )
    x[:, 1] += 1.0 * rank

    set_log_level(LogLevel.INFO)
    geom = create_geometry(
        topology, [tri._cpp_object, quad._cpp_object], nodes, xdofs, x.flatten(), 2
    )
    mesh = Mesh_float64(MPI.COMM_WORLD, topology, geom)

    assert mesh.geometry.x.shape == (6, 3)

    # Second order dofmap on mixed mesh
    elements, dofmaps = create_element_dofmap(
        mesh, [basix.CellType.triangle, basix.CellType.quadrilateral], 2
    )

    assert len(elements) == 2
    assert elements[0].basix_element.cell_type.name == "triangle"
    assert elements[1].basix_element.cell_type.name == "quadrilateral"

    assert len(dofmaps) == 2
    q0, q1 = dofmaps
    assert q0.index_map.size_local == q1.index_map.size_local
    # Triangles
    print(q0.list)
    assert q0.list.shape == (2, 6)
    assert len(q0.dof_layout.entity_dofs(2, 0)) == 0
    # Quadrilaterals
    print(q1.list)
    assert q1.list.shape == (1, 9)
    assert len(q1.dof_layout.entity_dofs(2, 0)) == 1


def test_dofmap_prism_mesh():
    # Prism mesh
    cells = [np.array([0, 1, 2, 3, 4, 5], dtype=np.int64)]
    # cells with global indexing
    orig_index = [np.array([0, 1, 2, 3, 4, 5], dtype=np.int64)]
    # No ghosting
    ghost_owners = [np.array([], dtype=np.int32)]
    # All vertices are on boundary
    boundary_vertices = np.array([0, 1, 2, 3, 4, 5], dtype=np.int64)

    topology = Topology(
        create_topology(
            MPI.COMM_SELF, [CellType.prism], cells, orig_index, ghost_owners, boundary_vertices, 1
        )
    )
    topology.create_entities(2)

    # Create dofmaps for Geometry
    prism = coordinate_element(CellType.prism, 1)
    nodes = np.array([0, 1, 2, 3, 4, 5], dtype=np.int64)
    xdofs = np.array([0, 1, 2, 3, 4, 5], dtype=np.int64)
    x = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [0.0, 1.0, 1.0],
        ],
        dtype=np.float64,
    )

    set_log_level(LogLevel.INFO)
    geom = create_geometry(topology._cpp_object, [prism._cpp_object], nodes, xdofs, x.flatten(), 3)
    mesh = Mesh_float64(MPI.COMM_WORLD, topology._cpp_object, geom)

    elements, dofmaps = create_element_dofmap(mesh, [basix.CellType.prism], 2)
    assert len(elements) == 1
    assert len(dofmaps) == 1
    q = dofmaps[0]
    assert q.index_map.size_local == 18
    print(q.list)
    facet_dofs = []
    for j in range(5):
        facet_dofs += q.dof_layout.entity_dofs(2, j)
    assert len(facet_dofs) == 3


def test_locate_dofs_mixed_topology(mixed_topology_mesh: Mesh_float64) -> None:
    cpp_mesh = mixed_topology_mesh
    cell_types = cpp_mesh.topology.cell_types
    elements = [element("Lagrange", cell_type.name, 1) for cell_type in cell_types]
    domain = ufl.Mesh(element("Lagrange", cell_types[0].name, 1, shape=(3,)))
    mesh = Mesh(cpp_mesh, domain)
    cpp_elements = [
        finiteelement(ct, e, np.float64, 3) for ct, e in zip(cell_types, elements, strict=True)
    ]
    dofmaps = create_dofmaps(mesh.comm, mesh.topology, cpp_elements)
    cpp_space = FunctionSpace_float64(
        cpp_mesh,
        [cast(FiniteElement_float64, e._cpp_object) for e in cpp_elements],
        [d._cpp_object for d in dofmaps],
    )
    V = FunctionSpace(mesh, elements[0], cpp_space)

    def bottom(x):
        return np.isclose(x[2], 0.0)

    tdim = mesh.topology.dim
    fdim = tdim - 1
    mesh.topology.create_connectivity(fdim, tdim)
    dofs = []
    for facet_type in (CellType.triangle, CellType.quadrilateral):
        index = mesh.topology.entity_types[fdim].index(facet_type)
        facets = locate_entities(cpp_mesh, fdim, bottom, index)
        assert mesh.comm.allreduce(facets.size, op=MPI.SUM) > 0
        dofs.append(locate_dofs_topological(V, fdim, facets, entity_type_index=index))

    expected = []
    for dofmap, geometry_dofs in zip(dofmaps, mesh.geometry.dofmaps, strict=True):
        on_bottom = np.isclose(mesh.geometry.x[geometry_dofs, 2], 0.0)
        expected.append(dofmap.list[on_bottom])
    np.testing.assert_array_equal(np.union1d(*dofs), np.unique(np.concatenate(expected)))

    with pytest.raises(IndexError, match="Entity type index"):
        locate_dofs_topological(V, fdim, np.empty(0, dtype=np.int32), entity_type_index=-1)
    with pytest.raises(IndexError, match="Input entity"):
        locate_dofs_topological(V, fdim, np.array([-1], dtype=np.int32), entity_type_index=0)
