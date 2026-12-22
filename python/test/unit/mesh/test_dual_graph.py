from mpi4py import MPI

import numpy as np
import numpy.typing as npt
import pytest

from dolfinx import graph, mesh


def to_adj(cells, dtype):
    cflat = []
    coff = [0]
    for c in cells:
        cflat += c
        cc = coff[-1] + len(c)
        coff += [cc]
    adj = graph.adjacencylist(np.array(cflat, dtype=dtype), np.array(coff, dtype=dtype))
    return adj


def test_dgrsph_1d() -> None:
    rank = MPI.COMM_WORLD.Get_rank()
    size = MPI.COMM_WORLD.Get_size()
    n0 = rank * 3
    x = n0 + 3
    if rank == size - 1:
        x = 0
    # Circular chain of interval cells
    cells = [[n0, n0 + 1], [n0 + 1, n0 + 2], [n0 + 2, x]]
    w = mesh.build_dual_graph(MPI.COMM_WORLD, mesh.CellType.interval, to_adj(cells, np.int64), 2, 1)
    assert w.num_nodes == 3
    for i in range(w.num_nodes):
        assert len(w.links(i)) == 2


def branching_intervals(n):
    """Two rings of n intervals joined by n rungs, three intervals per vertex."""
    i = np.arange(n, dtype=np.int64)
    j = (i + 1) % n
    rings = [np.stack([i, j], axis=1), np.stack([n + i, n + j], axis=1)]
    rungs = np.stack([i, n + i], axis=1)
    return [np.concatenate([*rings, rungs])]


def tetrahedra_and_prisms(num_groups):
    """A tetrahedron and three prisms per group, sharing triangles and a quadrilateral."""
    v = 16 * np.arange(num_groups, dtype=np.int64)
    tets = np.stack([v, v + 1, v + 2, v + 3], axis=1)
    prisms = [
        np.stack([v, v + 1, v + 2, v + 4, v + 5, v + 6], axis=1),
        np.stack([v, v + 1, v + 10, v + 4, v + 5, v + 11], axis=1),
        np.stack([v + 4, v + 5, v + 6, v + 7, v + 8, v + 9], axis=1),
    ]
    return [tets, np.stack(prisms, axis=1).reshape(-1, 6)]


@pytest.mark.parametrize("max_facet_to_cell_links", [None, 2])
@pytest.mark.parametrize(
    "cell_types, create_cells",
    [
        ([mesh.CellType.interval], branching_intervals),
        ([mesh.CellType.tetrahedron, mesh.CellType.prism], tetrahedra_and_prisms),
    ],
)
def test_dual_graph_threads(cell_types, create_cells, max_facet_to_cell_links):
    """The dual graph does not depend on the number of threads."""
    # Enough cells and facets per rank for several sub-ranges. Shuffled,
    # so that equal facets are interleaved, and with the vertices
    # renumbered, so that the facets of a cell are spread over the
    # sub-ranges.
    rng = np.random.default_rng(5)
    cells = create_cells(20_000)
    num_vertices = max(c.max() for c in cells) + 1
    vertices = 2**20 * MPI.COMM_WORLD.rank + rng.permutation(num_vertices)
    for c in cells:
        rng.shuffle(c)
    cells = [vertices[c].ravel() for c in cells]

    g1 = mesh.build_dual_graph(MPI.COMM_WORLD, cell_types, cells, max_facet_to_cell_links, 1)
    for num_threads in (2, 3, 4):
        g = mesh.build_dual_graph(
            MPI.COMM_WORLD, cell_types, cells, max_facet_to_cell_links, num_threads
        )
        np.testing.assert_array_equal(g.offsets, g1.offsets)
        np.testing.assert_array_equal(g.array, g1.array)


def cube_tetrahedra(n: int) -> npt.NDArray[np.int64]:
    """Cells of a cube of n^3 cubes, six tetrahedra per cube."""
    v = np.arange((n + 1) ** 3, dtype=np.int64).reshape(n + 1, n + 1, n + 1)
    corners = [
        v[i : n + i, j : n + j, k : n + k].ravel() for i in (0, 1) for j in (0, 1) for k in (0, 1)
    ]
    tets = [[0, 1, 3, 7], [0, 1, 5, 7], [0, 2, 3, 7], [0, 2, 6, 7], [0, 4, 5, 7], [0, 4, 6, 7]]
    return np.stack(corners, axis=1)[:, tets].reshape(-1, 4)


def sorted_links(g: graph.AdjacencyList) -> list[npt.NDArray[np.int64]]:
    return [np.sort(g.links(i)) for i in range(g.num_nodes)]


@pytest.mark.parametrize("shuffle", [False, True])
@pytest.mark.parametrize("max_facet_to_cell_links", [2, None])
def test_distributed_dual_graph(shuffle: bool, max_facet_to_cell_links: int | None) -> None:
    """The distributed dual graph matches the serial one, for any number of threads."""
    # A slice of the cells on each rank, in cube order (few facets shared
    # across ranks) or shuffled (most facets matched on another rank).
    # Shuffled, each of 3 ranks sends more than 8192 facets, so the loops
    # over facets are split into several sub-ranges.
    comm = MPI.COMM_WORLD
    cells = cube_tetrahedra(20)
    if shuffle:
        np.random.default_rng(11).shuffle(cells)
    r0, r1 = (len(cells) * comm.rank // comm.size, len(cells) * (comm.rank + 1) // comm.size)
    types = [mesh.CellType.tetrahedron]
    ref = mesh.build_dual_graph(MPI.COMM_SELF, types, [cells.ravel()], 2, 1)
    g1 = mesh.build_dual_graph(comm, types, [cells[r0:r1].ravel()], max_facet_to_cell_links, 1)
    for e, e_ref in zip(sorted_links(g1), sorted_links(ref)[r0:r1], strict=True):
        np.testing.assert_array_equal(e, e_ref)

    for num_threads in (2, 3, 7, 64):
        g = mesh.build_dual_graph(
            comm, types, [cells[r0:r1].ravel()], max_facet_to_cell_links, num_threads
        )
        np.testing.assert_array_equal(g.offsets, g1.offsets)
        np.testing.assert_array_equal(g.array, g1.array)
