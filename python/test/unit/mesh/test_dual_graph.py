from mpi4py import MPI

import numpy as np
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
