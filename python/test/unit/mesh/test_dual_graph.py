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


@pytest.mark.parametrize("max_facet_to_cell_links", [2, 3, None])
def test_facet_link_bound(max_facet_to_cell_links) -> None:
    """Dual graph size when facets have more cells than the bound."""
    comm = MPI.COMM_WORLD
    # Interval cells joining all pairs of n vertices: each vertex (facet)
    # is shared by k = n - 1 cells
    n = 12
    k = n - 1
    cells = np.column_stack(np.triu_indices(n, k=1)) if comm.rank == 0 else np.empty((0, 2))
    w = mesh.build_dual_graph(
        comm,
        mesh.CellType.interval,
        graph.adjacencylist(cells.astype(np.int64)),
        max_facet_to_cell_links,
        1,
    )

    # The cells sharing a vertex are connected to the b - 1 cells before
    # and after them, i.e. to all cells sharing the vertex if b = k
    b = k if max_facet_to_cell_links is None else max_facet_to_cell_links
    num_edges = comm.allreduce(w.array.size, op=MPI.SUM)
    assert num_edges == n * (b - 1) * (2 * k - b)
