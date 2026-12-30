from mpi4py import MPI

import numpy as np
import numpy.typing as npt

import dolfinx
import dolfinx.common
import dolfinx.graph
import dolfinx.mesh
from dolfinx.mesh import CellType


def determine_sharing_ranks(
    comm: MPI.Comm, indices: npt.NDArray[np.int64]
) -> dolfinx.graph.AdjacencyList[np.int32]:
    """Determine the ranks that share each index, and its owner.

    Python version of ``determine_sharing_ranks`` in ``Topology.cpp``.
    Each index is sent to its 'post office' rank. This sees all ranks
    that have the index, picks the owner, and replies to them.

    Args:
        comm: MPI communicator.
        indices: Global indices on this rank, sorted and unique.

    Returns:
        Ranks that have each index in ``indices``, owner first.
    """
    # The post office of an index is the rank that holds it when [0, N)
    # is split evenly over the ranks (as MPI::index_owner)
    N = comm.allreduce(int(indices.max(initial=-1)), MPI.MAX) + 1
    range_ends = np.cumsum(N // comm.size + (np.arange(comm.size) < N % comm.size))
    office = np.searchsorted(range_ends, indices, side="right")
    received = comm.alltoall([indices[office == p] for p in range(comm.size)])

    # At the post office: group the ranks that sent each index
    src = np.repeat(np.arange(comm.size, dtype=np.int32), [len(r) for r in received])
    index = np.concatenate(received)
    unique, group, count = np.unique(index, return_inverse=True, return_counts=True)
    ranks = src[np.argsort(index, kind="stable")]

    # Pick an owner and swap it to the front of its group. The index is
    # hashed (Fibonacci hashing) to balance ownership. C++ draws a random
    # number instead, so owners differ.
    first = np.cumsum(count) - count
    index_hash = (unique.astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15)) >> np.uint64(32)
    pick = first + index_hash.astype(np.int64) % count
    ranks[first], ranks[pick] = ranks[pick], ranks[first]

    # Reply to each rank, in the order it sent its indices. As `indices`
    # is sorted, so are the post offices and the replies are in order.
    sharing = np.split(ranks, first[1:])
    replies = comm.alltoall([[sharing[g] for g in group[src == p]] for p in range(comm.size)])
    links = [r for reply in replies for r in reply]
    offsets = np.cumsum([0, *(len(r) for r in links)], dtype=np.int32)
    return dolfinx.graph.adjacencylist(np.concatenate([np.empty(0, np.int32), *links]), offsets)


def input_data(comm: MPI.Comm) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.int64]]:
    # nx x ny grid of unit squares, each split into two triangles. For
    # nx = 5, ny = 2 (20 cells):
    #
    #  12 -- 13 -- 14 -- 15 -- 16 -- 17
    #   |  /  |  /  |  /  |  /  |  /  |
    #   6 --- 7 --- 8 --- 9 -- 10 -- 11
    #   |  /  |  /  |  /  |  /  |  /  |
    #   0 --- 1 --- 2 --- 3 --- 4 --- 5
    nx, ny = 5, 2
    i, j = np.meshgrid(np.arange(nx + 1), np.arange(ny + 1))
    x_all = np.column_stack([i.ravel(), j.ravel()]).astype(np.float64)
    v0 = (np.arange(ny, dtype=np.int64)[:, None] * (nx + 1) + np.arange(nx)).ravel()
    v1, v2, v3 = v0 + 1, v0 + nx + 2, v0 + nx + 1
    cells_all = np.column_stack([v0, v1, v2, v0, v2, v3]).reshape(-1, 3)

    # Input: local c->v data
    if comm.rank < (num_parts := min(comm.size, 2)):
        x = np.array_split(x_all, num_parts)[comm.rank]
        cells = np.array_split(cells_all, num_parts)[comm.rank]
    else:
        x = np.empty((0, 2), dtype=np.float64)
        cells = np.empty((0, 3), dtype=np.int64)

    return x, cells


def build_im0(
    comm: MPI.Intracomm, vertices: npt.NDArray[np.int64]
) -> tuple[dolfinx.common.IndexMap, npt.NDArray[np.int64]]:
    """Build the vertex index map of the input cells.

    Args:
        comm: MPI communicator.
        vertices: Input indices of the vertices on this rank, sorted and
            unique.

    Returns:
        Index map, and the input index of each local vertex, i.e. owned
        vertices followed by ghosts.
    """
    # a) each vertex gets an owner
    # TODO: can be restricted to boundary only vertices
    sharing_ranks = determine_sharing_ranks(comm, vertices)
    vertex_owner = sharing_ranks.array[sharing_ranks.offsets[:-1]]

    # b) compute local vertex count and offset
    owned = vertices[vertex_owner == comm.rank]
    offset = comm.scan(owned.size) - owned.size

    # c) send ghosts
    count = np.diff(sharing_ranks.offsets)
    v, r = np.repeat(vertices, count), sharing_ranks.array
    is_sent = (np.repeat(vertex_owner, count) == comm.rank) & (r != comm.rank)
    v, r = v[is_sent], r[is_sent]
    sent = np.column_stack([v, offset + np.searchsorted(owned, v)])
    received = comm.alltoall([sent[r == p] for p in range(comm.size)])
    ghosts, ghost_indices = np.vstack(received).T
    ghost_owners = np.repeat(np.arange(comm.size, dtype=np.int32), [len(g) for g in received])

    # d) im_0
    dest_src = (np.unique(r).astype(np.int32), np.unique(ghost_owners))
    im0 = dolfinx.common.index_map(
        comm, owned.size, (np.ascontiguousarray(ghost_indices), ghost_owners), dest_src=dest_src
    )

    return im0, np.concatenate([owned, ghosts])


def redistribute_im(
    im0: dolfinx.common.IndexMap,
    cells: npt.NDArray[np.int32],
    cell_owners: npt.NDArray[np.int32],
) -> tuple[dolfinx.common.IndexMap, npt.NDArray[np.int64]]:
    """Build the vertex index map for a new distribution of the cells.

    A vertex is owned by the lowest rank that gets one of its cells, and
    is a ghost on every other rank that gets one.

    Args:
        im0: Vertex index map for the current distribution.
        cells: Vertices of the cells on this rank, as local indices of
            ``im0``. Shape ``(num_cells, num_cell_vertices)``.
        cell_owners: New rank of each cell.

    Returns:
        Index map, and the ``im0`` global index of each local vertex,
        i.e. owned vertices followed by ghosts.
    """
    comm = im0.comm
    num_owned = im0.size_local

    # a) (vertex, rank) for each rank that gets a cell of a vertex
    links = np.column_stack([cells.ravel(), np.repeat(cell_owners, cells.shape[1])])
    v, r = np.ascontiguousarray(np.unique(links, axis=0).T)

    # b) ghost vertices: send the ranks to the owner in im_0 (reverse
    #    scatter with a list per ghost; for 'lowest rank' the minimum
    #    alone would do)
    ghost = v[v >= num_owned] - num_owned
    sent = np.column_stack([im0.ghosts[ghost], r[v >= num_owned]])
    received = comm.alltoall([sent[im0.owners[ghost] == p] for p in range(comm.size)])
    v_recv, r_recv = np.vstack(received).T

    # c) owner in im_0 sees the new ranks of all cells of a vertex, and
    #    picks the lowest as new owner
    x = dolfinx.la.vector(im0, dtype=np.int32)
    new_owners = x.array
    new_owners[:] = comm.size
    np.minimum.at(new_owners, v[v < num_owned], r[v < num_owned])
    np.minimum.at(new_owners, v_recv - im0.local_range[0], r_recv.astype(np.int32))
    assert np.all(new_owners[:num_owned] < comm.size), "Vertex without a cell."

    # d) send the new owner back to the ghosts
    x.scatter_forward()

    # e) tell each new rank its vertices (im_0 global index) and their
    #    owners. Follows the cells, so could be sent along with them.
    sent = np.column_stack([new_owners[v], im0.local_to_global(v)])
    received = comm.alltoall([sent[r == p] for p in range(comm.size)])
    owners, vertices = np.unique(np.vstack(received), axis=0).T
    owned = vertices[owners == comm.rank]
    ghosts, ghost_owners = vertices[owners != comm.rank], owners[owners != comm.rank]
    ghost_owners = ghost_owners.astype(np.int32)

    # f) number the owned vertices, and get the new index of each ghost
    #    from its owner (`ghosts` is sorted by owner)
    offset = comm.scan(owned.size) - owned.size
    requests = comm.alltoall([ghosts[ghost_owners == p] for p in range(comm.size)])
    replies = comm.alltoall([offset + np.searchsorted(owned, req) for req in requests])
    ghost_indices = np.concatenate(replies).astype(np.int64)

    # g) im_1
    dest = np.flatnonzero([len(req) > 0 for req in requests]).astype(np.int32)
    im1 = dolfinx.common.index_map(
        comm, owned.size, (ghost_indices, ghost_owners), dest_src=(dest, np.unique(ghost_owners))
    )

    return im1, np.concatenate([owned, ghosts])


comm = MPI.COMM_WORLD
x, cells = input_data(comm)
vertices = np.unique(cells)

# Step 1 - build im_0
im0, original_vertices = build_im0(comm, vertices)

ghosts = original_vertices[im0.size_local :]
print(
    f"rank {comm.rank}: {im0.size_local} owned + "
    f"{im0.num_ghosts} ghost vertices of {im0.size_global}\n"
    f"  owned {original_vertices[: im0.size_local].tolist()}\n"
    f"  ghosts (input index: owner) "
    f"{dict(zip(ghosts.tolist(), im0.owners.tolist(), strict=True))}",
    flush=True,
)

# From here on vertices are identified by im_0 only: c->v with local
# and with global indices
order = np.argsort(original_vertices)
cells_local = order[np.searchsorted(original_vertices, cells, sorter=order)].astype(np.int32)
cells0 = im0.local_to_global(cells_local.ravel()).reshape(cells.shape)

# Step 3 - distribute
#   a) compute dual-graph
dual_graph = dolfinx.mesh.build_dual_graph(
    comm, CellType.triangle, dolfinx.graph.adjacencylist(cells0), max_facet_to_cell_links=2
)

#   b) call partitioner (black box): new rank of each cell
dest = dolfinx.graph.partition(comm, comm.size, dual_graph)
cell_owners = dest.array[dest.offsets[:-1]]

#   c) from cell destinations and im_0 compute redistributed im_0
im1, vertices0 = redistribute_im(im0, cells_local, cell_owners)

# Check against the redistributed cells: im_1 has exactly their
# vertices, and ghosts agree with their owners on the vertex
cells1 = dolfinx.graph.distribute(comm, cells0, dest)[0]
assert np.array_equal(np.unique(cells1), np.sort(vertices0))
assert im1.size_global == im0.size_global
u = dolfinx.la.vector(im1, dtype=np.int64)
u.array[: im1.size_local] = vertices0[: im1.size_local]
u.scatter_forward()
assert np.array_equal(u.array, vertices0)

# Debug only: input index of each im_0 global index, for printing
to_input = np.concatenate(comm.allgather(original_vertices[: im0.size_local]))
original_vertices1 = to_input[vertices0]
ghosts = original_vertices1[im1.size_local :]
print(
    f"rank {comm.rank}: {cells1.shape[0]} cells (was {cells.shape[0]}), {im1.size_local} owned + "
    f"{im1.num_ghosts} ghost vertices of {im1.size_global}\n"
    f"  owned {np.sort(original_vertices1[: im1.size_local]).tolist()}\n"
    f"  ghosts (input index: owner) "
    f"{dict(zip(ghosts.tolist(), im1.owners.tolist(), strict=True))}",
    flush=True,
)

# Step 4 - construct
# TODO: build a (non-ghosted) topology purely from c->v and im_0

# Step 5 - ghosted mesh
# TODO: build a ghosted topology from non-ghosted topology
#   a) a ghost mode is just a switch in this abstraction, add @chris's
#      shared vertex code
#   b) critical operation is the extension of indexmaps by ghosts. simple,
#      right?


# mix, repeat and cycle:
#   - enable ghosting on demand, not be default in mesh generation
#   - redistribute a fully constructed mesh/topology (without ever needing
#     a post-office, matching step)
#   - N->M process distribution of meshes (for N<M this is just extending
#     the im with empty space, do we care about N>=M? figour out im if so)
