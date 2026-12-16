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


comm = MPI.COMM_WORLD
x, cells = input_data(comm)

# Step 0 - dual graph
dual_graph = dolfinx.mesh.build_dual_graph(
    comm, CellType.triangle, dolfinx.graph.adjacencylist(cells), max_facet_to_cell_links=2
)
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

# Step 3 - distribute
# TODO:
#   a) compute dual-graph
#   b) call partitioner
#   c) from cell destinations and im_0 compute redistributed im_0

# dest = dolfinx.graph.partition(comm, comm.size, dual_graph)
# owners = dest.array[dest.offsets[:-1]]
# cells1 = dolfinx.graph.distribute(comm, cells, dest)[0]
# vertices = np.unique(cells1)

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
