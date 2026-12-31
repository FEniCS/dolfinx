# Copyright (C) 2025-2026 Garth N. Wells
#
# This file is part of DOLFINx (https://www.fenicsproject.org)
#
# SPDX-License-Identifier:    LGPL-3.0-or-later

import numpy as np
import pytest

from dolfinx.graph import adjacencylist, reorder_rcm


def test_reorder_rcm_threads() -> None:
    """The reverse Cuthill-McKee reordering does not depend on the number of threads."""
    # 3D grid graph (many equal degrees), with every fifth node also
    # linked to a random node, plus a disconnected path, an isolated node
    # and a repeated link. Its levels pass the 4096 nodes at which the
    # search starts threads.
    n = 30
    m = n**3
    rng = np.random.default_rng(7)
    idx = np.arange(m).reshape(n, n, n)
    v = np.arange(0, m, 5)
    w = rng.integers(0, m, v.size)
    edges = np.concatenate(
        [
            np.stack([idx[:-1].ravel(), idx[1:].ravel()], axis=1),
            np.stack([idx[:, :-1].ravel(), idx[:, 1:].ravel()], axis=1),
            np.stack([idx[:, :, :-1].ravel(), idx[:, :, 1:].ravel()], axis=1),
            np.stack([v[v != w], w[v != w]], axis=1),
            [[m, m + 1], [m + 1, m + 2]],
        ]
    )
    src = np.concatenate([edges[:, 0], edges[:, 1], [m]])
    dst = np.concatenate([edges[:, 1], edges[:, 0], [m + 1]])

    # Shuffle the links of each node
    order = rng.permutation(src.size)
    order = order[np.argsort(src[order], kind="stable")]
    offsets = np.searchsorted(src[order], np.arange(m + 5)).astype(np.int32)
    g = adjacencylist(dst[order].astype(np.int32), offsets)

    r = reorder_rcm(g)
    for num_threads in (2, 3, 7, 64, 200):
        np.testing.assert_array_equal(reorder_rcm(g, num_threads), r)

    # More threads than nodes
    g1 = adjacencylist(np.array([1, 0], dtype=np.int32), np.array([0, 1, 2], dtype=np.int32))
    np.testing.assert_array_equal(reorder_rcm(g1, 8), reorder_rcm(g1))
    with pytest.raises(ValueError):
        reorder_rcm(g1, 0)


def test_reorder_rcm_threads_components() -> None:
    """The reordering of many small components does not depend on the number of threads."""
    rng = np.random.default_rng(3)
    sizes = rng.integers(1, 6, 5000)
    offsets = np.concatenate([[0], np.cumsum(sizes)])
    src, dst = [], []
    for o, n in zip(offsets[:-1], sizes, strict=True):
        # Path through the component's nodes
        src += list(range(o, o + n - 1)) + list(range(o + 1, o + n))
        dst += list(range(o + 1, o + n)) + list(range(o, o + n - 1))
    src, dst = np.array(src), np.array(dst)
    order = np.argsort(src, kind="stable")
    g = adjacencylist(
        dst[order].astype(np.int32),
        np.searchsorted(src[order], np.arange(offsets[-1] + 1)).astype(np.int32),
    )
    r = reorder_rcm(g)
    for num_threads in (3, 8):
        np.testing.assert_array_equal(reorder_rcm(g, num_threads), r)


def test_reorder_rcm_disconnected() -> None:
    """Each component of a disconnected graph is reordered as if it were the whole graph."""
    rng = np.random.default_rng(5)

    # Many small random trees, and two larger components with a level
    # wide enough for the search to start threads: a hub linked to m
    # nodes, each linked to one more node
    edges = [
        np.stack([rng.integers(0, np.arange(1, n)), np.arange(1, n)], axis=1)
        for n in rng.integers(1, 9, 4000)
    ]
    for m in (4200, 5000):
        hub, leaf = np.arange(1, m + 1), np.arange(m + 1, 2 * m + 1)
        edges.append(np.stack([np.append(0 * hub, hub), np.append(hub, leaf)], axis=1))
    sizes = np.array([len(e) + 1 for e in edges])
    num_nodes = sizes.sum()

    # Number the nodes at random, so that components are interleaved
    p = rng.permutation(num_nodes)
    component = np.empty(num_nodes, dtype=np.int32)
    component[p] = np.repeat(np.arange(sizes.size), sizes)
    e = p[np.concatenate([e + o for e, o in zip(edges, np.cumsum(sizes) - sizes, strict=True)])]
    src, dst = np.append(e[:, 0], e[:, 1]), np.append(e[:, 1], e[:, 0])
    order = np.argsort(src, kind="stable")
    links = dst[order].astype(np.int32)
    offsets = np.searchsorted(src[order], np.arange(num_nodes + 1)).astype(np.int32)
    degree = np.diff(offsets)

    # Reorder each component on its own. Components are numbered in order
    # of their first node of minimal degree.
    parts = []
    by_component = np.argsort(component, kind="stable")
    for nodes in np.split(by_component, np.cumsum(sizes)[:-1]):
        c_links = np.concatenate([links[offsets[i] : offsets[i + 1]] for i in nodes])
        c_offsets = np.append(0, np.cumsum(degree[nodes])).astype(np.int32)
        g = adjacencylist(np.searchsorted(nodes, c_links).astype(np.int32), c_offsets)
        start = nodes[np.argmin(degree[nodes])]
        parts.append((degree[start], start, nodes[np.argsort(reorder_rcm(g))]))
    parts.sort(key=lambda part: part[:2])
    r_ref = np.empty(num_nodes, dtype=np.int32)
    r_ref[np.concatenate([nodes for _, _, nodes in parts])] = np.arange(num_nodes)

    g = adjacencylist(links, offsets)
    for num_threads in (1, 3, 8):
        np.testing.assert_array_equal(reorder_rcm(g, num_threads), r_ref)


def test_reorder_rcm_empty() -> None:
    """A graph with no nodes gives an empty reordering."""
    g = adjacencylist(np.array([], dtype=np.int32), np.array([0], dtype=np.int32))
    assert reorder_rcm(g).size == 0
