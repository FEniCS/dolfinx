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
