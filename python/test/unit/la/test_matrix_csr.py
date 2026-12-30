# Copyright (C) 2023 Chris N. Richardson
# Copyright (C) 2026 Garth N. Wells
#
# This file is part of DOLFINx (https://www.fenicsproject.org)
#
# SPDX-License-Identifier:    LGPL-3.0-or-later
"""Unit tests for MatrixCSR."""

from mpi4py import MPI

import numpy as np
import pytest

import ufl
from dolfinx import fem
from dolfinx.common import has_debug_wrappers, index_map
from dolfinx.la import BlockMode, InsertMode, matrix_csr, set_diagonal, sparsity_pattern
from dolfinx.mesh import GhostMode, create_unit_square


def create_test_sparsity(n, bs):
    im = index_map(MPI.COMM_WORLD, n)
    sp = sparsity_pattern(MPI.COMM_WORLD, [im, im], [bs, bs])
    if bs == 1:
        for i in range(2):
            for j in range(2):
                sp.insert(2 + i, 4 + j)
    else:
        sp.insert(1, 2)
    sp.finalize()
    return sp


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
def test_add(dtype) -> None:
    rows = np.array([2, 3], dtype=np.int32)
    cols = np.array([4, 5], dtype=np.int32)
    block_rows = np.array([1], dtype=np.int32)
    block_cols = np.array([2], dtype=np.int32)

    # Regular CSR Matrix 6x6 with bs=1
    sp = create_test_sparsity(6, 1)
    mat1 = matrix_csr(sp, dtype=dtype)

    # Insert a block using plain indices
    mat1.add(rows, 1, cols, 1, np.array([1.0, 2.0, 3.0, 4.0], dtype=dtype))

    # Insert to same block using bs=2 data
    mat1.add(block_rows, 2, block_cols, 2, np.array([10.0, 20.0, 30.0, 40.0], dtype=dtype))

    A1 = mat1.to_dense()

    # Block CSR Matrix 3x3 with bs=2
    sp = create_test_sparsity(3, 2)
    mat2 = matrix_csr(sp, dtype=dtype)

    # Insert a block using bs=1 data
    mat2.add(rows, 1, cols, 1, np.array([10.0, 20.0, 30.0, 40.0], dtype=dtype))

    # Insert a block using bs=2 data
    mat2.add(block_rows, 2, block_cols, 2, np.array([1.0, 2.0, 3.0, 4.0], dtype=dtype))

    A2 = mat2.to_dense()

    assert np.allclose(A1, A2)

    # Block CSR Matrix 3x3 with bs=2, expanded (should be same as A1)
    mat3 = matrix_csr(sp, BlockMode.expanded, dtype=dtype)

    # Insert a block using bs=1 data
    mat3.add(rows, 1, cols, 1, np.array([10.0, 2.0, 30.0, 4.0]))

    # Insert a block using bs=2 data
    mat3.add(block_rows, 2, block_cols, 2, np.array([1.0, 20.0, 3.0, 40.0]))

    A3 = mat3.to_dense()
    assert np.allclose(A1, A3)

    mat3.set_value(0)
    assert mat3.squared_norm() == 0.0  # /NOSONAR


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
def test_set(dtype) -> None:
    mpi_size = MPI.COMM_WORLD.size
    rows = np.array([2, 3], dtype=np.int32)
    cols = np.array([4, 5], dtype=np.int32)
    block_rows = np.array([1], dtype=np.int32)
    block_cols = np.array([2], dtype=np.int32)

    # Regular CSR Matrix 6x6 with bs=1
    sp = create_test_sparsity(6, 1)
    mat1 = matrix_csr(sp, dtype=dtype)

    # Set a block with bs=1
    mat1.set(rows, 1, cols, 1, np.array([2.0, 3.0, 4.0, 5.0], dtype=dtype))
    n1 = mat1.squared_norm()
    assert n1 == 54.0 * mpi_size  # /NOSONAR

    # Set same block with bs=2
    mat1.set(block_rows, 2, block_cols, 2, np.array([2.0, 3.0, 4.0, 5.0], dtype=dtype))
    n2 = mat1.squared_norm()
    assert n1 == n2


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
def test_set_blocked(dtype) -> None:
    mpi_size = MPI.COMM_WORLD.size
    # Blocked CSR Matrix 3x3 with bs=2
    sp = create_test_sparsity(3, 2)
    mat1 = matrix_csr(sp, dtype=dtype)

    # Set a block with bs=1
    mat1.set(
        np.array([2, 3], dtype=np.int32),
        1,
        np.array([4, 5], dtype=np.int32),
        1,
        np.array([2.0, 3.0, 4.0, 5.0], dtype=dtype),
    )
    n1 = mat1.squared_norm()
    assert n1 == 54.0 * mpi_size  # /NOSONAR


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
def test_distributed_csr(dtype) -> None:
    size = MPI.COMM_WORLD.size
    rank = MPI.COMM_WORLD.rank
    if size == 1:
        return

    # global size N
    N = 36
    nghost = 3
    nbr = (rank + 1) % size
    n = int(N / size)
    ghosts = np.array(range(n * nbr, n * nbr + nghost), dtype=np.int64)
    owner = np.ones_like(ghosts, dtype=np.int32) * nbr

    im = index_map(MPI.COMM_WORLD, n, (ghosts, owner), tag=0)
    sp = sparsity_pattern(MPI.COMM_WORLD, [im, im], [1, 1])
    for i in range(n):
        for j in range(n + nghost):
            sp.insert(i, j)
    for i in range(n, n + nghost):
        for j in range(n, n + nghost):
            sp.insert(i, j)
    sp.finalize()

    mat = matrix_csr(sp, dtype=dtype)
    irow = np.array(range(n), dtype=np.int32)
    icol = np.array(range(n + nghost), dtype=np.int32)
    data = np.ones(len(irow) * len(icol), dtype=dtype) * 2.0
    mat.add(irow, 1, icol, 1, data)

    irow = np.array(range(n, n + nghost), dtype=np.int32)
    icol = np.array(range(n, n + nghost), dtype=np.int32)
    data = np.ones(len(irow) * len(icol), dtype=dtype)
    mat.add(irow, 1, icol, 1, data)
    pre_final_sum = mat.data.sum()
    mat.scatter_reverse()
    assert np.isclose(mat.data.sum(), pre_final_sum)


@pytest.mark.parametrize(
    "dtype",
    [
        np.float32,
        np.float64,
        pytest.param(np.complex64, marks=pytest.mark.xfail_win32_complex),
        pytest.param(np.complex128, marks=pytest.mark.xfail_win32_complex),
    ],
)
def test_set_block_matrix(dtype):
    mesh_dtype = np.real(dtype(0)).dtype
    ghost_mode = GhostMode.shared_facet
    mesh = create_unit_square(MPI.COMM_WORLD, 2, 4, ghost_mode=ghost_mode, dtype=mesh_dtype)
    V = fem.functionspace(mesh, ("Lagrange", 1, (2,)))
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    a = fem.form(ufl.inner(u, v) * ufl.dx, dtype=dtype)
    A = fem.create_matrix(a)
    As = A.to_scipy(ghosted=True)
    assert As.blocksize == (2, 2)


@pytest.mark.parametrize(
    "dtype",
    [
        np.float32,
        np.float64,
        pytest.param(np.complex64, marks=pytest.mark.xfail_win32_complex),
        pytest.param(np.complex128, marks=pytest.mark.xfail_win32_complex),
    ],
)
def test_set_diagonal_distributed(dtype) -> None:
    mesh_dtype = np.real(dtype(0)).dtype
    ghost_mode = GhostMode.shared_facet
    mesh = create_unit_square(MPI.COMM_WORLD, 5, 5, ghost_mode=ghost_mode, dtype=mesh_dtype)
    V = fem.functionspace(mesh, ("Lagrange", 1))

    tdim = mesh.topology.dim
    cellmap = mesh.topology.index_map(tdim)
    num_cells = cellmap.size_local + cellmap.num_ghosts

    # Integration domain includes ghost cells
    cells_domains = [(1, np.arange(0, num_cells))]
    dx = ufl.Measure("dx", subdomain_data=cells_domains, domain=mesh)

    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    a = fem.form(ufl.inner(u, v) * dx(1), dtype=dtype)

    # get index map from function space
    index_map = V.dofmap.index_map
    num_dofs = index_map.size_local + index_map.num_ghosts

    # list of dofs including ghost dofs
    dofs = np.arange(0, num_dofs, dtype=np.int32)

    # create matrix
    A = fem.create_matrix(a)
    As = A.to_scipy(ghosted=True)

    # set diagonal values
    value = dtype(1.0)
    set_diagonal(A, dofs, value)

    # check diagonal values: they should be 1.0, including ghost dofs
    diag = As.diagonal()
    reference = np.full_like(diag, value, dtype=dtype)
    assert np.allclose(diag, reference)

    # Update matrix: this will remove ghost rows and diagonal values of
    # ghost rows will be added to diagonal of corresponding process
    A.scatter_reverse()

    diag = As.diagonal()
    nlocal = index_map.size_local
    assert (diag[nlocal:] == dtype(0.0)).all()

    data, offsets = index_map.index_to_dest_ranks()
    for dof in range(nlocal):
        owners = data[offsets[dof] : offsets[dof + 1]]
        assert diag[dof] == len(owners) + 1

    # create matrix
    A = fem.create_matrix(a)
    As = A.to_scipy(ghosted=True)

    # set diagonal values using dirichlet bc: this will set diagonal values of
    # owned rows only
    bc = fem.dirichletbc(dtype(0.0), dofs, V)
    fem.set_bc_diagonal(A, a.function_spaces[0], [bc], value)

    # check diagonal values: they should be 1.0, except ghost dofs
    diag = As.diagonal()
    reference = np.full_like(diag, value, dtype=dtype)
    assert np.allclose(diag[:nlocal], reference[:nlocal])
    assert np.allclose(diag[nlocal:], np.zeros_like(diag[nlocal:]))

    # Update matrix:
    # this will zero ghost rows and diagonal values are already zero.
    A.scatter_reverse()
    assert (As.diagonal()[nlocal:] == dtype(0.0)).all()
    assert (As.diagonal()[:nlocal] == dtype(1.0)).all()


@pytest.mark.parametrize(
    "dtype",
    [
        np.float32,
        np.float64,
        pytest.param(np.complex64, marks=pytest.mark.xfail_win32_complex),
        pytest.param(np.complex128, marks=pytest.mark.xfail_win32_complex),
    ],
)
def test_set_diagonal_per_row(dtype) -> None:
    """Test setting a different diagonal value for each row."""
    mesh = create_unit_square(MPI.COMM_WORLD, 6, 5, dtype=np.real(dtype(0)).dtype)
    V = fem.functionspace(mesh, ("Lagrange", 1))
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    a = fem.form(ufl.inner(u, v) * ufl.dx, dtype=dtype)
    A = fem.create_matrix(a)
    As = A.to_scipy(ghosted=True)

    # Every other owned row, with value rows[i] + 1 on row rows[i]
    rows = np.arange(0, V.dofmap.index_map.size_local, 2, dtype=np.int32)
    diagonals = (rows + 1).astype(dtype)
    set_diagonal(A, rows, diagonals)

    diag = As.diagonal()
    assert np.allclose(diag[rows], diagonals)
    mask = np.ones(diag.shape[0], dtype=bool)
    mask[rows] = False
    assert np.allclose(diag[mask], 0.0)

    # Adding the same values again doubles the diagonal
    set_diagonal(A, rows, diagonals, InsertMode.add)
    assert np.allclose(As.diagonal()[rows], 2 * diagonals)

    # Adding a single value to every row
    set_diagonal(A, rows, dtype(1), InsertMode.add)
    assert np.allclose(As.diagonal()[rows], 2 * diagonals + 1)

    # Inserting overwrites
    set_diagonal(A, rows, diagonals)
    assert np.allclose(As.diagonal()[rows], diagonals)

    # Number of values must match number of rows
    with pytest.raises(ValueError):
        set_diagonal(A, rows, diagonals[:-1])


@pytest.mark.parametrize(
    "dtype",
    [
        np.float32,
        np.float64,
        pytest.param(np.complex64, marks=pytest.mark.xfail_win32_complex),
        pytest.param(np.complex128, marks=pytest.mark.xfail_win32_complex),
    ],
)
def test_set_bc_diagonal_duplicate_rows(dtype):
    """A row constrained by more than one condition is set once.

    Checked with ``InsertMode.add``, where a repeated row would
    otherwise double the diagonal.
    """
    mesh = create_unit_square(MPI.COMM_WORLD, 6, 5, dtype=np.real(dtype(0)).dtype)
    V = fem.functionspace(mesh, ("Lagrange", 2))
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    a = fem.form(ufl.inner(u, v) * ufl.dx, dtype=dtype)

    # Constrain the first few owned dofs, with the second condition
    # covering a subset of the first
    n = min(V.dofmap.index_map.size_local, 8)
    dofs0 = np.arange(n, dtype=np.int32)
    bc0 = fem.dirichletbc(dtype(1), dofs0, V)
    bc1 = fem.dirichletbc(dtype(2), dofs0[: n // 2], V)

    # Adjoining ranges sharing their end point: the concatenation is
    # already sorted, but still holds a duplicate
    bc_lo = fem.dirichletbc(dtype(4), dofs0[: n // 2 + 1], V)
    bc_hi = fem.dirichletbc(dtype(5), dofs0[n // 2 :], V)

    # Reference: the rows of bc0 alone
    A_ref = fem.create_matrix(a)
    fem.set_bc_diagonal(A_ref, V, [bc0], dtype(1), InsertMode.add)
    reference = A_ref.to_scipy(ghosted=True).diagonal()
    assert np.allclose(reference[dofs0], 1.0)

    for bcs in ([bc0, bc1], [bc_lo, bc_hi]):
        A = fem.create_matrix(a)
        fem.set_bc_diagonal(A, V, bcs, dtype(1), InsertMode.add)
        assert np.allclose(A.to_scipy(ghosted=True).diagonal(), reference)


@pytest.mark.parametrize("block_mode", [BlockMode.compact, BlockMode.expanded])
def test_insert_large_block(block_mode) -> None:
    bs = 4
    A = matrix_csr(create_test_sparsity(3, bs), block_mode)
    rows = np.array([1], dtype=np.int32)
    cols = np.array([2], dtype=np.int32)
    x = np.arange(1, bs**2 + 1, dtype=np.float64)

    A.set_value(1.0)
    A.set(rows, bs, cols, bs, x)
    np.testing.assert_array_equal(A.data, x)
    A.add(rows, bs, cols, bs, x)
    np.testing.assert_array_equal(A.data, 2 * x)


@pytest.mark.parametrize("block_mode", [BlockMode.compact, BlockMode.expanded])
@pytest.mark.parametrize("bs0, bs1", [(3, 5), (np.int32(5), np.int64(3))])
def test_insert_rectangular_blocks(block_mode, bs0, bs1) -> None:
    """Rectangular data blocks may span several matrix blocks."""
    comm = MPI.COMM_WORLD
    im = index_map(comm, 6)
    sp = sparsity_pattern(comm, [im, im], [2, 2])
    blocks = np.arange(im.size_local, dtype=np.int32)
    sp.insert(blocks, blocks)
    sp.finalize()

    rows = np.array([1, 0], dtype=np.int32)
    cols = np.array([1, 0], dtype=np.int32)
    scalar_rows = (rows[:, None] * bs0 + np.arange(bs0, dtype=np.int32)).ravel()
    scalar_cols = (cols[:, None] * bs1 + np.arange(bs1, dtype=np.int32)).ravel()
    x = np.arange(1, scalar_rows.size * scalar_cols.size + 1, dtype=np.float64)

    # Reference: insert the same values one scalar entry at a time
    ref = matrix_csr(sp, block_mode)
    ref.set(scalar_rows, 1, scalar_cols, 1, x)

    A = matrix_csr(sp, block_mode)
    A.set(rows, bs0, cols, bs1, x)
    np.testing.assert_array_equal(A.data, ref.data)
    A.add(rows, bs0, cols, bs1, x)
    np.testing.assert_array_equal(A.data, 2 * ref.data)


@pytest.mark.parametrize("op", ["add", "set"])
@pytest.mark.parametrize(
    "bs0, bs1, error",
    [(0, 3, ValueError), (3, -1, ValueError), (2, 3, ValueError), (1, 2.5, TypeError)],
)
def test_insert_invalid_block_size(op, bs0, bs1, error) -> None:
    A = matrix_csr(create_test_sparsity(6, 1))
    indices = np.array([2], dtype=np.int32)
    with pytest.raises(error):
        getattr(A, op)(indices, bs0, indices, bs1, np.ones(2))
    assert not np.any(A.data)


@pytest.mark.parametrize("op", ["add", "set"])
def test_insert_values_shape(op) -> None:
    """Values may be flat or have the shape of the inserted entries."""
    rows = np.array([2], dtype=np.int32)
    cols = np.array([2], dtype=np.int32)
    x = np.arange(1, 9, dtype=np.float64).reshape(2, 4)

    # The matrix has one 4x4 block, and x covers its first two rows
    expected = np.concatenate([x.ravel(), np.zeros(8)])
    for values in (x, np.asfortranarray(x), x.ravel()):
        A = matrix_csr(create_test_sparsity(3, 4))
        getattr(A, op)(rows, 2, cols, 4, values)
        np.testing.assert_array_equal(A.data, expected)

    A = matrix_csr(create_test_sparsity(3, 4))
    for values in (x.T, x.reshape(1, 8), x.reshape(1, 2, 4)):
        with pytest.raises(ValueError, match="x must be a flat array or have shape"):
            getattr(A, op)(rows, 2, cols, 4, values)
    assert not np.any(A.data)


@pytest.mark.parametrize("op", ["add", "set"])
def test_insert_block_size_overflow(op) -> None:
    A = matrix_csr(create_test_sparsity(6, 1))
    indices = np.zeros(4, dtype=np.int32)
    with pytest.raises(ValueError, match="x size must equal"):
        getattr(A, op)(indices, 2**30, indices, 2**30, np.empty(0, dtype=np.float64))


@pytest.mark.parametrize("op", ["add", "set"])
def test_insert_column_block_out_of_range(op) -> None:
    comm = MPI.COMM_WORLD
    sp = sparsity_pattern(comm, [index_map(comm, 3), index_map(comm, 5)], [1, 1])
    sp.insert(np.arange(3, dtype=np.int32), np.arange(2, 5, dtype=np.int32))
    sp.finalize()
    A = matrix_csr(sp)

    rows = np.array([0], dtype=np.int32)
    # Multiplying this index by 3 would wrap to 2 in 32-bit arithmetic.
    cols = np.array([1431655766], dtype=np.int32)
    with pytest.raises(IndexError, match="Entry not in sparsity"):
        getattr(A, op)(rows, 3, cols, 3, np.ones(9))
    assert not np.any(A.data)


@pytest.mark.skipif(not has_debug_wrappers, reason="Index checks are debug-only")
@pytest.mark.parametrize("op", ["add", "set"])
@pytest.mark.parametrize("row", [-1, 2, 1431655766])
def test_insert_row_block_out_of_range(op, row) -> None:
    A = matrix_csr(create_test_sparsity(6, 1))
    # Row 2 ends past the last row; 1431655766 * 3 wraps to 2 in 32-bit.
    rows = np.array([row], dtype=np.int32)
    cols = np.array([0], dtype=np.int32)
    with pytest.raises(IndexError, match="rows array"):
        getattr(A, op)(rows, 3, cols, 3, np.ones(9))
    assert not np.any(A.data)


@pytest.mark.skipif(not has_debug_wrappers, reason="Index checks are debug-only")
@pytest.mark.parametrize("op", ["add", "set"])
def test_insert_negative_column(op) -> None:
    A = matrix_csr(create_test_sparsity(6, 1))
    rows = np.array([0], dtype=np.int32)
    cols = np.array([-1], dtype=np.int32)
    with pytest.raises(IndexError, match="cols array"):
        getattr(A, op)(rows, 1, cols, 1, np.ones(1))


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
def test_bad_entry(dtype) -> None:
    index = np.array([0], dtype=np.int32)

    sp = create_test_sparsity(6, 1)
    mat1 = matrix_csr(sp, dtype=dtype)

    # Set block in bs=1 matrix (tests insert_scalar_csr)
    with pytest.raises(IndexError):
        mat1.set(index, 2, index, 2, np.array([1.0, 2.0, 3.0, 4.0], dtype=dtype))

    # Set an single entry in bs=1 matrix (tests insert_csr)
    with pytest.raises(IndexError):
        mat1.add(index, 1, index, 1, np.array([1.0], dtype=dtype))

    sp = create_test_sparsity(3, 2)
    mat2 = matrix_csr(sp, BlockMode.compact, dtype=dtype)
    # Add unblocked data to a bs=2 matrix (tests insert_mismatched_csr)
    with pytest.raises(IndexError):
        mat2.add(
            np.array([0, 1], dtype=np.int32),
            1,
            np.array([0, 1], dtype=np.int32),
            1,
            np.array([2.0, 3.0, 4.0, 5.0], dtype=dtype),
        )


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
def test_eliminate_zeros_tolerance(dtype) -> None:
    """Entries are removed from storage iff |value| <= tol (i.e. kept iff
    strictly greater than tol), and storage is compacted accordingly.
    """
    sp = create_test_sparsity(6, 1)
    mat = matrix_csr(sp, dtype=dtype)

    # ``to_dense()`` indexes columns *globally*, so on more than one rank
    # this rank's local columns 4 and 5 are offset by its column range
    # start -- only rank 0 has that offset equal to zero.
    col0 = mat.index_map(1).local_range[0]

    # The sparsity pattern from create_test_sparsity(6, 1) has exactly four
    # explicit entries: (2, 4), (2, 5), (3, 4), (3, 5). Populate them with
    # values straddling a tolerance of 1.0: an exact zero, a value below
    # tol, a value exactly at the tol boundary, and a value clearly above.
    below, boundary, above = dtype(0.5), dtype(1.0), dtype(2.0)
    mat.add(
        np.array([1], dtype=np.int32),
        2,
        np.array([2], dtype=np.int32),
        2,
        np.array([0.0, below, boundary, above], dtype=dtype),
    )

    A_before = mat.to_dense()
    nnz_before = int(mat.indptr[-1])
    assert nnz_before == 4

    tol = dtype(1.0)
    mat.eliminate_zeros(tol)

    nnz_after = int(mat.indptr[-1])
    A_after = mat.to_dense()

    # Only the entry strictly greater in magnitude than tol should survive:
    # the exact zero, the below-tolerance value, and the boundary value
    # (== tol, not > tol) must all be dropped from storage.
    assert nnz_after == 1
    assert A_after[2, col0 + 4] == 0
    assert A_after[2, col0 + 5] == 0
    assert A_after[3, col0 + 4] == 0
    assert np.isclose(A_after[3, col0 + 5], above)

    # Values above tolerance are left completely untouched.
    assert A_after[3, col0 + 5] == A_before[3, col0 + 5]


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
def test_eliminate_zeros_default_tolerance(dtype) -> None:
    """With no tolerance supplied, only exact structural zeros are removed;
    small-but-nonzero entries must survive.

    Note:
        The ``dolfinx.la.MatrixCSR.eliminate_zeros`` Python wrapper always
        forwards an explicit value to the C++ layer, so this default is
        applied in Python rather than relying on the nanobind binding's
        own default argument.
    """
    sp = create_test_sparsity(6, 1)
    mat = matrix_csr(sp, dtype=dtype)

    # ``to_dense()`` indexes columns *globally*, so on more than one rank
    # this rank's local columns 4 and 5 are offset by its column range
    # start -- only rank 0 has that offset equal to zero.
    col0 = mat.index_map(1).local_range[0]

    tiny = dtype(1e-6)
    mat.add(
        np.array([1], dtype=np.int32),
        2,
        np.array([2], dtype=np.int32),
        2,
        np.array([0.0, tiny, 10.0, 40.0], dtype=dtype),
    )

    assert int(mat.indptr[-1]) == 4

    mat.eliminate_zeros()  # default tol = 0

    assert int(mat.indptr[-1]) == 3  # only the exact zero is dropped

    A = mat.to_dense()
    assert A[2, col0 + 4] == 0
    assert np.isclose(A[2, col0 + 5], tiny)
    assert np.isclose(A[3, col0 + 4], 10.0)
    assert np.isclose(A[3, col0 + 5], 40.0)


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
def test_eliminate_zeros_no_change_when_nothing_within_tolerance(dtype) -> None:
    """eliminate_zeros must be a no-op (and not corrupt data) when no
    entries fall within the given tolerance.
    """
    sp = create_test_sparsity(6, 1)
    mat = matrix_csr(sp, dtype=dtype)
    mat.add(
        np.array([1], dtype=np.int32),
        2,
        np.array([2], dtype=np.int32),
        2,
        np.array([10.0, 20.0, 30.0, 40.0], dtype=dtype),
    )

    nnz_before = int(mat.indptr[-1])
    A_before = mat.to_dense()

    mat.eliminate_zeros(dtype(1.0))

    assert int(mat.indptr[-1]) == nnz_before
    assert np.allclose(mat.to_dense(), A_before)


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
def test_eliminate_zeros_blocked_partial(dtype) -> None:
    """A block with any entry above tolerance must be kept in full, even
    though some of its other entries are within tolerance.
    """
    sp = create_test_sparsity(3, 2)
    mat = matrix_csr(sp, BlockMode.compact, dtype=dtype)

    # Single bs=2 block at block-row 1, block-col 2 -> rows (2, 3), cols (4, 5).
    # Not all entries are within tolerance, so the whole block must survive
    # unchanged.
    mat.add(
        np.array([1], dtype=np.int32),
        2,
        np.array([2], dtype=np.int32),
        2,
        np.array([0.0, 0.5, 1.0, 5.0], dtype=dtype),
    )
    A_before = mat.to_dense()

    mat.eliminate_zeros(dtype(1.0))

    assert np.allclose(mat.to_dense(), A_before)


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
def test_eliminate_zeros_blocked_whole_block(dtype) -> None:
    """A block is only dropped from storage when *every* one of its
    bs0*bs1 entries is within tolerance; a block with even one entry
    above tolerance is kept in full, byte-for-byte.
    """
    im = index_map(MPI.COMM_WORLD, 4)
    sp = sparsity_pattern(MPI.COMM_WORLD, [im, im], [2, 2])
    sp.insert(0, 1)
    sp.insert(2, 3)
    sp.finalize()
    mat = matrix_csr(sp, BlockMode.compact, dtype=dtype)

    # Block at block-row 0, block-col 1 -> rows (0, 1), cols (2, 3).
    # Every entry is within tolerance, so the whole block should be
    # dropped from storage.
    mat.add(
        np.array([0], dtype=np.int32),
        2,
        np.array([1], dtype=np.int32),
        2,
        np.array([0.1, 0.2, 0.3, 0.4], dtype=dtype),
    )
    # Block at block-row 2, block-col 3 -> rows (4, 5), cols (6, 7). One
    # entry exceeds tolerance, so the whole block must be kept unchanged.
    mat.add(
        np.array([2], dtype=np.int32),
        2,
        np.array([3], dtype=np.int32),
        2,
        np.array([0.1, 0.2, 0.3, 5.0], dtype=dtype),
    )

    A_before = mat.to_dense()
    assert int(mat.indptr[-1]) == 2  # two blocks in storage

    mat.eliminate_zeros(dtype(1.0))

    assert int(mat.indptr[-1]) == 1  # the all-below-tolerance block is dropped

    A_after = mat.to_dense()
    assert np.allclose(A_after[0:2, 2:4], 0)
    assert np.array_equal(A_after[4:6, 6:8], A_before[4:6, 6:8])


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
def test_eliminate_zeros_finalizes(dtype) -> None:
    rows = np.array([1], dtype=np.int32)
    cols = np.array([2], dtype=np.int32)

    """eliminate_zeros() can shrink the sparsity, which invalidates the
    precomputed ghost-row communication pattern. Once called, further
    modification of the matrix must be rejected rather than silently
    corrupting data.
    """
    sp = create_test_sparsity(6, 1)
    mat = matrix_csr(sp, dtype=dtype)
    mat.add(rows, 2, cols, 2, np.array([10.0, 20.0, 30.0, 40.0], dtype=dtype))

    mat.eliminate_zeros(dtype(1.0))

    with pytest.raises(RuntimeError):
        mat.add(rows, 2, cols, 2, np.array([1.0, 2.0, 3.0, 4.0], dtype=dtype))

    with pytest.raises(RuntimeError):
        mat.set(rows, 2, cols, 2, np.array([1.0, 2.0, 3.0, 4.0], dtype=dtype))

    with pytest.raises(RuntimeError):
        mat.scatter_reverse()
