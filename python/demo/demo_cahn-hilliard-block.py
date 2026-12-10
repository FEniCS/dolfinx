# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: light
#       format_version: '1.5'
#       jupytext_version: 1.15.1
# ---

# # Cahn-Hilliard equation with a scalable block preconditioner
#
# Copyright (C) 2026 Garth N. Wells
#
# This file is part of DOLFINx (<https://www.fenicsproject.org>)
#
# SPDX-License-Identifier:    LGPL-3.0-or-later
#
# ```{admonition} Download sources
# :class: download
# * {download}`Python script <./demo_cahn-hilliard-block.py>`
# * {download}`Jupyter notebook <./demo_cahn-hilliard-block.ipynb>`
# ```
#
# The {doc}`Cahn-Hilliard demo <demo_cahn-hilliard>` solves each Newton
# step with a sparse direct solver. That is robust, but the cost and the
# memory of a direct factorisation grow faster than the problem size, so
# it sets a ceiling on the mesh. This demo keeps the same equations and
# replaces the solver with a block preconditioner whose Krylov iteration
# count barely moves as the mesh is refined.
#
# This demo illustrates how to:
#
# - Drive PETSc's `SNES` directly, rather than through
#   {py:class}`NonlinearProblem <dolfinx.fem.petsc.NonlinearProblem>`
# - Assemble a problem into a nested (`MATNEST`) block matrix
# - Precondition the block system with `PCFIELDSPLIT` and a Schur
#   complement factorisation
# - Supply a Schur complement approximation of your own as a PETSc
#   Python preconditioner
#
# ## The block system
#
# With the same $\theta$-scheme and splitting as the original demo, the
# unknowns at each step are the concentration $c$ and the chemical
# potential $\mu$, and the residual is
#
# $$
# \begin{aligned}
# F_0 &= \int_\Omega (c - c_n) q \, {\rm d} x
#      + \Delta t \int_\Omega \nabla \mu_{n+\theta}
#        \cdot \nabla q \, {\rm d} x, \\
# F_1 &= \int_\Omega \mu v \, {\rm d} x
#      - \int_\Omega \frac{{\rm d} f}{{\rm d} c} v \, {\rm d} x
#      - \lambda \int_\Omega \nabla c \cdot \nabla v \, {\rm d} x .
# \end{aligned}
# $$
#
# Writing $M$ for the mass matrix, $K$ for the stiffness matrix and $N$
# for the mass matrix weighted by $f''(c)$, the Jacobian has the $2
# \times 2$ block form
#
# $$
# J =
# \begin{bmatrix}
#   M & \theta \Delta t\, K \\
#   -(N + \lambda K) & M
# \end{bmatrix}.
# $$
#
# A direct solver treats this as one matrix. A block preconditioner
# instead works with the blocks, starting from the block $LDU$
# factorisation
#
# $$
# J = L D U =
# \begin{bmatrix} I & 0 \\ -(N + \lambda K) M^{-1} & I \end{bmatrix}
# \begin{bmatrix} M & 0 \\ 0 & S \end{bmatrix}
# \begin{bmatrix} I & M^{-1} \theta \Delta t\, K \\ 0 & I \end{bmatrix},
# \qquad
# S = M + (N + \lambda K) M^{-1} \theta \Delta t\, K ,
# $$
#
# where $S$ is the Schur complement of $M$ in $J$. This is Gaussian
# elimination applied to blocks: multiplying the first block row by
# $(N + \lambda K) M^{-1}$ and adding it to the second removes the
# $(1,0)$ block and leaves $S$ in the $(1,1)$ position.
#
# Applying $J^{-1} = U^{-1} D^{-1} L^{-1}$ requires solves with $M$ and
# $S$ and products with the off-diagonal blocks. For these elements,
# diagonally preconditioned conjugate gradients solves with $M$ in a
# mesh-independent number of steps. The challenge is solving with $S$,
# which is dense and is represented implicitly.
#
# ## Approximating the Schur complement
#
# Dropping $N$ leaves
#
# $$
# S_0 = M + \theta \Delta t\, \lambda\, K M^{-1} K ,
# $$
#
# a mass matrix plus a discrete fourth-order (biharmonic) operator.
# $M^{-1}$ makes $S_0$ dense, so forming it for AMG would be impractical.
# Following the *matching* strategy of {cite:t}`Pearson2012schur`,
# look instead for an approximation $\hat{S} = S_1 M^{-1} S_2$ with
# sparse factors, chosen so that the product reproduces both terms.
# Taking $S_1 = S_2 = B = M + aK$ gives
#
# $$
# B M^{-1} B = M + 2 a K + a^{2} K M^{-1} K ,
# $$
#
# so setting $a = \sqrt{\theta \Delta t \lambda}$ matches the first and
# the third term exactly. The only error is the middle term $2aK$, and
# it is bounded. For a vector $z$, writing $y = a M^{-1/2} K z$ and
# $w = M^{1/2} z$, the Rayleigh quotient is
#
# $$
# \frac{z^{T} S_0 z}{z^{T} \hat{S} z}
#   = \frac{y^{T}y + w^{T}w}{y^{T}y + w^{T}w + 2 y^{T}w} ,
# \qquad y^{T} w = a\, z^{T} K z \ge 0 ,
# $$
#
# and $0 \le \lVert y - w \rVert^{2}$ gives $2y^{T}w \le y^{T}y +
# w^{T}w$. The eigenvalues of $\hat{S}^{-1} S_0$ therefore lie in
# $[1/2, 1]$ whatever the mesh size, the time step and $\lambda$.
# {cite:t}`Bergermann2023phasefield` prove this bound (their Lemma 3.1)
# for a semi-implicit scheme, in which $f'$ is evaluated at the previous
# step, so that $N$ never appears.
#
# Here Newton's method treats $f'$ implicitly, and $N$ is not small.
# $f''(c) = 100(2 - 12c + 12c^2)$ is negative when
# $|c - 1/2| < \sqrt{3}/6$, which includes the initial mixture.
# $\theta \Delta t\, N M^{-1} K$ can then be comparable to the rest of $S$.
# Freezing $f''$, so that $N = f'' M$, shows its effect. For a
# generalised eigenvector $K \phi = k M \phi$, with $x = ak$,
#
# $$
# \frac{\phi^{T} S \phi}{\phi^{T} \hat{S} \phi}
#   = \frac{1 + \beta x + x^{2}}{(1 + x)^{2}}
#   = 1 + \frac{(\beta - 2)\, x}{(1 + x)^{2}},
# \qquad
# \beta = f'' \sqrt{\frac{\theta \Delta t}{\lambda}} .
# $$
#
# Since $0 \le x/(1 + x)^{2} \le 1/4$, the eigenvalues lie in
# $[(2 + \beta)/4, 1]$ for $\beta < 2$ and in $[1, (2 + \beta)/4]$
# otherwise. The interval depends on $\Delta t / \lambda$ and the
# frozen value of $f''$. For example, at $c = 1/2$, where $f'' = -100$
# is smallest, the demo parameters give $\beta \approx -1.58$ and
# the bound is approximately $[0.10, 1]$.
#
# In this worst-case frozen model, the lower bound reaches zero at
# $\beta = -2$, which here corresponds to $\Delta t = 8 \times 10^{-6}$.
# A zero eigenvalue at that threshold would require a discrete mode
# with $ak = 1$. Above the threshold a negative eigenvalue requires a
# mode in the interval where $1 + \beta x + x^2 < 0$.
#
# The point of the construction is that $B = M + aK$ is a shifted
# Laplacian: sparse, symmetric, positive definite, and exactly what
# algebraic multigrid is good at. Applying
#
# $$
# \hat{S}^{-1} = B^{-1} M B^{-1}
# $$
#
# costs two AMG applications and one sparse matrix-vector product, and
# $B$ does not change from step to step, so it is assembled and its AMG
# hierarchy built once.
#
# ## The preconditioner
#
# The preconditioner drops $L$ from the factorisation above and replaces
# $S$ in $D$ with $\hat{S}$, giving
# $\hat{D} = {\rm diag}(M, \hat{S})$ and
#
# $$
# P = \hat{D} U =
# \begin{bmatrix}
#   M & \theta \Delta t\, K \\
#   0 & \hat{S}
# \end{bmatrix},
# \qquad
# P^{-1} =
# \begin{bmatrix}
#   M^{-1} & -M^{-1} \theta \Delta t\, K \hat{S}^{-1} \\
#   0 & \hat{S}^{-1}
# \end{bmatrix},
# \qquad
# \hat{S} = B M^{-1} B .
# $$
#
# The preconditioned matrix is
#
# $$
# J P^{-1} = L D U (\hat{D} U)^{-1} = L D \hat{D}^{-1}
#   = L\, {\rm diag}(I, S \hat{S}^{-1}) ,
# $$
#
# which is block lower triangular with eigenvalues $1$ and those of
# $S \hat{S}^{-1}$. With $\hat{S} = S$ and exact block solves,
# $(J P^{-1} - I)^2 = 0$, so GMRES converges in at most two iterations
# in exact arithmetic. The bounds above concern the ideal Schur block
# for $N = 0$ or frozen $f''$. The refinement results below measure the
# performance of FGMRES with spatially varying $f''$ and inexact solves.
#
# Applying $P^{-1}$ takes one solve with $\hat{S}$, one product with
# $\theta \Delta t\, K$ and one solve with $M$. In the code, $M^{-1}$ is
# applied by conjugate gradients with a Jacobi preconditioner to a
# relative tolerance of $10^{-2}$, and each $B^{-1}$ by a single
# AMG V-cycle. This is PETSc's `PCFIELDSPLIT` with a Schur complement
# factorisation of type `upper`.

# +
import os
from contextlib import nullcontext
from pathlib import Path

from mpi4py import MPI
from petsc4py import PETSc

import numpy as np

import ufl
from dolfinx import default_real_type, fem, has_hdf5, io, mesh
from dolfinx.fem.petsc import (
    assemble_matrix,
    assemble_vector,
    assign,
    create_matrix,
    create_vector,
)

# -

# Model and discretisation parameters. `theta = 0.5` is Crank-Nicolson.

lmbda = 1.0e-2  # surface parameter
dt = 5.0e-6  # time step
theta = 0.5  # time stepping family

# The two fields are discretised with linear Lagrange elements. They are
# held in *separate* function spaces rather than one mixed space: a
# blocked assembly needs a space per block, so that each block of the
# Jacobian is a matrix in its own right and the preconditioner can
# address them. `clone` gives a second, distinct space on the same mesh.
#
# The demo doubles as a test. That run only has to exercise the code, so
# under CI it takes a coarse mesh and a few steps; run on its own it
# uses the largest mesh in the results below. Set
# `DOLFINX_CH_BLOCK_CELLS` and `DOLFINX_CH_BLOCK_STEPS` to override
# the number of cells per side and time steps.

# +
ci = "CI" in os.environ or "GITHUB_ACTIONS" in os.environ
n = int(os.getenv("DOLFINX_CH_BLOCK_CELLS", "16" if ci else "64"))
num_steps = int(os.getenv("DOLFINX_CH_BLOCK_STEPS", "3" if ci else "30"))
if min(n, num_steps) < 1:
    raise ValueError("The number of cells per side and time steps must be positive.")

msh = mesh.create_unit_cube(MPI.COMM_WORLD, n, n, n, mesh.CellType.tetrahedron)
V = fem.functionspace(msh, ("Lagrange", 1))
W = V.clone()
# -

c, mu = fem.Function(V, name="c"), fem.Function(W, name="mu")
c0, mu0 = fem.Function(V), fem.Function(W)

q, v = ufl.TestFunction(V), ufl.TestFunction(W)
dc, dmu = ufl.TrialFunction(V), ufl.TrialFunction(W)

# The free energy and the residual are those of the original demo.

# +
cvar = ufl.variable(c)
f = 100 * cvar**2 * (1 - cvar) ** 2
dfdc = ufl.diff(f, cvar)

mu_mid = (1.0 - theta) * mu0 + theta * mu

F0 = ufl.inner(c - c0, q) * ufl.dx + dt * ufl.inner(ufl.grad(mu_mid), ufl.grad(q)) * ufl.dx
F1 = (
    ufl.inner(mu, v) * ufl.dx
    - ufl.inner(dfdc, v) * ufl.dx
    - lmbda * ufl.inner(ufl.grad(c), ufl.grad(v)) * ufl.dx
)
# -

# The residual and Jacobian are given as a list and a list of lists. This
# is what marks the problem as blocked; the shape of these containers is
# the block structure of the system. The $(1,0)$ block is kept as `J10`
# for the Jacobian callback below.

F = fem.form([F0, F1])
J10 = fem.form(ufl.derivative(F1, c, dc))
J = [
    [fem.form(ufl.derivative(F0, c, dc)), fem.form(ufl.derivative(F0, mu, dmu))],
    [J10, fem.form(ufl.derivative(F1, mu, dmu))],
]

# A PETSc Python preconditioner is any object with an `apply` method.
# This one applies $\hat{S}^{-1} = B^{-1} M B^{-1}$. The
# inner solver is a single AMG V-cycle: the approximation is already
# inexact, so solving with it accurately would be wasted work. PETSc
# calls the optional `destroy` method when the preconditioner is freed,
# which frees the PETSc objects the context holds.


class MatchedSchur:
    """Apply the inverse of the matched Schur approximation."""

    def __init__(self, B: PETSc.Mat, M: PETSc.Mat, prefix: str):
        """Build the AMG solver for the repeated factor ``B``."""
        self.M = M
        self.ksp = PETSc.KSP().create(B.getComm())
        self.ksp.setOperators(B)
        self.ksp.setOptionsPrefix(prefix)
        self.ksp.setFromOptions()
        self.work = M.createVecLeft()
        self.rhs = M.createVecLeft()

    def apply(self, _pc: PETSc.PC, x: PETSc.Vec, y: PETSc.Vec) -> None:
        """Set ``y`` to the approximate Schur inverse applied to ``x``."""
        self.ksp.solve(x, self.work)
        self.M.mult(self.work, self.rhs)
        self.ksp.solve(self.rhs, y)

    def destroy(self, _pc: PETSc.PC) -> None:
        """Free the inner solver and work objects with the owning PC."""
        for obj in (self.ksp, self.M, self.work, self.rhs):
            obj.destroy()


# The Jacobian is assembled into a nested matrix. `MATNEST` keeps each
# block as a separate matrix, which gives the index sets that
# `PCFIELDSPLIT` needs for free, lets the $(0,0)$ block be handed
# straight to a solver, and lets one block be reassembled without
# touching the others.

# +
A = create_matrix(J, kind="nest")
b = create_vector([V, W], kind="nest")
x = create_vector([V, W], kind="nest")

assemble_matrix(A, J)
A.assemble()
# -

# PETSc passes each callback the point at which to evaluate the form
# and the vector or matrix to assemble into.
#
# The Krylov solver updates the owned entries of `x`. The forward scatter
# refreshes the ghost entries before copying into `c` and `mu`. Assembly
# needs these values when a locally owned cell uses DOFs owned by another
# process.
#
# The Cahn-Hilliard problem has no Dirichlet conditions -- the boundary
# conditions are the natural ones -- so neither callback has to lift
# columns or set constrained rows, and the residual reduces to
# "assemble, then reverse-scatter the contributions each process made to
# entries it does not own".
#
# The sub-vectors and sub-matrices returned by `getNestSubVecs` and
# `getNestSubMatrix` are new references to blocks the nest owns.
# Destroying them releases only those references; the blocks remain.
#
# Only one of the four Jacobian blocks depends on the solution: the
# $(1,0)$ block $-(N + \lambda K)$, through $f''(c)$ in $N$. The other
# three are $M$, $\theta \Delta t\, K$ and $M$, which is why the matrix
# was assembled in full just above. `J10` is that block; the callback
# rebuilds it and leaves the rest of the nest as it is.


# +
def ghost_update(vec: PETSc.Vec, insert: PETSc.InsertMode, mode: PETSc.ScatterMode) -> None:
    """Scatter between owned and ghost entries of each block."""
    for sub in vec.getNestSubVecs():
        sub.ghostUpdate(addv=insert, mode=mode)
        sub.destroy()


def residual(_snes: PETSc.SNES, x: PETSc.Vec, b: PETSc.Vec) -> None:
    """Assemble the blocked residual at ``x`` into ``b``."""
    ghost_update(x, PETSc.InsertMode.INSERT, PETSc.ScatterMode.FORWARD)
    assign(x, [c, mu])

    for sub in b.getNestSubVecs():
        with sub.localForm() as sub_local:
            sub_local.set(0.0)
        sub.destroy()
    assemble_vector(b, F)

    # Add contributions made to entries owned by other processes. SNES
    # reads only owned entries, so the ghosts are not updated
    ghost_update(b, PETSc.InsertMode.ADD, PETSc.ScatterMode.REVERSE)


def jacobian(_snes: PETSc.SNES, x: PETSc.Vec, J_mat: PETSc.Mat, _P: PETSc.Mat) -> None:
    """Assemble the solution-dependent Jacobian block at ``x``."""
    ghost_update(x, PETSc.InsertMode.INSERT, PETSc.ScatterMode.FORWARD)
    assign(x, [c, mu])

    A10 = J_mat.getNestSubMatrix(1, 0)
    A10.zeroEntries()
    assemble_matrix(A10, J10)
    A10.destroy()

    # Assembling the nest assembles each block, A10 included, and marks
    # the nest as changed, so PCFIELDSPLIT sees the new block
    J_mat.assemble()


snes = PETSc.SNES().create(msh.comm)  # type: ignore[arg-type]
snes.setFunction(residual, b)
snes.setJacobian(jacobian, A, None)
# -

# The solver options. The Schur part of the preconditioner is a fixed
# linear operator -- one AMG V-cycle per factor -- but the $(0,0)$ block
# is solved by CG to a relative tolerance, which is not, so the outer
# method has to be flexible and is FGMRES. `schur_fact_type upper`
# needs one solve with the $(0,0)$ block per application rather than the
# two a full factorisation needs, for the same iteration count here.
#
# In double precision, the outer linear solve uses a looser relative
# tolerance than the nonlinear solve. The mass solve inside the
# preconditioner uses a relative tolerance of `1e-2`.
# Set `DOLFINX_CH_BLOCK_SCHUR=selfp` to use
# PETSc's assembled Schur approximation for the benchmark comparison.

# +
schur = os.getenv("DOLFINX_CH_BLOCK_SCHUR", "matched")
if schur not in ("matched", "selfp"):
    raise ValueError("DOLFINX_CH_BLOCK_SCHUR must be 'matched' or 'selfp'.")
matched = schur == "matched"
amg_prefix = "schur_" if matched else "fieldsplit_mu_"

# Use GAMG for complex scalars or when hypre is unavailable.
complex_scalars = np.issubdtype(PETSc.ScalarType, np.complexfloating)
amg = "hypre" if PETSc.Sys().hasExternalPackage("hypre") and not complex_scalars else "gamg"

# The tolerances are for double precision. In single precision they are
# raised to a fixed multiple of machine epsilon, which keeps them
# reachable
eps = float(np.finfo(default_real_type).eps)
petsc_options: dict[str, str | float | int] = {
    "snes_type": "newtonls",
    "snes_linesearch_type": "basic",
    "snes_rtol": max(1.0e-9, 1.0e3 * eps),
    "ksp_type": "fgmres",
    "ksp_rtol": max(1.0e-6, 1.0e2 * eps),
    "pc_type": "fieldsplit",
    "pc_fieldsplit_type": "schur",
    "pc_fieldsplit_schur_fact_type": "upper",
    "pc_fieldsplit_schur_precondition": "a11" if matched else "selfp",
    # The (0,0) block is a mass matrix: CG with Jacobi is mesh independent
    "fieldsplit_c_ksp_type": "cg",
    "fieldsplit_c_ksp_rtol": 1.0e-2,
    "fieldsplit_c_pc_type": "jacobi",
    "fieldsplit_mu_ksp_type": "preonly",
}
if matched:
    petsc_options["schur_ksp_type"] = "preonly"
amg_options: dict[str, str | float | int] = {"pc_type": amg}
if amg == "hypre":
    # BoomerAMG settings chosen to limit coarse operator fill on this mesh.
    amg_options |= {
        "pc_hypre_type": "boomeramg",
        "pc_hypre_boomeramg_max_iter": 1,
        "pc_hypre_boomeramg_tol": 0.0,
        "pc_hypre_boomeramg_strong_threshold": 0.7,
        "pc_hypre_boomeramg_coarsen_type": "HMIS",
        "pc_hypre_boomeramg_interp_type": "ext+i",
        "pc_hypre_boomeramg_P_max": 4,
        "pc_hypre_boomeramg_truncfactor": 0.3,
        "pc_hypre_boomeramg_agg_nl": 1,
    }
petsc_options.update({amg_prefix + key: value for key, value in amg_options.items()})

# The options go into PETSc's global options database under a prefix
# that only this solver uses, and are removed once the solver is set up
prefix = "demo_cahn-hilliard-block_"
opts = PETSc.Options()
for key, value in petsc_options.items():
    opts[prefix + key] = value
snes.setOptionsPrefix(prefix)
snes.setFromOptions()
# -

# The initial concentration is a small random perturbation of a uniform
# mixture. As in the original demo, the initial chemical potential is
# zero. A consistent initial potential would satisfy
# $M\mu_0 = b(c_0) + \lambda Kc_0$, where $b(c_0)$ is the load vector
# for $f'(c_0)$. The zero value enters the time discretisation, so the
# first step uses $\mu_{0+\theta} = \theta\mu$ in the concentration
# residual.

rng = np.random.default_rng(42)
c.x.array[:] = 0.63 + 0.02 * (0.5 - rng.random(c.x.array.shape[0]))
c.x.scatter_forward()
assign([c, mu], x)

# `PCFIELDSPLIT` is configured once the Jacobian has values, because
# setting up a Schur complement needs the operators. The index sets come
# from the nest, and naming the splits `c` and `mu` is what makes the
# `fieldsplit_c_` and `fieldsplit_mu_` options above apply to them. The
# matched variant supplies a Python PC for the Schur block. It assembles
# $B = M + aK$ once and takes $M$ from the constant $(1,1)$ block of the
# Jacobian. In the `selfp` variant, PETSc builds the Schur approximation
# from the Jacobian blocks and applies AMG directly to it.

# +
ksp = snes.getKSP()
ksp.setOperators(A, A)
pc = ksp.getPC()
row_sets, col_sets = A.getNestISs()
pc.setFieldSplitIS(("c", row_sets[0]), ("mu", row_sets[1]))
for index_set in row_sets + col_sets:
    index_set.destroy()
pc.setUp()

if matched:
    a_schur = np.sqrt(theta * dt * lmbda)
    B_mat = assemble_matrix(
        fem.form(
            ufl.inner(dmu, v) * ufl.dx + a_schur * ufl.inner(ufl.grad(dmu), ufl.grad(v)) * ufl.dx
        )
    )
    B_mat.assemble()

    mass_ksp, schur_ksp = pc.getFieldSplitSubKSP()
    schur_pc = schur_ksp.getPC()
    schur_pc.setType("python")
    schur_pc.setPythonContext(MatchedSchur(B_mat, A.getNestSubMatrix(1, 1), prefix + "schur_"))
    schur_pc.setUp()
    # The owning KSPs and PCFIELDSPLIT retain references to these objects.
    for obj in (B_mat, schur_pc, schur_ksp, mass_ksp):
        obj.destroy()

for key in petsc_options:
    del opts[prefix + key]
# -

# `SNES` can record the Krylov iterations each Newton step takes, which
# is the quantity that should stay flat under refinement. `reset=True`
# clears the record at the start of each solve.

snes.setConvergenceHistory(reset=True)

# Step in time, reporting the work each step took. The solution of the
# previous step is kept as well as the current one for extrapolation.
#
# When HDF5 is available, write the concentration to XDMF. The context
# manager closes the file when the loop exits.
# PETSc destruction can be collective, so the `finally` block releases
# the solver objects even if SNES reports a failure. Releasing the
# Schur PC calls `MatchedSchur.destroy`. `PETSc.garbage_cleanup`
# releases PETSc references deferred by Python garbage collection.

# +
t = 0.0
newton_total, krylov_total = 0, 0
c_prev, mu_prev = np.zeros_like(c.x.array), np.zeros_like(mu.x.array)
try:
    if has_hdf5:
        out = Path("demo_ch_block" if matched else "demo_ch_block_selfp")
        out.mkdir(parents=True, exist_ok=True)
        writer = io.XDMFFile(msh.comm, out / "output.xdmf", "w")
    else:
        writer = nullcontext()

    with writer as file:
        if file is not None:
            file.write_mesh(msh)
            file.write_function(c, 0.0)

        for step in range(num_steps):
            t += dt
            c_prev[:], mu_prev[:] = c0.x.array, mu0.x.array
            c0.x.array[:] = c.x.array
            mu0.x.array[:] = mu.x.array

            # Extrapolate from the last two solved steps.
            if step > 1:
                c.x.array[:] = 2.0 * c0.x.array - c_prev
                mu.x.array[:] = 2.0 * mu0.x.array - mu_prev

            assign([c, mu], x)
            snes.solve(None, x)
            reason = snes.getConvergedReason()
            if reason < 0:  # type: ignore[operator]
                raise RuntimeError(f"Step {step + 1} did not converge: {reason}")

            assign(x, [c, mu])
            c.x.scatter_forward()
            mu.x.scatter_forward()
            num_newton = snes.getIterationNumber()
            num_krylov = snes.getLinearSolveIterations()
            newton_total += num_newton
            krylov_total += num_krylov
            if msh.comm.rank == 0:
                # Skip the initial residual in the history.
                per_step = " ".join(str(k) for k in snes.getConvergenceHistory()[1][1:])
                print(
                    f"step {step + 1:3d}  t = {t:.2e}  Newton {num_newton}  "
                    f"Krylov {num_krylov} ({per_step})"
                )
            if file is not None:
                file.write_function(c, t)
finally:
    for obj in (pc, ksp, snes, A, b, x):
        obj.destroy()
    PETSc.garbage_cleanup(msh.comm)  # type: ignore[arg-type]
# -

# Compare the average number of Krylov iterations per Newton step
# across meshes to assess how the preconditioner scales with refinement.

# +
num_dofs = V.dofmap.index_map.size_global + W.dofmap.index_map.size_global
if msh.comm.rank == 0:
    print(f"Degrees of freedom:            {num_dofs}")
    print(f"Newton iterations:             {newton_total}")
    if newton_total > 0:
        print(f"Krylov iterations per Newton:  {krylov_total / newton_total:.1f}")
# -

# ## Results
#
# The solver results are for thirty steps on one process with real
# double precision and BoomerAMG in a Release build. PETSc's `selfp`
# forms $A_{11} - A_{10}\, {\rm diag}(A_{00})^{-1} A_{01}$. Both variants
# use the same AMG settings and outer and mass solvers. For example, to
# run the two cases with 16 cells per side:
#
# ```sh
# DOLFINX_CH_BLOCK_CELLS=16 DOLFINX_CH_BLOCK_STEPS=30 \
#   python demo_cahn-hilliard-block.py
# DOLFINX_CH_BLOCK_CELLS=16 DOLFINX_CH_BLOCK_STEPS=30 \
#   DOLFINX_CH_BLOCK_SCHUR=selfp python demo_cahn-hilliard-block.py
# ```
#
# | Cells/side | Unknowns | Matched | `selfp` | AMG operator complexity |
# | --- | --- | --- | --- | --- |
# | 16 | 9 826 | 13.8, 2.7 s, 161 MB | 9.0, 3.5 s, 171 MB | 1.00 |
# | 24 | 31 250 | 15.1, 7.8 s, 217 MB | 10.1, 12.8 s, 269 MB | 1.00 |
# | 32 | 71 874 | 15.1, 20.4 s, 328 MB | 11.6, 33.2 s, 457 MB | 1.12 |
# | 48 | 235 298 | 16.0, 74.3 s, 798 MB | 17.9, 141.0 s, 1235 MB | 1.19 |
# | 64 | 549 250 | 17.2, 185.8 s, 1690 MB | 25.7, 436.5 s, 2845 MB | 1.24 |
#
# The solver columns give average Krylov iterations per Newton step,
# wall time and peak resident set size. The matched solver's iteration
# count rises by about a quarter and the `selfp` count nearly triples.
# The matched solver is faster on all five meshes.
#
# AMG operator complexity is the total number of nonzeros across all
# AMG levels divided by the number on the finest level. The values
# for the matched solver come from separate Release profiles of 30
# steps through 32 cells per side and three steps on the finer meshes.
# BoomerAMG built the hierarchy for $B$ once per run. The small coarse
# operators limit the cost of each V-cycle. The `selfp` matrix contains
# $f''(c)$ and requires a new hierarchy as the Jacobian changes.
#
# In separate parallel runs, the matched solver took 185.8 s on one
# process, 117.3 s on two and 69.0 s on four for 549 250 unknowns. Both
# the partition used by AMG and the per-process random initial data can
# affect iteration counts.
#
# ## References
# ```{bibliography}
# :filter: docname in docnames
# ```
