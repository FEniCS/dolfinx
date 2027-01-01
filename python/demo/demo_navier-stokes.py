# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: light
#       format_version: '1.5'
#       jupytext_version: 1.13.6
# ---

# # Divergence conforming discontinuous Galerkin method for Navier-Stokes
#
# ```{admonition} Download sources
# :class: download
# * {download}`Python script <./demo_navier-stokes.py>`
# * {download}`Jupyter notebook <./demo_navier-stokes.ipynb>`
# ```
# This demo illustrates how to:
# - Implement a divergence conforming discontinuous Galerkin method
#   for the Navier-Stokes equations.
# - Tune MUMPS to support singular systems.
#
# The method conserves mass exactly and uses upwinding.
# The formulation is based on a combination of [A fully divergence-free
# finite element method for magnetohydrodynamic equations](
# https://doi.org/10.1142/S0218202518500173) by Hiptmair et al.,
# [A Note on Discontinuous Galerkin Divergence-free Solutions of the
# Navier-Stokes Equations](https://doi.org/10.1007/s10915-006-9107-7)
# by Cockburn et al, and [On the Divergence Constraint in Mixed Finite
# Element Methods for Incompressible Flows](https://doi.org/10.1137/15M1047696)
# by John et al.
#
# ## Governing equations
#
# We consider the incompressible Navier-Stokes equations in a domain
# $\Omega \subset \mathbb{R}^d$, $d \in \{2, 3\}$, and time interval
# $(0, \infty)$, given by
#
# $$
# \begin{aligned}
# \partial_t u - \nu \Delta u + (u \cdot \nabla)u + \nabla p &= f
# \text{ in } \Omega_t, \\
# \nabla \cdot u &= 0 \text{ in } \Omega_t,
# \end{aligned}
# $$
#
# where $u: \Omega_t \to \mathbb{R}^d$ is the velocity field, $p:
# \Omega_t \to \mathbb{R}$ is the pressure field, $f: \Omega_t \to
# \mathbb{R}^d$ is a prescribed force, $\nu \in \mathbb{R}^+$ is the
# kinematic viscosity, and $\Omega_t := \Omega \times (0, \infty)$.
#
# The problem is supplemented with the initial condition
#
# $$
#     u(x, 0) = u_0(x) \text{ in } \Omega
# $$
#
# and boundary condition
#
# $$
#     u = u_D \text{ on } \partial \Omega \times (0, \infty),
# $$
#
# where $u_0: \Omega \to \mathbb{R}^d$ is a prescribed initial velocity
# field which satisfies the divergence free condition. The pressure
# field is only determined up to a constant, so we seek the unique
# pressure field satisfying
#
# $$
#     \int_\Omega p = 0.
# $$
#
# ## Discrete problem
#
# We begin by introducing the function spaces
#
# $$
# \begin{aligned}
#     V_h^g &:= \left\{v \in H(\text{div}; \Omega);
#     v|_K \in V_h(K) \; \forall K \in \mathcal{T}, v \cdot n = g \cdot n
#     \text{ on } \partial \Omega \right\} \\
#     Q_h &:= \left\{q \in L^2_0(\Omega);
#     q|_K \in Q_h(K) \; \forall K \in \mathcal{T} \right\}.
# \end{aligned}
# $$
#
# The local spaces $V_h(K)$ and $Q_h(K)$ should satisfy
#
# $$
#     \nabla \cdot V_h(K) \subseteq Q_h(K),
# $$
# in order for mass to be conserved exactly. Suitable choices on
# affine simplex cells include
#
# $$
#     V_h(K) := \mathbb{RT}_k(K) \text{ and }
#     Q_h(K) := \mathbb{P}_k(K),
# $$
#
# or
#
# $$
#     V_h(K) := \mathbb{BDM}_k(K) \text{ and }
#     Q_h(K) := \mathbb{P}_{k-1}(K).
# $$
#
# Let two cells $K^+$ and $K^-$ share a facet $F$. The trace of a
# piecewise smooth vector valued function $\phi$ on F taken approaching
# from inside $K^+$ (resp. $K^-$) is denoted $\phi^{+}$ (resp.
# $\phi^-$). We now introduce the average
# $\renewcommand{\avg}[1]{\left\{\!\!\left\{#1\right\}\!\!\right\}}$
#
# $$
#     \avg{\phi} = \frac{1}{2} \left(\phi^+ + \phi^-\right)
#
# $$
#
# and jump $\renewcommand{\jump}[1]{[\![ #1 ]\!]}$
#
# $$
#     \jump{\phi} = \phi^+ \otimes n^+ + \phi^- \otimes n^-,
# $$
#
# operators, where $n$ denotes the outward unit normal to $\partial K$.
# Finally, let the upwind flux of $\phi$ with respect to a vector field
# $\psi$ be defined as
#
# $$
#     \hat{\phi}^\psi :=
#     \begin{cases}
#         \lim_{\epsilon \downarrow 0} \phi(x - \epsilon \psi(x)), \;
#         x \in \partial K \setminus \Gamma^\psi, \\
#         0, \qquad \qquad \qquad \qquad x \in \partial K \cap \Gamma^\psi,
#     \end{cases}
# $$
#
# where $\Gamma^\psi = \left\{x \in \Gamma; \; \psi(x) \cdot n(x) < 0
# \right\}$.
#
# The semi-discrete version problem (in dimensionless form) is: find
# $(u_h, p_h) \in V_h^{u_D} \times Q_h$ such that
#
# $$
# \begin{aligned}
#   \int_\Omega \partial_t u_h \cdot v + a_h(u_h, v_h) + c_h(u_h; u_h, v_h)
#   + b_h(v_h, p_h) &= \int_\Omega f \cdot v_h + L_{a_h}(v_h) +
#   L_{c_h}(v_h) \quad \forall v_h \in V_h^0, \\
#   b_h(u_h, q_h) &= 0 \quad \forall q_h \in Q_h,
# \end{aligned}
# $$
#
# where
# $\renewcommand{\sumK}[0]{\sum_{K \in \mathcal{T}_h}}$
# $\renewcommand{\sumF}[0]{\sum_{F \in \mathcal{F}_h}}$
#
# $$
# \begin{aligned}
#   a_h(u, v) &= Re^{-1} \left(\sumK \int_K \nabla u : \nabla v
#   - \sumF \int_F \avg{\nabla u} : \jump{v}
#   - \sumF \int_F \avg{\nabla v} : \jump{u} \\
#   + \sumF \int_F \frac{\alpha}{h_K} \jump{u} : \jump{v}\right), \\
#   c_h(w; u, v) &= - \sumK \int_K u \cdot \nabla \cdot (v \otimes w)
#   + \sumK \int_{\partial_K} w \cdot n \hat{u}^{w} \cdot v, \\
#   L_{a_h}(v_h) &= Re^{-1} \left(- \int_{\partial \Omega} u_D \otimes n :
#   \nabla_h v_h + \frac{\alpha}{h} u_D \otimes n : v_h \otimes n \right),
#   \\
#   L_{c_h}(v_h) &= - \int_{\partial \Omega} u_D \cdot n \hat{u}_D \cdot
#   v_h, \\
#   b_h(v, q) &= - \int_K \nabla \cdot v q.
# \end{aligned}
# $$
#
#
# ## Implementation

# +
import sys
from contextlib import ExitStack
from functools import partial

from mpi4py import MPI
from petsc4py import PETSc

import numpy as np

import ufl
from dolfinx import default_real_type, fem, has_adios2, io, mesh
from dolfinx.fem.petsc import LinearProblem

# -

# The exact Kovasznay flow supplies the velocity boundary data and
# provides a reference solution for the error calculation.


# +
def u_e_expr(x, reynolds_number):
    """Expression for the exact velocity solution to Kovasznay flow."""
    decay = reynolds_number / 2 - np.sqrt(reynolds_number**2 / 4 + 4 * np.pi**2)
    return np.vstack(
        (
            1 - np.exp(decay * x[0]) * np.cos(2 * np.pi * x[1]),
            decay / (2 * np.pi) * np.exp(decay * x[0]) * np.sin(2 * np.pi * x[1]),
        )
    )


def p_e_expr(x, reynolds_number):
    """Expression for the exact pressure solution to Kovasznay flow."""
    decay = reynolds_number / 2 - np.sqrt(reynolds_number**2 / 4 + 4 * np.pi**2)
    return (1 / 2) * (1 - np.exp(2 * decay * x[0]))


# -

# On exterior facets, set the normal velocity degrees of freedom using
# the exact velocity. The same boundary data is used in the weak terms
# that impose tangential velocity.


def create_velocity_boundary_condition(V, exact_velocity):
    """Interpolate the boundary data and constrain the normal velocity."""
    msh = V.mesh
    u_D = fem.Function(V)
    u_D.interpolate(exact_velocity)

    tdim = msh.topology.dim
    msh.topology.create_connectivity(tdim - 1, tdim)
    boundary_facets = mesh.exterior_facet_indices(msh.topology)
    boundary_dofs = fem.locate_dofs_topological(V, tdim - 1, boundary_facets)
    return u_D, fem.dirichletbc(u_D, boundary_dofs)


# ## Variational forms
#
# The initial condition is the solution of a Stokes problem. Its
# variational form omits convection and the time derivative.


# +
def jump(phi, n):
    """Compute the jump of a vector valued function phi across facets."""
    return ufl.outer(phi("+"), n("+")) + ufl.outer(phi("-"), n("-"))


def stokes_forms(VQ, f, u_D, alpha, reynolds_number):
    """Build the forms for the Stokes problem used as initial condition."""
    msh = u_D.function_space.mesh
    u, p = ufl.TrialFunctions(VQ)
    v, q = ufl.TestFunctions(VQ)
    h = ufl.CellDiameter(msh)
    n = ufl.FacetNormal(msh)

    a = (1.0 / reynolds_number) * (
        ufl.inner(ufl.grad(u), ufl.grad(v)) * ufl.dx
        - ufl.inner(ufl.avg(ufl.grad(u)), jump(v, n)) * ufl.dS
        - ufl.inner(jump(u, n), ufl.avg(ufl.grad(v))) * ufl.dS
        + (alpha / ufl.avg(h)) * ufl.inner(jump(u, n), jump(v, n)) * ufl.dS
        - ufl.inner(ufl.grad(u), ufl.outer(v, n)) * ufl.ds
        - ufl.inner(ufl.outer(u, n), ufl.grad(v)) * ufl.ds
        + (alpha / h) * ufl.inner(ufl.outer(u, n), ufl.outer(v, n)) * ufl.ds
    )
    a -= ufl.inner(p, ufl.div(v)) * ufl.dx
    a -= ufl.inner(ufl.div(u), q) * ufl.dx

    L = ufl.inner(f, v) * ufl.dx + (1 / reynolds_number) * (
        -ufl.inner(ufl.outer(u_D, n), ufl.grad(v)) * ufl.ds
        + (alpha / h) * ufl.inner(ufl.outer(u_D, n), ufl.outer(v, n)) * ufl.ds
    )
    L += ufl.inner(fem.Constant(msh, default_real_type(0.0)), q) * ufl.dx
    return a, L


# -

# Add backward Euler and the upwind convective terms to the Stokes
# forms. The forms refer to `u_n`, the velocity at the previous step.


def navier_stokes_forms(a, L, VQ, u_n, u_D, delta_t):
    """Extend the Stokes forms with time stepping and convection."""
    u, _ = ufl.TrialFunctions(VQ)
    v, _ = ufl.TestFunctions(VQ)
    n = ufl.FacetNormal(u_n.function_space.mesh)
    lmbda = ufl.conditional(ufl.gt(ufl.dot(u_n, n), 0), 1, 0)
    u_uw = lmbda("+") * u("+") + lmbda("-") * u("-")
    a += (
        ufl.inner(u / delta_t, v) * ufl.dx
        - ufl.inner(u, ufl.div(ufl.outer(v, u_n))) * ufl.dx
        + ufl.inner((ufl.dot(u_n, n))("+") * u_uw, v("+")) * ufl.dS
        + ufl.inner((ufl.dot(u_n, n))("-") * u_uw, v("-")) * ufl.dS
        + ufl.inner(ufl.dot(u_n, n) * lmbda * u, v) * ufl.ds
    )

    L += (
        ufl.inner(u_n / delta_t, v) * ufl.dx
        - ufl.inner(ufl.dot(u_n, n) * (1 - lmbda) * u_D, v) * ufl.ds
    )
    return a, L


# ## Solver and time stepping
#
# Both problems use a blocked
# {py:class}`LinearProblem <dolfinx.fem.petsc.LinearProblem>` with MUMPS.
# The pressure is determined up to a constant, so subtract its mean
# after each solve.


# +
def create_linear_problem(a, L, u_h, p_h, bc_u, options_prefix):
    """Create a blocked velocity-pressure problem."""
    solver_options = {
        "ksp_type": "preonly",
        "pc_type": "lu",
        "pc_factor_mat_solver_type": "mumps",
        "mat_mumps_icntl_14": 80,  # Increase MUMPS working memory
        "mat_mumps_icntl_24": 1,  # Handle the pressure nullspace
        "mat_mumps_icntl_25": 0,  # Handle the pressure nullspace
        "ksp_error_if_not_converged": 1,
    }
    a_blocks: list[list[ufl.Form | None]] = ufl.extract_blocks(a)  # type: ignore[assignment]
    L_blocks: list[ufl.Form] = ufl.extract_blocks(L)  # type: ignore[assignment]
    return LinearProblem(
        a_blocks,
        L_blocks,
        u=[u_h, p_h],
        bcs=[bc_u],
        kind="mpi",
        petsc_options_prefix=options_prefix,
        petsc_options=solver_options,
    )


def domain_average(msh, v):
    """Compute the average of a function over the domain."""
    vol = msh.comm.allreduce(
        fem.assemble_scalar(fem.form(fem.Constant(msh, default_real_type(1.0)) * ufl.dx)),
        op=MPI.SUM,
    )
    return (1 / vol) * msh.comm.allreduce(fem.assemble_scalar(fem.form(v * ufl.dx)), op=MPI.SUM)


# -

# The Raviart-Thomas velocity is interpolated into a vector-valued
# discontinuous Lagrange space for visualisation. Set up the transient
# problem once and reuse it by updating the previous velocity in place.


def solve_navier_stokes(msh, k, reynolds_number, t_end, num_time_steps):
    """Solve the initial Stokes problem and advance the flow."""
    V = fem.functionspace(msh, ("Raviart-Thomas", k + 1))
    Q = fem.functionspace(msh, ("Discontinuous Lagrange", k))
    VQ = ufl.MixedFunctionSpace(V, Q)
    W = fem.functionspace(msh, ("Discontinuous Lagrange", k + 1, (msh.geometry.dim,)))

    delta_t = fem.Constant(msh, default_real_type(t_end / num_time_steps))
    alpha = fem.Constant(msh, default_real_type(6.0 * k**2))

    f = fem.Function(W)
    exact_velocity = partial(u_e_expr, reynolds_number=reynolds_number)
    u_D, bc_u = create_velocity_boundary_condition(V, exact_velocity)
    a, L = stokes_forms(VQ, f, u_D, alpha, reynolds_number)

    u_h = fem.Function(V)
    p_h = fem.Function(Q, name="p")
    stokes_problem = create_linear_problem(a, L, u_h, p_h, bc_u, "demo_stokes__stokes_problem_")
    try:
        stokes_problem.solve()
    except PETSc.Error as e:
        if e.ierr == 92:  # type: ignore[attr-defined]
            print("The required PETSc solver/preconditioner is not available. Exiting.")
            print(e)
            sys.exit(0)
        else:
            raise e
    p_h.x.array[:] -= domain_average(msh, p_h)

    t = 0.0
    u_vis = None
    u_file = None
    p_file = None
    with ExitStack() as writers:
        if has_adios2:
            u_vis = fem.Function(W, name="u_init")
            u_vis.interpolate(u_h)
            u_file = writers.enter_context(io.VTXWriter(msh.comm, "u.bp", u_vis))
            p_file = writers.enter_context(io.VTXWriter(msh.comm, "p.bp", p_h))
            u_file.write(t)
            p_file.write(t)
        else:
            print("File output requires ADIOS2.")

        u_n = fem.Function(V, name="u_prev")
        u_n.x.array[:] = u_h.x.array
        a, L = navier_stokes_forms(a, L, VQ, u_n, u_D, delta_t)
        navier_stokes_problem = create_linear_problem(
            a, L, u_h, p_h, bc_u, "demo_stokes__navier_stokes_problem_"
        )
        for _ in range(num_time_steps):
            t += float(delta_t.value)
            navier_stokes_problem.solve()
            p_h.x.array[:] -= domain_average(msh, p_h)

            if u_vis is not None and u_file is not None and p_file is not None:
                u_vis.interpolate(u_h)
                u_file.write(t)
                p_file.write(t)

            u_n.x.array[:] = u_h.x.array

    return u_h, p_h


# ## Verification
#
# Report the velocity and mean-adjusted pressure errors against the
# exact solution. The method conserves mass, so also check that the
# divergence of the computed velocity is within roundoff.


# +
def norm_L2(comm, v):
    """Compute the L2(Ω)-norm of v."""
    return np.sqrt(
        comm.allreduce(fem.assemble_scalar(fem.form(ufl.inner(v, v) * ufl.dx)), op=MPI.SUM)
    )


def report_errors(msh, u_h, p_h, k, reynolds_number):
    """Check mass conservation and report the L2 errors."""
    V_e = fem.functionspace(msh, ("Lagrange", k + 3, (msh.geometry.dim,)))
    Q_e = fem.functionspace(msh, ("Lagrange", k + 2))

    u_e = fem.Function(V_e)
    u_e.interpolate(partial(u_e_expr, reynolds_number=reynolds_number))
    p_e = fem.Function(Q_e)
    p_e.interpolate(partial(p_e_expr, reynolds_number=reynolds_number))

    e_u = norm_L2(msh.comm, u_h - u_e)
    e_div_u = norm_L2(msh.comm, ufl.div(u_h))
    assert np.isclose(e_div_u, 0.0, atol=float(1.0e5 * np.finfo(default_real_type).eps))
    p_e_avg = domain_average(msh, p_e)
    e_p = norm_L2(msh.comm, p_h - (p_e - p_e_avg))

    PETSc.Sys.Print(f"e_u = {e_u:.5e}")
    PETSc.Sys.Print(f"e_div_u = {e_div_u:.5e}")
    PETSc.Sys.Print(f"e_p = {e_p:.5e}")


# -

# ## Run the demo


# +
def main():
    """Run the Kovasznay flow demo in real scalar mode."""
    if np.issubdtype(PETSc.ScalarType, np.complexfloating):
        print("Demo should only be executed with DOLFINx real mode")
        return

    n_el = 16
    num_time_steps = 25
    t_end = 10
    reynolds_number = 25
    k = 1

    msh = mesh.create_unit_square(MPI.COMM_WORLD, n_el, n_el)
    u_h, p_h = solve_navier_stokes(msh, k, reynolds_number, t_end, num_time_steps)
    report_errors(msh, u_h, p_h, k, reynolds_number)


if __name__ == "__main__":
    main()
# -
