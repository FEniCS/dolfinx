# Copyright (C) 2026 DOLFINx contributors
#
# This file is part of DOLFINx (https://www.fenicsproject.org)
#
# SPDX-License-Identifier:    LGPL-3.0-or-later

# # Linear shell on a parametrised cylinder
#
# ```{admonition} Download sources
# :class: download
# * {download}`Python script <./demo_shell.py>`
# * {download}`Jupyter notebook <./demo_shell.ipynb>`
# ```
#
# This demo solves a linear Naghdi shell problem: a cylindrical panel,
# clamped at one axial end, under inward normal pressure. It illustrates
# an analytic surface parametrisation, a mixed displacement/director
# space, and membrane, bending and transverse shear energies. The same
# panel is then solved again with a TDNNS formulation of the bending
# energy, which carries the bending moment as an independent unknown.
# See {doc}`Shell on an embedded Gmsh surface <demo_shell_gmsh>` for
# the formulation on a general curved mesh.
#
# The model includes transverse shear deformation and assumes small
# displacements and rotations. Cubic bubble enrichment and partial
# selective reduced integration (PSRI) alleviate membrane and shear
# locking. This demo uses the practical PSRI variant of
# {cite:t}`hale2018shells`; it does not establish thickness-uniform
# convergence for this geometry.
# Running on multiple MPI ranks requires PETSc with MUMPS or SuperLU_DIST.
#
# ## Geometry and kinematics
#
# We mesh a rectangle in coordinates $(s,z)$, where $s$ is circumferential
# arc length and $z$ is the axial coordinate. The reference midsurface is
#
# $$
# \Phi(s,z)=(R\sin(s/R),z,R\cos(s/R)),\qquad
# -\pi R/4\leq s\leq\pi R/4,\quad 0\leq z\leq L.
# $$
#
# Its tangent vectors $a_1=\partial_s\Phi$ and
# $a_2=\partial_z\Phi$ are orthonormal, so the surface metric is the
# identity and the surface area element is $\mathrm{d}s\,\mathrm{d}z$.
# Choose the outward director $n=(\sin(s/R),0,\cos(s/R))$.
# The unknowns are the Cartesian displacement $u\in\mathbb{R}^3$ and
# two tangential director components $\beta\in\mathbb{R}^2$, giving
# $\eta=\beta_1 a_1+\beta_2 a_2$. Thus $\eta\cdot n=0$.
# These components describe the change of the director, rather than
# rotations about the tangent axes; no drilling rotation is introduced.
#
# With $A=\nabla\Phi$, linearising the three-dimensional kinematics
# $\Phi+u+\zeta(n+\eta)$ gives the strain measures
#
# $$
# \begin{aligned}
# e(u)&=\operatorname{sym}(A^T\nabla u),\\
# k(u,\beta)&=\operatorname{sym}
#     (A^T\nabla\eta+(\nabla u)^T\nabla n),\\
# \gamma(u,\beta)&=A^T\eta+(\nabla u)^T n.
# \end{aligned}
# $$
#
# All gradients are with respect to $(s,z)$. In particular,
# differentiating $\eta$ also differentiates the tangent frame.
# The curvature term involving $\nabla n$ must be retained in $k$.
#
# ## Variational problem
#
# For isotropic plane stress, set $\mu=E/[2(1+\nu)]$ and
# $\lambda_{\mathrm{ps}}=E\nu/(1-\nu^2)$, and define
# $C(e)=2\mu e+\lambda_{\mathrm{ps}}\operatorname{tr}(e)I$.
# The displacement and director change vanish at $z=0$; all other
# edges have natural, traction-free boundary conditions. Find $(u,\beta)$
# such that, for all admissible $(v,\delta)$,
#
# $$
# \int_\omega\left[t C(e(u)):e(v)
# +\frac{t^3}{12}C(k(u,\beta)):k(v,\delta)
# +\kappa_s\mu t\,\gamma(u,\beta)\cdot\gamma(v,\delta)\right]
# \,\mathrm{d}s\,\mathrm{d}z
# =\int_\omega(-p n)\cdot v\,\mathrm{d}s\,\mathrm{d}z,
# $$
#
# where $t$ is thickness, $p$ is pressure per unit midsurface area, and
# $\kappa_s=5/6$ is the shear correction factor. The pressure direction
# is fixed in the reference configuration.

# +
from pathlib import Path

from mpi4py import MPI
from petsc4py import PETSc

import numpy as np

import basix
import ufl
from basix.ufl import blocked_element, element, enriched_element, mixed_element
from dolfinx import default_real_type, fem, has_hdf5, mesh
from dolfinx.fem.petsc import LinearProblem

comm = MPI.COMM_WORLD
R, length = 1.0, 2.0
thickness, young, poisson = 0.1, 1.0e7, 0.3
pressure = 1.0
mu = young / (2 * (1 + poisson))
lambda_ps = young * poisson / (1 - poisson**2)
shear_correction = 5 / 6

msh = mesh.create_rectangle(
    comm,
    ((-np.pi * R / 4, 0.0), (np.pi * R / 4, length)),
    (12, 20),
    cell_type=mesh.CellType.triangle,
)
cell = msh.basix_cell()
p2 = element("Lagrange", cell, 2, dtype=default_real_type)
bubble = element("Bubble", cell, 3, dtype=default_real_type)
U = blocked_element(enriched_element([p2, bubble]), shape=(3,))
B = element("Lagrange", cell, 2, shape=(2,), dtype=default_real_type)
W = fem.functionspace(msh, mixed_element([U, B]))
V, _ = W.sub(0).collapse()
Q, _ = W.sub(1).collapse()

x = ufl.SpatialCoordinate(msh)
angle = x[0] / R
position = ufl.as_vector((R * ufl.sin(angle), x[1], R * ufl.cos(angle)))
tangent = ufl.as_vector((ufl.cos(angle), 0, -ufl.sin(angle)))
axis = ufl.as_vector((0, 1, 0))
normal = ufl.as_vector((ufl.sin(angle), 0, ufl.cos(angle)))
A = ufl.grad(position)
dx = ufl.Measure("dx", domain=msh, metadata={"quadrature_degree": 6})
dx_reduced = ufl.Measure("dx", domain=msh, metadata={"quadrature_degree": 2})
h = ufl.CellDiameter(msh)
alpha = ufl.min_value(1.0, (thickness / h) ** 2)
# -

# ## Partial selective reduced integration
#
# Displacement uses $[P_2+B_3]^3$, with one interior cubic bubble per
# component and triangle; director components use $[P_2]^2$. The bubbles
# vanish on edges and therefore do not change the essential boundary
# conditions. Split the membrane and shear stiffness contributions:
#
# $$
# a_h=a_b+\alpha(a_m+a_s)
# +(1-\alpha)(a_m^{\mathrm{red}}+a_s^{\mathrm{red}}),
# \qquad \alpha|_K=\min\{1,(t/h_K)^2\}.
# $$
#
# Here $h_K$ is the cell diameter in the arc-length parameter domain.
# Bending uses degree-six quadrature throughout; the reduced membrane
# and shear terms use degree-two quadrature. Load integrals also retain
# degree-six quadrature. The fully integrated fraction controls modes
# missed by reduced integration, and clipping $\alpha$ keeps both weights
# nonnegative when $t>h_K$. Degree-two quadrature on these triangles uses
# three points; a one-point rule can introduce spurious modes.
# This follows the FEniCS-Shells implementation {cite}`hale2018shells`.


def strains(u, beta):
    """Return membrane, bending and shear strains in the tangent frame."""
    eta = beta[0] * tangent + beta[1] * axis
    e = ufl.sym(A.T * ufl.grad(u))
    k = ufl.sym(A.T * ufl.grad(eta) + ufl.grad(u).T * ufl.grad(normal))
    gamma = A.T * eta + ufl.grad(u).T * normal
    return e, k, gamma


def stress(e):
    """Apply the isotropic plane-stress constitutive tensor."""
    return 2 * mu * e + lambda_ps * ufl.tr(e) * ufl.Identity(2)


def stiffness(u, beta, v, delta, *, psri=True):
    """Return the shell stiffness form with optional PSRI."""
    e, k, gamma = strains(u, beta)
    ev, kv, gammav = strains(v, delta)
    membrane_shear = thickness * ufl.inner(
        stress(e), ev
    ) + shear_correction * mu * thickness * ufl.inner(gamma, gammav)
    bending = thickness**3 / 12 * ufl.inner(stress(k), kv)
    if psri:
        return (bending + alpha * membrane_shear) * dx + (1 - alpha) * membrane_shear * dx_reduced
    else:
        return (bending + membrane_shear) * dx


def integral(expression):
    """Assemble a scalar integral over all MPI ranks."""
    value = fem.assemble_scalar(fem.form(expression))
    return comm.allreduce(value, op=MPI.SUM)


# ## Verification
#
# First check that a rigid rotation has zero strain. For a constant
# rotation vector $w$, take $u=w\times\Phi$ and $\eta=w\times n$.
# This checks the changing tangent frame and the curvature term in $k$.

# +
omega = ufl.as_vector((0.2, -0.3, 0.4))
u_rigid = ufl.cross(omega, position)
eta_rigid = ufl.cross(omega, normal)
beta_rigid = ufl.as_vector((ufl.dot(eta_rigid, tangent), ufl.dot(eta_rigid, axis)))
rigid_strains = strains(u_rigid, beta_rigid)
rigid_norm = integral(sum(ufl.inner(e, e) for e in rigid_strains) * dx).real
assert rigid_norm < 100 * np.finfo(default_real_type).eps ** 2
# -

# Next solve a manufactured problem with exact displacement
# $u_{\mathrm{ex}}=(0,c z^2,0)$ and $\beta_{\mathrm{ex}}=0$.
# Its only nonzero strain is $e_{22}=2cz$. Prescribe this displacement
# and zero director change on every edge. Integration by parts gives
# the required surface force
#
# $$
# f_{\mathrm{ex}}=2ct\left[
# \frac{\lambda_{\mathrm{ps}}z}{R}n
# -(\lambda_{\mathrm{ps}}+2\mu)a_2\right].
# $$
#
# The normal force balances the circumferential membrane stress. Since
# the exact fields lie in the quadratic finite element space, the error
# should be close to solver and quadrature accuracy.
# This check uses full integration to verify the continuous shell model.
# Reduced integration is not exact for the curved-frame terms, even when
# the displacement is polynomial in the parameter coordinates.

# +
u, beta = ufl.TrialFunctions(W)
v, delta = ufl.TestFunctions(W)
a = stiffness(u, beta, v, delta)
zero_beta = fem.Function(Q, dtype=PETSc.ScalarType)
exact = fem.Function(V, dtype=PETSc.ScalarType)
c = 1.0e-3
exact.interpolate(lambda x: np.vstack((np.zeros_like(x[1]), c * x[1] ** 2, np.zeros_like(x[1]))))
msh.topology.create_connectivity(1, 2)
boundary = mesh.exterior_facet_indices(msh.topology)
bc_exact = fem.dirichletbc(exact, fem.locate_dofs_topological((W.sub(0), V), 1, boundary), W.sub(0))
bc_beta = fem.dirichletbc(
    zero_beta, fem.locate_dofs_topological((W.sub(1), Q), 1, boundary), W.sub(1)
)
f_exact = 2 * c * thickness * (lambda_ps * x[1] / R * normal - (lambda_ps + 2 * mu) * axis)
options = {"ksp_type": "preonly", "pc_type": "lu", "ksp_error_if_not_converged": True}
if comm.size > 1:
    if PETSc.Sys().hasExternalPackage("mumps") and PETSc.IntType == np.int32:
        options["pc_factor_mat_solver_type"] = "mumps"
    elif PETSc.Sys().hasExternalPackage("superlu_dist"):
        options["pc_factor_mat_solver_type"] = "superlu_dist"
    else:
        raise RuntimeError("Parallel shell demo requires MUMPS or SuperLU_DIST.")
verification = LinearProblem(
    stiffness(u, beta, v, delta, psri=False),
    ufl.inner(f_exact, v) * dx,
    bcs=[bc_exact, bc_beta],
    petsc_options_prefix="demo_shell_verification_",
    petsc_options=options,
)
verified = verification.solve()
assert isinstance(verified, fem.Function)
u_verified, beta_verified = ufl.split(verified)
error = integral(ufl.inner(u_verified - exact, u_verified - exact) * dx).real
scale = integral(ufl.inner(exact, exact) * dx).real
rotation_error = integral(ufl.inner(beta_verified, beta_verified) * dx).real
tolerance = np.sqrt(np.finfo(default_real_type).eps)
assert np.sqrt(error / scale) < tolerance
assert np.sqrt(rotation_error / scale) < tolerance
if comm.rank == 0:
    print(f"Manufactured displacement relative L2 error: {np.sqrt(error / scale):.3e}")
# -

# ## Pressure-loaded panel
#
# Clamp the end $z=0$ and solve with the normal pressure load.
# The work balance below uses the PSRI energy of the discrete problem.
# It is an identity, so its residual measures the round-off of the
# direct solve amplified by the conditioning of a thin shell. That
# residual scales with the machine epsilon rather than its square root,
# so use a tolerance proportional to machine epsilon.

# +
clamped = mesh.locate_entities_boundary(msh, 1, lambda x: np.isclose(x[1], 0.0))
zero_u = fem.Function(V, dtype=PETSc.ScalarType)
bcs = [
    fem.dirichletbc(zero_u, fem.locate_dofs_topological((W.sub(0), V), 1, clamped), W.sub(0)),
    fem.dirichletbc(zero_beta, fem.locate_dofs_topological((W.sub(1), Q), 1, clamped), W.sub(1)),
]
work_tolerance = 1e6 * np.finfo(default_real_type).eps
double_precision = np.finfo(default_real_type).eps < 1e-10
load = ufl.inner(-pressure * normal, v) * dx
problem = LinearProblem(a, load, bcs=bcs, petsc_options_prefix="demo_shell_", petsc_options=options)
solution = problem.solve()
assert isinstance(solution, fem.Function)
uh, betah = ufl.split(solution)
energy_twice = integral(stiffness(uh, betah, uh, betah)).real
work = integral(ufl.inner(-pressure * normal, uh) * dx).real
assert np.isfinite(energy_twice) and energy_twice > 0
assert abs(energy_twice - work) / energy_twice < work_tolerance
if comm.rank == 0:
    print(f"Elastic energy: {energy_twice / 2:.6e}")
    print(f"Relative work balance error: {abs(energy_twice - work) / energy_twice:.3e}")
# -

# ## A TDNNS formulation of the bending energy
#
# The formulation above puts the bending energy in terms of the
# curvature $k(u,\beta)$, so the director change must lie in $H^1$. The
# tangential-displacement normal-normal-stress (TDNNS) method instead
# carries the bending moment $\sigma$ as an independent unknown and
# weakens both continuity requirements: $\sigma$ need only have a
# continuous normal-normal component $\sigma_{nn}$, and $\beta$ only a
# continuous tangential component $\beta_t$. See
# {cite:t}`pechstein2017tdnns`.
#
# Because the tangent frame here is orthonormal and parallel along the
# surface, $a_i\cdot\partial_j a_k=0$, so $A^T\nabla\eta=\nabla\beta$
# and the curvature splits as
#
# $$
# k(u,\beta)=\operatorname{sym}(\nabla\beta)
#   +\operatorname{sym}\!\left((\nabla u)^T\nabla n\right).
# $$
#
# Only the first term differentiates $\beta$. Replacing the bending
# energy by its Hellinger--Reissner complementary form, with
# $C_b=(t^3/12)C$, gives
#
# $$
# -\frac{1}{2}\int_\omega C_b^{-1}\sigma:\sigma
# +\int_\omega\sigma:k(u,\beta),
# $$
#
# and the term that differentiates $\beta$ is given its distributional
# meaning element by element,
#
# $$
# \langle\sigma,\nabla\beta\rangle_h=\sum_T\left[
# \int_T\sigma:\nabla\beta\,\mathrm{d}x
# -\int_{\partial T}\sigma_{nn}\,\beta_n\,\mathrm{d}s\right].
# $$
#
# This is well defined for the chosen spaces: $\sigma_{nn}$ is
# single-valued on a facet, so the element-boundary term pairs it with
# the jump of $\beta_n$, which is the component $\beta$ is free to jump
# in. Writing the volume term as $\int\operatorname{div}\sigma\cdot\beta$
# instead gives a *different* operator, differing by a
# $\sigma_{nt}\beta_t$ jump, whose discrete solution collapses to zero
# under refinement.
#
# Discretise $\sigma$ with Hellan--Herrmann--Johnson elements and
# $\beta$ with second-kind Nédélec elements. The result is a symmetric
# saddle-point system, so it needs a direct solver.
#
# The clamped edge fixes $u$ and $\beta_t$; $\sigma$ is left free there,
# and the boundary term $-\int\sigma_{nn}\beta_n$ weakly enforces
# $\beta_n=0$. On the free edges the natural condition $\sigma_{nn}=0$
# is imposed on the moment degrees of freedom instead.
#
# TDNNS removes shear locking by construction, but this panel is
# membrane-dominated and the membrane term locks on its own. The bubble
# enrichment and PSRI of the previous section are therefore kept for the
# membrane and shear energies. With them the two discretisations agree
# closely at this thickness; as the panel is made thinner, TDNNS is the
# more accurate of the two on coarse meshes.

# +
moment_element = element("HHJ", cell, 2, dtype=default_real_type)
rotation_element = element("N2E", cell, 2, dtype=default_real_type)
W_tdnns = fem.functionspace(msh, mixed_element([moment_element, rotation_element, U]))
S_tdnns, _ = W_tdnns.sub(0).collapse()
Q_tdnns, _ = W_tdnns.sub(1).collapse()
V_tdnns, _ = W_tdnns.sub(2).collapse()


n_facet = ufl.FacetNormal(msh)


def compliance(moment):
    """Apply the inverse of the bending constitutive tensor."""
    trace_factor = lambda_ps / (2 * mu + 2 * lambda_ps)
    deviator = moment - trace_factor * ufl.tr(moment) * ufl.Identity(2)
    return 12 / thickness**3 * deviator / (2 * mu)


def displacement_curvature(u):
    """Return the part of the curvature that depends on displacement."""
    return ufl.sym(ufl.grad(u).T * ufl.grad(normal))


def moment_pairing(moment, beta, *, moment_is_test):
    """Return the distributional pairing of a moment with grad(beta).

    ``ufl.inner`` conjugates its second argument, which in a
    sesquilinear form must be the test function, so the two arguments
    are ordered according to which one carries it.
    """
    facet_normal = n_facet("+")
    moment_nn = ufl.dot(ufl.dot(ufl.avg(moment), facet_normal), facet_normal)
    jump_beta_n = ufl.dot(beta("+"), facet_normal) + ufl.dot(beta("-"), n_facet("-"))
    boundary_nn = ufl.dot(ufl.dot(moment, n_facet), n_facet)
    boundary_beta_n = ufl.dot(beta, n_facet)
    if moment_is_test:
        volume, facet = ufl.inner(ufl.grad(beta), moment), ufl.inner(jump_beta_n, moment_nn)
        boundary = ufl.inner(boundary_beta_n, boundary_nn)
    else:
        volume, facet = ufl.inner(moment, ufl.grad(beta)), ufl.inner(moment_nn, jump_beta_n)
        boundary = ufl.inner(boundary_nn, boundary_beta_n)
    return volume * dx - facet * ufl.dS - boundary * ufl.ds


sigma_t, beta_t, u_t = ufl.TrialFunctions(W_tdnns)
tau_t, delta_t, v_t = ufl.TestFunctions(W_tdnns)
membrane_t = ufl.sym(A.T * ufl.grad(u_t))
membrane_v = ufl.sym(A.T * ufl.grad(v_t))
shear_t = A.T * (beta_t[0] * tangent + beta_t[1] * axis) + ufl.grad(u_t).T * normal
shear_v = A.T * (delta_t[0] * tangent + delta_t[1] * axis) + ufl.grad(v_t).T * normal
membrane_shear = thickness * ufl.inner(
    stress(membrane_t), membrane_v
) + shear_correction * mu * thickness * ufl.inner(shear_t, shear_v)
a_tdnns = (
    -ufl.inner(compliance(sigma_t), tau_t) * dx
    + moment_pairing(tau_t, beta_t, moment_is_test=True)
    + ufl.inner(displacement_curvature(u_t), tau_t) * dx
    + moment_pairing(sigma_t, delta_t, moment_is_test=False)
    + ufl.inner(sigma_t, displacement_curvature(v_t)) * dx
    + alpha * membrane_shear * dx
    + (1 - alpha) * membrane_shear * dx_reduced
)
# -

# The moment degrees of freedom attached to a boundary facet are exactly
# its normal-normal moments, so constraining them on the free edges
# imposes $\sigma_{nn}=0$ there.

# +
free_edges = np.setdiff1d(mesh.exterior_facet_indices(msh.topology), clamped)
bcs_tdnns = [
    fem.dirichletbc(
        fem.Function(S_tdnns, dtype=PETSc.ScalarType),
        fem.locate_dofs_topological((W_tdnns.sub(0), S_tdnns), 1, free_edges),
        W_tdnns.sub(0),
    ),
    fem.dirichletbc(
        fem.Function(Q_tdnns, dtype=PETSc.ScalarType),
        fem.locate_dofs_topological((W_tdnns.sub(1), Q_tdnns), 1, clamped),
        W_tdnns.sub(1),
    ),
    fem.dirichletbc(
        fem.Function(V_tdnns, dtype=PETSc.ScalarType),
        fem.locate_dofs_topological((W_tdnns.sub(2), V_tdnns), 1, clamped),
        W_tdnns.sub(2),
    ),
]
problem_tdnns = LinearProblem(
    a_tdnns,
    ufl.inner(-pressure * normal, v_t) * dx,
    bcs=bcs_tdnns,
    petsc_options_prefix="demo_shell_tdnns_",
    petsc_options=options,
)
solution_tdnns = problem_tdnns.solve()
assert isinstance(solution_tdnns, fem.Function)
u_mixed = ufl.split(solution_tdnns)[2]
# -

# Both discretisations approximate the same shell model, so the work
# done by the pressure must agree to discretisation error. On this mesh
# they differ by about $5\times10^{-5}$. In single precision the
# round-off of the direct solve of this indefinite system is two orders
# of magnitude larger than that difference, and it depends on the
# partition, so the bound there is loosened to one that only catches
# gross failure.

# +
tdnns_tolerance = 1e-2 if double_precision else 1e-1
work_tdnns = integral(ufl.inner(-pressure * normal, u_mixed) * dx).real
work_naghdi = integral(ufl.inner(-pressure * normal, uh) * dx).real
assert abs(work_tdnns - work_naghdi) / abs(work_naghdi) < tdnns_tolerance
if comm.rank == 0:
    print(f"TDNNS external work: {work_tdnns:.6e}")
    print(
        f"Relative difference from the displacement formulation: "
        f"{abs(work_tdnns - work_naghdi) / abs(work_naghdi):.3e}"
    )
# -

# ## Output
#
# Write a cubic visualization mesh on the physical cylinder, with the
# displacement as point data. Equispaced cubic nodes preserve the bubble
# contribution and match VTK's Lagrange node convention. Each cell has
# its own nodes, so the interpolated displacement is preserved cellwise.
# VTKHDF output requires HDF5 support. The writer names its point-data
# array `u`.
#
# Open `out_shell/shell.vtkhdf` in ParaView, click **Apply**, and use
# **Surface** representation and **Reset Camera**. Apply **Warp By Vector**
# to `u`, increasing the scale factor to make the displacement visible.


# +
def keep_cells_on_rank(
    comm: MPI.Comm, nparts: int, centroids: np.ndarray, weights: np.ndarray | None
) -> np.ndarray:
    """Keep visualization cells on their source rank."""
    return np.full(centroids.shape[0], comm.rank, dtype=np.int32)


def write_shell_vtkhdf(filename: Path, displacement: fem.Function, coordinates: np.ndarray) -> None:
    """Write cubic geometry and displacement with matching nodes."""
    from dolfinx.io import vtkhdf

    V_output = displacement.function_space
    source = V_output.mesh
    index_map = V_output.dofmap.index_map
    num_points = index_map.size_local
    start = index_map.local_range[0]
    num_cells = source.topology.index_map(source.topology.dim).size_local
    cells = V_output.dofmap.list[:num_cells].astype(np.int64) + start
    output_domain = ufl.Mesh(
        element(
            "Lagrange",
            source.basix_cell(),
            3,
            lagrange_variant=basix.LagrangeVariant.equispaced,
            shape=(3,),
            dtype=default_real_type,
        )
    )
    output_mesh = mesh.create_mesh(
        source.comm,
        cells,
        output_domain,
        coordinates[:num_points],
        partitioner=mesh.create_geometric_cell_partitioner(keep_cells_on_rank),
    )
    # Mesh construction can reorder nodes. Recover the input ordering.
    num_output_points = output_mesh.geometry.index_map().size_local
    input_nodes = output_mesh.geometry.input_global_indices[:num_output_points] - start
    assert np.all((input_nodes >= 0) & (input_nodes < num_points))
    values = displacement.x.array.reshape(-1, 3)[input_nodes].real.copy()
    vtkhdf.write_mesh(filename, output_mesh)
    vtkhdf.write_point_data(filename, output_mesh, values.ravel(), 0.0)


output_element = element(
    "DG",
    msh.basix_cell(),
    3,
    lagrange_variant=basix.LagrangeVariant.equispaced,
    shape=(3,),
    dtype=default_real_type,
)
out_folder = Path("out_shell")
if has_hdf5:
    V_out = fem.functionspace(msh, output_element)
    displacement = fem.Function(V_out, dtype=PETSc.ScalarType)
    displacement.interpolate(solution.sub(0))
    reference_position = fem.Function(V_out, dtype=default_real_type)
    reference_position.interpolate(
        fem.Expression(position, V_out.element.interpolation_points, dtype=default_real_type)
    )
    out_folder.mkdir(exist_ok=True)
    write_shell_vtkhdf(
        out_folder / "shell.vtkhdf", displacement, reference_position.x.array.reshape(-1, 3)
    )
# -

# Release the PETSc factorisations in the same order on all ranks.

# +
del problem, problem_tdnns, verification
# -

# ## PyVista visualization
#
# With HDF5 support and PyVista installed, read the VTKHDF file on
# rank zero and show displacement magnitude on the deformed surface.
# The grey mesh shows the reference geometry. Amplify the displacement
# by at most 1000, capped at 15% of the panel length.
# Set `PYVISTA_OFF_SCREEN=true` to plot without opening a window.
# The screenshot is saved to `out_shell/shell.png`.

# +
if has_hdf5 and comm.rank == 0:
    try:
        import pyvista
    except ModuleNotFoundError:
        print("Install 'pyvista' to plot the shell: 'python3 -m pip install pyvista'")
    else:
        grid = pyvista.read(out_folder / "shell.vtkhdf")
        grid.point_data["displacement_magnitude"] = np.linalg.norm(grid.point_data["u"], axis=1)
        warp_factor = min(1000.0, 0.15 * length / grid.point_data["displacement_magnitude"].max())
        warped = grid.warp_by_vector("u", factor=warp_factor)
        plotter = pyvista.Plotter(window_size=(1000, 800))
        plotter.add_text(f"Cylinder: displacement x {warp_factor:.0f}", font_size=10)
        plotter.add_mesh(grid, style="wireframe", color="grey", opacity=0.1)
        plotter.add_mesh(
            warped,
            scalars="displacement_magnitude",
            show_edges=True,
            edge_color="grey",
            edge_opacity=0.2,
            scalar_bar_args={
                "title": "Displacement magnitude",
                "fmt": "%.2e",
                "n_labels": 4,
                "position_x": 0.2,
                "position_y": 0.04,
                "width": 0.6,
            },
        )
        plotter.camera_position = [
            (2 * R, 2.6 * R, 4.7 * R),
            (0, 0.45 * length, 0.45 * R),
            (0, 1, 0),
        ]
        plotter.reset_camera()
        plotter.camera.zoom(0.85)
        plotter.show(screenshot=out_folder / "shell.png")
# -

# ## References
# ```{bibliography}
# :filter: docname in docnames
# ```
