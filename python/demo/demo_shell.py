# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: light
#       format_version: '1.5'
#       jupytext_version: 1.14.1
# ---

# Copyright (C) 2026 Garth N. Wells
#
# This file is part of DOLFINx (https://www.fenicsproject.org)
#
# SPDX-License-Identifier:    LGPL-3.0-or-later

# # Pinched cylinder
#
# ```{admonition} Download sources
# :class: download
# * {download}`Python script <./demo_shell.py>`
# * {download}`Jupyter notebook <./demo_shell.ipynb>`
# ```
#
# Solve the full pinched cylinder with the linear Naghdi and
# tangential-displacement normal-normal-stress (TDNNS) formulations.
# Use the geometry, material and opposing radial midpoint loads of
# {cite:t}`belytschko1985stress` with the rim conditions specified below.
# This demo illustrates how to build a mesh with periodic connectivity,
# assemble point loads using vertex integrals, and use bubble enrichment
# with different quadrature rules in the same form.
# See {doc}`Shells on embedded Gmsh surfaces <demo_shell_gmsh>` for
# the formulation on a general curved mesh.
#
# The model includes transverse shear deformation and assumes small
# displacements and rotations. Cubic bubble enrichment and partial
# selective reduced integration (PSRI) alleviate membrane and shear
# locking. This demo uses the practical PSRI variant of
# {cite:t}`hale2018shells`; it does not establish thickness-uniform
# convergence for this geometry. Running on multiple MPI ranks requires
# PETSc with MUMPS or SuperLU_DIST.
#
# ## Geometry and kinematics
#
# Use arc length $s$ around the circumference and axial coordinate $z$.
# The reference midsurface is
#
# $$
# \Phi(s,z)=(R\sin(s/R),z,R\cos(s/R)),\qquad
# s\in\mathbb{R}/(2\pi R\mathbb{Z}),\quad 0\leq z\leq L.
# $$
#
# Its tangent vectors $a_1=\partial_s\Phi$ and
# $a_2=\partial_z\Phi$ are orthonormal, so the surface metric is the
# identity and the surface area element is $\mathrm{d}s~\mathrm{d}z$.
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
# At both rims fix the transverse components $u_1$ and $u_3$. The axial
# component $u_2$ and the director change are free along the rims. Pin
# $u_2$ at one rim vertex to remove rigid axial translation. The published
# diaphragm conditions also fix rotation about the cylinder axis, which
# corresponds to $\beta_1=0$. Here that rotation is free.
#
# Let $\omega$ be the parameter domain. The two load vertices are
# $q_+=(0,L/2)$ and $q_-=(\pi R,L/2)$. For a finite-element test
# displacement $v$, the two inward forces, each of magnitude $P$, give
# $\ell(v)=P(v_3(q_-)-v_3(q_+))$. The vertex integrals evaluate these
# point values directly.
#
# Find $(u,\beta)$ in the discrete trial space such that for all
# admissible finite-element tests $(v,\delta)$,
#
# $$
# \int_\omega\left[t C(e(u)):e(v)
# +\frac{t^3}{12}C(k(u,\beta)):k(v,\delta)
# +\kappa_s\mu t\,\gamma(u,\beta)\cdot\gamma(v,\delta)\right]
# ~\mathrm{d}s~\mathrm{d}z
# =\ell(v),
# $$
#
# where $t$ is thickness and $\kappa_s=5/6$ is the shear correction factor.
#
# ## Mesh and loads
#
# Connect the last circumferential strip to the first column of vertices.
# The topology is closed around the circumference, but the arc-length
# coordinates need two values on the seam. Interpolate the coordinates
# into a discontinuous element and unwrap the seam cells by adding one
# circumference to their first-column coordinates. The fields still
# share degrees of freedom across the seam. Grade the mesh towards
# the two load meridians and midspan to resolve the local indentation.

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
R, length = 300.0, 600.0
thickness, young, poisson = 3.0, 3.0e6, 0.3
force = 1.0
mu = young / (2 * (1 + poisson))
lambda_ps = young * poisson / (1 - poisson**2)
shear_correction = 5 / 6

circumference = 2 * np.pi * R
n_theta, n_axial = 48, 18
if comm.rank == 0:
    grading = 0.8
    theta = 2 * np.pi * (np.arange(n_theta) / n_theta - 0.25)
    s_grid = R * (theta - grading * np.sin(2 * theta) / 2)
    z_fraction = np.linspace(0.0, 1.0, n_axial + 1)
    z_grid = length * (z_fraction + grading * np.sin(2 * np.pi * z_fraction) / (2 * np.pi))
    s_nodes, z_nodes = np.meshgrid(s_grid, z_grid, indexing="ij")
    coordinates = np.column_stack((s_nodes.ravel(), z_nodes.ravel()))
    vertices = np.arange(coordinates.shape[0], dtype=np.int64).reshape(n_theta, n_axial + 1)
    next_vertices = np.roll(vertices, -1, axis=0)
    a, b = vertices[:, :-1].ravel(), next_vertices[:, :-1].ravel()
    c, d = vertices[:, 1:].ravel(), next_vertices[:, 1:].ravel()
    cells = np.column_stack((a, b, c, b, d, c)).reshape(-1, 3)
else:
    cells = np.empty((0, 3), dtype=np.int64)
    coordinates = np.empty((0, 2), dtype=default_real_type)

coordinate_element = element("Lagrange", "triangle", 1, shape=(2,), dtype=default_real_type)
wrapped = mesh.create_mesh(
    comm, cells, coordinate_element, coordinates, ghost_mode=mesh.GhostMode.shared_facet
)
cmap = fem.coordinate_element(
    mesh.CellType.triangle, 1, dtype=default_real_type, discontinuous=True
)
msh = fem.interpolate_geometry(wrapped, cmap)
cell_nodes = msh.geometry.dofmaps[0]
s_cell = msh.geometry.x[cell_nodes, 0]
seam = np.ptp(s_cell, axis=1) > circumference / 2
s_cell[seam] = np.where(s_cell[seam] < 0, s_cell[seam] + circumference, s_cell[seam])
msh.geometry.x[cell_nodes, 0] = s_cell

# The two meshes share their topology. Use the continuous geometry to
# locate the vertices, then attach their tags to the computational mesh.
msh.topology.create_connectivity(1, 2)
msh.topology.create_connectivity(0, 2)

ends = mesh.exterior_facet_indices(msh.topology)
axial_pin = mesh.locate_entities(wrapped, 0, lambda x: np.isclose(x[0], 0) & np.isclose(x[1], 0))
positive_z = mesh.locate_entities(
    wrapped, 0, lambda x: np.isclose(x[0], 0) & np.isclose(x[1], length / 2)
)
negative_z = mesh.locate_entities(
    wrapped, 0, lambda x: np.isclose(x[0], circumference / 2) & np.isclose(x[1], length / 2)
)
vertex_map = msh.topology.index_map(0)
assert vertex_map is not None
load_vertices = np.concatenate((positive_z, negative_z))
load_markers = np.repeat(np.array([1, 2], dtype=np.int32), [positive_z.size, negative_z.size])
owned = np.argsort(load_vertices)
owned = owned[load_vertices[owned] < vertex_map.size_local]
assert comm.allreduce(owned.size, op=MPI.SUM) == 2
load_tags = mesh.meshtags(msh, 0, load_vertices[owned], load_markers[owned])
dP = ufl.Measure("dP", domain=msh, subdomain_data=load_tags)


def pinch_load(v):
    """Return the work of the two inward point forces on v."""
    return -force * ufl.conj(v[2]) * dP(1) + force * ufl.conj(v[2]) * dP(2)


def diaphragm_conditions(displacement: fem.FunctionSpace) -> list[fem.DirichletBC]:
    """Fix transverse motion at the ends and one axial displacement."""
    bcs = []
    for component, dim, entities in ((0, 1, ends), (2, 1, ends), (1, 0, axial_pin)):
        subspace = displacement.sub(component)
        space, _ = subspace.collapse()
        dofs = fem.locate_dofs_topological((subspace, space), dim, entities)
        bcs.append(fem.dirichletbc(fem.Function(space, dtype=PETSc.ScalarType), dofs, subspace))
    return bcs


cell = msh.basix_cell()
p2 = element("Lagrange", cell, 2, dtype=default_real_type)
bubble = element("Bubble", cell, 3, dtype=default_real_type)
U = blocked_element(enriched_element([p2, bubble]), shape=(3,))
B = element("Lagrange", cell, 2, shape=(2,), dtype=default_real_type)
W = fem.functionspace(msh, mixed_element([U, B]))

x = ufl.SpatialCoordinate(msh)
angle = x[0] / R
position = ufl.as_vector((R * ufl.sin(angle), x[1], R * ufl.cos(angle)))
tangent = ufl.as_vector((ufl.cos(angle), 0, -ufl.sin(angle)))
axis = ufl.as_vector((0, 1, 0))
normal = ufl.as_vector((ufl.sin(angle), 0, ufl.cos(angle)))
A = ufl.grad(position)
dx = ufl.Measure("dx", domain=msh, metadata={"quadrature_degree": 6})
dx_reduced = ufl.Measure("dx", domain=msh, metadata={"quadrature_degree": 2})
# Each parameter cell is a right triangle. Compute its diameter from
# the unwrapped coordinates and store it in a cellwise constant field.
V_h = fem.functionspace(msh, ("DG", 0))
h = fem.Function(V_h, dtype=PETSc.ScalarType)
z_cell = msh.geometry.x[cell_nodes, 1]
h.x.array[V_h.dofmap.list[:, 0]] = np.hypot(np.ptp(s_cell, axis=1), np.ptp(z_cell, axis=1))
alpha = ufl.min_value(1.0, (thickness / ufl.real(h)) ** 2)
# -

# ## Partial selective reduced integration
#
# Displacement uses $[P_2+B_3]^3$, with one interior cubic bubble per
# component and triangle; director components use $[P_2]^2$. The bubbles
# vanish on edges and therefore do not change the essential boundary
# conditions. Split the membrane and shear stiffness contributions:
#
# $$
# \begin{aligned}
# a_h&=a_b+\alpha(a_m+a_s)
# +(1-\alpha)(a_m^{\mathrm{red}}+a_s^{\mathrm{red}}),\\
# \alpha|_K&=\min\{1,(t/h_K)^2\}.
# \end{aligned}
# $$
#
# Here $h_K$ is the cell diameter in the arc-length parameter domain.
# Bending uses degree-six quadrature throughout; the reduced membrane
# and shear terms use degree-two quadrature. The fully integrated
# fraction controls modes missed by reduced integration, and clipping
# $\alpha$ keeps both weights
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
area = integral(1 * dx).real
assert np.isclose(area, circumference * length)
assert rigid_norm / area < 100 * np.finfo(default_real_type).eps ** 2
# -

# ## Displacement formulation
#
# Assemble the point forces with vertex integrals on the tagged load
# vertices. In the full-integration comparison, use degree-six
# quadrature for every stiffness term on the same mesh. Reuse the
# loads and rim constraints for TDNNS.

# +
u, beta = ufl.TrialFunctions(W)
v, delta = ufl.TestFunctions(W)
options = {"ksp_type": "preonly", "pc_type": "lu", "ksp_error_if_not_converged": True}
if PETSc.Sys().hasExternalPackage("mumps") and PETSc.IntType == np.int32:
    options["pc_factor_mat_solver_type"] = "mumps"
elif comm.size > 1:
    if PETSc.Sys().hasExternalPackage("superlu_dist"):
        options["pc_factor_mat_solver_type"] = "superlu_dist"
    else:
        raise RuntimeError("Parallel shell demo requires MUMPS or SuperLU_DIST.")

bcs = diaphragm_conditions(W.sub(0))
load = pinch_load(v)
problem = LinearProblem(
    stiffness(u, beta, v, delta),
    load,
    bcs=bcs,
    petsc_options_prefix="demo_shell_",
    petsc_options=options,
)
solution = problem.solve()
assert isinstance(solution, fem.Function)
uh, _ = ufl.split(solution)
problem_full = LinearProblem(
    stiffness(u, beta, v, delta, psri=False),
    load,
    bcs=bcs,
    petsc_options_prefix="demo_shell_full_",
    petsc_options=options,
)
solution_full = problem_full.solve()
assert isinstance(solution_full, fem.Function)
uh_full, _ = ufl.split(solution_full)
del problem, problem_full
# -

# ## TDNNS formulation
#
# The bending energy above contains $\nabla\beta$, so $\beta$ must lie in
# $H^1$. The TDNNS method {cite}`pechstein2017tdnns` introduces the
# bending moment $\sigma$ as an unknown with continuous normal-normal
# component. In exchange, only the tangential component of $\beta$ needs
# to be continuous.
#
# The tangent frame is orthonormal and parallel along the surface,
# $a_i\cdot\partial_j a_k=0$, so $A^T\nabla\eta=\nabla\beta$ and
#
# $$
# \begin{aligned}
# k(u,\beta)&=\operatorname{sym}(\nabla\beta)+k_u(u),\\
# k_u(u)&=\operatorname{sym}\!\left((\nabla u)^T\nabla n\right).
# \end{aligned}
# $$
#
# Only the first term differentiates $\beta$. Let $m$ be the outward unit
# normal to the boundary of a triangle $K$ in the parameter domain, and
# write $\sigma_{mm}=\sigma m\cdot m$ and $\beta_m=\beta\cdot m$. Since
# $\beta_m$ can jump between triangles, $\nabla\beta$ is paired with a
# moment in the distributional sense,
#
# $$
# \langle\sigma,\nabla\beta\rangle_h=\sum_K\left[
# \int_K\sigma:\nabla\beta\,\mathrm{d}A
# -\int_{\partial K}\sigma_{mm}\,\beta_m\,\mathrm{d}\ell\right],
# $$
#
# where $\mathrm{d}A=\mathrm{d}s\,\mathrm{d}z$ and $\mathrm{d}\ell$ is
# length along the facets. With $C_b=(t^3/12)C$ and $a_{ms}$ denoting the
# membrane and shear terms of the PSRI form $a_h$, find
# $(\sigma,\beta,u)$ such that, for all admissible $(\tau,\delta,v)$,
#
# $$
# \begin{aligned}
# -\int_\omega C_b^{-1}\sigma:\tau\,\mathrm{d}A
#   +\langle\tau,\nabla\beta\rangle_h
#   +\int_\omega\tau:k_u(u)\,\mathrm{d}A&=0,\\
# \langle\sigma,\nabla\delta\rangle_h
#   +\int_\omega\sigma:k_u(v)\,\mathrm{d}A
#   +a_{ms}(u,\beta;v,\delta)&=\ell(v).
# \end{aligned}
# $$
#
# The first equation enforces the moment-curvature law weakly through
# the discrete curvature pairing, including its facet terms. The second
# equation enforces equilibrium. The system is indefinite, so we use
# a direct solver.
#
# Discretise $\sigma$ with Hellan--Herrmann--Johnson (HHJ) elements and
# $\beta$ with second-kind Nédélec elements. The director is free at the
# ends, so the normal-normal moment $\sigma_{mm}$ vanishes there and is
# imposed as an essential condition in the HHJ space.
#
# The mixed bending term does not prevent membrane locking, so the bubble
# enrichment and PSRI are retained for the membrane and shear energies.

# +
moment_element = element("HHJ", cell, 2, dtype=default_real_type)
rotation_element = element("N2E", cell, 2, dtype=default_real_type)
W_tdnns = fem.functionspace(msh, mixed_element([moment_element, rotation_element, U]))
S_tdnns, _ = W_tdnns.sub(0).collapse()

facet_normal = ufl.FacetNormal(msh)


def compliance(moment):
    """Apply the inverse of the bending constitutive tensor."""
    trace_factor = lambda_ps / (2 * mu + 2 * lambda_ps)
    scaled_moment = 12 / thickness**3 * moment
    return (scaled_moment - trace_factor * ufl.tr(scaled_moment) * ufl.Identity(2)) / (2 * mu)


def displacement_curvature(u):
    """Return the part of the curvature that depends on displacement."""
    return ufl.sym(ufl.grad(u).T * ufl.grad(normal))


def moment_pairing(moment, beta, *, moment_is_test):
    """Return the distributional pairing of a moment with grad(beta)."""

    def inner(a, b):
        # ufl.inner conjugates its second argument, which must hold the
        # test function.
        return ufl.inner(a, b) if moment_is_test else ufl.inner(b, a)

    beta_m = ufl.dot(beta, facet_normal)
    moment_mm = ufl.dot(ufl.dot(moment, facet_normal), facet_normal)
    # moment_mm is continuous, so either side can be used. The outward
    # normals are opposite, so the sum of beta_m is its jump.
    return (
        inner(ufl.grad(beta), moment) * dx
        - inner(beta_m("+") + beta_m("-"), moment_mm("+")) * ufl.dS
        - inner(beta_m, moment_mm) * ufl.ds
    )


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

# The moment degrees of freedom on each end facet determine
# $\sigma_{mm}$.

# +
bcs_tdnns = diaphragm_conditions(W_tdnns.sub(2))
moment_dofs = fem.locate_dofs_topological((W_tdnns.sub(0), S_tdnns), 1, ends)
bcs_tdnns.append(
    fem.dirichletbc(fem.Function(S_tdnns, dtype=PETSc.ScalarType), moment_dofs, W_tdnns.sub(0))
)
problem_tdnns = LinearProblem(
    a_tdnns,
    pinch_load(v_t),
    bcs=bcs_tdnns,
    petsc_options_prefix="demo_shell_tdnns_",
    petsc_options=options,
)
solution_tdnns = problem_tdnns.solve()
assert isinstance(solution_tdnns, fem.Function)
u_mixed = ufl.split(solution_tdnns)[2]
del problem_tdnns
PETSc.garbage_cleanup(comm)
# -

# ## Benchmark deflection
#
# Compare the inward radial displacement at each load with the
# published reference $1.8248\times10^{-5}$
# {cite:t}`belytschko1985stress`, which uses the axial rotation restraint.
# With the same elements and mesh, Naghdi gives a deflection 4.7%
# below the reference with full integration and 0.9% above it with
# PSRI. The TDNNS deflection is 1.7% above the reference. The
# quadrature comparison depends on the mesh and thickness. See the
# graded embedded cylinder in {doc}`demo_shell_gmsh`.

# +
reference_deflection = 1.8248e-5
for name, displacement in (
    ("Naghdi (PSRI)", uh),
    ("TDNNS (PSRI)", u_mixed),
    ("Naghdi (full integration)", uh_full),
):
    inward = np.array(
        [integral(-displacement[2] * dP(1)).real, integral(displacement[2] * dP(2)).real]
    )
    if np.dtype(default_real_type) == np.float64 and displacement is not uh_full:
        assert np.allclose(inward, reference_deflection, atol=0.0, rtol=0.04)
    if comm.rank == 0:
        print(
            f"{name} inward deflection at the two loads: {inward[0]:.6e}, {inward[1]:.6e} "
            f"(reference {reference_deflection:.6e})"
        )
# -

# ## Output
#
# Export the real part of the Naghdi displacement computed with PSRI.
# Interpolate the geometry and displacement at equispaced cubic nodes.
# Continuous cubics preserve the quadratic displacement and its cubic
# bubble enrichment. Map the parameter mesh onto the cylinder for output.
# The mesh still reports a geometric dimension of two, while VTKHDF
# writes all three coordinate components.
#
# Open `out_shell/shell.vtkhdf` in ParaView and apply
# **Warp By Vector** to the point-data array `u`. VTKHDF requires HDF5.

# +
out_folder = Path("out_shell")
output_file = out_folder / "shell.vtkhdf"
if has_hdf5:
    from dolfinx.io import vtkhdf

    variant = basix.LagrangeVariant.equispaced
    cmap = fem.coordinate_element(
        msh.topology.cell_type, 3, variant=int(variant), dtype=default_real_type
    )
    msh_out = fem.interpolate_geometry(msh, cmap)
    output_element = element(
        "Lagrange",
        msh.basix_cell(),
        3,
        lagrange_variant=variant,
        shape=(3,),
        dtype=default_real_type,
    )
    V_out = fem.functionspace(msh, output_element)
    displacement = fem.Function(V_out, dtype=PETSc.ScalarType)
    displacement.interpolate(solution.sub(0))

    s = msh_out.geometry.x[:, 0].copy()
    msh_out.geometry.x[:, 0] = R * np.sin(s / R)
    msh_out.geometry.x[:, 2] = R * np.cos(s / R)

    # Match geometry nodes to displacement dofs cell by cell.
    values = np.empty_like(msh_out.geometry.x)
    values[msh_out.geometry.dofmaps[0]] = displacement.x.array.reshape(-1, 3)[
        V_out.dofmap.list
    ].real
    num_nodes = msh_out.geometry.index_map().size_local

    out_folder.mkdir(exist_ok=True)
    vtkhdf.write_mesh(output_file, msh_out)
    vtkhdf.write_point_data(output_file, msh_out, values[:num_nodes].ravel(), 0.0)
# -

# ## PyVista visualization
#
# With HDF5 support and PyVista installed, read the VTKHDF file on
# rank zero and show displacement magnitude on the deformed surface.
# The grey mesh shows the reference geometry. Scale the largest
# displacement to 15% of the cylinder radius.
# Set `PYVISTA_OFF_SCREEN=true` to plot without opening a window.
# The screenshot is saved to `out_shell/shell.png`.

# +
if has_hdf5 and comm.rank == 0:
    try:
        import pyvista
    except ModuleNotFoundError:
        print("Install 'pyvista' to plot the shell: 'python3 -m pip install pyvista'")
    else:
        grid = pyvista.read(output_file)
        grid.point_data["displacement_magnitude"] = np.linalg.norm(grid.point_data["u"], axis=1)
        warp_factor = 0.15 * R / grid.point_data["displacement_magnitude"].max()
        warped = grid.warp_by_vector("u", factor=warp_factor)
        plotter = pyvista.Plotter(window_size=(1000, 800))
        plotter.add_text(f"Pinched cylinder: displacement x {warp_factor:.2e}", font_size=10)
        plotter.add_mesh(grid, style="wireframe", color="grey", opacity=0.1)
        plotter.add_mesh(
            warped,
            scalars="displacement_magnitude",
            show_edges=True,
            clim=(0, grid.point_data["displacement_magnitude"].max()),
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
            (4 * R, 3 * R, 4 * R),
            (0, length / 2, 0),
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
