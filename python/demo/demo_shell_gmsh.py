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

# # Shells on embedded Gmsh surfaces
#
# ```{admonition} Download sources
# :class: download
# * {download}`Python script <./demo_shell_gmsh.py>`
# * {download}`Jupyter notebook <./demo_shell_gmsh.ipynb>`
# ```
#
# Solve a flared, perforated shell panel under inward pressure and the
# full pinched-cylinder benchmark. Both use quadratic meshes embedded
# in three dimensions, generated and tagged with Gmsh.
#
# This demo illustrates how to:
#
# - Import tagged surface meshes and assemble loads on vertices.
# - Use HHJ and second-kind Nédélec elements on a curved surface.
# - Use shared-facet ghosting for interior facet integrals.
# - Store cell diameters in a piecewise constant function.
#
# The displacement formulation uses Cartesian rotations with drilling
# stabilisation. The tangential-displacement normal-normal-stress (TDNNS)
# formulation uses an independent bending moment and interpolates the
# membrane strain into a Regge space.
# See {doc}`Pinched cylinder <demo_shell>` for
# the shell model and its simpler form on a cylinder.
#
# Both formulations use an isotropic plane-stress material with Young's
# modulus $E$, Poisson's ratio $\nu$, shear modulus $\mu$ and plane-stress
# tensor $C$, as defined there. The thickness is $t$ and the shear
# correction factor is $\kappa_s=5/6$. This demo requires
# Gmsh. Running on multiple MPI ranks also requires PETSc with MUMPS or
# SuperLU_DIST.

# +
from pathlib import Path

from mpi4py import MPI
from petsc4py import PETSc

import gmsh
import numpy as np

import basix
import ufl
from basix.ufl import blocked_element, element, enriched_element, mixed_element
from dolfinx import default_real_type, fem, has_hdf5, mesh
from dolfinx.fem.petsc import LinearProblem
from dolfinx.io import gmsh as gmshio

comm = MPI.COMM_WORLD
# -

# ## Mesh generation
#
# Construct the panel directly in physical space using OpenCASCADE.
# Revolve a spline profile through a quarter turn to make a flared panel
# with a waist and varying curvature in both surface directions. Cut
# three circular bores, a rounded slot and a scallop at the free end.
# These cuts are made by solids passing through the surface along the
# Cartesian $z$ direction; their rims follow the curved CAD surface.
# A distance-based size field refines around the openings and free rim.
#
# The quadratic triangles approximate the CAD surface: their nodes lie on
# it, while points between nodes need not. The mesh has topological
# dimension two and geometric dimension three. Tag the shell, clamped
# arc, opening rims and free edges as physical groups. The panel is
# clamped along one rim and the other edges are mechanically free.
# The TDNNS formulation below integrates over interior facets, which in
# parallel requires cells ghosted across facets, so the mesh is built with
# `shared_facet` ghosting rather than the default.

# The cylinder uses the same benchmark dimensions and loads as
# {doc}`demo_shell`. Remove the two end caps from the CAD volume, embed
# two load points in the lateral surface, and refine the mesh around
# them. The closed mesh includes the entire circumference and length.
# Tag the rims for the transverse displacement constraints. A tagged
# vertex on one rim fixes the remaining axial translation.


# +
def perforated_panel(R: float, length: float) -> float:
    """Create the perforated panel and boundary tags on rank zero."""
    gmsh.model.add("flared_perforated_shell")
    occ = gmsh.model.occ
    profile_points = [
        occ.addPoint(-radius / np.sqrt(2), y, radius / np.sqrt(2))
        for y, radius in zip(
            length * np.array([0, 0.18, 0.38, 0.60, 0.82, 1]),
            R * np.array([1, 0.82, 1.18, 0.86, 1.12, 1.35]),
            strict=True,
        )
    ]
    profile = occ.addSpline(profile_points)
    revolved = occ.revolve([(1, profile)], 0, 0, 0, 0, 1, 0, np.pi / 2)
    panel = [(dim, tag) for dim, tag in revolved if dim == 2]
    tools = [
        (3, occ.addCylinder(x * R, y * length, 0, 0, 0, 3 * R, radius * R))
        for x, y, radius in [(-0.35, 0.28, 0.13), (0.35, 0.38, 0.16), (0.42, 0.55, 0.10)]
    ]
    slot_radius = 0.11 * R
    slot_y = 0.72 * length
    slot_start, slot_end = -0.15 * R, 0.20 * R
    slot_box = occ.addBox(
        slot_start, slot_y - slot_radius, 0, slot_end - slot_start, 2 * slot_radius, 3 * R
    )
    slot_caps = [
        (3, occ.addCylinder(x, slot_y, 0, 0, 0, 3 * R, slot_radius)) for x in (slot_start, slot_end)
    ]
    slot, _ = occ.fuse([(3, slot_box)], slot_caps)
    scallop = occ.addCylinder(0, 1.03 * length, 0, 0, 0, 3 * R, 0.25 * R)
    perforated, _ = occ.cut(panel, tools + slot + [(3, scallop)])
    occ.synchronize()
    surfaces = [tag for dim, tag in perforated if dim == 2]
    cad_area = sum(occ.getMass(2, tag) for tag in surfaces)
    boundary_curves = gmsh.model.getBoundary(perforated, oriented=False)
    clamped_curves, opening_curves, free_curves = [], [], []
    for dim, tag in boundary_curves:
        _, y_min, _, _, y_max, _ = gmsh.model.getBoundingBox(dim, tag)
        if np.isclose(y_min, 0, atol=1e-6) and np.isclose(y_max, 0, atol=1e-6):
            clamped_curves.append(tag)
        elif y_min > 1e-6 and y_max < length - 1e-6:
            opening_curves.append(tag)
        else:
            free_curves.append(tag)
    assert clamped_curves and opening_curves
    gmsh.model.addPhysicalGroup(2, surfaces, tag=1)
    gmsh.model.addPhysicalGroup(1, clamped_curves, tag=2)
    gmsh.model.addPhysicalGroup(1, opening_curves, tag=3)
    gmsh.model.addPhysicalGroup(1, free_curves, tag=4)
    gmsh.model.setPhysicalName(2, 1, "shell")
    gmsh.model.setPhysicalName(1, 2, "clamped")
    gmsh.model.setPhysicalName(1, 3, "openings")
    gmsh.model.setPhysicalName(1, 4, "free_edges")

    distance = gmsh.model.mesh.field.add("Distance")
    gmsh.model.mesh.field.setNumbers(distance, "CurvesList", opening_curves + free_curves)
    gmsh.model.mesh.field.setNumber(distance, "Sampling", 100)
    threshold = gmsh.model.mesh.field.add("Threshold")
    gmsh.model.mesh.field.setNumber(threshold, "InField", distance)
    gmsh.model.mesh.field.setNumber(threshold, "SizeMin", 0.035 * R)
    gmsh.model.mesh.field.setNumber(threshold, "SizeMax", 0.10 * R)
    gmsh.model.mesh.field.setNumber(threshold, "DistMin", 0.08 * R)
    gmsh.model.mesh.field.setNumber(threshold, "DistMax", 0.35 * R)
    gmsh.model.mesh.field.setAsBackgroundMesh(threshold)
    return cad_area


def pinched_cylinder(radius: float, length: float) -> float:
    """Create the cylinder and tag its supports and loads."""
    gmsh.model.add("pinched_cylinder")
    occ = gmsh.model.occ
    volume = occ.addCylinder(0, 0, 0, 0, length, 0, radius)
    # Rotate the CAD seam away from both load points.
    occ.rotate([(3, volume)], 0, 0, 0, 0, 1, 0, np.pi / 4)
    occ.synchronize()
    faces = gmsh.model.getBoundary([(3, volume)], oriented=False)
    caps, sides = [], []
    for face in faces:
        _, y_min, _, _, y_max, _ = gmsh.model.getBoundingBox(*face)
        if y_max - y_min > length / 2:
            sides.append(face)
        else:
            caps.append(face)
    [(_, side)] = sides
    occ.remove([(3, volume), *caps], recursive=False)
    top = occ.addPoint(0, length / 2, radius)
    bottom = occ.addPoint(0, length / 2, -radius)
    occ.synchronize()

    rims = []
    for curve in gmsh.model.getBoundary(sides, oriented=False):
        _, y_min, _, _, y_max, _ = gmsh.model.getBoundingBox(*curve)
        if y_max - y_min < length / 2:
            rims.append(curve)
    pin = next(
        tag
        for _, tag in gmsh.model.getBoundary(rims, combined=False, oriented=False)
        if np.isclose(gmsh.model.getValue(0, tag, [])[1], 0)
    )
    gmsh.model.mesh.embed(0, [top, bottom], 2, side)
    gmsh.model.addPhysicalGroup(2, [side], tag=1, name="shell")
    gmsh.model.addPhysicalGroup(1, [tag for _, tag in rims], tag=2, name="diaphragms")
    gmsh.model.addPhysicalGroup(0, [top], tag=1, name="positive_z_load")
    gmsh.model.addPhysicalGroup(0, [bottom], tag=2, name="negative_z_load")
    gmsh.model.addPhysicalGroup(0, [pin], tag=3, name="axial_pin")

    distance = gmsh.model.mesh.field.add("Distance")
    gmsh.model.mesh.field.setNumbers(distance, "PointsList", [top, bottom])
    threshold = gmsh.model.mesh.field.add("Threshold")
    gmsh.model.mesh.field.setNumber(threshold, "InField", distance)
    gmsh.model.mesh.field.setNumber(threshold, "SizeMin", radius / 60)
    gmsh.model.mesh.field.setNumber(threshold, "SizeMax", radius / 7)
    gmsh.model.mesh.field.setNumber(threshold, "DistMin", radius / 20)
    gmsh.model.mesh.field.setNumber(threshold, "DistMax", radius / 2)
    gmsh.model.mesh.field.setAsBackgroundMesh(threshold)
    return occ.getMass(2, side)


def import_surface(R: float, length: float, *, pinched: bool) -> tuple[gmshio.MeshData, float]:
    """Generate and distribute one quadratic Gmsh surface."""
    gmsh.initialize()
    cad_area = 0.0
    if comm.rank == 0:
        cad_area = pinched_cylinder(R, length) if pinched else perforated_panel(R, length)
        gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
        gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
        gmsh.model.mesh.generate(2)
        gmsh.model.mesh.setOrder(2)
    data = gmshio.model_to_mesh(gmsh.model, comm, 0, gdim=3, ghost_mode=mesh.GhostMode.shared_facet)
    gmsh.finalize()
    return data, comm.bcast(cad_area, root=0)


# -

# ## Geometry and rotations
#
# The $3\times2$ cell Jacobian supplies two tangent vectors. Their cross
# product gives the normal, whose sign is chosen to point away from the
# axis of revolution. Unlike a normal on planar triangles, this normal
# varies within a quadratic cell. Differentiating it retains the
# curvature.
# We form an orthonormal tangent basis $T=[t_1,t_2]$ using the axial
# direction; the profile stays away from the axis and its normal is
# never parallel to the axial direction.
#
# Use three Cartesian rotation components $\theta$, with director change
# $\eta=\theta\times n$. Cartesian coefficients do not depend on the
# tangent basis chosen by a cell. The mesh is only $C^0$, so its normal
# can differ across cell edges; strains use the cellwise geometry.
# Surface gradients $\nabla_\Sigma$ are supplied by UFL on the embedded
# mesh, and the projected strain measures are
#
# $$
# \begin{aligned}
# e&=\operatorname{sym}(T^T\nabla_\Sigma u\,T),\\
# k&=\operatorname{sym}\left[T^T\left(\nabla_\Sigma\eta
#       +(\nabla_\Sigma u)^T\nabla_\Sigma n\right)T\right],\\
# \gamma_T&=T^T\left[\eta+(\nabla_\Sigma u)^T n\right].
# \end{aligned}
# $$
#
# Rotation about $n$ does not change the director. Constrain this drilling
# component to the in-plane displacement spin using
# $d=\theta\cdot n-\tfrac12\operatorname{curl}_\Sigma u\cdot n$, which
# vanishes for a rigid rotation. The stabilisation follows the linear
# shell tour of {cite:t}`shell-gmsh-bleyer2024tours`. Find $(u,\theta)$
# in the discrete trial space such that for all admissible
# finite-element tests $(v,\psi)$,
#
# $$
# \begin{aligned}
# \int_\Sigma\Big[&t\,C(e(u)):e(v)
#   +\frac{t^3}{12}C(k(u,\theta)):k(v,\psi)
#   +\kappa_s\mu t\,\gamma_T(u,\theta)\cdot\gamma_T(v,\psi)\\
#   &+\frac{Et^3}{h_K^2}d(u,\theta)\,d(v,\psi)\Big]\,\mathrm{d}A
#   =\ell(v),
# \end{aligned}
# $$
#
# Here $h_K$ is the cell size and $\ell$ is the external work of the
# pressure or point loads.
#
# Use quadratic displacement enriched by a cubic cell bubble and
# partial selective reduced integration (PSRI) to alleviate locking.
# Integrate the fraction $\alpha=\min(1,(t/h_K)^2)$ of the membrane and
# shear terms with the full rule and the rest with degree-two
# quadrature. Compute $h_K$ using {py:meth}`Mesh.h <dolfinx.mesh.Mesh.h>`
# and store it in a cellwise constant function. In the code, `ufl.real`
# marks real quantities so that comparisons are valid in complex builds.

# ## Displacement formulation
#
# Clamp the tagged panel arc and apply inward pressure. On the cylinder,
# fix the two transverse displacement components at each rim and pin
# the axial component at one vertex. As in {doc}`demo_shell`, the
# director is free at both rims. The published benchmark also fixes
# rotation about the cylinder axis. Apply the two opposing inward
# point forces by evaluating the finite-element tests at the tagged
# vertices.

# ## TDNNS formulation
#
# The parametrised demo uses the director change as an independent
# field. Here, following {cite:t}`shell-gmsh-neunteufel2024shells`, the
# independent field $\gamma$ is the transverse shear vector in ambient
# coordinates. It is tangent to the surface and its component along an
# edge is continuous. Its tangent-frame components are $T^T\gamma$,
# the same shear quantity denoted by $\gamma_T$ in the Naghdi form.
# The director change is
#
# $$
# \eta(u,\gamma)=\gamma-(\nabla_\Sigma u)^T n.
# $$
#
# Setting $\gamma=0$ recovers the Hellan--Herrmann--Johnson (HHJ) method
# for a Koiter shell.
#
# The displacement is only $C^0$, so $(\nabla_\Sigma u)^T n$, and hence
# $\eta$, jumps between cells even where the surface is smooth. As on the
# cylinder, the curvature is therefore paired with the bending moment
# $\sigma$ in the distributional sense,
#
# $$
# \begin{aligned}
# b(\sigma;u,\gamma)=\sum_K\bigg[
#   &\int_K\sigma:\left(\nabla_\Sigma\eta
#   +(\nabla_\Sigma u)^T\nabla_\Sigma n\right)\mathrm{d}A\\
#   &-\int_{\partial K}\sigma_{mm}\,\eta\cdot m\,\mathrm{d}\ell\bigg],
# \end{aligned}
# $$
#
# where $m$ is the outward co-normal of cell $K$, the unit vector tangent
# to the surface and normal to the cell edge, and
# $\sigma_{mm}=\sigma m\cdot m$ is continuous. On an interior edge, the
# two contributions $-\eta\cdot m$ sum to the linearised change in the
# dihedral angle between the cells when $\gamma=0$. The moment has the
# sign of $k$, which is opposite to the sign in
# {cite:t}`shell-gmsh-neunteufel2024shells`.
#
# With $C_b=(t^3/12)C$, find $(\sigma,\gamma,u)$ such that, for all
# admissible $(\tau,\delta,v)$,
#
# $$
# \begin{aligned}
# -\int_\Sigma C_b^{-1}\sigma:\tau\,\mathrm{d}A+b(\tau;u,\gamma)&=0,\\
# b(\sigma;v,\delta)+\int_\Sigma\left[\kappa_s\mu t\,\gamma\cdot\delta
#   +t\,C(\mathcal{R}e(u)):\mathcal{R}e(v)\right]\mathrm{d}A
#   &=\ell(v).
# \end{aligned}
# $$
#
# The first equation enforces the moment-curvature law weakly through
# $b$. The operator $\mathcal{R}$ interpolates the membrane strain into
# degree-one Regge elements to alleviate membrane locking. It preserves
# the first two moments of the tangential-tangential component on each
# edge and the cell mean of the pulled-back strain.
#
# Use quadratic displacement with degree-one HHJ moments and degree-one
# second-kind Nédélec shear. The mapped moment and shear fields are
# tangent to the surface and represented in ambient coordinates. The
# bending compliance and Regge membrane strain are evaluated in the
# tangent frame $T$. On the clamped arc, set $u$ and the component of
# $\gamma$ along the edge to zero. The edge term weakly enforces
# $\eta\cdot m=0$. Set $\sigma_{mm}=0$ on the other panel edges and
# on both cylinder rims, where the director is free.

# Degree-one Regge interpolation reproduces affine strains, so it is
# implemented here by adding a correction for each quadratic monomial.
# Let $J$ be the cell Jacobian and $D_\xi u$ the gradient of $u$ with
# respect to the reference coordinates $\xi$. For quadratic geometry and
# displacement, the pulled-back membrane strain
# $\operatorname{sym}(J^T D_\xi u)$ is quadratic in $\xi$. The corrections
# for $\xi_1^2$, $\xi_1\xi_2$ and $\xi_2^2$ are computed once on the
# reference triangle. The pseudoinverse $J^\dagger$ then gives the map
# $J^\dagger T$ from the interpolated strain to the tangent frame.


# +
def regge_interpolator(surface: mesh.Mesh, J, T):
    """Construct the Regge membrane strain interpolant."""
    regge = basix.create_element(basix.ElementFamily.Regge, surface.basix_cell(), 1)
    vertices = basix.cell.geometry(surface.basix_cell())
    symmetric_tensors = np.array([[[1, 0], [0, 0]], [[0, 1], [1, 0]], [[0, 0], [0, 1]]])
    reference_coordinates = element(
        "DG", surface.basix_cell(), 1, shape=(2,), dtype=default_real_type
    )
    V_reference = fem.functionspace(surface, reference_coordinates)
    xi = fem.Function(V_reference, dtype=PETSc.ScalarType)
    # Store the reference coordinates at each cell's DG1 nodes.
    assert reference_coordinates.basix_element is not None
    xi.x.array.reshape(-1, 2)[V_reference.dofmap.list] = reference_coordinates.basix_element.points
    quadratic_powers = ((0, 0), (0, 1), (1, 1))
    num_edge_points = sum(len(points) for points in regge.x[1])
    vertex_basis = regge.tabulate(0, vertices)[0].transpose(0, 2, 1)
    corrections = []
    for i, j in quadratic_powers:
        values = regge.points[:, i] * regge.points[:, j]
        # The interior moments use the cell mean. Supply the exact mean of
        # the quadratic in place of its value at the centroid.
        values[num_edge_points:] = 1 / (6 if i == j else 12)
        interpolated = []
        for tensor in symmetric_tensors:
            dofs = regge.interpolation_matrix @ (tensor.reshape(-1, 1) * values).ravel()
            vertex_values = (vertex_basis @ dofs).reshape(3, 2, 2)
            affine = (
                ufl.as_matrix(vertex_values[0])
                + xi[0] * ufl.as_matrix(vertex_values[1] - vertex_values[0])
                + xi[1] * ufl.as_matrix(vertex_values[2] - vertex_values[0])
            )
            interpolated.append(affine - xi[i] * xi[j] * ufl.as_matrix(tensor))
        corrections.append(interpolated)

    def regge_membrane(w):
        """Return the interpolated membrane strain in the tangent frame."""
        reference_gradient = ufl.grad(w) * J
        reference_strain = ufl.sym(J.T * reference_gradient)
        # Reference derivatives of the two affine factors.
        dJ = [ufl.dot(ufl.grad(J), J[:, i]) for i in range(2)]
        d_gradient = [ufl.dot(ufl.grad(reference_gradient), J[:, i]) for i in range(2)]
        for (i, j), correction in zip(quadratic_powers, corrections, strict=True):
            coefficient = dJ[i].T * d_gradient[j]
            if i != j:
                coefficient += dJ[j].T * d_gradient[i]
            coefficient = ufl.sym(coefficient)
            reference_strain += sum(
                coefficient[a, b] * term
                for (a, b), term in zip(quadratic_powers, correction, strict=True)
            )
        tangent_map = ufl.JacobianInverse(surface) * T
        return tangent_map.T * reference_strain * tangent_map

    return regge_membrane


# -

# ## Solving both problems
#
# Both cases use the same embedded-shell forms. Check the area against
# the CAD surface and verify that a rigid rotation produces zero strain.
# For the panel, compare the external work from the two formulations.
# The balance of elastic energy and external work checks the solve.
# For the cylinder, compare both inward deflections with the benchmark
# value $1.8248\times10^{-5}$ {cite:t}`shell-gmsh-belytschko1985stress`.
# Repeat the Naghdi solve on the same graded mesh with degree-six
# quadrature for every stiffness term. The deflections are 0.8 to
# 1.0% below the reference with full integration and 1.2 to 1.3% above
# it with PSRI. The parametrised cylinder in {doc}`demo_shell` shows
# a larger effect of quadrature.


# +
def integral(expression):
    """Assemble a scalar integral over all MPI ranks."""
    value = fem.assemble_scalar(fem.form(expression))
    return comm.allreduce(value, op=MPI.SUM)


def zero_condition(space: fem.FunctionSpace, dim: int, entities: np.ndarray) -> fem.DirichletBC:
    """Set the degrees of freedom on tagged entities to zero."""
    collapsed, _ = space.collapse()
    dofs = fem.locate_dofs_topological((space, collapsed), dim, entities)
    return fem.dirichletbc(fem.Function(collapsed, dtype=PETSc.ScalarType), dofs, space)


def solve_shell(
    data: gmshio.MeshData,
    cad_area: float,
    thickness: float,
    young: float,
    load_magnitude: float,
    *,
    pinched: bool,
) -> fem.Function:
    """Solve both formulations on the same surface."""
    surface = data.mesh
    assert surface.topology.dim == 2 and surface.geometry.dim == 3
    facet_tags = data.facet_tags
    assert facet_tags is not None
    support = facet_tags.find(2)
    poisson = 0.3
    mu = young / (2 * (1 + poisson))
    lambda_ps = young * poisson / (1 - poisson**2)
    shear_correction = 5 / 6
    eps = np.finfo(default_real_type).eps
    double_precision = eps < 1e-10
    axis = ufl.as_vector((0, 1, 0))
    omega = ufl.as_vector((0.2, -0.3, 0.4))

    X = ufl.SpatialCoordinate(surface)
    J = ufl.Jacobian(surface)
    j0 = ufl.as_vector((J[0, 0], J[1, 0], J[2, 0]))
    j1 = ufl.as_vector((J[0, 1], J[1, 1], J[2, 1]))
    cross = ufl.cross(j0, j1)
    n_cell = cross / ufl.sqrt(ufl.dot(cross, cross))
    radial = ufl.as_vector((X[0], 0, X[2]))
    n_surface = ufl.conditional(ufl.gt(ufl.real(ufl.dot(n_cell, radial)), 0), n_cell, -n_cell)
    t1 = ufl.cross(axis, n_surface)
    t1 = t1 / ufl.sqrt(ufl.dot(t1, t1))
    t2 = ufl.cross(n_surface, t1)
    T = ufl.as_matrix(((t1[0], t2[0]), (t1[1], t2[1]), (t1[2], t2[2])))

    p2 = element("Lagrange", surface.basix_cell(), 2, dtype=default_real_type)
    bubble = element("Bubble", surface.basix_cell(), 3, dtype=default_real_type)
    U = blocked_element(enriched_element([p2, bubble]), shape=(3,))
    surface_rotation_element = element(
        "Lagrange", surface.basix_cell(), 2, shape=(3,), dtype=default_real_type
    )
    W_surface = fem.functionspace(surface, mixed_element([U, surface_rotation_element]))
    dx_surface = ufl.Measure("dx", domain=surface, metadata={"quadrature_degree": 6})
    dx_surface_reduced = ufl.Measure("dx", domain=surface, metadata={"quadrature_degree": 2})
    cell_map = surface.topology.index_map(2)
    assert cell_map is not None
    surface_cells = np.arange(cell_map.size_local + cell_map.num_ghosts, dtype=np.int32)
    H = fem.functionspace(surface, ("DG", 0))
    h_surface = fem.Function(H, dtype=PETSc.ScalarType)
    h_surface.x.array[H.dofmap.list[:, 0]] = surface.h(2, surface_cells)
    h_surface.x.scatter_forward()
    alpha_surface = ufl.min_value(1.0, (thickness / ufl.real(h_surface)) ** 2)

    def surface_strains(u, theta):
        """Return the shell and drilling strains."""
        eta = ufl.cross(theta, n_surface)
        gradient = ufl.grad(u)
        e = ufl.sym(T.T * gradient * T)
        k = ufl.sym(T.T * (ufl.grad(eta) + gradient.T * ufl.grad(n_surface)) * T)
        gamma = T.T * (eta + gradient.T * n_surface)
        drilling = ufl.dot(theta, n_surface) - ufl.dot(ufl.curl(u), n_surface) / 2
        return e, k, gamma, drilling

    def stress(e):
        """Apply the isotropic plane-stress constitutive tensor."""
        return 2 * mu * e + lambda_ps * ufl.tr(e) * ufl.Identity(2)

    def surface_stiffness(u, theta, v, psi, *, psri=True):
        """Return the shell stiffness with optional PSRI."""
        e, k, gamma, drilling = surface_strains(u, theta)
        ev, kv, gammav, drillingv = surface_strains(v, psi)
        membrane_shear = thickness * ufl.inner(
            stress(e), ev
        ) + shear_correction * mu * thickness * ufl.inner(gamma, gammav)
        bending = thickness**3 / 12 * ufl.inner(stress(k), kv)
        stabilisation = young * thickness**3 / h_surface**2 * ufl.inner(drilling, drillingv)
        if not psri:
            return (bending + stabilisation + membrane_shear) * dx_surface
        return (bending + stabilisation + alpha_surface * membrane_shear) * dx_surface + (
            1 - alpha_surface
        ) * membrane_shear * dx_surface_reduced

    surface_area = integral(1 * dx_surface).real
    assert cad_area > 0
    assert abs(surface_area / cad_area - 1) < 0.005
    curvature_squared = integral(
        ufl.inner(ufl.grad(n_surface), ufl.grad(n_surface)) * dx_surface
    ).real
    assert np.isfinite(curvature_squared) and curvature_squared > 0
    if not pinched:
        gaussian_curvature = ufl.real(ufl.det(T.T * ufl.grad(n_surface) * T))
        positive_curvature = integral(ufl.max_value(gaussian_curvature, 0) * dx_surface).real
        negative_curvature = integral(-ufl.min_value(gaussian_curvature, 0) * dx_surface).real
        assert positive_curvature > 0 and negative_curvature > 0
    rigid_surface = surface_strains(ufl.cross(omega, X), omega)
    surface_rigid_norm = integral(sum(ufl.inner(e, e) for e in rigid_surface) * dx_surface).real
    assert surface_rigid_norm < surface_area * 1000 * eps**2

    dP = None
    axial_pin = None
    if pinched:
        vertex_tags = data.ridge_tags
        assert vertex_tags is not None
        axial_pin = vertex_tags.find(3)
        dP = ufl.Measure("dP", domain=surface, subdomain_data=vertex_tags)
        assert integral(1 * dP(1)) == integral(1 * dP(2)) == integral(1 * dP(3)) == 1

    def load(v):
        if dP is not None:
            return load_magnitude * (-ufl.conj(v[2]) * dP(1) + ufl.conj(v[2]) * dP(2))
        return ufl.inner(-load_magnitude * n_surface, v) * dx_surface

    def displacement_conditions(space):
        if axial_pin is not None:
            return [
                zero_condition(space.sub(0), 1, support),
                zero_condition(space.sub(2), 1, support),
                zero_condition(space.sub(1), 0, axial_pin),
            ]
        return [zero_condition(space, 1, support)]

    u_s, theta = ufl.TrialFunctions(W_surface)
    v_s, psi = ufl.TestFunctions(W_surface)
    bcs_surface = displacement_conditions(W_surface.sub(0))
    if not pinched:
        bcs_surface.append(zero_condition(W_surface.sub(1), 1, support))
    options = {"ksp_type": "preonly", "pc_type": "lu", "ksp_error_if_not_converged": True}
    if (pinched or comm.size > 1) and (
        PETSc.Sys().hasExternalPackage("mumps") and PETSc.IntType == np.int32
    ):
        options["pc_factor_mat_solver_type"] = "mumps"
    elif comm.size > 1:
        if PETSc.Sys().hasExternalPackage("superlu_dist"):
            options["pc_factor_mat_solver_type"] = "superlu_dist"
        else:
            raise RuntimeError("Parallel shell demo requires MUMPS or SuperLU_DIST.")
    rhs = load(v_s)

    def solve_displacement(*, psri: bool) -> fem.Function:
        prefix = "demo_shell_surface_" if psri else "demo_shell_surface_full_"
        problem = LinearProblem(
            surface_stiffness(u_s, theta, v_s, psi, psri=psri),
            rhs,
            bcs=bcs_surface,
            petsc_options_prefix=prefix,
            petsc_options=options,
        )
        solution = problem.solve()
        assert isinstance(solution, fem.Function)
        return solution

    surface_solution = solve_displacement(psri=True)
    u_surface, theta_surface = ufl.split(surface_solution)
    surface_energy_twice = integral(
        surface_stiffness(u_surface, theta_surface, u_surface, theta_surface)
    ).real
    surface_work = integral(load(u_surface)).real
    assert np.isfinite(surface_energy_twice) and surface_energy_twice > 0
    surface_balance = abs(surface_energy_twice - surface_work) / surface_energy_twice
    if double_precision:
        assert surface_balance < 1e-6
    if comm.rank == 0 and not pinched:
        print(f"Gmsh shell elastic energy: {surface_energy_twice / 2:.6e}")
        print(f"Gmsh relative work balance error: {surface_balance:.3e}")
        print(f"Gmsh surface area / CAD area: {surface_area / cad_area:.6f}")

    W_surface_tdnns = fem.functionspace(
        surface,
        mixed_element(
            [
                element("HHJ", surface.basix_cell(), 1, dtype=default_real_type),
                element("N2E", surface.basix_cell(), 1, dtype=default_real_type),
                element("Lagrange", surface.basix_cell(), 2, shape=(3,), dtype=default_real_type),
            ]
        ),
    )
    co_normal = ufl.FacetNormal(surface)
    dS_surface = ufl.Measure("dS", domain=surface, metadata={"quadrature_degree": 6})
    ds_surface = ufl.Measure("ds", domain=surface, metadata={"quadrature_degree": 6})

    def compliance(moment):
        """Apply the inverse of the bending constitutive tensor."""
        trace_factor = lambda_ps / (2 * mu + 2 * lambda_ps)
        scaled_moment = 12 / thickness**3 * moment
        return (scaled_moment - trace_factor * ufl.tr(scaled_moment) * ufl.Identity(2)) / (2 * mu)

    def bending_pairing(moment, w, shear, *, moment_is_test):
        """Pair a bending moment with the distributional curvature."""

        def inner(a, b):
            # ufl.inner conjugates its second argument, which must hold the
            # test function.
            return ufl.inner(a, b) if moment_is_test else ufl.inner(b, a)

        eta = shear - ufl.grad(w).T * n_surface
        curvature = ufl.grad(eta) + ufl.grad(w).T * ufl.grad(n_surface)
        eta_m = ufl.dot(eta, co_normal)
        moment_mm = ufl.dot(ufl.dot(moment, co_normal), co_normal)
        # Each cell uses its own outward co-normal, so the sum of eta_m
        # is its jump. The normal-normal moment is continuous.
        return (
            inner(curvature, moment) * dx_surface
            - inner(eta_m("+") + eta_m("-"), moment_mm("+")) * dS_surface
            - inner(eta_m, moment_mm) * ds_surface
        )

    regge_membrane = regge_interpolator(surface, J, T)
    rigid_membrane = regge_membrane(ufl.cross(omega, X))
    assert integral(ufl.inner(rigid_membrane, rigid_membrane) * dx_surface).real < (
        surface_area * 1000 * eps**2
    )

    sigma_s, gamma_s, u_s_tdnns = ufl.TrialFunctions(W_surface_tdnns)
    tau_s, delta_s, v_s_tdnns = ufl.TestFunctions(W_surface_tdnns)
    membrane_only = thickness * ufl.inner(
        stress(regge_membrane(u_s_tdnns)), regge_membrane(v_s_tdnns)
    )
    a_surface_tdnns = (
        -ufl.inner(compliance(T.T * sigma_s * T), T.T * tau_s * T) * dx_surface
        + bending_pairing(tau_s, u_s_tdnns, gamma_s, moment_is_test=True)
        + bending_pairing(sigma_s, v_s_tdnns, delta_s, moment_is_test=False)
        + shear_correction * mu * thickness * ufl.inner(gamma_s, delta_s) * dx_surface
        + membrane_only * dx_surface
    )

    bcs_surface_tdnns = displacement_conditions(W_surface_tdnns.sub(2))
    if pinched:
        free_edges = support
    else:
        free_edges = np.concatenate((facet_tags.find(3), facet_tags.find(4)))
        bcs_surface_tdnns.append(zero_condition(W_surface_tdnns.sub(1), 1, support))
    bcs_surface_tdnns.append(zero_condition(W_surface_tdnns.sub(0), 1, free_edges))

    surface_tdnns_options = dict(options)
    if surface_tdnns_options.get("pc_factor_mat_solver_type") == "mumps":
        surface_tdnns_options["mat_mumps_icntl_14"] = "400"
    surface_tdnns_problem = LinearProblem(
        a_surface_tdnns,
        load(v_s_tdnns),
        bcs=bcs_surface_tdnns,
        petsc_options_prefix="demo_shell_surface_tdnns_",
        petsc_options=surface_tdnns_options,
    )
    surface_tdnns_solution = surface_tdnns_problem.solve()
    assert isinstance(surface_tdnns_solution, fem.Function)
    u_surface_tdnns = ufl.split(surface_tdnns_solution)[2]
    del surface_tdnns_problem
    if dP is not None:
        solution_full = solve_displacement(psri=False)
        u_surface_full, _ = ufl.split(solution_full)
        ref = 1.8248e-5
        for name, displacement in (
            ("Naghdi (PSRI)", u_surface),
            ("TDNNS", u_surface_tdnns),
            ("Naghdi (full integration)", u_surface_full),
        ):
            inward = np.array(
                [integral(-displacement[2] * dP(1)).real, integral(displacement[2] * dP(2)).real]
            )
            if double_precision:
                assert np.allclose(inward, ref, atol=0, rtol=0.05)
            if comm.rank == 0:
                print(
                    f"Gmsh pinched cylinder {name} inward deflections: "
                    f"{inward[0]:.6e}, {inward[1]:.6e} (reference {ref:.6e})"
                )
    else:
        work_surface_tdnns = integral(load(u_surface_tdnns)).real
        relative_difference = abs(work_surface_tdnns - surface_work) / abs(surface_work)
        if double_precision:
            assert relative_difference < 5e-2
        if comm.rank == 0:
            print(f"Gmsh TDNNS external work: {work_surface_tdnns:.6e}")
            print(f"Gmsh TDNNS relative difference from Naghdi: {relative_difference:.3e}")

    PETSc.garbage_cleanup(comm)
    return surface_solution.sub(0)


# -

# ## Output
#
# With HDF5 support, export the real part of the Naghdi displacement
# computed with PSRI. Interpolate the geometry and displacement onto
# equispaced cubic nodes and write VTKHDF point data. Open
# `out_shell/shell_gmsh.vtkhdf` for the panel or
# `out_shell/shell_gmsh_pinched.vtkhdf` for the cylinder
# in ParaView and apply **Warp By Vector** to `u`. With PyVista installed,
# also render both solutions and save screenshots with the same stems.
# Set `PYVISTA_OFF_SCREEN=true` to render without opening windows.


# +
def write_output(displacement: fem.Function, R: float, length: float, *, pinched: bool) -> None:
    """Write the displacement and plot the deformed shell."""
    if not has_hdf5:
        return

    from dolfinx.io import vtkhdf

    surface = displacement.function_space.mesh
    out_folder = Path("out_shell")
    stem = "shell_gmsh_pinched" if pinched else "shell_gmsh"
    output_file = out_folder / f"{stem}.vtkhdf"
    variant = basix.LagrangeVariant.equispaced
    cmap = fem.coordinate_element(
        surface.topology.cell_type, 3, variant=int(variant), dtype=default_real_type
    )
    msh_out = fem.interpolate_geometry(surface, cmap)
    output_element = element(
        "Lagrange",
        surface.basix_cell(),
        3,
        lagrange_variant=variant,
        shape=(3,),
        dtype=default_real_type,
    )
    V_out = fem.functionspace(surface, output_element)
    u_out = fem.Function(V_out, dtype=PETSc.ScalarType)
    u_out.interpolate(displacement)

    # Match geometry nodes to displacement dofs cell by cell.
    values = np.empty_like(msh_out.geometry.x)
    values[msh_out.geometry.dofmaps[0]] = u_out.x.array.reshape(-1, 3)[V_out.dofmap.list].real
    num_nodes = msh_out.geometry.index_map().size_local

    out_folder.mkdir(exist_ok=True)
    vtkhdf.write_mesh(output_file, msh_out)
    vtkhdf.write_point_data(output_file, msh_out, values[:num_nodes].ravel(), 0.0)

    if comm.rank != 0:
        return

    try:
        import pyvista
    except ModuleNotFoundError:
        print("Install 'pyvista' to plot the shell: 'python3 -m pip install pyvista'")
    else:
        grid = pyvista.read(output_file)
        grid.point_data["displacement_magnitude"] = np.linalg.norm(grid.point_data["u"], axis=1)
        max_displacement = grid.point_data["displacement_magnitude"].max()
        warp_factor = 0.15 * length / max_displacement
        if not pinched:
            warp_factor = min(1000.0, warp_factor)
        warped = grid.warp_by_vector("u", factor=warp_factor)
        plotter = pyvista.Plotter(window_size=(1000, 800))
        title = "Gmsh pinched cylinder" if pinched else "Gmsh panel"
        plotter.add_text(f"{title}: displacement x {warp_factor:.3g}", font_size=10)
        plotter.add_mesh(grid, style="wireframe", color="grey", opacity=0.1)
        plotter.add_mesh(
            warped,
            scalars="displacement_magnitude",
            clim=(0, max_displacement),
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
        if pinched:
            plotter.camera_position = [(4 * R, 3 * R, 4 * R), (0, length / 2, 0), (0, 1, 0)]
        plotter.reset_camera()
        plotter.camera.zoom(0.85)
        plotter.show(screenshot=out_folder / f"{stem}.png")


panel, panel_area = import_surface(1.0, 2.0, pinched=False)
panel_displacement = solve_shell(panel, panel_area, 0.1, 1.0e7, 1.0, pinched=False)
write_output(panel_displacement, 1.0, 2.0, pinched=False)

cylinder, cylinder_area = import_surface(300.0, 600.0, pinched=True)
cylinder_displacement = solve_shell(cylinder, cylinder_area, 3.0, 3.0e6, 1.0, pinched=True)
write_output(cylinder_displacement, 300.0, 600.0, pinched=True)
# -

# ## References
# ```{bibliography}
# :filter: cited
# :keyprefix: shell-gmsh-
# ```
