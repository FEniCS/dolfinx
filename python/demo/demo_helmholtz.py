# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: light
#       format_version: '1.5'
#       jupytext_version: 1.13.6
# ---

# # Helmholtz equation: scattering of sound by rigid obstacles
#
# Copyright (C) 2018-2026 Samuel Groth, Jørgen S. Dokken and Garth N.
# Wells
#
# ```{admonition} Download sources
# :class: download
# * {download}`Python script <./demo_helmholtz.py>`
# * {download}`Jupyter notebook <./demo_helmholtz.ipynb>`
# ```
#
# This demo illustrates how to:
# - Create a complex-valued (sesquilinear) finite element formulation
# - Generate an exterior scattering domain with [Gmsh](https://gmsh.info),
#   using curved (second-order) cells and a mesh size field that refines
#   towards the obstacles
# - Apply a sound-hard (Neumann) condition on an obstacle and an
#   approximate radiation condition on the truncation boundary
# - Verify a computed field against an analytical (Mie series) solution
# - Assemble and solve a complex-valued problem in a DOLFINx build with
#   real PETSc scalars
# - Build a two-level overlapping Schwarz preconditioner that runs in
#   parallel, with impedance transmission between subdomains and a
#   Dirichlet-to-Neumann coarse space
#
# The demo requires Gmsh.
#
# ## Problem definition
#
# A time-harmonic acoustic pressure $p(\boldsymbol{x}, t) = \Re \left(u
# (\boldsymbol{x}) e^{-i \omega t} \right)$ of angular frequency $\omega$
# in a medium with sound speed $c$ has a complex amplitude $u$ that
# satisfies the Helmholtz equation
#
# $$
# \nabla^2 u + k^2 u = 0, \qquad k = \omega / c = 2 \pi / \lambda,
# $$
#
# where $k$ is the wavenumber and $\lambda$ the wavelength. An incident
# plane wave $u_{i} = e^{i k \boldsymbol{d} \cdot \boldsymbol{x}}$
# travelling in the unit direction $\boldsymbol{d}$ strikes a collection
# of rigid (sound-hard) obstacles with boundary $\Gamma$, and is
# scattered. We solve for the scattered field $u_{s} = u - u_{i}$, which
# is the part of the solution that radiates outwards. On a sound-hard
# obstacle the normal velocity vanishes, $\partial u / \partial n = 0$,
# hence
#
# $$
# \frac{\partial u_{s}}{\partial n} = - \frac{\partial u_{i}}{\partial n}
# = - i k (\boldsymbol{d} \cdot \boldsymbol{n}) u_{i} \quad
# \text{on } \Gamma,
# $$
#
# where $\boldsymbol{n}$ is the unit normal pointing out of the
# computational domain, into the obstacle. The scattered field is
# defined on an unbounded domain and satisfies the Sommerfeld radiation
# condition at infinity. To get a finite computational domain $\Omega$
# we truncate at a circle $\Gamma_{R}$ of radius $R$ centred at the
# origin, and impose there the first-order
# Bayliss-Gunzburger-Turkel condition (Section 2 of
# {cite:t}`bayliss1982exterior`)
#
# $$
# \frac{\partial u_{s}}{\partial n} = \left(i k -
# \frac{1}{2R} \right) u_{s} \quad \text{on } \Gamma_{R}.
# $$
#
# The condition is cheap, but approximate: an outgoing wave of angular
# mode $m$ is reflected back into $\Omega$ with relative amplitude
# $\approx (4m^2 - 1) / (16 (kR)^2)$. The cylinder below excites modes up
# to $m \approx ka$, which are reflected by a few per cent, and that
# reflection is the leading error at the settings below. A perfectly
# matched layer (see the {doc}`PML demo <demo_pml>`) absorbs more
# effectively, at the cost of extra layers of cells.
#
# Multiplying by the conjugate of a test function $v$ and integrating by
# parts gives the variational problem (Section 2.3 of
# {cite:t}`ihlenburg1998scattering`): find $u_{s} \in V$ such that
#
# $$
# \int_{\Omega} \left( \nabla u_{s} \cdot \nabla \bar{v} - k^2 u_{s}
# \bar{v} \right) \, {\rm d} x - \int_{\Gamma_{R}} \left(i k -
# \frac{1}{2R} \right) u_{s} \bar{v} \, {\rm d} s = - \int_{\Gamma} i k
# (\boldsymbol{d} \cdot \boldsymbol{n}) u_{i} \bar{v} \, {\rm d} s
# \quad \forall v \in V,
# $$
#
# where $V = H^1(\Omega)$.
#
# ## Implementation
#
# We start by importing the necessary modules.

# +
import sys
import time
import typing
from itertools import pairwise
from pathlib import Path

from mpi4py import MPI
from petsc4py import PETSc

import gmsh
import numpy as np
import scipy.linalg
import scipy.sparse.linalg
import scipy.special

import basix.ufl
import ufl
from dolfinx import (
    default_real_type,
    default_scalar_type,
    fem,
    graph,
    has_hdf5,
    has_kahip,
    has_parmetis,
    has_ptscotch,
    io,
    la,
    mesh,
    plot,
)
from dolfinx.fem import petsc as fem_petsc
from dolfinx.fem.petsc import LinearProblem

try:
    import pyvista
except ModuleNotFoundError:
    print("pyvista is required to visualise the solution")
    pyvista = None
# -

# The incident wave and the radiation condition are complex-valued, so
# the solution and the form above are complex-valued and the form is
# sesquilinear rather than bilinear. DOLFINx can assemble it whatever
# scalar type PETSc was built with, because the scalar type of a form is
# fixed when the form is compiled. The *solver* must match the form: a
# PETSc solve is used when PETSc itself is complex, and SciPy's sparse LU
# factorisation otherwise, which limits the demo to a single process.

# +
# Complex scalar type at DOLFINx's precision
dtype = np.complex64 if default_real_type == np.float32 else np.complex128
petsc_is_complex = np.issubdtype(default_scalar_type, np.complexfloating)
if not petsc_is_complex and MPI.COMM_WORLD.size > 1:
    PETSc.Sys.Print("PETSc is configured with real scalars: this demo runs in serial only")
    sys.exit(0)
# -

# The cell size `h` gives a fixed number of nodes per wavelength. This
# does not hold the error fixed as $k$ grows, because of the pollution
# effect {cite}`ihlenburg1995pollution`, for which raising the degree is
# the cheaper remedy. Cells are refined to `h_obstacle` on the curved
# obstacle boundaries, which carry the data that drives the scattered
# field.

# +
wavelength = 0.5
k = 2 * np.pi / wavelength  # Wavenumber
direction = (1.0, 0.0)  # Incident wave direction
degree = 2  # Polynomial degree
nodes_per_wavelength = 12  # Lagrange nodes per wavelength

h = degree * wavelength / nodes_per_wavelength  # Cell size away from obstacles
h_obstacle = h / 2  # Cell size on the obstacle boundaries
# -

# ## Mesh generation
#
# The computational domain is a disc with circular obstacles cut out of
# it. The Gmsh OpenCASCADE kernel builds it with a Boolean cut, after
# which the boundary curves of the result are sorted into the obstacle
# boundary $\Gamma$ and the truncation boundary $\Gamma_{R}$, and tagged
# with named physical groups. A `Distance`/`Threshold` field pair grades
# the cell size from `h_obstacle` on the obstacles to `h` at a wavelength
# or more from them, and `setOrder(2)` makes the cells curved so that the
# circles are represented to second order.


def generate_mesh(obstacles, radius: float) -> gmsh.model:  # type: ignore[no-any-unimported]
    """Create a Gmsh model of a disc with circular obstacles removed.

    The cell sizes are taken from the parameters set above.

    Args:
        obstacles: Obstacles to remove, each given as a
            ``(x, y, radius)`` tuple.
        radius: Radius of the circular truncation boundary. The
            obstacles must lie strictly inside it.

    Returns:
        Gmsh model holding a generated second-order mesh, with physical
        groups ``"domain"``, ``"obstacle"`` (the obstacle boundaries)
        and ``"radiating"`` (the truncation boundary).
    """
    model = gmsh.model()
    model.add("scattering")
    model.setCurrent("scattering")

    disc = model.occ.addDisk(0.0, 0.0, 0.0, radius, radius)
    holes = [(2, model.occ.addDisk(x, y, 0.0, r, r)) for x, y, r in obstacles]
    (domain,), _ = model.occ.cut([(2, disc)], holes)
    model.occ.synchronize()

    # Classify boundary curves by their midpoint: on the truncation
    # boundary it is at distance `radius` from the origin
    obstacle_curves, radiating_curves = [], []
    for dim, tag in model.getBoundary([domain], oriented=False):
        t0, t1 = model.getParametrizationBounds(dim, tag)
        x, y, _ = model.getValue(dim, tag, [(t0[0] + t1[0]) / 2])
        curves = radiating_curves if np.isclose(np.hypot(x, y), radius) else obstacle_curves
        curves.append(tag)

    model.addPhysicalGroup(2, [domain[1]], name="domain")
    model.addPhysicalGroup(1, obstacle_curves, name="obstacle")
    model.addPhysicalGroup(1, radiating_curves, name="radiating")

    # Default sampling (20 points per curve) is too coarse for `h_obstacle`
    longest = max(model.occ.getMass(1, c) for c in obstacle_curves)
    model.mesh.field.add("Distance", 1)
    model.mesh.field.setNumbers(1, "CurvesList", obstacle_curves)
    model.mesh.field.setNumber(1, "Sampling", int(np.ceil(longest / h_obstacle)) + 1)
    model.mesh.field.add("Threshold", 2)
    model.mesh.field.setNumber(2, "InField", 1)
    model.mesh.field.setNumber(2, "SizeMin", h_obstacle)
    model.mesh.field.setNumber(2, "SizeMax", h)
    model.mesh.field.setNumber(2, "DistMin", 0.0)
    model.mesh.field.setNumber(2, "DistMax", wavelength)
    model.mesh.field.setAsBackgroundMesh(2)

    # Take the cell size from the field alone
    for option in ("FromPoints", "FromCurvature", "ExtendFromBoundary"):
        gmsh.option.setNumber(f"Mesh.MeshSize{option}", 0)

    model.mesh.generate(2)
    model.mesh.setOrder(2)
    return model


# The mesh is built by Gmsh on rank 0 only, and
# {py:func}`model_to_mesh <dolfinx.io.gmsh.model_to_mesh>` distributes it
# over the communicator, returning the mesh together with the tags and a
# map from physical group name to tag.


def create_mesh(obstacles, radius: float) -> io.gmsh.MeshData:
    """Create a distributed mesh of a disc with circular obstacles removed.

    Args:
        obstacles: Obstacles to remove, each given as a
            ``(x, y, radius)`` tuple.
        radius: Radius of the circular truncation boundary.

    The mesh is ghosted by a layer of cells, which the domain
    decomposition solver below uses as the overlap between processes.

    Returns:
        Mesh, its cell and facet tags, and the map from physical group
        name to tag.
    """
    model = generate_mesh(obstacles, radius) if MPI.COMM_WORLD.rank == 0 else None
    mesh_data = io.gmsh.model_to_mesh(
        model, MPI.COMM_WORLD, rank=0, gdim=2, ghost_mode=mesh.GhostMode.shared_facet
    )
    if model is not None:
        model.remove()
    return mesh_data


# ## Solver
#
# The incident wave appears both in the variational problem and in the
# post-processing, so it is expressed once as a UFL expression.


def plane_wave(msh):
    """Incident plane wave of unit amplitude.

    The wavenumber and direction are taken from the parameters set
    above.

    Args:
        msh: Mesh the wave is expressed on.

    Returns:
        UFL expression for ``exp(i k d.x)``.
    """
    x = ufl.SpatialCoordinate(msh)
    return ufl.exp(1j * k * ufl.dot(ufl.as_vector(direction), x))


# The tagged boundaries carry the two surface terms of the form, and the
# assembled system is factorised by a direct solver. Note the use of
# {py:func}`ufl.inner` rather than {py:func}`ufl.dot` or ``*``:
# `ufl.inner(u, v)` is $u \bar{v}$, conjugating its second argument,
# which makes `a` sesquilinear. The test function must therefore
# **always** be the second argument.


def scattering_forms(
    mesh_data: io.gmsh.MeshData, radius: float
) -> tuple[ufl.Form, ufl.Form, fem.FunctionSpace]:
    """Build the forms for the field scattered by sound-hard obstacles.

    The wavenumber, incident direction and polynomial degree are taken
    from the parameters set above.

    Args:
        mesh_data: Mesh and tags, as returned by :func:`create_mesh`.
        radius: Radius of the circular truncation boundary.

    Returns:
        Sesquilinear form, linear form, and the space they are posed on.
    """
    msh = mesh_data.mesh
    V = fem.functionspace(msh, ("Lagrange", degree))
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    n = ufl.FacetNormal(msh)
    d = ufl.as_vector(direction)
    ds = ufl.Measure("ds", domain=msh, subdomain_data=mesh_data.facet_tags)
    ds_obstacle = ds(mesh_data.physical_groups["obstacle"].tag)
    ds_radiating = ds(mesh_data.physical_groups["radiating"].tag)

    # A Constant, so the compiled form is independent of the radius
    beta = fem.Constant(msh, dtype(1j * k - 1 / (2 * radius)))
    a = (
        ufl.inner(ufl.grad(u), ufl.grad(v)) * ufl.dx
        - k**2 * ufl.inner(u, v) * ufl.dx
        - beta * ufl.inner(u, v) * ds_radiating
    )
    g = 1j * k * ufl.dot(d, n) * plane_wave(msh)
    L = -ufl.inner(g, v) * ds_obstacle
    return a, L, V


def factorisation(comm) -> str:
    """Choose the PETSc package that factorises the operator.

    MUMPS is preferred, then SuperLU_DIST, then the built-in PETSc
    factorisation, which runs on one process only.

    Args:
        comm: MPI communicator the solve runs on.

    Returns:
        Name of the factorisation package.
    """
    if PETSc.Sys.hasExternalPackage("mumps") and PETSc.IntType != np.int64:
        return "mumps"
    elif PETSc.Sys.hasExternalPackage("superlu_dist"):
        return "superlu_dist"
    elif comm.size > 1:
        raise RuntimeError("This demo requires a parallel LU solver.")
    else:
        return "petsc"


def solve_scattering(mesh_data: io.gmsh.MeshData, radius: float) -> fem.Function:
    """Solve for the field scattered by sound-hard obstacles.

    Args:
        mesh_data: Mesh and tags, as returned by :func:`create_mesh`.
        radius: Radius of the circular truncation boundary.

    Returns:
        Scattered field.
    """
    msh = mesh_data.mesh
    a, L, V = scattering_forms(mesh_data, radius)
    u_s = fem.Function(V, dtype=dtype, name="u_scattered")
    if petsc_is_complex:
        solver_type = factorisation(msh.comm)
        problem = LinearProblem(
            a,
            L,
            u=u_s,
            petsc_options_prefix="demo_helmholtz_",
            petsc_options={
                "ksp_type": "preonly",
                "pc_type": "lu",
                "pc_factor_mat_solver_type": solver_type,
                "ksp_error_if_not_converged": True,
            },
        )
        problem.solve()
    else:
        # Real PETSc cannot hold the complex operator: assemble a DOLFINx
        # CSR matrix and factorise it with SciPy
        A = fem.assemble_matrix(fem.form(a, dtype=dtype))
        A.scatter_reverse()
        b = fem.assemble_vector(fem.form(L, dtype=dtype))
        b.scatter_reverse(la.InsertMode.add)
        u_s.x.array[:] = scipy.sparse.linalg.spsolve(A.to_scipy(), b.array)

    return u_s


# ## Scattering by a circular cylinder
#
# The first case is a single sound-hard circular cylinder of radius $a$,
# with the domain truncated four wavelengths beyond it. Gmsh is
# initialised here, with its terminal output silenced, and finalised once
# the last mesh has been built.

# +
gmsh.initialize()
gmsh.option.setNumber("General.Terminal", 0)

cylinder_radius = 1.0
radius = cylinder_radius + 4 * wavelength
mesh_data = create_mesh([(0.0, 0.0, cylinder_radius)], radius)
u_s = solve_scattering(mesh_data, radius)
# -

# Scattering of a plane wave $e^{i k x}$ by a sound-hard circular
# cylinder has the classical series solution (Section 2.1.3 of
# {cite:t}`ihlenburg1998scattering`)
#
# $$
# u_{s}(r, \theta) = - \sum_{m=-\infty}^{\infty} i^{m}
# \frac{J_{m}^{\prime}(ka)}{H_{m}^{(1)\prime}(ka)} H_{m}^{(1)}(kr)
# e^{i m \theta},
# $$
#
# with $J_{m}$ the Bessel function of the first kind, $H^{(1)}_{m}$ the
# Hankel function of the first kind, which is the outgoing wave for the
# $e^{-i \omega t}$ convention used here, and a prime denoting
# differentiation with respect to the argument. Since $J_{-m} = (-1)^{m}
# J_{m}$, $H^{(1)}_{-m} = (-1)^{m} H^{(1)}_{m}$ and $i^{-m} = (-1)^{m}
# i^{m}$, the terms for $\pm m$ differ only in $e^{\pm i m \theta}$ and
# combine into $2 \cos(m \theta)$. The series is truncated ten terms
# beyond $ka$, after which the coefficients decay rapidly.


def mie_series(x, k: float, a: float):
    """Field scattered by a sound-hard cylinder, from a series solution.

    The cylinder is centred at the origin and the incident wave is a
    unit-amplitude plane wave travelling in the positive $x$-direction.

    Args:
        x: Points at which to evaluate the field, with shape
            ``(3, num_points)``.
        k: Wavenumber.
        a: Cylinder radius.

    Returns:
        Scattered field at ``x``.
    """
    r, theta = np.hypot(x[0], x[1]), np.arctan2(x[1], x[0])
    m = np.arange(int(k * a) + 11)
    c = 1j**m * scipy.special.jvp(m, k * a) / scipy.special.h1vp(m, k * a)
    c[1:] *= 2  # Combine the -m and m terms
    field = np.zeros_like(r, dtype=np.complex128)
    for m_i, c_i in zip(m, c, strict=True):
        field -= c_i * scipy.special.hankel1(m_i, k * r) * np.cos(m_i * theta)
    return field


# The series solution is interpolated into a higher-degree space and
# compared with the computed field. The error combines discretisation error
# with the larger error of the radiation condition, and reducing either
# alone does not help: halving the cell size, or moving $\Gamma_{R}$ from
# four to twelve wavelengths beyond the cylinder, leaves the error at
# $1.8 \times 10^{-2}$ (the larger domain carries more pollution error);
# doing both gives $3.4 \times 10^{-3}$.

# +
V_exact = fem.functionspace(mesh_data.mesh, ("Lagrange", degree + 2))
u_exact = fem.Function(V_exact, dtype=dtype, name="u_exact")
u_exact.interpolate(lambda x: mie_series(x, k, cylinder_radius).astype(dtype))


def relative_l2_error(u_h: fem.Function, u_ref: fem.Function) -> float:
    """Compute the relative $L^2$ error between two functions.

    Args:
        u_h: Approximate field.
        u_ref: Reference field.

    Returns:
        Relative error.
    """
    comm = u_ref.function_space.mesh.comm
    diff = u_h - u_ref
    error_form = fem.form(ufl.inner(diff, diff) * ufl.dx, dtype=dtype)
    norm_form = fem.form(ufl.inner(u_ref, u_ref) * ufl.dx, dtype=dtype)
    error = comm.allreduce(fem.assemble_scalar(error_form), MPI.SUM)
    norm = comm.allreduce(fem.assemble_scalar(norm_form), MPI.SUM)
    return float(np.sqrt(abs(error) / abs(norm)))


PETSc.Sys.Print(f"Relative L2 error in the scattered field: {relative_l2_error(u_s, u_exact):.2e}")
# -

# ## Focusing by a parabolic reflector
#
# Nothing in the solver is specific to a single obstacle, so the same
# code applies to a geometry for which no series solution is available.
# The reflector below is a chain of overlapping discs centred on the
# parabola $x = -y^2 / (4 f)$, which the Boolean cut fuses into a single
# scalloped obstacle. It is concave towards the incoming wave, so it acts
# as an acoustic mirror that reflects the wave back onto its focus
# $(-f, 0)$.

# +
focal_length = 1.5
half_aperture = 2.0  # Half-height of the reflector

y = np.linspace(-half_aperture, half_aperture, 13)
centres = np.column_stack((-(y**2) / (4 * focal_length), y))
# Over half the largest centre spacing, so neighbouring discs overlap
disc_radius = 0.6 * np.max(np.linalg.norm(np.diff(centres, axis=0), axis=1))
reflector = [(x_c, y_c, disc_radius) for x_c, y_c in centres]

radius = 3.5  # Four wavelengths beyond the focus
mesh_data = create_mesh(reflector, radius)
gmsh.finalize()

u_s = solve_scattering(mesh_data, radius)
# -

# The total field $u = u_{i} + u_{s}$ is the quantity of physical
# interest, and is interpolated into the space of the scattered field.

# +
msh = mesh_data.mesh
V = u_s.function_space
u = fem.Function(V, dtype=dtype, name="u_total")
u.interpolate(fem.Expression(u_s + plane_wave(msh), V.element.interpolation_points, dtype=dtype))
# -

# To quantify the focusing, the root-mean-square amplitude over a
# Gaussian window centred on the focus is normalised by the (unit)
# amplitude of the incident wave,
#
# $$
# G = \left( \frac{\int_{\Omega} w |u|^2 \, {\rm d} x}
# {\int_{\Omega} w \, {\rm d} x} \right)^{1/2}, \qquad
# w = e^{-|\boldsymbol{x} - \boldsymbol{x}_{f}|^2 / (2 \sigma^2)} .
# $$
#
# The window width $\sigma = \lambda / 2$ is comparable with the
# diffraction-limited spot size $\lambda f / D$ of a reflector of
# aperture $D$ (its full height, twice `half_aperture`). $G > 1$ means
# that the reflector concentrates sound at the focus.

# +
sigma = wavelength / 2
x_focus = ufl.as_vector((-focal_length, 0.0))
dx_focus = ufl.SpatialCoordinate(msh) - x_focus
w = ufl.exp(-ufl.dot(dx_focus, dx_focus) / (2 * sigma**2))
intensity_form = fem.form(w * ufl.inner(u, u) * ufl.dx, dtype=dtype)
weight_form = fem.form(w * ufl.dx, dtype=dtype)
intensity = msh.comm.allreduce(fem.assemble_scalar(intensity_form), MPI.SUM)
weight = msh.comm.allreduce(fem.assemble_scalar(weight_form), MPI.SUM)
PETSc.Sys.Print(f"Amplitude gain at the focus: {np.sqrt(abs(intensity) / abs(weight)):.2f}")
# -

# The total field is saved in VTKHDF format, for visualisation with,
# e.g., ParaView. A VTKHDF dataset holds one value per mesh node and is
# real-valued, so the real and imaginary parts are written as the two
# components of a vector field, whose magnitude is the amplitude $|u|$.
#
# The field is first interpolated into the Lagrange space of the mesh's
# coordinate element, whose degrees-of-freedom are the mesh nodes, and
# its values are put in node order through the two dofmaps. Each process
# writes the nodes it owns. This output requires DOLFINx to be built
# with HDF5.

# +
results = Path("out_helmholtz")
results.mkdir(exist_ok=True)

if has_hdf5:
    cmap = msh.geometry.cmaps[0]
    element = basix.ufl.element(
        "Lagrange",
        msh.basix_cell(),
        cmap.degree,
        lagrange_variant=basix.LagrangeVariant(cmap.variant),
        dtype=default_real_type,
    )
    u_nodes = fem.Function(fem.functionspace(msh, element), dtype=dtype)
    u_nodes.interpolate(u)

    u_cells = u_nodes.x.array[u_nodes.function_space.dofmap.list]
    values = np.zeros((msh.geometry.x.shape[0], 2), dtype=default_real_type)
    values[msh.geometry.dofmaps[0]] = np.stack((u_cells.real, u_cells.imag), axis=-1)

    num_nodes_owned = msh.geometry.index_map().size_local
    filename = results / "u_total.vtkhdf"
    io.vtkhdf.write_mesh(filename, msh)
    io.vtkhdf.write_point_data(filename, msh, values[:num_nodes_owned].reshape(-1), 0.0)
# -

# Finally, the real part of the total field is plotted, with the wave
# arriving from the left. Upstream of the reflector the incident and
# reflected fields interfere and the reflected field concentrates near
# the focus, while downstream the reflector casts a shadow. The colour
# scale is clipped at $\pm 2$, so the focal spot saturates it.

if pyvista is not None:
    cells, cell_types, x = plot.vtk_mesh(V)
    grid = pyvista.UnstructuredGrid(cells, cell_types, x)
    grid.point_data["u"] = u.x.array.real
    plotter = pyvista.Plotter()
    plotter.add_mesh(grid, cmap="RdBu_r", clim=(-2, 2), show_scalar_bar=True)
    plotter.view_xy()
    if pyvista.OFF_SCREEN:
        plotter.screenshot(results / "u_total.png", window_size=[800, 800])
    else:
        plotter.show()

# ## Solving without a direct factorisation
#
# Sparse LU factors fill in quickly in three dimensions. Krylov methods
# avoid this, but standard multigrid and incomplete factorisations struggle
# with the indefinite Helmholtz operator {cite}`gander2019helmholtz`:
# unpreconditioned GMRES takes about 3000 iterations on the reflector
# problem.
#
# Overlapping Schwarz {cite}`dolean2015ddm` solves a Helmholtz problem on
# each overlapping subdomain $\Omega_i$,
#
# $$
# M^{-1} = \sum_i R_i^{T} D_i A_i^{-1} R_i,
# $$
#
# where $R_i$ restricts to the degrees of freedom of $\Omega_i$, $A_i$ is
# the Helmholtz operator on $\Omega_i$ with a transmission condition on its
# artificial interface $\Gamma_i = \partial \Omega_i \setminus \partial
# \Omega$, and the diagonal $D_i$, with entries 0 or 1 here, form a
# partition of unity, $\sum_i R_i^{T} D_i R_i = I$.
#
# **Transmission condition.** A Dirichlet condition on $\Gamma_i$ reflects
# outgoing waves, and is nearly singular when $k^2$ is near a subdomain
# Dirichlet eigenvalue. Optimised restricted additive Schwarz (ORAS)
# {cite}`stcyr2007oras` instead uses the impedance condition of Després
# {cite}`despres1990helmholtz`, which is the outer boundary condition
# without its curvature term,
#
# $$
# \frac{\partial u}{\partial n} - i k u = 0 \quad \text{on } \Gamma_i.
# $$
#
# **Coarse space.** One-level Schwarz couples only neighbouring subdomains,
# so its iterations grow with their number; a coarse solve couples them
# globally. The discrete Dirichlet-to-Neumann (DtN) operator
# {cite}`nataf2011dtn,conen2014dtn` of a subdomain is the Schur complement
# on $\Gamma_i$ of its operator with the natural condition there,
#
# $$
# S_i = A_{\Gamma \Gamma} - A_{\Gamma I} A_{II}^{-1} A_{I \Gamma},
# $$
#
# where $I$ denotes the remaining degrees of freedom. Eigenmodes of
# $S_i g = \lambda M_{\Gamma} g$, where $M_{\Gamma}$ is the interface mass
# matrix, are selected using $\operatorname{Re} \lambda < k^{4/3}$, a
# threshold {cite:t}`bootland2021dtn` found effective for homogeneous
# problems on the unit square. Since $\lambda$ and $k$ both scale as one
# over length but $k^{4/3}$ does not, we apply the rule to the domain
# rescaled to unit diameter: for diameter $L$ it reads $\operatorname{Re}
# \lambda < k^{4/3} L^{1/3}$. We extend the modes by a local Helmholtz
# solve and weight them by the partition of unity. A local SVD removes
# dependencies introduced by the weights. The extension solves with
# $A_{II}$, the operator with a Dirichlet condition on $\Gamma_i$, and so
# breaks down when $k^2$ is near one of its eigenvalues, the problem that
# impedance transmission avoids in the local solves. The retained basis
# vectors form the columns of $Z$, and the coarse correction is applied
# by adapted deflation, as with ORAS in {cite:t}`bootland2021comparison`,
#
# $$
# M_{2}^{-1} = Q + M^{-1} (I - A Q), \qquad Q = Z E^{-1} Z^{*},
# \qquad E = Z^{*} A Z .
# $$
#
# As $A$ is indefinite, $E$ is not guaranteed to be invertible either.
#
# ## Subdomains in parallel
#
# Each process partitions its cells on {py:data}`MPI.COMM_SELF
# <mpi4py.MPI.COMM_SELF>`, grows each part by one cell layer, and assembles
# the local operators on separate meshes. The overlap between processes is
# the ghost layer of {py:attr}`GhostMode.shared_facet
# <dolfinx.mesh.GhostMode>`; a forward scatter supplies the ghost values
# for $R_i$. $D_i$ gives each owned degree of freedom to the first local
# subdomain whose part, before growing, holds it. A retained degree of
# freedom can lie on $\Gamma_i$ where the available ghost cells do not
# cover its full neighbourhood. The weights still sum to one for every
# degree of freedom, and $R_i^T D_i$ needs no communication. Each process
# holds its subdomains' columns of $Z$, and only the coarse matrix and
# right-hand side are summed across processes.
#
# The Krylov solves use complex PETSc in parallel, with a Python
# preconditioner, and SciPy in serial, which also works with real PETSc;
# the demo runs whichever are available. SciPy tests the true residual,
# PETSc's left-preconditioned GMRES the preconditioned one.

# +
if not (has_parmetis or has_ptscotch or has_kahip):
    PETSc.Sys.Print("The solver below needs DOLFINx built with a graph partitioner")
    sys.exit(0)

subdomains_per_process = 4
overlap = 1  # Cell layers
coarse_threshold = k ** (4 / 3) * (2 * radius) ** (1 / 3)
iteration_limit = 500
restart = 100
tolerance = np.sqrt(np.finfo(dtype).eps)
# -


class Subdomain(typing.NamedTuple):
    """Local operators and maps for the Schwarz and DtN solves."""

    dofs: np.ndarray  # Subdomain-to-process degree-of-freedom map
    weight: np.ndarray  # Mask selecting the entries kept by restricted Schwarz
    interface: np.ndarray
    interior: np.ndarray
    neumann: scipy.sparse.csc_matrix
    mass: scipy.sparse.csc_matrix
    impedance: scipy.sparse.linalg.SuperLU
    interior_lu: scipy.sparse.linalg.SuperLU


def partition_local_cells(msh: mesh.Mesh, num_parts: int, layers: int):
    """Partition local cells and grow the parts by vertex adjacency.

    Returns:
        For each part, its cells before and after growing.
    """
    topology = msh.topology
    tdim = topology.dim
    # Process-local vertex indices are unique on MPI.COMM_SELF
    c_to_v = topology.connectivity(tdim, 0)
    vertices = c_to_v.array.astype(np.int64)
    cells = graph.adjacencylist(vertices.reshape(c_to_v.num_nodes, -1))
    dual = mesh.build_dual_graph(MPI.COMM_SELF, topology.cell_type, cells)
    # With ghosting disabled there is exactly one destination per cell.
    parts = graph.partition(MPI.COMM_SELF, num_parts, dual).array

    partition = []
    for i in range(num_parts):
        core = grown = np.flatnonzero(parts == i).astype(np.int32)
        for _ in range(layers):
            incident = mesh.compute_incident_entities(topology, grown, tdim, 0)
            grown = mesh.compute_incident_entities(topology, incident, 0, tdim)
        partition.append((core, grown))
    return partition


def subdomain_mesh(msh: mesh.Mesh, cells):
    """Copy the selected cells onto a mesh on ``MPI.COMM_SELF``.

    Returns:
        The subdomain mesh, and for each of its input nodes the
        geometry node of ``msh`` it copies.
    """
    geometry_dofmap = msh.geometry.dofmaps[0][cells]
    nodes, local = np.unique(geometry_dofmap, return_inverse=True)
    parent_domain = msh.ufl_domain()
    assert parent_domain is not None
    domain = ufl.Mesh(parent_domain.ufl_coordinate_element())
    sub_msh = mesh.create_mesh(
        MPI.COMM_SELF,
        local.reshape(geometry_dofmap.shape).astype(np.int64),
        domain,
        msh.geometry.x[nodes, : msh.geometry.dim],
    )
    return sub_msh, nodes


def subdomain_facet_tags(msh: mesh.Mesh, tags: mesh.MeshTags, cells, sub_msh: mesh.Mesh, nodes):
    """Transfer the facet tags of ``msh`` to a subdomain mesh.

    A tagged facet is on the boundary of ``msh``, so it has one cell,
    and it belongs to the subdomain when that cell does. Its geometry
    nodes, renumbered as input nodes of the subdomain mesh, identify it
    there.
    """
    fdim = msh.topology.dim - 1
    f_to_c = msh.topology.connectivity(fdim, fdim + 1)
    cell_map = msh.topology.index_map(fdim + 1)
    in_subdomain = np.zeros(cell_map.size_local + cell_map.num_ghosts, dtype=bool)
    in_subdomain[cells] = True
    keep = in_subdomain[f_to_c.array[f_to_c.offsets[tags.indices]]]
    facet_nodes = mesh.entities_to_geometry(msh, fdim, tags.indices[keep])
    entities = np.searchsorted(nodes, facet_nodes).astype(np.int64)
    entities, values = io.distribute_entity_data(sub_msh, fdim, entities, tags.values[keep])
    sub_msh.topology.create_connectivity(fdim, fdim + 1)
    return mesh.meshtags_from_entities(
        sub_msh, fdim, graph.adjacencylist(entities), values.astype(np.int32)
    )


def build_subdomains(mesh_data: io.gmsh.MeshData, V: fem.FunctionSpace, radius: float):
    """Assemble local operators and compute their partition weights."""
    msh = mesh_data.mesh
    fdim = msh.topology.dim - 1
    tags = mesh_data.facet_tags
    assert tags is not None, "Facet tags are missing"
    radiating_tag = mesh_data.physical_groups["radiating"].tag
    radiation_marker, interface_marker = 1, 2
    index_map = V.dofmap.index_map
    claimed = np.zeros(index_map.size_local + index_map.num_ghosts, dtype=bool)

    subdomains = []
    for core, cells in partition_local_cells(msh, subdomains_per_process, overlap):
        sub_msh, nodes = subdomain_mesh(msh, cells)

        # Boundary facets of the subdomain that are not on the boundary
        # of the domain form the artificial interface
        physical = subdomain_facet_tags(msh, tags, cells, sub_msh, nodes)
        boundary = mesh.exterior_facet_indices(sub_msh.topology)
        interface_facets = np.setdiff1d(boundary, physical.indices)
        radiating_facets = physical.indices[physical.values == radiating_tag]
        marked = np.union1d(radiating_facets, interface_facets)
        values = np.where(np.isin(marked, interface_facets), interface_marker, radiation_marker)
        facet_tags = mesh.meshtags(sub_msh, fdim, marked, values.astype(np.int32))

        V_sub = fem.functionspace(sub_msh, ("Lagrange", degree))
        u, v = ufl.TrialFunction(V_sub), ufl.TestFunction(V_sub)
        ds = ufl.Measure("ds", domain=sub_msh, subdomain_data=facet_tags)
        beta = fem.Constant(sub_msh, dtype(1j * k - 1 / (2 * radius)))
        mass = ufl.inner(u, v)
        a = (ufl.inner(ufl.grad(u), ufl.grad(v)) - k**2 * mass) * ufl.dx
        a -= beta * mass * ds(radiation_marker)
        m = mass * ds(interface_marker)
        A = fem.assemble_matrix(fem.form(a, dtype=dtype)).to_scipy().tocsc()
        M = fem.assemble_matrix(fem.form(m, dtype=dtype)).to_scipy().tocsc()

        # A subdomain cell keeps its parent's vertex order, and Lagrange
        # dofmaps are permuted to the reference cell, so the two cell
        # dofmaps list the same degrees-of-freedom in the same order.
        parent = cells[sub_msh.topology.original_cell_index]
        dofs = np.empty(V_sub.dofmap.index_map.size_local, dtype=np.int32)
        dofs[V_sub.dofmap.list] = V.dofmap.list[parent]
        interface = np.sort(fem.locate_dofs_topological(V_sub, fdim, interface_facets))
        interior = np.setdiff1d(np.arange(dofs.size), interface)
        # Give each owned degree of freedom to its first core.
        in_core = np.isin(dofs, V.dofmap.list[core])
        weight = in_core & (dofs < index_map.size_local) & ~claimed[dofs]
        claimed[dofs[weight]] = True
        subdomains.append(
            Subdomain(
                dofs=dofs,
                weight=weight,
                interface=interface,
                interior=interior,
                neumann=A,
                mass=M,
                impedance=scipy.sparse.linalg.splu((A - 1j * k * M).tocsc()),
                interior_lu=scipy.sparse.linalg.splu(A[interior][:, interior].tocsc()),
            )
        )
    return subdomains


def schwarz(subdomains, scatter, num_owned: int):
    """Return the restricted additive Schwarz preconditioner."""

    def apply(r_owned):
        r = scatter(r_owned)
        z = np.zeros(num_owned, dtype=dtype)
        for s in subdomains:
            local = s.impedance.solve(r[s.dofs])
            z[s.dofs[s.weight]] = local[s.weight]
        return z

    return apply


def dtn_coarse_space(subdomains, num_owned: int, threshold: float):
    """Build a basis from the weighted extensions of interface modes.

    Returns:
        Sparse matrix whose columns are this process's coarse basis
        vectors, restricted to its owned degrees-of-freedom.
    """
    blocks = [scipy.sparse.csc_matrix((num_owned, 0), dtype=dtype)]
    for s in subdomains:
        interface, interior = s.interface, s.interior
        extension = -s.interior_lu.solve(s.neumann[interior][:, interface].toarray())
        S = s.neumann[interface][:, interface].toarray()
        S += s.neumann[interface][:, interior] @ extension
        mass = s.mass[interface][:, interface].toarray()
        if s.neumann.imag.count_nonzero() == 0:
            # No radiation facets: S is real symmetric, M_Gamma SPD
            eigenvalues, modes = scipy.linalg.eigh((S + S.conj().T) / 2, mass)
        else:
            eigenvalues, modes = scipy.linalg.eig(S, mass)
        traces = modes[:, eigenvalues.real < threshold]
        local = np.empty((s.dofs.size, traces.shape[1]), dtype=dtype)
        local[interface] = traces
        local[interior] = extension @ traces

        # Disjoint masks allow the rank to be determined locally.
        weighted = local[s.weight]
        basis, singular_values, _ = scipy.linalg.svd(weighted, full_matrices=False)
        if singular_values.size == 0:
            continue
        rank_tolerance = (
            max(weighted.shape) * np.finfo(singular_values.dtype).eps * singular_values[0]
        )
        modes = basis[:, singular_values > rank_tolerance]
        rows = np.repeat(s.dofs[s.weight], modes.shape[1])
        cols = np.tile(np.arange(modes.shape[1]), modes.shape[0])
        blocks.append(
            scipy.sparse.csc_matrix(
                (modes.ravel(), (rows, cols)), shape=(num_owned, modes.shape[1])
            )
        )
    return scipy.sparse.hstack(blocks, format="csc")


def two_level(Z, matvec, one_level, comm):
    """Factorise ``Z* A Z`` and return the deflated preconditioner."""
    num_owned, num_columns = Z.shape
    offsets = np.cumsum([0, *comm.allgather(num_columns)])
    offset, size = offsets[comm.rank], offsets[-1]
    if size == 0:
        return one_level, size

    Z_adjoint = Z.conj().T.tocsr()
    rows = slice(offset, offset + num_columns)
    E = np.zeros((size, size), dtype=dtype)
    empty = np.zeros(num_owned, dtype=dtype)
    for rank, (start, stop) in enumerate(pairwise(offsets)):
        for j in range(start, stop):
            # All ranks apply A, and each fills its own rows of E.
            z = Z[:, j - start].toarray().ravel() if rank == comm.rank else empty
            E[rows, j] = Z_adjoint @ matvec(z)
    factorised = scipy.linalg.lu_factor(comm.allreduce(E, MPI.SUM))

    def apply(r_owned):
        rhs = np.zeros(size, dtype=dtype)
        rhs[rows] = Z_adjoint @ r_owned
        y = scipy.linalg.lu_solve(factorised, comm.allreduce(rhs, MPI.SUM))
        z = Z @ y[rows]
        return z + one_level(r_owned - matvec(z))

    return apply, size


class SchwarzPreconditioner:
    """Adapt a preconditioner on owned entries to a PETSc Python PC."""

    def __init__(self, apply):
        """Store the preconditioner acting on owned entries."""
        self._apply = apply

    def apply(self, pc, x, y):  # noqa: D102 (PETSc interface)
        y.array_w[:] = self._apply(x.array_r)


def petsc_backend(a: ufl.Form, L: ufl.Form, comm):
    """Assemble a PETSc operator for mat-vecs, LU and GMRES."""
    A = fem_petsc.assemble_matrix(fem.form(a, dtype=dtype))
    A.assemble()
    rhs = fem_petsc.assemble_vector(fem.form(L, dtype=dtype))
    rhs.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
    x_vec, y_vec = A.createVecRight(), A.createVecLeft()

    def matvec(x_owned):
        x_vec.array_w[:] = x_owned
        A.mult(x_vec, y_vec)
        return y_vec.array_r.copy()

    def solve(preconditioner):
        x = rhs.duplicate()
        ksp = PETSc.KSP().create(comm)  # type: ignore[arg-type]
        ksp.setOperators(A)
        pc = ksp.getPC()
        if preconditioner is None:
            ksp.setType("preonly")
            pc.setType("lu")
            pc.setFactorSolverType(factorisation(comm))
        else:
            ksp.setType("gmres")
            ksp.setGMRESRestart(restart)
            ksp.setTolerances(rtol=float(tolerance), max_it=iteration_limit)
            pc.setType("python")
            pc.setPythonContext(SchwarzPreconditioner(preconditioner))
        try:
            ksp.solve(rhs, x)
            solution = x.array_r.copy()
            iterations = (
                ksp.getIterationNumber()
                if preconditioner is not None and ksp.is_converged
                else None
            )
            return solution, iterations
        finally:
            if preconditioner is not None:
                pc.setPythonContext(None)
            ksp.destroy()
            x.destroy()

    return matvec, solve


def scipy_backend(a: ufl.Form, L: ufl.Form):
    """Assemble a serial SciPy operator for mat-vecs, LU and GMRES."""
    A = fem.assemble_matrix(fem.form(a, dtype=dtype))
    A.scatter_reverse()
    rhs = fem.assemble_vector(fem.form(L, dtype=dtype))
    rhs.scatter_reverse(la.InsertMode.add)
    operator = A.to_scipy()

    def matvec(x_owned):
        return operator @ x_owned

    def solve(preconditioner):
        if preconditioner is None:
            return scipy.sparse.linalg.spsolve(operator.tocsc(), rhs.array), None

        residuals: list[float] = []
        x, info = scipy.sparse.linalg.gmres(
            operator,
            rhs.array,
            M=scipy.sparse.linalg.LinearOperator(
                operator.shape, preconditioner, dtype=operator.dtype
            ),
            restart=restart,
            maxiter=max(iteration_limit // restart, 1),
            rtol=tolerance,
            callback=residuals.append,
            callback_type="pr_norm",
        )
        return x, len(residuals) if info == 0 else None

    return matvec, solve


# +
comm = msh.comm
tdim = msh.topology.dim
for pair in ((tdim, 0), (0, tdim), (tdim - 1, tdim), (tdim, tdim - 1)):
    msh.topology.create_connectivity(*pair)

a, L, V = scattering_forms(mesh_data, radius)
index_map = V.dofmap.index_map
num_owned = index_map.size_local
ghosted = la.vector(index_map, 1, dtype=dtype)


def scatter(x_owned):
    """Return the owned and ghost entries after a forward scatter."""
    ghosted.array[:num_owned] = x_owned
    ghosted.scatter_forward()
    return ghosted.array


backends = {}
if petsc_is_complex:
    backends["PETSc"] = petsc_backend(a, L, comm)
if comm.size == 1:
    backends["SciPy"] = scipy_backend(a, L)
matvec, _ = next(iter(backends.values()))

# Report the elapsed time of the slowest process.
start = time.perf_counter()
subdomains = build_subdomains(mesh_data, V, radius)
one_level = schwarz(subdomains, scatter, num_owned)
subdomain_time = comm.allreduce(time.perf_counter() - start, MPI.MAX)

start = time.perf_counter()
Z = dtn_coarse_space(subdomains, num_owned, coarse_threshold)
two_level_apply, coarse_size = two_level(Z, matvec, one_level, comm)
coarse_time = comm.allreduce(time.perf_counter() - start, MPI.MAX)


def global_norm(x):
    """Compute the global Euclidean norm from the owned entries."""
    return np.sqrt(comm.allreduce(float(np.vdot(x, x).real), MPI.SUM))


reference = u_s.x.array[:num_owned]
norm = global_norm(reference)
num_subdomains = comm.allreduce(len(subdomains), MPI.SUM)
PETSc.Sys.Print(
    f"\n{num_subdomains} subdomains over {comm.size} process(es), "
    f"{coarse_size} coarse modes, {index_map.size_global} degrees-of-freedom"
)
PETSc.Sys.Print(f"setup: subdomains {subdomain_time:.2f} s, coarse space {coarse_time:.2f} s")
PETSc.Sys.Print(f"{'solver':<24}{'backend':>8}{'iterations':>12}{'solve (s)':>11}{'error':>10}")

for label, preconditioner in (
    ("direct (LU)", None),
    ("one-level (ORAS)", one_level),
    ("two-level (ORAS + DtN)", two_level_apply),
):
    for name, (_, solve) in backends.items():
        start = time.perf_counter()
        solution, iterations = solve(preconditioner)
        elapsed = comm.allreduce(time.perf_counter() - start, MPI.MAX)
        error = global_norm(solution - reference) / norm
        count = "--" if iterations is None else str(iterations)
        PETSc.Sys.Print(f"{label:<24}{name:>8}{count:>12}{elapsed:>11.2f}{error:>10.1e}")
# -

# ORAS cuts the iterations from thousands to tens. Excluding setup, both
# Schwarz solves take less time than the LU solve with four subdomains.
# One-level iterations grow with the number of subdomains, and the DtN
# space keeps two-level iterations nearly constant (SciPy, one process,
# varying `subdomains_per_process`):
#
# | subdomains | coarse modes | one-level | two-level |
# | ---------- | ------------ | --------- | --------- |
# | 4          | 362          | 23        | 5         |
# | 8          | 679          | 32        | 6         |
# | 16         | 1215         | 48        | 7         |
# | 32         | 1903         | 66        | 7         |
#
# This agrees with {cite:t}`bootland2021dtn`, who report nearly constant
# two-level counts for a homogeneous waveguide. With the unscaled
# threshold $k^{4/3}$ the coarse space is about two thirds the size, and
# two-level counts grow from 6 to 16. The coarse setup, the local
# eigenproblems and $E$, takes 1.9 s at 4 subdomains and 3.9 s at 32,
# more than the LU solve at this size; it pays off when it is reused
# across right-hand sides, or when the factors no longer fit in memory.
#
# The transmission condition matters too. With 16 subdomains, one-level
# ORAS takes 48 iterations, against 366 with Dirichlet transmission; with
# two cell layers of overlap, 44 against about 3000, as many as
# unpreconditioned GMRES.

# ## References
# ```{bibliography}
# :filter: docname in docnames
# ```
