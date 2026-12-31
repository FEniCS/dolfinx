# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: light
#       format_version: '1.5'
#       jupytext_version: 1.13.6
# ---

# # Helmholtz equation: a two-level overlapping Schwarz solver
#
# Copyright (C) 2018-2026 Samuel Groth, Jørgen S. Dokken and Garth N.
# Wells
#
# ```{admonition} Download sources
# :class: download
# * {download}`Python script <./demo_helmholtz_schwarz.py>`
# * {download}`Jupyter notebook <./demo_helmholtz_schwarz.ipynb>`
# ```
#
# This demo illustrates how to:
# - Build an overlapping Schwarz preconditioner from subdomain meshes,
#   using the ghost cells of a distributed mesh as the overlap between
#   processes
# - Use impedance transmission conditions between subdomains (optimised
#   restricted additive Schwarz)
# - Build a Dirichlet-to-Neumann coarse space and apply it by adapted
#   deflation
# - Solve with PETSc's GMRES and a Python preconditioner, or, in a DOLFINx
#   build with real PETSc scalars, with SciPy's GMRES
#
# The demo requires Gmsh and DOLFINx built with a graph partitioner.
#
# ## Problem definition
#
# The problem is the focusing of a plane wave by a parabolic reflector,
# from the {doc}`Helmholtz scattering demo <demo_helmholtz>`, which
# derives the formulation. An incident wave $u_{i} = e^{i k
# \boldsymbol{d} \cdot \boldsymbol{x}}$ of wavenumber $k$ and direction
# $\boldsymbol{d}$ strikes a sound-hard obstacle with boundary $\Gamma$,
# and the domain $\Omega$ is truncated at a circle $\Gamma_{R}$ of radius
# $R$. The scattered field $u_{s} \in V = H^1(\Omega)$ satisfies
#
# $$
# \int_{\Omega} \left( \nabla u_{s} \cdot \nabla \bar{v} - k^2 u_{s}
# \bar{v} \right) \, {\rm d} x - \int_{\Gamma_{R}} \left(i k -
# \frac{1}{2R} \right) u_{s} \bar{v} \, {\rm d} s = - \int_{\Gamma} i k
# (\boldsymbol{d} \cdot \boldsymbol{n}) u_{i} \bar{v} \, {\rm d} s
# \quad \forall v \in V.
# $$
#
# ## Method
#
# The scattering demo factorises the operator directly, but sparse LU
# factors fill in quickly in three dimensions. Krylov methods avoid this,
# but standard multigrid and incomplete factorisations struggle with the
# indefinite Helmholtz operator {cite}`gander2019helmholtz`:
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
# **Coarse space.** One-level Schwarz couples neighbouring subdomains, so
# its iteration count can grow with their number. A coarse solve couples
# them globally. The discrete Dirichlet-to-Neumann (DtN) operator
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
# dependencies introduced by the weights. The extension uses $A_{II}$
# with a Dirichlet condition on $\Gamma_i$, which can become singular at
# resonance. Away from the radiation boundary, resonance occurs when
# $k^2$ equals a generalised eigenvalue of the local stiffness and volume
# mass matrices restricted to $I$. The retained basis vectors form the
# columns of $Z$, and the coarse correction is applied
# by adapted deflation, as with ORAS in {cite:t}`bootland2021comparison`,
#
# $$
# M_{2}^{-1} = Q + M^{-1} (I - A Q), \qquad Q = Z E^{-1} Z^{*},
# \qquad E = Z^{*} A Z .
# $$
#
# As $A$ is indefinite, $E$ is not guaranteed to be invertible either.
#
# ## Implementation
#
# We start by importing the necessary modules.

# +
import sys
import time
import typing
import warnings

from mpi4py import MPI
from petsc4py import PETSc

import gmsh
import numpy as np
import scipy.linalg
import scipy.sparse.linalg

import ufl
from dolfinx import (
    default_real_type,
    default_scalar_type,
    fem,
    graph,
    has_kahip,
    has_parmetis,
    has_ptscotch,
    io,
    la,
    mesh,
)
from dolfinx.fem import petsc as fem_petsc

# -

# The forms are complex-valued whatever scalar type PETSc was built with,
# because the scalar type of a form is fixed when it is compiled (see the
# {doc}`scattering demo <demo_helmholtz>`). The Krylov solves use PETSc
# when PETSc itself is complex, and SciPy otherwise, which limits the
# demo to a single process.

# +
# Complex scalar type at DOLFINx's precision
dtype = np.complex64 if default_real_type == np.float32 else np.complex128
petsc_is_complex = np.issubdtype(default_scalar_type, np.complexfloating)
if not petsc_is_complex and MPI.COMM_WORLD.size > 1:
    PETSc.Sys.Print("PETSc is configured with real scalars: this demo runs in serial only")
    sys.exit(0)
if not (has_parmetis or has_ptscotch or has_kahip):
    PETSc.Sys.Print("This demo needs DOLFINx built with a graph partitioner")
    sys.exit(0)
# -

# The discretisation is that of the scattering demo: quadratic Lagrange
# elements with twelve nodes per wavelength away from the obstacle.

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

    The mesh is ghosted by a layer of cells, which the Schwarz
    preconditioner uses as the overlap between processes.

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


# ## Forms
#
# The incident wave and the forms are as in the scattering demo.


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


# The tagged boundaries carry the two surface terms of the form. Note the
# use of {py:func}`ufl.inner` rather than {py:func}`ufl.dot` or ``*``:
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


# ## Mesh
#
# The reflector is a chain of overlapping discs centred on the
# parabola $x = -y^2 / (4 f)$, which the Boolean cut fuses into a single
# scalloped obstacle. It is concave towards the incoming wave, so it acts
# as an acoustic mirror that reflects the wave back onto its focus
# $(-f, 0)$.

# +
gmsh.initialize()
gmsh.option.setNumber("General.Terminal", 0)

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
msh = mesh_data.mesh
# -

# ## Subdomains
#
# The subdomains come from the mesh distribution. Each process
# partitions the cells it holds, grows each part into an overlapping
# subdomain and copies it onto a mesh of its own, on which the local
# operators are assembled like those of any other problem. The overlap
# between processes is the ghost layer of {py:attr}`GhostMode.shared_facet
# <dolfinx.mesh.GhostMode>`, so a subdomain may contain ghost cells.
#
# The parameters of the solver are the number of subdomains on each
# process, the overlap, the selection threshold for the coarse space, and
# the GMRES settings.

# +
subdomains_per_process = 4
overlap = 1  # Cell layers
coarse_threshold = k ** (4 / 3) * (2 * radius) ** (1 / 3)
iteration_limit = 500
restart = 100
tolerance = np.sqrt(np.finfo(dtype).eps)
radiation_marker, interface_marker = 1, 2  # Subdomain facet tags
# -

# Each subdomain keeps its map into the process's degrees of freedom,
# its partition-of-unity weights, its factorised ORAS operator, and the
# matrices the coarse space is built from.


class Subdomain(typing.NamedTuple):
    """Local operators and maps for the Schwarz and DtN solves."""

    dofs: np.ndarray  # Subdomain-to-process degree-of-freedom map
    weight: np.ndarray  # Mask selecting the entries kept by restricted Schwarz
    interface: np.ndarray
    neumann: scipy.sparse.csc_matrix
    mass: scipy.sparse.csc_matrix
    impedance: scipy.sparse.linalg.SuperLU


# The cells a process holds are partitioned on {py:data}`MPI.COMM_SELF
# <mpi4py.MPI.COMM_SELF>`, and each part is grown by layers of cells
# sharing a vertex with it. A degree of freedom on the boundary of a
# part then lies inside the grown subdomain, away from its artificial
# interface, unless the process does not hold all the cells around it.


def partition_local_cells(msh: mesh.Mesh, num_parts: int, layers: int):
    """Partition local cells and grow the parts by vertex adjacency.

    Returns:
        For each part, its cells before and after growing.
    """
    topology = msh.topology
    tdim = topology.dim
    topology.create_connectivity(tdim, 0)
    topology.create_connectivity(0, tdim)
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


# A subdomain's cells are copied onto a mesh on `MPI.COMM_SELF`, and the
# facet tags carried over through their geometry nodes. The boundary
# facets of the subdomain mesh that carry no tag form the artificial
# interface $\Gamma_i$.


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
    msh.topology.create_connectivity(fdim, fdim + 1)
    msh.topology.create_connectivity(fdim + 1, fdim)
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


# On a subdomain, the Neumann matrix $A$ is the Helmholtz operator with
# the radiation condition on $\Gamma_{R}$ and the natural condition on
# $\Gamma_i$; the obstacle is sound-hard, so it contributes nothing. With
# the interface mass matrix $M_{\Gamma}$, the impedance condition gives
# the ORAS local operator $A_i = A - i k M_{\Gamma}$, and $A$ itself
# gives the DtN operator.


def local_operators(sub_msh: mesh.Mesh, facet_tags: mesh.MeshTags, radius: float):
    """Assemble the Neumann and interface mass matrices of a subdomain.

    The wavenumber, polynomial degree and facet markers are taken from
    the parameters set above.

    Returns:
        The subdomain's function space, Neumann matrix and interface
        mass matrix.
    """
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
    return V_sub, A, M


# A subdomain's degrees of freedom are mapped to the process's through
# the parent of each subdomain cell, without matching coordinates. $D_i$
# gives each owned degree of freedom to the first subdomain whose part,
# before growing, holds it. The weights sum to one for every degree of
# freedom, although a retained degree of freedom can lie on $\Gamma_i$
# where the process's ghost cells do not cover its full neighbourhood.


def build_subdomains(mesh_data: io.gmsh.MeshData, V: fem.FunctionSpace, radius: float):
    """Build the subdomains of the cells this process holds.

    The number of subdomains, the overlap, the wavenumber and the
    facet markers are taken from the parameters set above.

    Returns:
        The process's subdomains.
    """
    msh = mesh_data.mesh
    fdim = msh.topology.dim - 1
    tags = mesh_data.facet_tags
    assert tags is not None, "Facet tags are missing"
    radiating_tag = mesh_data.physical_groups["radiating"].tag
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
        V_sub, A, M = local_operators(sub_msh, facet_tags, radius)

        # A subdomain cell keeps its parent's vertex order, and Lagrange
        # dofmaps are permuted to the reference cell, so the two cell
        # dofmaps list the same degrees-of-freedom in the same order.
        parent = cells[sub_msh.topology.original_cell_index]
        dofs = np.empty(V_sub.dofmap.index_map.size_local, dtype=np.int32)
        dofs[V_sub.dofmap.list] = V.dofmap.list[parent]
        interface = np.sort(fem.locate_dofs_topological(V_sub, fdim, interface_facets))
        # Give each owned degree of freedom to its first core.
        in_core = np.isin(dofs, V.dofmap.list[core])
        weight = in_core & (dofs < index_map.size_local) & ~claimed[dofs]
        claimed[dofs[weight]] = True
        subdomains.append(
            Subdomain(
                dofs=dofs,
                weight=weight,
                interface=interface,
                neumann=A,
                mass=M,
                impedance=scipy.sparse.linalg.splu(A - 1j * k * M),
            )
        )
    return subdomains


# ## One-level preconditioner
#
# The two parallel operations in $R_i^{T} D_i A_i^{-1} R_i$ are ones a
# distributed vector already provides: $R_i$ reads the owned and ghost
# entries after a forward scatter, and $R_i^{T} D_i$ keeps owned entries
# only, each from one of the process's subdomains, so it needs no
# communication. The facet ghost layer may omit cells that share only
# a vertex with an owned cell. Near a process boundary, an owned degree
# of freedom can therefore lie on the artificial interface of the
# subdomain that supplies its value.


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


# ## Coarse space
#
# On each subdomain the Schur complement $S_i$ is formed from the Neumann
# matrix, and the eigenmodes of $S_i g = \lambda M_{\Gamma} g$ below the
# threshold are extended into the subdomain by a solve with $A_{II}$.
# Away from the radiation boundary the matrices are real symmetric and
# $M_{\Gamma}$ is positive definite, so a Hermitian eigensolver applies.


def dtn_modes(s: Subdomain, threshold: float) -> np.ndarray:
    """Compute the extended DtN eigenmodes of a subdomain.

    Returns:
        The selected modes on the subdomain's degrees-of-freedom, one
        per column.
    """
    interface = s.interface
    interior = np.setdiff1d(np.arange(s.dofs.size), interface)
    A_II = s.neumann[interior][:, interior]
    A_IG = s.neumann[interior][:, interface]
    A_GI = s.neumann[interface][:, interior]
    A_GG = s.neumann[interface][:, interface]
    extension = -scipy.sparse.linalg.splu(A_II).solve(A_IG.toarray())
    S = A_GG.toarray() + A_GI @ extension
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
    return local


# The modes are weighted by $D_i$ and mapped to the process's owned
# degrees of freedom. The weights can make modes linearly dependent, and
# as the subdomains' weights do not overlap, an SVD of each subdomain's
# weighted modes removes the dependencies locally. Each process holds the
# columns of $Z$ for its own subdomains, as a sparse matrix.


def dtn_coarse_space(subdomains, num_owned: int, threshold: float, comm):
    """Build a basis from the weighted extensions of interface modes.

    Returns:
        Sparse matrix whose columns are this process's coarse basis
        vectors, restricted to its owned degrees-of-freedom.
    """
    blocks = [scipy.sparse.csc_matrix((num_owned, 0), dtype=dtype)]
    failure = None
    for i, s in enumerate(subdomains):
        try:
            weighted = dtn_modes(s, threshold)[s.weight]
            basis, singular_values, _ = scipy.linalg.svd(weighted, full_matrices=False)
        except (RuntimeError, ValueError) as error:
            failure = f"rank {comm.rank}, subdomain {i}: {error}"
            break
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
    # Propagate local failures before any rank enters the coarse solve.
    failures = [message for message in comm.allgather(failure) if message is not None]
    if failures:
        raise RuntimeError("DtN coarse basis setup failed:\n" + "\n".join(failures))
    return scipy.sparse.hstack(blocks, format="csc")


# ## Two-level preconditioner
#
# Each column of $Z$ is non-zero on its own process only, so a process
# can compute the rows of $E = Z^{*} A Z$ for its own columns. For each
# column in turn, every process takes part in the product with $A$, the
# owner supplying the column and the others zero, and fills its rows.
# Only the small matrix $E$ and the coarse right-hand side are summed
# across processes.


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
    AZ = []
    for j in range(size):
        # All ranks apply A to column j, which only its owner holds.
        z = Z[:, j - offset].toarray().ravel() if rows.start <= j < rows.stop else empty
        AZ.append(scipy.sparse.csc_matrix(matvec(z)[:, np.newaxis]))
    E[rows] = (Z_adjoint @ scipy.sparse.hstack(AZ, format="csc")).toarray()
    E = comm.allreduce(E, MPI.SUM)
    with warnings.catch_warnings():
        warnings.simplefilter("error", scipy.linalg.LinAlgWarning)
        try:
            factorised = scipy.linalg.lu_factor(E)
        except scipy.linalg.LinAlgWarning as error:
            raise RuntimeError("The DtN coarse operator Z* A Z is singular.") from error

    def apply(r_owned):
        rhs = np.zeros(size, dtype=dtype)
        rhs[rows] = Z_adjoint @ r_owned
        y = scipy.linalg.lu_solve(factorised, comm.allreduce(rhs, MPI.SUM))
        z = Z @ y[rows]
        return z + one_level(r_owned - matvec(z))

    return apply, size


# ## Krylov solvers
#
# Only the global operator and the Krylov method depend on the backend.
# With complex PETSc, the operator is a `PETSc.Mat` and the
# preconditioner a Python `PC` inside PETSc's GMRES, which runs on any
# number of processes. Otherwise DOLFINx's own matrix is passed to SciPy's
# GMRES, on one process. Both also factorise the operator directly, for
# comparison. PETSc uses right preconditioning and stops on an estimate
# of the unpreconditioned residual norm. SciPy uses left preconditioning
# and checks the true residual before returning a converged solution.


class SchwarzPreconditioner:
    """Adapt a preconditioner on owned entries to a PETSc Python PC."""

    def __init__(self, apply):
        """Store the preconditioner acting on owned entries."""
        self._apply = apply

    def apply(self, pc, x, y):  # noqa: D102 (PETSc interface)
        y.array_w[:] = self._apply(x.array_r)


def petsc_backend(a: ufl.Form, L: ufl.Form, comm):
    """Assemble a PETSc operator for mat-vecs, LU and GMRES.

    The GMRES settings are taken from the parameters set above.
    """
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
            # petsc4py's stubs type the enum constants as int.
            ksp.setPCSide(PETSc.PC.Side.RIGHT)  # type: ignore[bad-argument-type]
            ksp.setNormType(
                PETSc.KSP.NormType.UNPRECONDITIONED  # type: ignore[bad-argument-type]
            )
            ksp.setGMRESRestart(restart)
            ksp.setTolerances(rtol=float(tolerance), atol=0.0, max_it=iteration_limit)
            pc.setType("python")
            pc.setPythonContext(SchwarzPreconditioner(preconditioner))
        try:
            ksp.solve(rhs, x)
            solution = x.array_r.copy()
            iterations = None if preconditioner is None else ksp.getIterationNumber()
            return solution, iterations, ksp.is_converged
        finally:
            if preconditioner is not None:
                pc.setPythonContext(None)
            ksp.destroy()
            x.destroy()

    return matvec, solve, rhs.array_r.copy()


def scipy_backend(a: ufl.Form, L: ufl.Form):
    """Assemble a serial SciPy operator for mat-vecs, LU and GMRES.

    The GMRES settings are taken from the parameters set above.
    """
    A = fem.assemble_matrix(fem.form(a, dtype=dtype))
    A.scatter_reverse()
    rhs = fem.assemble_vector(fem.form(L, dtype=dtype))
    rhs.scatter_reverse(la.InsertMode.add)
    operator = A.to_scipy()

    def matvec(x_owned):
        return operator @ x_owned

    def solve(preconditioner):
        if preconditioner is None:
            x = scipy.sparse.linalg.spsolve(operator.tocsc(), rhs.array)
            return x, None, bool(np.all(np.isfinite(x)))

        residuals: list[float] = []
        x, info = scipy.sparse.linalg.gmres(
            operator,
            rhs.array,
            M=scipy.sparse.linalg.LinearOperator(
                operator.shape, preconditioner, dtype=operator.dtype
            ),
            restart=restart,
            maxiter=iteration_limit,
            rtol=tolerance,
            callback=residuals.append,
            callback_type="legacy",  # Count inner iterations in maxiter
        )
        return x, len(residuals), info == 0

    return matvec, solve, rhs.array


# ## Solving
#
# The forms are assembled on the distributed mesh, with a ghosted vector
# for the forward scatter that $R_i$ needs. The demo builds the
# preconditioners, then runs the direct solver and both Schwarz methods
# on whichever backends are available, reporting the elapsed time of the
# slowest process. Each row reports the true residual relative to the
# right-hand side and the error relative to the first successful direct
# solution. A solve must meet the common residual tolerance to count as
# converged.

# +
comm = msh.comm
a, L, V = scattering_forms(mesh_data, radius)
index_map = V.dofmap.index_map
num_owned = index_map.size_local
ghosted = la.vector(index_map, 1, dtype=dtype)


def scatter(x_owned):
    """Return the owned and ghost entries after a forward scatter."""
    ghosted.array[:num_owned] = x_owned
    ghosted.scatter_forward()
    return ghosted.array


def global_norm(x):
    """Compute the global Euclidean norm from the owned entries."""
    return np.sqrt(comm.allreduce(float(np.vdot(x, x).real), MPI.SUM))


backends = {}
if petsc_is_complex:
    backends["PETSc"] = petsc_backend(a, L, comm)
if comm.size == 1:
    backends["SciPy"] = scipy_backend(a, L)
matvec, _, _ = next(iter(backends.values()))

start = time.perf_counter()
subdomains = build_subdomains(mesh_data, V, radius)
one_level = schwarz(subdomains, scatter, num_owned)
subdomain_time = comm.allreduce(time.perf_counter() - start, MPI.MAX)

start = time.perf_counter()
Z = dtn_coarse_space(subdomains, num_owned, coarse_threshold, comm)
two_level_apply, coarse_size = two_level(Z, matvec, one_level, comm)
coarse_time = comm.allreduce(time.perf_counter() - start, MPI.MAX)

num_subdomains = comm.allreduce(len(subdomains), MPI.SUM)
PETSc.Sys.Print(
    f"\n{num_subdomains} subdomains over {comm.size} process(es), "
    f"{coarse_size} coarse modes, {index_map.size_global} degrees-of-freedom"
)
PETSc.Sys.Print(f"setup: subdomains {subdomain_time:.2f} s, coarse space {coarse_time:.2f} s")
PETSc.Sys.Print(
    f"{'solver':<24}{'backend':>8}{'iterations':>12}{'solve (s)':>11}"
    f"{'residual':>12}{'error':>10}  status"
)

reference, norm = None, 1.0
rhs_norms = {name: global_norm(rhs) for name, (_, _, rhs) in backends.items()}
for label, preconditioner in (
    ("direct (LU)", None),
    ("one-level (ORAS)", one_level),
    ("two-level (ORAS + DtN)", two_level_apply),
):
    for name, (backend_matvec, solve, rhs) in backends.items():
        start = time.perf_counter()
        solution, iterations, converged = solve(preconditioner)
        elapsed = comm.allreduce(time.perf_counter() - start, MPI.MAX)
        residual_norm = global_norm(rhs - backend_matvec(solution))
        rhs_norm = rhs_norms[name]
        residual = residual_norm / rhs_norm if rhs_norm else (0.0 if residual_norm == 0 else np.inf)
        converged = converged and residual <= tolerance
        if preconditioner is None and converged and reference is None:
            reference, norm = solution, global_norm(solution) or 1.0
        error = "--" if reference is None else f"{global_norm(solution - reference) / norm:.1e}"
        count = "--" if iterations is None else str(iterations)
        status = "converged" if converged else "not converged"
        PETSc.Sys.Print(
            f"{label:<24}{name:>8}{count:>12}{elapsed:>11.2f}{residual:>12.1e}{error:>10}  {status}"
        )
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
# {cite:t}`bootland2021dtn` report nearly constant two-level counts for a
# homogeneous waveguide with uniform square subdomains. With the unscaled
# threshold $k^{4/3}$ the coarse space is about two thirds the size, and
# two-level counts grow from 6 to 16. The coarse setup, the local
# eigenproblems and $E$, takes 1.6 s at 4 subdomains and 1.9 s at 32,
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
