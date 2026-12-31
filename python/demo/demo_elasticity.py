# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: light
#       format_version: '1.5'
#       jupytext_version: 1.13.6
# ---

# # Elasticity using algebraic multigrid
#
# Copyright © 2020-2022 Garth N. Wells and Michal Habera
#
# ```{admonition} Download sources
# :class: download
# * {download}`Python script <./demo_elasticity.py>`
# * {download}`Jupyter notebook <./demo_elasticity.ipynb>`
# ```
# This demo solves the equations of static linear elasticity.
# This demo illustrates how to:
# - Use a smoothed aggregation algebraic multigrid solver
# - Use {py:class}`Expression <dolfinx.fem.Expression>` to compute
#   derived quantities of a solution
#
# The required modules are first imported:


# +
from mpi4py import MPI
from petsc4py import PETSc

import numpy as np

import ufl
from dolfinx import has_hdf5, io, la
from dolfinx.fem import (
    DirichletBC,
    Expression,
    Form,
    Function,
    FunctionSpace,
    dirichletbc,
    form,
    functionspace,
    locate_dofs_topological,
)
from dolfinx.fem.petsc import apply_lifting, assemble_matrix, assemble_vector
from dolfinx.mesh import CellType, GhostMode, Mesh, create_box, locate_entities_boundary

dtype = PETSc.ScalarType
# -

# ## Create the operator near-nullspace
#
# Smooth aggregation algebraic multigrid solvers require the so-called
# 'near-nullspace', which is the nullspace of the operator in the
# absence of boundary conditions. The below function builds a
# `PETSc.NullSpace` object for a 3D elasticity problem. The nullspace is
# spanned by six vectors -- three translation modes and three rotation
# modes.
#
# Note, for the pure PETSc use case the nullspace construction can be
# shortened to
# ```python
# coords = V.tabulate_dof_coordinates()[:V.dofmap.index_map.size_local,:]
# coords = coords.ravel()
# vec = PETSc.Vec().createWithArray(coords, bsize=gdim, comm=mesh.comm)
# ns = PETSc.NullSpace().createRigidBody(vec)
# ```


def build_nullspace(V: FunctionSpace):
    """Build PETSc nullspace for 3D elasticity."""
    # Create vectors that will span the nullspace
    bs = V.dofmap.index_map_bs
    length0 = V.dofmap.index_map.size_local
    basis = [la.vector(V.dofmap.index_map, bs=bs, dtype=dtype) for i in range(6)]

    # Transposed views, so that b[k][i] is component i of mode k and
    # x[i] coordinate i, at every node
    b = [v.array.reshape(-1, bs).T for v in basis]
    x = V.tabulate_dof_coordinates().T

    # Set the three translational rigid body modes
    for i in range(3):
        b[i][i] = 1.0

    # Set the three rotational rigid body modes
    b[3][0] = -x[1]
    b[3][1] = x[0]
    b[4][0] = x[2]
    b[4][2] = -x[0]
    b[5][1] = -x[2]
    b[5][2] = x[1]

    la.orthonormalize(basis)

    basis_petsc = [
        PETSc.Vec().createWithArray(v.array[: bs * length0], bsize=bs, comm=V.mesh.comm)  # type: ignore[arg-type]
        for v in basis
    ]
    return PETSc.NullSpace().create(vectors=basis_petsc)


# ## Problem definition
#
# The stress is computed from a displacement field and the two Lamé
# parameters.


def σ(v, μ, λ):
    """Return an expression for the stress σ given a displacement field."""
    return 2.0 * μ * ufl.sym(ufl.grad(v)) + λ * ufl.tr(ufl.sym(ufl.grad(v))) * ufl.Identity(len(v))


# The problem setup is separated from the solver so that the mesh, loading
# and material parameters can be chosen independently. The function below
# constructs the centripetal source term $f = \rho \omega^2 [x_0, \, x_1]$,
# a vector-valued Lagrange space and the variational forms.


def create_problem(msh: Mesh, ρ: float, ω: float, μ: float, λ: float):
    """Create the displacement space and the elasticity variational forms."""
    x = ufl.SpatialCoordinate(msh)
    f = ufl.as_vector((ρ * ω**2 * x[0], ρ * ω**2 * x[1], 0.0))

    gdim = msh.geometry.dim
    V = functionspace(msh, ("Lagrange", 1, (gdim,)))
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    a = form(ufl.inner(σ(u, μ, λ), ufl.grad(v)) * ufl.dx)
    L = form(ufl.inner(f, v) * ufl.dx)
    return V, a, L


# A homogeneous (zero) boundary condition is created on $x_0 = 0$ and
# $x_1 = 1$ by finding all facets on these boundaries, and then creating
# a Dirichlet boundary condition object.


def create_boundary_condition(V: FunctionSpace) -> DirichletBC:
    """Create the homogeneous displacement condition on the two fixed faces."""
    msh = V.mesh
    fdim = msh.topology.dim - 1
    facets = locate_entities_boundary(
        msh, dim=fdim, marker=lambda x: np.isclose(x[0], 0.0) | np.isclose(x[1], 1.0)
    )
    return dirichletbc(
        np.zeros(msh.geometry.dim, dtype=dtype),
        locate_dofs_topological(V, entity_dim=fdim, entities=facets),
        V=V,
    )


# ## Assemble and solve
#
# The bilinear form `a` is assembled into a matrix `A`, with
# modifications for the Dirichlet boundary conditions. The call
# `A.assemble()` completes any parallel communication required to
# compute the matrix.
#
# The linear form `L` is assembled into a vector `b`, and then modified
# by {py:func}`apply_lifting <dolfinx.fem.petsc.apply_lifting>` to
# account for the Dirichlet boundary conditions. After calling
# {py:func}`apply_lifting <dolfinx.fem.petsc.apply_lifting>`, the method
# `ghostUpdate` accumulates entries on the owning rank, and this is
# followed by setting the boundary values in `b`.
#
# The solver also attaches the operator near-nullspace and uses a
# conjugate gradient method preconditioned by algebraic multigrid.


def solve_elasticity(V: FunctionSpace, a: Form, L: Form, bc: DirichletBC) -> Function:
    """Assemble and solve the linear elasticity system."""
    A = assemble_matrix(a, bcs=[bc])
    A.assemble()

    b = assemble_vector(L)
    apply_lifting(b, [a], bcs=[[bc]])
    b.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)  # type: ignore[arg-type]
    bc.set(b.array_w)

    # Create the near-nullspace and attach it to the PETSc matrix.
    ns = build_nullspace(V)
    A.setNearNullSpace(ns)
    A.setOption(PETSc.Mat.Option.SPD, True)  # type: ignore[arg-type]

    # Set solver options.
    opts = PETSc.Options()
    opts["ksp_type"] = "cg"  # type: ignore[index]
    opts["ksp_rtol"] = 1.0e-8  # type: ignore[index]
    opts["pc_type"] = "gamg"  # type: ignore[index]

    # Use Chebyshev smoothing for multigrid.
    opts["mg_levels_ksp_type"] = "chebyshev"  # type: ignore[index]
    opts["mg_levels_pc_type"] = "jacobi"  # type: ignore[index]

    # Improve estimate of eigenvalues for Chebyshev smoothing.
    opts["mg_levels_ksp_chebyshev_esteig_steps"] = 10  # type: ignore[index]

    # Create PETSc Krylov solver and set the matrix operator.
    solver = PETSc.KSP().create(V.mesh.comm)  # type: ignore[arg-type]
    solver.setFromOptions()
    solver.setOperators(A)

    # Set a monitor, solve the linear system and display the solver configuration.
    uh = Function(V)
    solver.setMonitor(lambda _, its, rnorm: print(f"Iteration: {its}, rel. residual: {rnorm}"))
    solver.solve(b, uh.x.petsc_vec)
    solver.view()

    # Scatter forward the solution vector to update ghost values.
    uh.x.scatter_forward()
    return uh


# ## Post-processing
#
# Expressions for the deviatoric and Von Mises stress are defined.
# The Von Mises stress is interpolated in a piecewise-constant space by
# creating an {py:class}`Expression <dolfinx.fem.Expression>` that is
# interpolated into a {py:class}`Function <dolfinx.fem.Function>`.
# This is independent of the solver and can be used for other displacement
# fields with the same material law.


def compute_von_mises_stress(uh: Function, μ: float, λ: float) -> Function:
    """Compute the Von Mises stress in a piecewise-constant space."""
    sigma_dev = σ(uh, μ, λ) - (1 / 3) * ufl.tr(σ(uh, μ, λ)) * ufl.Identity(len(uh))
    sigma_vm = ufl.sqrt((3 / 2) * ufl.inner(sigma_dev, sigma_dev))

    W = functionspace(uh.function_space.mesh, ("Discontinuous Lagrange", 0))
    sigma_vm_expr = Expression(sigma_vm, W.element.interpolation_points)
    sigma_vm_h = Function(W)
    sigma_vm_h.interpolate(sigma_vm_expr)
    return sigma_vm_h


# ## Solve the problem
#
# Create a {py:func}`box mesh <dolfinx.mesh.create_box>` and set the
# loading and material parameters. The functions above then set up,
# solve and post-process the problem.

# +
msh = create_box(
    MPI.COMM_WORLD,
    [np.array([0.0, 0.0, 0.0]), np.array([2.0, 1.0, 1.0])],
    (16, 16, 16),
    CellType.tetrahedron,
    ghost_mode=GhostMode.shared_facet,
)

ω, ρ = 300.0, 10.0
E = 1.0e9
ν = 0.3
μ = E / (2.0 * (1.0 + ν))
λ = E * ν / ((1.0 + ν) * (1.0 - 2.0 * ν))

V, a, L = create_problem(msh, ρ, ω, μ, λ)
bc = create_boundary_condition(V)
uh = solve_elasticity(V, a, L, bc)
sigma_vm_h = compute_von_mises_stress(uh, μ, λ)
# -

# Save displacement field `uh` and the Von Mises stress `sigma_vm_h` in
# XDMF format files. XDMF output requires DOLFINx to be built with HDF5.

# +
if has_hdf5:
    with io.XDMFFile(msh.comm, "out_elasticity/displacements.xdmf", "w") as file:
        file.write_mesh(msh)
        file.write_function(uh)

    with io.XDMFFile(msh.comm, "out_elasticity/von_mises_stress.xdmf", "w") as file:
        file.write_mesh(msh)
        file.write_function(sigma_vm_h)
# -

# Finally, we compute the $L^2$ norm of the displacement solution
# vector. This is a collective operation (i.e., the method
# {py:func}`norm <dolfinx.la.norm>` must be called from all MPI ranks),
# but we print the norm only on rank 0.

# +
unorm = la.norm(uh.x)
if msh.comm.rank == 0:
    print("Solution vector norm:", unorm)
# -

# The solution vector norm can be a useful check that the solver is
# computing the same result when running in serial and in parallel.
