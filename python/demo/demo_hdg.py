# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: light
#       format_version: '1.5'
#       jupytext_version: 1.13.6
# ---

# # HDG scheme for the Poisson equation
#
# ```{admonition} Download sources
# :class: download
# * {download}`Python script <./demo_hdg.py>`
# * {download}`Jupyter notebook <./demo_hdg.ipynb>`
# ```
# This demo illustrates how to:
#
# - Solve Poisson's equation using an HDG scheme.
# - Define custom integration domains
# - Create a submesh over all facets of the mesh
# - Use `ufl.MixedFunctionSpace` to define blocked problems.
# - Assemble mixed systems with multiple, related meshes

# +
import sys

from mpi4py import MPI
from petsc4py import PETSc

import numpy as np

import ufl.core.expr
from dolfinx import fem, has_adios2, mesh
from dolfinx.fem import extract_function_spaces
from dolfinx.fem.petsc import (
    apply_lifting,
    assemble_matrix,
    assemble_vector,
    assign,
    create_vector,
    set_bc,
)

# -


# We start by creating two convenience functions: One to compute
# the L2 norm of a UFL expression, and one to define the integration
# domains for the facets of all cells in a mesh.


def norm_L2(v: ufl.core.expr.Expr, measure: ufl.Measure = ufl.dx) -> np.inexact:
    """Convenience function to compute the L2 norm of a UFL expression."""
    compiled_form = fem.form(ufl.inner(v, v) * measure)
    comm = compiled_form.mesh.comm
    return np.sqrt(comm.allreduce(fem.assemble_scalar(compiled_form), op=MPI.SUM))  # type: ignore[return-value]


# In DOLFINx, we represent integration domains over entities of
# codimension > 0 as a tuple `(cell_idx, local_entity_idx)`,
# where `cell_idx` is the index of the cell in the mesh
# (local to process), and `local_entity_idx` is the local index
# of the sub entity (local to cell). For the HDG scheme, we will
# integrate over the facets of each cell (for internal facets,
# there will be repeat entries, from the viewpoint of the connected cells).


def compute_cell_boundary_facets(msh: mesh.Mesh) -> np.ndarray:
    """Integration entities for integrals on boundaries of all cells.

    Parameters:
        msh: The mesh.

    Returns:
        Facets to integrate over, identified by ``(cell, local facet
        index)`` pairs.
    """
    tdim = msh.topology.dim
    fdim = tdim - 1
    n_f = mesh.cell_num_entities(msh.topology.cell_type, fdim)
    n_c = msh.topology.index_map(tdim).size_local
    return np.vstack((np.repeat(np.arange(n_c), n_f), np.tile(np.arange(n_f), n_c))).T.flatten()


def u_e(x, tdim):
    """Exact solution in the dimension of the volume mesh."""
    u_e = 1
    for i in range(tdim):
        u_e *= ufl.sin(ufl.pi * x[i])
    return u_e


# ## Facet submesh
#
# The trace unknown uses a discontinuous Lagrange space on a submesh
# containing every facet of the volume mesh. Pass the submesh entity map
# to the bilinear form and use it to locate the strongly constrained
# trace degrees of freedom.
#
# ```{admonition} Note
# The entity map need not be the identity in parallel, even though the
# submesh contains all facets.
# ```


def create_facet_submesh(msh: mesh.Mesh):
    """Create a mesh of all facets and return its entity map."""
    fdim = msh.topology.dim - 1
    msh.topology.create_entities(fdim)
    facet_imap = msh.topology.index_map(fdim)
    num_facets = facet_imap.size_local + facet_imap.num_ghosts
    facets = np.arange(num_facets, dtype=np.int32)
    facet_mesh, facet_mesh_emap = mesh.create_submesh(msh, fdim, facets)[:2]
    return facet_mesh, facet_mesh_emap


# ## Variational formulation
#
# Use a {py:class}`ufl.MixedFunctionSpace` to define trial and test
# functions on the volume and the facet submesh. The cell-boundary
# integrals use a `ds` measure with the integration entities supplied by
# `compute_cell_boundary_facets`. A facet shared by two cells contributes
# once from each cell.
#
# The measure determines the integration domain. When compiling the
# bilinear form, pass the {py:class}`EntityMap <dolfinx.mesh.EntityMap>`
# that relates the facet submesh to the volume mesh. The two blocks of
# the linear form each integrate over their own mesh.


def create_hdg_forms(V, Vbar, k, facet_mesh_emap):
    """Build and compile the blocked HDG forms."""
    msh = V.mesh
    facet_mesh = Vbar.mesh
    W = ufl.MixedFunctionSpace(V, Vbar)
    u, ubar = ufl.TrialFunctions(W)
    v, vbar = ufl.TestFunctions(W)

    dx_c = ufl.Measure("dx", domain=msh)
    cell_boundary_facets = compute_cell_boundary_facets(msh)
    cell_boundaries = 1  # Tag for the cell boundaries
    ds_c = ufl.Measure("ds", subdomain_data=[(cell_boundaries, cell_boundary_facets)], domain=msh)
    dx_f = ufl.Measure("dx", domain=facet_mesh)

    h = ufl.CellDiameter(msh)
    n = ufl.FacetNormal(msh)
    gamma = 16.0 * k**2 / h  # Scaled penalty parameter

    x = ufl.SpatialCoordinate(msh)
    c = 1.0 + 0.1 * ufl.sin(ufl.pi * x[0]) * ufl.sin(ufl.pi * x[1])
    a = (
        ufl.inner(c * ufl.grad(u), ufl.grad(v)) * dx_c
        - ufl.inner(c * (u - ubar), ufl.dot(ufl.grad(v), n)) * ds_c(cell_boundaries)
        - ufl.inner(ufl.dot(ufl.grad(u), n), c * (v - vbar)) * ds_c(cell_boundaries)
        + gamma * ufl.inner(c * (u - ubar), v - vbar) * ds_c(cell_boundaries)
    )

    f = -ufl.div(c * ufl.grad(u_e(x, msh.topology.dim)))
    L = ufl.inner(f, v) * dx_c
    L += ufl.inner(fem.Constant(facet_mesh, PETSc.ScalarType(0.0)), vbar) * dx_f  # type: ignore[operator]

    a_ufl: list[list[ufl.Form | None]] = ufl.extract_blocks(a)  # type: ignore[assignment]
    a_blocked: list[list[fem.Form | None]] = fem.form(  # type: ignore[assignment]
        a_ufl,
        entity_maps=[facet_mesh_emap],
    )
    L_ufl: list[ufl.Form] = ufl.extract_blocks(L)  # type: ignore[assignment]
    L_blocked: list[fem.Form] = fem.form(L_ufl)  # type: ignore[assignment]
    return a_blocked, L_blocked


# ## Dirichlet condition
#
# Locate the exterior facets of the volume mesh and map their indices to
# cells of the facet submesh. Apply the zero boundary value to the trace
# degrees of freedom on those cells.


def create_trace_boundary_condition(msh, Vbar, facet_mesh_emap):
    """Constrain the trace space on the exterior facets."""
    fdim = msh.topology.dim - 1
    msh_boundary_facets = mesh.exterior_facet_indices(msh.topology)
    facet_mesh_boundary_facets = facet_mesh_emap.sub_topology_to_topology(
        msh_boundary_facets, inverse=True
    )
    Vbar.mesh.topology.create_connectivity(fdim, fdim)
    dofs = fem.locate_dofs_topological(Vbar, fdim, facet_mesh_boundary_facets)
    return fem.dirichletbc(PETSc.ScalarType(0.0), dofs, Vbar)  # type: ignore[operator]


# ## Assembly and solution
#
# Assemble the blocked matrix, lift the Dirichlet values into the right
# hand side, and accumulate contributions from other ranks before
# setting the constrained entries. After the direct solve, update
# ghost entries and assign the result to the two solution functions.


def solve_hdg(V, Vbar, a_blocked, L_blocked, bc):
    """Assemble and solve for the volume and trace fields."""
    A = assemble_matrix(a_blocked, bcs=[bc])
    A.assemble()

    b = assemble_vector(L_blocked)
    bcs1 = fem.bcs_by_block(fem.extract_function_spaces(a_blocked, 1), [bc])
    apply_lifting(b, a_blocked, bcs=bcs1)
    b.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)  # type: ignore[arg-type]
    bcs0 = fem.bcs_by_block(extract_function_spaces(L_blocked), [bc])
    set_bc(b, bcs0)

    ksp = PETSc.KSP().create(V.mesh.comm)  # type: ignore[arg-type]
    ksp.setOperators(A)
    ksp.setType("preonly")
    ksp.getPC().setType("lu")
    ksp.getPC().setFactorSolverType("superlu_dist")

    try:
        x_vec = create_vector([V, Vbar])
        ksp.solve(b, x_vec)
        ksp.destroy()
        x_vec.ghostUpdate(addv=PETSc.InsertMode.INSERT, mode=PETSc.ScatterMode.FORWARD)  # type: ignore[arg-type]
        b.destroy()
    except PETSc.Error as e:
        if e.ierr == 92:  # type: ignore[attr-defined]
            print("The required PETSc solver/preconditioner is not available. Exiting.")
            print(e)
            sys.exit(0)
        else:
            raise e

    u, ubar = fem.Function(V, name="u"), fem.Function(Vbar, name="ubar")
    assign(x_vec, [u, ubar])  # type: ignore
    x_vec.destroy()
    return u, ubar


# ## Output and verification


# +
def write_solution(u, ubar):
    """Write the volume and trace fields on their respective meshes."""
    if has_adios2:
        from dolfinx.io import VTXWriter

        with VTXWriter(u.function_space.mesh.comm, "u.bp", u, "bp4") as f:
            f.write(0.0)
        with VTXWriter(u.function_space.mesh.comm, "ubar.bp", ubar, "bp4") as f:
            f.write(0.0)
    else:
        print("ADIOS2 required for VTX output")


def report_errors(u, ubar):
    """Report errors on the volume and facet meshes."""
    msh = u.function_space.mesh
    tdim = msh.topology.dim
    x = ufl.SpatialCoordinate(msh)
    x_bar = ufl.SpatialCoordinate(ubar.function_space.mesh)
    e_u = norm_L2(u - u_e(x, tdim))
    e_ubar = norm_L2(ubar - u_e(x_bar, tdim))
    PETSc.Sys.Print(f"e_u = {e_u:.5e}")
    PETSc.Sys.Print(f"e_ubar = {e_ubar:.5e}")


# -

# Run the unit-cube example with cubic elements on both meshes.


# +
def main():
    """Solve the HDG Poisson problem on the unit cube."""
    n_el = 8
    k = 3
    msh = mesh.create_unit_cube(MPI.COMM_WORLD, n_el, n_el, n_el, ghost_mode=mesh.GhostMode.none)
    facet_mesh, facet_mesh_emap = create_facet_submesh(msh)

    V = fem.functionspace(msh, ("Discontinuous Lagrange", k))
    Vbar = fem.functionspace(facet_mesh, ("Discontinuous Lagrange", k))
    a_blocked, L_blocked = create_hdg_forms(V, Vbar, k, facet_mesh_emap)
    bc = create_trace_boundary_condition(msh, Vbar, facet_mesh_emap)
    u, ubar = solve_hdg(V, Vbar, a_blocked, L_blocked, bc)
    write_solution(u, ubar)
    report_errors(u, ubar)


if __name__ == "__main__":
    main()
# -
