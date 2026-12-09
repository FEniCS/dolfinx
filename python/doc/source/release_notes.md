# Release notes

## v0.12.0 (draft)

### Removal of `get_petsc_lib()`

`dolfinx.fem.petsc.get_petsc_lib()` has been removed. On Linux and macOS,
code that used it to load PETSc C symbols can pass `petsc4py.PETSc.__file__`
to the library loader. The petsc4py extension is linked to PETSc, so the
loader can resolve symbols from that dependency.

```python
from ctypes import CDLL

from petsc4py import PETSc

petsc = CDLL(PETSc.__file__)
MatSetValuesLocal = petsc.MatSetValuesLocal
```

### Interpolating the independent components of a symmetric tensor

**Authors**: [Garth N. Wells](https://github.com/garth-wells)

A callable interpolated into a symmetric rank-2 tensor space
(`symmetry=True`) may now return only the `d * (d + 1) / 2` components the
space stores, the lower triangle row by row, instead of all `d * d`
components of the `(d, d)` tensor. For a `(3, 3)` tensor that is 6 rows
ordered `(0, 0), (1, 0), (1, 1), (2, 0), (2, 1), (2, 2)`. Returning all
`d * d` components still works. The same applies to `fem::interpolate` and
`Function::interpolate` with a callable in C++
([\#3159](https://github.com/FEniCS/dolfinx/issues/3159)).

### Expressions on ridges and peaks

**Authors**: [Jørgen S. Dokken](https://github.com/jorgensd)

{py:class}`dolfinx.fem.Expression` may now be evaluated on the ridges and peaks of a mesh, i.e.
its codimension-2 and codimension-3 entities, by giving evaluation points on the reference cell
of the entity: the reference interval for the edges of a 3D mesh, and a points array with zero
columns for the vertices of a 2D (ridges) or 3D (peaks) mesh. As for facets, the entities are passed to
{py:func}`dolfinx.fem.Expression.eval` as `(cell, local entity index)` pairs, and a coefficient
may live on a submesh of the entities being evaluated over.

{py:class}`dolfinx.fem.Expression` also gained `entity_dim` and `num_points` properties: the
topological dimension of the entities the Expression is evaluated on, and the number of
evaluation points.

In C++, `fem::pack_coefficients` for a list of coefficients takes the topology of the entities
instead of their mesh, and the dimension of the entities as a new argument, e.g.
`Expression::entity_dim()`. A coefficient or argument on another mesh must live on the
entities being evaluated over; evaluating an Expression on entities of another dimension
now raises `std::invalid_argument` (`ValueError` in Python).

### H(div) spaces on manifolds

**Authors**: [Jørgen S. Dokken](https://github.com/jorgensd)

Raviart-Thomas, Brezzi-Douglas-Marini and their quadrilateral counterparts
(RTCF, BDMCF) now work on manifolds, such as a surface in 3D, including
surfaces that cannot be oriented, such as a Möbius strip. These elements are
mapped by the contravariant Piola map. On a manifold its Jacobian is not
square, so it cannot give a cell an orientation. The normal of each cell then
follows the order of its vertices, and the space is conforming only if the two
cells of every facet agree on it. Previously, cells with opposite normals gave
silently wrong results ([\#4571](https://github.com/FEniCS/dolfinx/issues/4571)).

The fix is stored on the topology, one facet at a time:

- {py:meth}`Topology.create_facet_orientations
  <dolfinx.mesh.Topology.create_facet_orientations>` negates, on each facet
  whose two cells disagree, the degrees-of-freedom of one of them. It needs
  no consistent orientation of the whole surface, and no ghost cells. It
  raises an error for an edge shared by more than two cells (e.g. a T-joint).
- {py:meth}`Topology.facet_orientations
  <dolfinx.mesh.Topology.facet_orientations>` returns the sign on each facet
  of each cell, and {py:meth}`Topology.has_facet_orientations
  <dolfinx.mesh.Topology.has_facet_orientations>` whether they have been
  computed.

Which cell of a facet carries the sign depends on the partitioning; the field
does not. Lagrange and Nédélec spaces do not need the signs. The mixed
Poisson demo on the sphere is {doc}`demos/demo_manifold`;
{doc}`demos/demo_mobius` and {doc}`demos/demo_mobius_eikonal` solve problems
on a Möbius strip, and {doc}`demos/demo_branching_manifold` on a T-joint, with
one space per branch coupled by a Lagrange multiplier.

Creating an H(div) space on a manifold now raises a `RuntimeError` until
`mesh.topology.create_facet_orientations()` has been called. Calling it after
creating such spaces invalidates existing {py:class}`dolfinx.fem.Function`
data on them.
In C++, `FiniteElement::depends_on_cell_orientation` is renamed
`FiniteElement::depends_on_facet_orientations`.


### Consistent cell orientations of surfaces

**Authors**: [Jørgen S. Dokken](https://github.com/jorgensd)

{py:func}`dolfinx.mesh.compute_cell_orientations` returns, for each cell of
an orientable surface, the sign, `1` or `-1`, that makes the normals of all cells
agree. Nothing is stored on the topology. Multiplying
{py:class}`ufl.CellNormal` by these signs, through a piecewise constant
function, gives a consistent normal, as needed for the surface curl
`dot(n, curl(w))` in vorticity formulations.
{doc}`demos/demo_manifold_vorticity` solves mixed Poisson on the sphere with a
rotated Nédélec flux and reproduces the Raviart-Thomas solution.


### Assembly over ridges and peaks with data on a submesh

**Authors**: [Jørgen S. Dokken](https://github.com/jorgensd)

A form integrated over the ridges (`ufl.dr`) or peaks (`ufl.dp`) of a mesh may
now have an argument or coefficient on a codimension-2 or codimension-3
submesh, in the same way that a facet integral may have one on a codimension-1
submesh.


### Peak integrals replace vertex integrals

**Authors**: [Paul T. Kühner](https://github.com/schnellerhase) and [Jørgen S. Dokken](https://github.com/jorgensd)

An integral over the vertices of a mesh, previously written with `ufl.dP`, now
uses the measure for the codimension of those vertices. On a tetrahedral or
hexahedral mesh, the vertices are peaks (codimension 3), integrated with the new
measure {py:obj}`ufl.dp`. On a triangular or quadrilateral mesh, the vertices
are ridges (codimension 2), integrated with {py:obj}`ufl.dr`. For example, on a 3D mesh,

```python
L = f * v * ufl.dP(1, domain=mesh, subdomain_data=tags)
```

becomes

```python
L = f * v * ufl.dp(1, domain=mesh, subdomain_data=tags)
```

On an interval mesh, `ufl.ds` covers only the boundary vertices, whether integrated over the
whole mesh or over tagged vertices. To integrate over every vertex of an
interval mesh, pass `(cell, local vertex)` pairs to `ufl.ds`:

```python
vertices = np.arange(mesh.topology.index_map(0).size_local, dtype=np.int32)
mesh.topology.create_connectivity(0, 1)
mesh.topology.create_connectivity(1, 0)
entities = dolfinx.fem.compute_integration_domains(
    dolfinx.fem.IntegralType.exterior_facet, mesh.topology, vertices
)
ds = ufl.Measure("ds", domain=mesh, subdomain_data=[(1, entities)])
L = f * v * ds(1)
```

With custom integration, ridge and peak integrals accept discontinuous
elements. Each ridge or peak is integrated from one of the cells that share it,
and a discontinuous field takes its value from that cell. To choose the cell,
pass the `(cell, local entity)` pairs yourself. For example, to integrate a
discontinuous field `g` over ridges, each seen from a chosen cell,

```python
entities = np.array([[cell_0, local_ridge_0], [cell_1, local_ridge_1]], dtype=np.int32)
dr = ufl.Measure("dr", domain=mesh, subdomain_data=[(1, entities.ravel())])
J = g * dr(1)
```

Without explicit pairs, the integrand must have the same value from every cell
that shares a ridge or peak. DOLFINx then computes the integration entities and
picks the cell itself, so {py:func}`dolfinx.fem.form` raises a `ValueError` for
an integrand whose value depends on that choice. DOLFINx computes the entities
when

- no subdomain data is given,
- the subdomain data is a {py:class}`MeshTags <dolfinx.mesh.MeshTags>`, or
- the integral has no subdomain id, so it covers all entities.

Four kinds of integrand depend on the cell:

- discontinuous fields,
- derivatives of continuous fields, such as `ufl.grad(u)`,
- cell quantities, such as `ufl.CellDiameter`, and
- functions on a submesh of the same dimension as the mesh, which may not
  contain the picked cell.

To integrate any of these, pass the `(cell, local entity)` pairs as shown above.

### Entity permutations are computed per dimension

**Authors**: [Jørgen S. Dokken](https://github.com/jorgensd)

Permutations of a cell's sub-entities are now computed for one entity
dimension at a time, rather than for every dimension at once.

The single `create_entity_permutations()` call has been split in two, along
the line of what the two kinds of permutation data are for:

- {py:meth}`Topology.create_entity_permutations
  <dolfinx.mesh.Topology.create_entity_permutations>` now takes a `dim`
  argument, matching {py:meth}`Topology.create_entities
  <dolfinx.mesh.Topology.create_entities>`, and computes only that dimension.
  These permutations are passed to FFCx kernels as `quadrature_permutation`,
  so that cells sharing an entity agree on the order of the quadrature points
  on it. Which dimension is needed follows from the integral, not from the
  element: an interior facet integral needs `tdim - 1`, a ridge integral
  `tdim - 2`. Vertices have no orientation, so `dim` 0 gives an empty array.
- {py:meth}`Topology.create_cell_permutations
  <dolfinx.mesh.Topology.create_cell_permutations>` computes the packed
  per-cell permutation info, previously a side effect of
  `create_entity_permutations()`. It describes the orientation of all of a
  cell's sub-entities at once, and is required by elements whose DOF
  transformations are not the identity: applied once to the dofmap when it is
  built where those transformations are permutations (higher-order Lagrange),
  and to the element tensor on each cell at assembly time where they are not
  (N1curl, Raviart-Thomas).

Code that called `create_entity_permutations()` in order to use
{py:meth}`Topology.get_cell_permutation_info
<dolfinx.mesh.Topology.get_cell_permutation_info>` should now call
`create_cell_permutations()`.

Both are now computed from the global indices of a cell's own vertices, so
neither creates mesh entities and neither is collective. The permutations of
one dimension are unpacked from the packed cell info, which covers every
dimension that has an orientation. `create_cell_permutations()` previously
created every entity of dimension below the cell dimension, and
`create_entity_permutations(dim)` created the entities of dimension `dim`;
code that relied on either side effect should call
{py:meth}`Topology.create_entities <dolfinx.mesh.Topology.create_entities>`
itself. A form integrated over facets or ridges still creates the entities it
integrates over.

`get_cell_permutation_info()` now raises if `create_cell_permutations()` has
not been called, including on a rank that holds no cells, where it previously
returned an empty array.

`Topology.get_facet_permutations` has been removed. Use the new
{py:meth}`Topology.get_entity_permutations
<dolfinx.mesh.Topology.get_entity_permutations>`, which takes the entity
dimension, after calling `create_entity_permutations(dim)` for it:
`get_facet_permutations()` becomes `get_entity_permutations(tdim - 1)`.


In C++, `mesh::compute_entity_permutations` now takes an entity dimension and
returns only that dimension's permutations, the cell permutation info is
returned by the new `mesh::compute_cell_permutations`, and
`Topology::get_facet_permutations` has been removed in favour of
`Topology::get_entity_permutations(dim)`.
`mesh::compute_cell_permutations` requires only the cell-to-vertex
connectivity and the vertex index map. `mesh::compute_entity_permutations`
still measures the entities of a dimension against the cells incident to them,
and so still requires those entities, but `Topology` no longer uses it.

### A first-class SNES interface for C++

**Authors**: [Jack Hale](https://github.com/jhale)

C++ users now have a `nls::petsc::SNESSolver` class that adapts C++ callables
to the PETSc SNES callback interface and handles PETSc memory management,
approximately following the design of
{py:class}`dolfinx.fem.petsc.NonlinearProblem` on the Python side. The C++
hyperelasticity demo has a full example of use.

Python users should use {py:class}`dolfinx.fem.petsc.NonlinearProblem`, which
works with petsc4py's SNES interface directly.

### HDF5 is now an optional dependency

**Authors**: [Paul T. Kühner](https://github.com/schnellerhase)

HDF5 is no longer required to build DOLFINx. It is found and used by
default, and can be required or disabled with the CMake switch
`DOLFINX_ENABLE_HDF5` (`AUTO`, `ON` or `OFF`), like the other optional
packages. Without HDF5, `dolfinx::io::XDMFFile`, `dolfinx::io::VTKHDF`
and `dolfinx::io::hdf5` are not compiled (the `HAS_HDF5` macro is not
defined), and `dolfinx.io.XDMFFile` and `dolfinx.io.vtkhdf` are not
available from Python. `dolfinx.has_hdf5` reports whether the build has
HDF5, and the Python tests that need it carry the `hdf5` pytest marker
and can be deselected with `-m "not hdf5"`.

### `transfer_meshtags_to_submesh` argument order change

{py:func}`dolfinx.mesh.transfer_meshtags_to_submesh` now takes its
`cell_map`/`vertex_map` arguments in that order (previously
`vertex_map`/`cell_map`), matching the `(entity_map, vertex_map)` order
{py:func}`dolfinx.mesh.create_submesh` returns them in.

### `IntegralType.vertex` replaced by `IntegralType.peak`

{py:class}`dolfinx.fem.IntegralType` replaces `vertex` with `peak`. In C++,
`fem::IntegralType` and `ufcx_integral_type` now order their values by
codimension: `ridge` changes from 4 to 3, and `peak` takes the value 4. Code
that stores or compares these integer values must be updated.

### Removal of the deprecated Newton solver

The `NewtonSolver` and `NewtonSolverNonlinearProblem` classes, deprecated in
v0.10.0 in favor of {py:class}`dolfinx.fem.petsc.NonlinearProblem` for Python
users, have now been removed from both interfaces. As `NewtonSolver` was the
only member of the `dolfinx.nls` module, the module has been removed.

## v0.11.0

Since the 0.10.0 release, there has been 177 merged pull requests from 27 contributors.
Below follows a summary of the biggest changes to the Python API.
A full diff can be found [here](https://github.com/FEniCS/dolfinx/compare/v0.10.0.post5...v0.11.0).

### SuperLU_DIST interface

**Authors**: [Jack Hale](https://github.com/jhale) and [Chris Richardson](https://github.com/chrisrichardson)

After the support for Windows was added in v0.9.0, there has been a lack of parallel supported solvers to
solve the resulting linear problems. Furthermore, PETSc sometimes can feel complicated for simple problems presented
during teaching. In this release, we add support for using SuperLU_DIST with native sparse matrices
{py:class}`dolfinx.la.MatrixCSR`.

The following constructors and classes have been added:

- {py:func}`dolfinx.la.superlu_dist.superlu_dist_matrix`: Deep-copy all data from {py:class}`dolfinx.la.MatrixCSR` to
  SUPERLU_Dist matrix.
- {py:func}`dolfinx.la.superlu_dist.superlu_dist_solver`: Create a {py:class}`dolfinx.la.superlu_dist.SuperLUDistSolver`
  which you can use to call {py:meth}`set_option<dolfinx.la.superlu_dist.SuperLUDistSolver.set_option>`,
  {py:meth}`set_A<dolfinx.la.superlu_dist.SuperLUDistSolver.set_A>` or {py:meth}`solve<dolfinx.la.superlu_dist.SuperLUDistSolver.solve>`.
- {py:class}`dolfinx.fem.problems.LinearProblem`: An interface similar to the {py:class}`dolfinx.fem.petsc.LinearProblem`, i.e.
  it takes in {py:class}`ufl.Form` for the bilinear and linear forms, along with appropriate
  {py:class}`Dirichlet boundary conditions<dolfinx.fem.DirichletBC>`,
  solver options, and {py:class}`entity_maps<dolfinx.mesh.EntityMap>`.

### Built-in matrix support

**Authors**: [Chris Richardson](https://github.com/chrisrichardson)

- Adds {py:meth}`A.transpose()<dolfinx.la.MatrixCSR.transpose>`, {py:meth}`A.mult(x, y, transpose=True)<dolfinx.la.MatrixCSR.mult>`
  and {py:meth}`A.matmul(B)<dolfinx.la.MatrixCSR.matmul>` to the built- in matrices
- Templated matrices in the Python API for block size `[i, i], i=1,2,3`.
- Improved tests for square and rectangular matrices

### The 'real' element

**Authors**: [Jørgen S. Dokken](https://github.com/jorgensd) and [Matthew Scroggs](https://github.com/mscroggs)

The real-element has for a long time not been present in DOLFINx. This has mainly been due to the fact that the implementation
in legacy FEniCS introduced a ton of special casing within core functionality, which we thought was better to avoid in DOLFINx.
However, a prototype implementation of the real-element has been around for a few releases, and has now been implemented in the
core libraries. Users can now call

```python
import basix.ufl
import dolfinx.fem

el = basix.ufl.real_element(mesh.basix_cell(), dtype=dtype, value_shape=(N,))
R = dolfinx.fem.functionspace(mesh, el)
```

to create a function space consisting of `N` values (of data type `dtype`, which can be a complex type).

Furthermore, to use this space alongside other spaces, for instance for Lagrange multipliers, users are
recommended to use {py:class}`ufl.MixedFunctionSpace(V, R, ...)<ufl.MixedFunctionSpace>` and
{py:func}`ufl.extract_blocks` to create blocked systems that can be used in {py:class}`dolfinx.fem.petsc.LinearProblem`
or {py:class}`dolfinx.fem.petsc.NonlinearProblem`.



### Threading

**Authors**: [Chris Richardson](https://github.com/chrisrichardson), [Jørgen S. Dokken](https://github.com/jorgensd)
and [Garth N. Wells](https://github.com/garth-wells)

For a long time, DOLFINx has been exclusively using MPI for the distribution of computational load.
However, with the computational landscape evolving to more and more heterogeneous systems,
the need for additional parallelisation methods are required.
In this release, we introduce initial threading support using
[std::jthread`](https://en.cppreference.com/cpp/thread/jthread) in the following methods:
- {py:meth}`dolfinx.mesh.Topology.create_entities`
- {py:func}`dolfinx.geometry.compute_distances_gjk`
which both take an optional argument `num_threads` which specifies how many CPU threads should be used.

### New and improved demos

**Authors**: [Jørgen S. Dokken](https://github.com/jorgensd), [Paul T. Kühner](https://github.com/schnellerhase)

A new demo showcasing how to use PETSc and matrix-free solvers can be found in
[demo_matrix-free-petsc](./demos/demo_matrix-free-petsc)

The [PML demo](./demos/demo_pml) now shows how to use one-sided interior facet
integrals with manual specification of integration entities.

The [Biharmonic demo](./demos/demo_biharmonic) has gone through a major revision, using:
- A more suitable choice of finite elements (as P2 yields sub-optimal convergence)
- Better choice of penalty parameter
- Change of boundary conditions from simply supported to clamped and explaining the effect of different BCs.
- Verify solution with the method of manufactured solutions and add relevant references

In general, demos now consistently use `tdim=mesh.topology.dim`, `fdim = tdim -1` and `gdim = mesh.geometry.dim` to
avoid confusion for new users.


### Further improvements in submesh support

**Authors**: [Jørgen S. Dokken](https://github.com/jorgensd)

A feature that for a long time has existed outside of the FEniCS core is the
{py:func}`dolfinx.mesh.transfer_meshtags_to_submesh`, which makes it possible to transfer a
meshtag from a parent mesh to a submesh. This function is now part of the core library.

Another feature introduced in this release is the usage of submesh quantities in {py:class}`dolfinx.fem.Expression`.
You can now pass {py:class}`Expressions<ufl.core.expr.Expr>` containing coefficients and constants from a submesh,
combined with geometric quantities, coefficients, and constants of the parent mesh.
For example

```python
V = fem.functionspace(mesh, el)
u = fem.Function(V, dtype=dtype)
# Populate `u` ...

mesh.topology.create_connectivity(mesh.topology.dim - 1, mesh.topology.dim)
exterior_facets = exterior_facet_indices(mesh.topology)
submesh, entity_map, _, _ = create_submesh(mesh, mesh.topology.dim - 1, exterior_facets)
u_sub = fem.Function(fem.functionspace(submesh, sub_el), dtype=dtype)
# Populate `u_sub` ...

quadrature_points, _ = basix.make_quadrature(basix.CellType.interval, qdegree)
quadrature_points = quadrature_points.astype(xtype)

n_h = ufl.FacetNormal(mesh)
f = u * n + u_sub * n

mesh.topology.create_connectivity(mesh.topology.dim - 1, mesh.topology.dim)
compiled_expr = fem.Expression(expr, quadrature_points, dtype=dtype, entity_maps=[entity_map])
```


### Extending GMSH and VTKHDF IO

**Authors**: [Jørgen S. Dokken](https://github.com/jorgensd)

With the [changes to mesh](#mesh) in v0.10.0 `max_facet_to_cell_links` was introduced to make
it possible to create meshes with joints, branches, etc.
This is now exposed in {py:func}`dolfinx.io.gmsh.model_to_mesh`.

Furthermore, new cell types are supported for the `vtkhdf` backend, including all
linear and quadratic VTK cell types.

The GMSH interface can now read in meshes on mixed-topology grids using {py:func}`dolfinx.io.gmsh.model_to_mesh`
or {py:func}`dolfinx.io.gmsh.read_from_msh`. There is currently no support for
reading {py:class}`entity tags<dolfinx.mesh.MeshTags>` on mixed-topology grids through this interface yet.


### Exposing tolerances for non-affine pull-backs

**Authors**: [Jørgen S. Dokken](https://github.com/jorgensd)

A set of users have had issues with non-affine geometries, in particular higher order grids,
and the tolerance and maximum number of iterations in the
{py:meth}`dolfinx.fem.CoordinateElement.pull_back`, {py:meth}`dolfinx.fem.Function.interpolate_nonmatching`
and {py:meth}`dolfinx.fem.Function.eval` yielding errors such as:
```bash
RuntimeError: Newton method failed to converge for non-affine geometry
```
If you see this error message, try to increase the `maxiter` or `tol`.


### Mixed topology meshes, prisms and pyramid cells
**Authors**: [Jørgen S. Dokken](https://github.com/jorgensd) and [Chris Richardson](https://github.com/chrisrichardson)

For mixed topology meshes, there are many notions that do not align with the original design of DOLFINx.
Examples are the members `num_entity_dofs` and `num_entity_closure_dofs` of {py:class}`dolfinx.cpp.fem.ElementDofLayout`,
as prisms and pyramids do not have the same number of dofs per sub-entity.
They have been removed, and users should instead call
{py:meth}`len(ElementDofLayout.entity_dofs(dim, entity_index))<dolfinx.cpp.fem.ElementDofLayout.entity_dofs>`

Furthermore, {py:func}`dolfinx.fem.apply_lifting` and {py:func}`dolfinx.fem.assemble_scalar` now work for mixed-topology meshes.

### Meshes

**Authors**: [Jørgen S. Dokken](https://github.com/jorgensd) and [Jack Hale](https://github.com/jhale)

- New function {py:func}`dolfinx.mesh.create_point_mesh` to create a point cloud mesh with no points shared between
  the different processes. Useful for reading in point measures or outputting data.
- Built in mesh-generators such as {py:func}`dolfinx.mesh.create_rectangle` now takes an optional
  argument `gdim` that embeds in a larger space. This simplifies the testing process for problems on manifolds.
- New function {py:func}`dolfinx.fem.interpolate_geometry` that allows users to create a new mesh either raising or lowering the
  polynomial order of the mesh geometry. The topology is shared between the old and new grid. It is also possible to
  switch the Lagrange-variant of the underlying coordinate element.

### Interpolation

**Authors**: [Jørgen S. Dokken](https://github.com/jorgensd) and [Garth N. Wells](https://github.com/garth-wells)

A crucial bug interpolating Piola-mapped elements from parent to a codim-0 submesh has been fixed for this release.


### Modernizing UFL

**Authors**: [Paul T. Kühner](https://github.com/schnellerhase)

UFL is a Python project that has been in development for almost 20 years, and
Python has gone through a massive modernization during this time.
One of the visually pleasing improvements is the use of `@property`-decorators.
{py:class}`ufl.AbstractCell` now uses properties for
{py:attr}`topological_dimension<ufl.AbstractCell.topological_dimension>` and
{py:attr}`cellname<ufl.AbstractCell.cellname>`, etc. while
{py:class}`ufl.Mesh` now has {py:attr}`geometric_dimension<ufl.Mesh.geometric_dimension>`.
See [UFL PR \#385](https://github.com/FEniCS/ufl/pull/385) for more details.

## v0.10.0

Since the 0.9.0 release, there have  been 311 merged pull requests from 25 contributors.
Below follows a summary of the biggest changes to the Python-API from these pull requests.
In addition to the changes below, the ever-lasting quest of improving performance and squashing bugs continues.

### PETSc API

**Authors**: [Jørgen S. Dokken](https://github.com/jorgensd), [Francesco Ballarin](https://github.com/francesco-ballarin),
[Jack Hale](https://github.com/jhale) and [Garth N. Wells](https://github.com/garth-wells)

Mapping data between {py:class}`PETSc.Vec<petsc4py.PETSc.Vec>` and {py:class}`dolfinx.fem.Function`s is now
trivial for blocked problems by using {py:func}`dolfinx.fem.petsc.assign`.

Both solvers and assembly routines interfacing with PETSc has received a drastic make-over to
improve usability and maintenance, both for developers and end-users.

#### Improved non-linear (Newton) solver

The FEniCS project has for the last 15 years had its own implementation of a Newton solver.
We no longer see the need of providing this solver, as the {py:class}`PETSc SNES<petsc4py.PETSc.SNES>` solver,
and equivalent solver for C++ provides more features than our own implementation.

The previously shipped `dolfinx.nls.petsc.NewtonSolver` is deprecated, in favor of
{py:class}`dolfinx.fem.petsc.NonlinearProblem`, which now integrates directly with {py:class}`petsc4py.PETSc.SNES`.

The non-linear problem object that was sent into `dolfinx.nls.petsc.NewtonSolver` has been renamed
to `NewtonSolverNonlinearProblem` (`dolfinx.fem.petsc.NewtonSolverNonlinearProblem`) and is also deprecated.

The new {py:class}`NonlinearProblem<dolfinx.fem.petsc.NonlinearProblem>` has additional support for blocked systems,
such as {py:attr}`NEST<petsc4py.PETSc.Mat.Type.NEST>` by supplying `kind="nest"` to its initializer. See the documentation for further
information.

#### Improved {py:class}`dolfinx.fem.petsc.LinearProblem`

- The {py:class}`dolfinx.fem.petsc.LinearProblem` now supports blocked problems, either specified manually or by using
  {py:func}`ufl.extract_blocks`. By changing the input-argument `kind`, the user can now decide if they want to use
  the DOLFINx blocked PETSc implementation (`kind="mpi"`) or the `kind=`{py:attr}`"nest"<petsc4py.PETSc.Mat.Type.NEST>`.
- The default behavior for non-blocked systems remains the same as before.
- The users can now also specify a (blocked) form for preconditioning through the `P` keyword argument in the constructor.

#### Assembly routines

In earlier versions of DOLFINx, there were three assembly routines for {py:class}`PETSc.Vec<petsc4py.PETSc.Vec>` and {py:class}`PETSc.Mat<petsc4py.PETSc.Mat>`:
- `assemble_*`
- `assemble_*_block`
- `assemble_*_nest`

This caused a lot of duplicate logic in codes.
Therefore, we have unified all these assembly routines under {py:func}`dolfinx.fem.petsc.assemble_vector` and {py:func}`dolfinx.fem.petsc.assemble_matrix`.
The input keyword argument `kind` selects the relevant assembler routine.
See for instance the [Stokes demo](./demos/demo_stokes) for a detailed introduction.
Similar changes has been done to {py:func}`dolfinx.fem.petsc.apply_lifting`.

#### Linear algebra submodule

There is now a sub-module ({py:mod}`dolfinx.la.petsc`) containing PETSc LA operations.

#### Interpolation

The {py:func}`dolfinx.fem.discrete_curl` operator has been added to DOLFINx, to cater to
[Hypre Auxiliary-space Divergence Solver](https://hypre.readthedocs.io/en/latest/solvers-ads.html)
- A {py:class}`petsc4py.PETSc.Mat` equivalent can be found under {py:func}`dolfinx.fem.petsc.discrete_curl`.

### Simplified demos

#### Usage of {py:class}`ufl.MixedFunctionSpace` and {py:func}`ufl.extract_blocks`

**Authors**: [Jørgen S. Dokken](https://github.com/jorgensd) and [Joe Dean](https://github.com/jpdean/)

Initially introduced as part of the [v0.9.0-release](https://fenicsproject.org/blog/v0.9.0/#extract-blocks),
usage of these two UFL-abstractions has been propagated into the demos, to make it even easier for users to
see examples of how to work with blocked problems.

*TODO*: Add profiling of blocked/mixed-element vs mixedfunction-space.

#### Usage of {py:class}`ufl.ZeroBaseForm`

**Author**:  [Garth N. Wells](https://github.com/garth-wells)
For a long time, it has not been possible to specify the right hand side of a linear PDE as empty.
This means that users often have had to resolve to adding `dolfinx.fem.Constant(mesh, 0.0)*v*ufl.dx`
to ensure that one can use the dolfinx form compilation functions.
With the introduction of {py:class}`ufl.ZeroBaseForm` this is no longer required.
The aforementioned workaround can now be reduced to `ufl.ZeroBaseForm((v, ))`, which avoid extra
assembly calls within DOLFINx.

### Form compiler and integral types
**Author**: [Susanne Claus](https://github.com/sclaus2), [Paul T. Kühner](https://github.com/schnellerhase),
and [Jørgen S. Dokken](https://github.com/jorgensd)
- The tabulation kernels now have an extra input, a `void*`, to make it possible to pass custom data for custom kernels.
- New {py:class}`dolfinx.fem.IntegralType` support
  - Vertex integrals: {py:obj}`ufl.dP`
  - Ridge integrals (codim=2); {py:obj}`ufl.dr`
- One can now assemble the diagonal of a bilinear form into a vector by adding `form_compiler_options={"part":"diagonal"}`
  when calling {py:func}`dolfinx.fem.form`. Instead of calling {py:func}`dolfinx.fem.petsc.assemble_matrix` one should now call
  {py:func}`dolfinx.fem.petsc.assemble_vector`. This is useful for matrix-free solvers with Jacobi smoothing.

### Mesh

**Authors**: [Paul T. Kühner](https://github.com/schnellerhase), [Joe Dean](https://github.com/jpdean/),
[Garth N. Wells](https://github.com/garth-wells), [Jørgen S. Dokken](https://github.com/jorgensd) and [Chris Richardson](https://github.com/chrisrichardson)

- Uniform mesh refinement of all {py:class}`CellTypes<dolfinx.mesh.CellType>` is available through
{py:func}`dolfinx.mesh.uniform_refine`.
- Branching meshes (a mesh where a single facet is connected to more than two cells), such as T-joints (3 cells connected to a single facet)
  are now supported as input meshes to DOLFINx. To ensure proper partitioning in parallel, one should change the default
  option `max_facet_to_cell_links` to how many cells a facet
  can be attached to in {py:meth}`dolfinx.io.XDMFFile.read_mesh`, {py:func}`dolfinx.io.vtkhdf.read_mesh` and
  {py:func}`dolfinx.mesh.create_mesh`.
- One can no longer use `set_connectivity` or `set_index_map` to modify {py:class}`dolfinx.mesh.Topology`
  objects. Any connectivity that is not `(tdim, 0)`, (`tdim`, `tdim`) or `(0, 0)` should be created with
 {py:meth}`dolfinx.mesh.Topology.create_connectivity`. The aforementioned connections should be attached
 to the topology when calling `dolfinx.cpp.mesh.create_topology`.
- Mixed-dimensional support has been vastly improved by creating {py:class}`dolfinx.mesh.EntityMap`,
  which replaces the numpy arrays used as `entity_maps` in {py:func}`dolfinx.fem.form` in the previous release.
  This is a two-way map, meaning that the user no longer has to take care of creating the correct mapping.
  The two-way map from a sub-mesh to a parent mesh is returned as part of {py:func}`dolfinx.mesh.create_submesh`.


### Linear Algebra

**Authors**: [Chris Richardson](https://github.com/chrisrichardson)

The native {py:class}`matrix-format<dolfinx.la.MatrixCSR>` now has a sparse matrix-vector multiplication
{py:meth}`dolfinx.la.MatrixCSR.mult`. Note that the {py:class}`dolfinx.la.Vector` that you multiply with should use the
{py:attr}`dolfinx.la.MatrixCSR.index_map(1)<dolfinx.la.MatrixCSR.index_map>` rather than the one stemming from the
{py:meth}`dolfinx.fem.FunctionSpace.dofmap.index_map<dolfinx.fem.DofMap.index_map>`.


### Collision detection
**Author**: [Chris Richardson](https://github.com/chrisrichardson)
The collision detection algorithm {py:func}`dolfinx.geometry.compute_distance_gjk` now used multiprecision to ensure
proper collision detection. The algorithm has also been improve to work on co-planar convex hulls.

### Documentation
**Authors**: [Paul T. Kühner](https://github.com/schnellerhase), [Garth N. Wells](https://github.com/garth-wells),
 [Mehdi Slimani](https://github.com/ordinary-slim) and [Jørgen S. Dokken](https://github.com/jorgensd)
- Several classes that have only been exposed through the {ref}`dolfinx_cpp_interface` have gotten proper
  Python classes and functions. This includes:
  - {py:class}`dolfinx.graph.AdjacencyList`
  - {py:class}`dolfinx.fem.FiniteElement`
  - {py:func}`dolfinx.geometry.determine_point_ownership`
- Tons of typos, formatting fixes and improvements have been made.
- Usage of [intersphinx](https://www.sphinx-doc.org/en/master/usage/extensions/intersphinx.html) and
  [sphinx-codeautolink](https://sphinx-codeautolink.readthedocs.io) to make the documentation more interactive.
  Most classes, functions and methods in any demo on the webpage can now redirect you to the relevant package API.


### Revised timer logic

**Authors**: [Garth N. Wells](https://github.com/garth-wells) and [Paul T. Kühner](https://github.com/schnellerhase)

Instead of using the [Boost timer library](https://www.boost.org/doc/libs/1_89_0/libs/timer/doc/index.html),
we have opted for the standard timing library [std::chrono](https://en.cppreference.com/w/cpp/header/chrono.html).
The switch is mainly due to some observed inaccuracies in timings with Boost.
This removes the notion of wall, system and user time.
See or {py:class}`Timer<dolfinx.common.Timer>` for examples of usage.


### IO

#### GMSH

**Authors**: [Paul T. Kühner](https://github.com/schnellerhase),  [Jørgen S. Dokken](https://github.com/jorgensd),
[Henrik N.T. Finsberg](https://github.com/finsberg) and [Pierric Mora](https://github.com/pierricmora)

The GMSH interface to DOLFINx has received a major upgrade.
- An **API**-breaking change is that the module `dolfinx.io.gmshio` has been renamed to {py:mod}`dolfinx.io.gmsh`.
- Another API-breaking change is the return type of `dolfinx.io.gmshio.model_to_mesh` and
  `dolfinx.io.read_from_msh`. Instead of returning the {py:class}`dolfinx.mesh.Mesh`, cell and facet
  {py:class}`dolfinx.mesh.MeshTags`, it now returns a {py:class}`dolfinx.io.gmsh.MeshData` data-class,
  that can contain {py:class}`dolfinx.mesh.MeshTags` of an sub-entity:
    - Cell (codim 0)
    - Facet (codim 1)
    - Ridge (codim 2)
    - Peak (codim 3)
- Additional checks and error handing for `Physical` tags from GMSH has been added to improve the user experience.

#### VTKHDF5

**Authors**: [Chris Richardson](https://github.com/chrisrichardson) and [Jørgen S. Dokken](https://github.com/jorgensd)

As Kitware has stated that [VTKHDF](https://www.kitware.com/vtk-hdf-reader/) is the future format they want to support,
we have started the transition to this format.
Currently, the following features have been implemented:
- Reading meshes: {py:func}`dolfinx.io.vtkhdf.read_mesh`. Supports mixed topology.
- Writing meshes: {py:func}`dolfinx.io.vtkhdf.write_mesh`. Supports mixed topology.
- Writing point data {py:func}`dolfinx.io.vtkhdf.write_point_data`.
  The point data should have the same ordering as the geometry nodes of the mesh.
- Writing cell data {py:func}`dolfinx.io.vtkhdf.write_cell_data`.

#### VTXWriter

**Authors**: [Mehdi Slimani](https://github.com/ordinary-slim) and [Jørgen S. Dokken](https://github.com/jorgensd)

The writer does now support time-dependent DG-0 data, which can be written in the same file as a set of functions
from another (unique) function space.

#### XDMF

**Author**: [Massimiliano Leoni](https://github.com/mleoni-pf) and [Paul T. Kühner](https://github.com/schnellerhase)
- When using {py:meth}`dolfinx.io.XDMFFile.read_meshtags` one can now specify the attribute name, if the grid has
multiple tags assigned to it.
- Flushing data to file is now possible with {py:meth}`dolfinx.io.XDMFFile.flush`. This is useful when wanting to visualize
  long-running jobs in Paraview.

#### Remove Fides backend
As we unfortunately haven't seen an expanding set of features for the
[Fides Reader](https://fides.readthedocs.io/en/latest/paraview/paraview.html)
in Paraview, we have decided to remove it from DOLFINx.

#### Pyvista

Pyvista no longer requires `pyvista.start_xvfb` if one has installed `vtk` with OSMesa support.

