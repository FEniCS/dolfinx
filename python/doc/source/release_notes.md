# Release notes

## v0.12.0

Since v0.11.0, DOLFINx has merged 359 pull requests. Seventeen contributors
opened 351 of them, and Dependabot opened the other eight.

See the [full diff from v0.11.0 to v0.12.0](https://github.com/FEniCS/dolfinx/compare/v0.11.0...v0.12.0).

### Partitioning and ordering parallel meshes

A mesh can now be partitioned across MPI ranks along a Morton or Hilbert
space-filling curve. A hybrid partitioner combines geometric and graph
partitioning. For problems where cells have different assembly costs, pass
`(partitioner, cell_weights)` to `mesh.create_mesh` to balance the work
with PT-SCOTCH or ParMETIS.

Once cells have been distributed, DOLFINx uses reverse Cuthill–McKee ordering
within each rank by default. Use `reorder_fn` to choose a geometric ordering
or supply your own. The {doc}`partitioning demo <demos/demo_partition>`
compares load imbalance and the number of facets cut by each partition.
Graphs can also be partitioned directly from Python with `dolfinx.graph.partition`.
[#4286](https://github.com/FEniCS/dolfinx/pull/4286), [#4439](https://github.com/FEniCS/dolfinx/pull/4439), [#4403](https://github.com/FEniCS/dolfinx/pull/4403), [#4474](https://github.com/FEniCS/dolfinx/pull/4474), [#4635](https://github.com/FEniCS/dolfinx/pull/4635).

### Domain decomposition with PETSc

DOLFINx can assemble a PETSc `MATIS` operator, which stores one local matrix
per MPI rank. This allows PETSc's balancing domain decomposition by
constraints (BDDC) preconditioner to act on the subdomains. Create the mesh
with `GhostMode.none` and request matrix kind `"is"`. The discrete gradient
and curl now use the sparsity of the operator on each mesh entity, which
matters for preconditioners that use the connectivity encoded in the matrix.

The {doc}`domain decomposition demo <demos/demo_dd-solvers>` shows how to
supply rigid body modes for elasticity and a discrete gradient for an H(curl)
problem. It also demonstrates overlapping Schwarz with PETSc's HPDDM
preconditioner. The {doc}`mixed Poisson demo <demos/demo_mixed-poisson>`
uses BDDC for a coupled flux–pressure system.
[#4580](https://github.com/FEniCS/dolfinx/pull/4580), [#4591](https://github.com/FEniCS/dolfinx/pull/4591), [#4605](https://github.com/FEniCS/dolfinx/pull/4605).

### Higher-order Gmsh meshes and VTKHDF round trips

The Gmsh reader now imports complete Lagrange cells across a wider range
of orders. The tested ranges are degrees 1–10 for intervals, triangles,
quadrilaterals and tetrahedra, 1–9 for hexahedra and prisms, and 1–8 for
pyramids. These ranges apply to the cells themselves. Facet tags on prism
and pyramid meshes are still unsupported. [#4617](https://github.com/FEniCS/dolfinx/pull/4617), [#4711](https://github.com/FEniCS/dolfinx/pull/4711).

VTKHDF preserves single- and double-precision coordinates on write.
Linear and quadratic prisms and quadratic serendipity quadrilaterals and
hexahedra can be written and read back with their coordinate element.
VTK output and plotting support linear pyramids. The complete quadratic
Lagrange pyramid has no corresponding VTK cell type.
[#4613](https://github.com/FEniCS/dolfinx/pull/4613), [#4616](https://github.com/FEniCS/dolfinx/pull/4616), [#4623](https://github.com/FEniCS/dolfinx/pull/4623), [#4630](https://github.com/FEniCS/dolfinx/pull/4630), [#4670](https://github.com/FEniCS/dolfinx/pull/4670).

### Finite elements and orientation on surfaces

**Authors**: [Jørgen S. Dokken](https://github.com/jorgensd)

#### H(div) spaces on manifolds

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


#### Consistent cell normals on orientable surfaces

{py:func}`dolfinx.mesh.compute_cell_orientations` returns, for each cell of
an orientable surface, the sign, `1` or `-1`, that makes the normals of all cells
agree. Nothing is stored on the topology. Multiplying
{py:class}`ufl.CellNormal` by these signs, through a piecewise constant
function, gives a consistent normal, as needed for the surface curl
`dot(n, curl(w))` in vorticity formulations.
{doc}`demos/demo_manifold_vorticity` solves mixed Poisson on the sphere with a
rotated Nédélec flux and reproduces the Raviart-Thomas solution.

### Cell marking for adaptive refinement

Use `mesh.mark_equidistribution(values, index_map, theta)` to mark cells
from squared error indicators. It selects entries greater than
`theta**2 * mean(values)`, where the mean is taken over all owned entries
across ranks. The existing `mesh.mark_maximum` now takes the same arguments
and uses `theta * max(values)` as its threshold. Both return local indices
and can mark ghost entries. Update ghost values before calling either
function. [#4476](https://github.com/FEniCS/dolfinx/pull/4476), [#4187](https://github.com/FEniCS/dolfinx/pull/4187).

### Discontinuous mesh geometry

Cells can now have independent coordinate degrees of freedom while retaining
the original mesh topology. For example, to move the cells of an existing
mesh independently, create a coordinate element with `discontinuous=True`
and pass it to `fem.interpolate_geometry`. Forms can be assembled on the
resulting mesh. A shared facet can then have two geometric realizations,
one from each incident cell. [#4544](https://github.com/FEniCS/dolfinx/pull/4544).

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

### Assembly over ridges with data on a codimension-2 submesh

**Authors**: [Jørgen S. Dokken](https://github.com/jorgensd)

A form integrated over the ridges of a mesh (`ufl.dR`) may now have an
argument or coefficient on a codimension-2 submesh, in the same way that a
facet integral may have one on a codimension-1 submesh.

Vertex integrals with data on another mesh remain unsupported and now raise a
message naming the types that are supported.

### Interpolating symmetric tensor fields

**Authors**: [Garth N. Wells](https://github.com/garth-wells) and [Paul T. Kühner](https://github.com/schnellerhase)

`Function.interpolate` can now transfer a tensor field directly between
a blocked symmetric space and a full tensor representation, including
Regge and Hellan–Herrmann–Johnson elements. Interpolation into a symmetric
space expects symmetric input. To take the symmetric part of a general
tensor, symmetrize it explicitly first.
[#4593](https://github.com/FEniCS/dolfinx/pull/4593), [#4644](https://github.com/FEniCS/dolfinx/pull/4644).

A callable interpolated into a symmetric rank-2 tensor space
(`symmetry=True`) may now return only the `d * (d + 1) / 2` components the
space stores, the lower triangle row by row, instead of all `d * d`
components of the `(d, d)` tensor. For a `(3, 3)` tensor that is 6 rows
ordered `(0, 0), (1, 0), (1, 1), (2, 0), (2, 1), (2, 2)`. Returning all
`d * d` components still works. The same applies to `fem::interpolate` and
`Function::interpolate` with a callable in C++
([\#3159](https://github.com/FEniCS/dolfinx/issues/3159)).

### Interpolation between nonmatching meshes

When the source and target meshes overlap only partially, pass
`allow_extrapolation=False` to `fem.create_interpolation_data` to leave
target points outside the source mesh unowned. The default continues to
assign such a point to the closest candidate cell found by the search.
[#4453](https://github.com/FEniCS/dolfinx/pull/4453).

### Component access for Real spaces

For a vector- or tensor-valued Real space, `V.sub(i)` now extracts the
component with flattened index `i`. For example, a vector of global
Lagrange multipliers can be addressed one multiplier at a time.
[#4260](https://github.com/FEniCS/dolfinx/pull/4260).

### Nonlinear solves with PETSc SNES

**Authors**: [Jack Hale](https://github.com/jhale), [Ottar Hellan](https://github.com/ottarph), and [Garth N. Wells](https://github.com/garth-wells)

C++ users now have a `nls::petsc::SNESSolver` class that adapts C++ callables
to the PETSc SNES callback interface and handles PETSc memory management,
approximately following the design of
{py:class}`dolfinx.fem.petsc.NonlinearProblem` on the Python side. The C++
hyperelasticity demo has a full example of use.

Python users should use {py:class}`dolfinx.fem.petsc.NonlinearProblem`, which
works with petsc4py's SNES interface directly. Its `set_update` method accepts
a callback that runs before each nonlinear iteration. Nested systems supply
their field index sets to PETSc for field-split preconditioning even when the
Jacobian also serves as the preconditioning matrix.
[#4433](https://github.com/FEniCS/dolfinx/pull/4433), [#4689](https://github.com/FEniCS/dolfinx/pull/4689).

The {doc}`snap-through buckling demo <demos/demo_snap-through>` uses PETSc's
arc-length solver to follow a hyperelastic arch through a limit point and
plot the load–displacement curve. [#4615](https://github.com/FEniCS/dolfinx/pull/4615).

The `NewtonSolver` and `NewtonSolverNonlinearProblem` classes, deprecated in
v0.10.0 in favor of {py:class}`dolfinx.fem.petsc.NonlinearProblem` for Python
users, have now been removed from both interfaces. As `NewtonSolver` was the
only member of the `dolfinx.nls` module, the module has been removed.

### Blocked sparse matrices and SuperLU_DIST

`la.MatrixCSR.matmul` now multiplies matrices with matching square block
sizes, as arise in vector-valued problems. After final assembly and the
last reverse scatter, `A.eliminate_zeros()` removes all-zero blocks in
place. With a tolerance, it drops a block if every entry has magnitude at
most that tolerance. This ends further assembly into the matrix.
[#4411](https://github.com/FEniCS/dolfinx/pull/4411), [#4647](https://github.com/FEniCS/dolfinx/pull/4647).

SuperLU_DIST now accepts blocked input matrices, including matrices with
different row and column block sizes. The solver uses ParMETIS column
ordering and parallel symbolic factorization by default. The latter can
be controlled with the `ParSymbFact` option.
[#4252](https://github.com/FEniCS/dolfinx/pull/4252), [#4665](https://github.com/FEniCS/dolfinx/pull/4665).

### Mesh construction and repeated assembly

Mesh construction uses threaded topology and permutation routines and
more efficient sorting for large meshes. Pass `num_threads` to
`XDMFFile.read_mesh` or `dolfinx.io.vtkhdf.read_mesh` to set the number
of threads used to build the mesh during import.
[#4302](https://github.com/FEniCS/dolfinx/pull/4302), [#4319](https://github.com/FEniCS/dolfinx/pull/4319), [#4396](https://github.com/FEniCS/dolfinx/pull/4396), [#4527](https://github.com/FEniCS/dolfinx/pull/4527).

Matrix and vector assembly reuse scratch storage inside cell loops.
Assembling a PETSc matrix also avoids redundant index translations when
the row and column maps coincide. In a P1 Poisson benchmark on a tetrahedral
mesh of a cube with 64 subdivisions per side, this reduced matrix reassembly
time from 265 ms to 206 ms.
[#3915](https://github.com/FEniCS/dolfinx/pull/3915), [#4376](https://github.com/FEniCS/dolfinx/pull/4376), [#4438](https://github.com/FEniCS/dolfinx/pull/4438), [benchmark in #4549](https://github.com/FEniCS/dolfinx/pull/4549).

PETSc `LinearProblem` and `NonlinearProblem` cache which degrees of
freedom are constrained. For time-dependent Dirichlet data, update the
boundary values in place. They are read on each solve or nonlinear step.
If the set of constraints changes, assigning `problem.bcs = new_bcs`
rebuilds the cached data. [#4583](https://github.com/FEniCS/dolfinx/pull/4583), [#4589](https://github.com/FEniCS/dolfinx/pull/4589).

### Sharing ghost communication between distributed vectors

Vectors with the same parallel layout can share a communication plan
through `la.vector(index_map, scatterer=...)`. For applications that can
compute while ghost values are in flight, `common.Scatterer` exposes
forward and reverse begin/end operations with an mpi4py request and
caller-supplied buffers. The layout is accessible through the Python
`common.IndexMap` class. [#4487](https://github.com/FEniCS/dolfinx/pull/4487), [#4489](https://github.com/FEniCS/dolfinx/pull/4489), [#4496](https://github.com/FEniCS/dolfinx/pull/4496).

### Python type information and input errors

The Python package now ships type stubs for the compiled bindings.
Type annotations and overloads describe results
such as the single form or nested list of forms returned by `fem.form`,
so editors and type checkers can follow calls through the Python API.
[#4342](https://github.com/FEniCS/dolfinx/pull/4342), [#4383](https://github.com/FEniCS/dolfinx/pull/4383), [#4419](https://github.com/FEniCS/dolfinx/pull/4419).

Python callers now get more specific exceptions for invalid input. For
example, a mismatch between mesh and element precision raises `ValueError`,
and an invalid subelement index raises `IndexError`. Applications that
catch errors from these calls should update their exception handlers.
[#4443](https://github.com/FEniCS/dolfinx/pull/4443), [#4628](https://github.com/FEniCS/dolfinx/pull/4628).

### Using DOLFINx from C++

- CMake projects can link against `dolfinx::dolfinx` after
  `find_package(DOLFINX REQUIRED)`. When PETSc or SLEPc is installed with
  pip, CMake can discover it through the Python interpreter, including
  when building an application against an installed DOLFINx.
  [#4274](https://github.com/FEniCS/dolfinx/pull/4274), [#4469](https://github.com/FEniCS/dolfinx/pull/4469).
- The PETSc linear and nonlinear solver wrappers and the SLEPc eigensolver
  now return the convergence reason from `solve()`. Applications can
  distinguish convergence from divergence at the call site.
  [#4448](https://github.com/FEniCS/dolfinx/pull/4448).
- The custom cell kernel demo compares standard form assembly with direct
  calls to handwritten and FFCx-generated kernels. It shows how to make
  the kernel visible to the compiler for inlining in the cell loop.
  [#4473](https://github.com/FEniCS/dolfinx/pull/4473), [#4553](https://github.com/FEniCS/dolfinx/pull/4553).
- C++ applications using spdlog can configure DOLFINx messages separately
  through the named `dolfinx` logger, available as `dolfinx::logger()`
  after logging is initialized.
  [#4650](https://github.com/FEniCS/dolfinx/pull/4650).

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

### `transfer_meshtags_to_submesh` argument order change

{py:func}`dolfinx.mesh.transfer_meshtags_to_submesh` now takes its
`cell_map`/`vertex_map` arguments in that order (previously
`vertex_map`/`cell_map`), matching the `(entity_map, vertex_map)` order
{py:func}`dolfinx.mesh.create_submesh` returns them in.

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

