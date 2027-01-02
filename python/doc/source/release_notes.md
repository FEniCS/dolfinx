# Release notes

## v0.13.0 (draft)

### Threaded mesh geometry utilities

**Authors**: [Garth N. Wells](https://github.com/garth-wells)

In C++, `mesh::locate_entities`, `mesh::locate_entities_boundary`,
`mesh::exterior_facet_indices` and `mesh::compute_incident_entities`
accept an optional `num_threads`. Computing cell centroids for geometric
partitioning uses the mesh construction threads. The results do not
depend on the number of threads.

**Breaking changes**

- `locate_entities_boundary` no longer creates the vertex-to-cell
  connectivity. Create it before passing located vertices to
  `fem.locate_dofs_topological`, which otherwise raises an error:

  ```python
  msh.topology.create_connectivity(0, msh.topology.dim)
  vertices = mesh.locate_entities_boundary(msh, 0, marker)
  dofs = fem.locate_dofs_topological(V, 0, vertices)
  ```

- The C++ overloads of `mesh::exterior_facet_indices` and
  `mesh::locate_entities` without a facet or entity type index are
  deprecated. Pass the index, which is `0` for a mesh with one type of
  facet or entity.

[#4776](https://github.com/FEniCS/dolfinx/pull/4776).

### Threaded bounding box trees

**Authors**: [Garth N. Wells](https://github.com/garth-wells)

Building a `geometry::BoundingBoxTree` for the entities of a mesh is
faster, including with one thread. In C++, the constructor accepts an
optional `num_threads`. The tree does not depend on the number of
threads.

[#4777](https://github.com/FEniCS/dolfinx/pull/4777).

### Threaded mesh refinement

**Authors**: [Garth N. Wells](https://github.com/garth-wells)

In C++, `refinement::refine` accepts an optional `num_threads`, which is
also used to create the refined mesh. For interval meshes, only this
last step is threaded. The results do not depend on the number of
threads.

**Breaking changes**

- The C++ functions `refinement::plaza::compute_refinement_data` and
  `refinement::create_new_vertices` have a new required argument,
  `num_threads`. Pass `1` for the previous behaviour.

[#4778](https://github.com/FEniCS/dolfinx/pull/4778).

### Threaded function space creation and collapse

**Authors**: [Garth N. Wells](https://github.com/garth-wells) and [Jørgen S.
Dokken](https://github.com/jorgensd)

`functionspace`, `create_dofmaps`, `FunctionSpace.collapse` and
`Function.collapse` accept an optional `num_threads`, as do the
corresponding C++ functions. Collapsing uses the threads only when the
collapsed dofmap has a block structure that the parent does not, e.g.
for a vector-valued subspace of a mixed space. The results do not depend
on the number of threads.

**Breaking changes**

- The C++ functions `fem::create_dofmap` and `fem::create_dofmaps` have a
  new required argument, `num_threads`. Pass `1` for the previous
  behaviour.

[#4812](https://github.com/FEniCS/dolfinx/pull/4812).

### Threaded geometry interpolation

**Authors**: [Garth N. Wells](https://github.com/garth-wells)

`interpolate_geometry` accepts an optional `num_threads`, in C++ and
Python. The threads are used to create the new geometry dofmap; the new
coordinates are computed on one thread. The result does not depend on
the number of threads.

[#4842](https://github.com/FEniCS/dolfinx/pull/4842).

### Faster and better balanced Morton and Hilbert partitioning

**Authors**: [Garth N. Wells](https://github.com/garth-wells)

Partitioning a mesh with `graph.partition_morton` or
`graph.partition_hilbert` is faster, and the partitions are better
balanced. Partitions of long or thin domains, such as channels and
plates, have fewer cut facets. Reordering cells with
`graph.reorder_morton` or `graph.reorder_hilbert` is also faster for most
meshes. The corresponding C++ functions, e.g.
`graph::partition_sfc_hilbert`, have the same changes.

**Breaking changes**

- Meshes partitioned with these functions are distributed differently
  over the MPI ranks than in previous versions.
- The Morton and Hilbert reorderings differ from previous versions if the
  bounding box of the points is not a cube (a square in 2D). The same
  scale is now used in all directions, so the curve is no longer
  stretched with the domain.

[#4851](https://github.com/FEniCS/dolfinx/pull/4851).

### Faster and more robust GJK distance computations

**Authors**: [Garth N. Wells](https://github.com/garth-wells)

The GJK distance algorithm uses a new simplex solver that improves
accuracy for high-aspect-ratio cells, such as those in boundary-layer
meshes, and removes the Boost.Multiprecision dependency
([#3836](https://github.com/FEniCS/dolfinx/issues/3836)). The algorithm
uses the input precision throughout. For very small or large
coordinates, cast all point arrays to `float64` before calling if
intermediate products could underflow or overflow in `float32`.

**Breaking changes**

- In Python, `compute_distance_gjk` returns a vector and a Boolean.
  `compute_distances_gjk` returns an array of vectors and a Boolean
  array. Each flag reports convergence within `max_iterations`, which
  defaults to 15 simplex updates. If a query reaches the limit without
  converging, it returns its last vector. The norm is an upper bound
  on the distance up to floating-point rounding.
- The C++ functions also return pairs. Omit the former explicit
  scalar template arguments so the compiler can deduce the range types.
- `determine_point_ownership` tests each candidate cell using a
  distance cutoff of `100 * eps` times the largest absolute mesh
  coordinate across all ranks. Previously it used the fixed distance
  cutoff `sqrt(10 * eps)`. A cell must first pass the bounding-box
  search with the supplied `padding`. With `find_closest_cell=False`,
  points with no candidate within the cutoff are left unowned.
- `compute_colliding_cells` replaces the fixed distance cutoff of
  `1e-6` with `100 * eps` times the largest absolute coordinate of the
  query point and the candidate cell's nodes. The cutoff can increase
  or decrease depending on the coordinate magnitudes and dtype.

In both collision cutoffs, `eps` is the machine epsilon of the mesh
coordinate type.

[#4771](https://github.com/FEniCS/dolfinx/pull/4771).

### Faster dof reordering

**Authors**: [Garth N. Wells](https://github.com/garth-wells)

Building the graph used to reorder dofs is faster, including with one
thread, and uses `num_threads`. This speeds up `FunctionSpace.collapse`
and `Function.collapse` for a vector-valued subspace of a mixed space,
and C++ function space creation with a `reorder_fn`. The dof numbering is
unchanged.

[#4839](https://github.com/FEniCS/dolfinx/pull/4839).

### Threaded reverse Cuthill-McKee reordering

**Authors**: [Garth N. Wells](https://github.com/garth-wells)

The default reverse Cuthill-McKee cell reordering in mesh construction
uses the mesh construction threads. The reordering does not depend on
the number of threads.
[#4758](https://github.com/FEniCS/dolfinx/pull/4758).

**Breaking changes**

- In C++, `graph::reorder_rcm` takes a required `num_threads` argument.
  In Python, `graph.reorder_rcm` accepts an optional `num_threads`.

### Explicit thread counts in lower-level C++ functions

**Authors**: [Garth N. Wells](https://github.com/garth-wells)

**Breaking changes**

- The following C++ functions require a `num_threads` argument. Pass `1`
  to use one thread.

  - `fem::build_dofmap_data`
  - `graph::build::distribute`, `graph::build::compute_local_to_global`
    and `graph::build::compute_local_to_local`
  - `mesh::compute_connectivity`
  - `mesh::create_geometry`, which also requires `reorder_fn`. Pass
    `nullptr`, the previous default, to skip the reordering.
  - `sort_by_perm` for column-major data

- `graph::build::compute_local_to_local` requires `local1_to_global` to
  be sorted. This is checked only in debug builds.

[#4834](https://github.com/FEniCS/dolfinx/pull/4834).

### Correct dofmaps for collapsed vector-valued subspaces

**Authors**: [Jørgen S. Dokken](https://github.com/jorgensd) and [Garth N.
Wells](https://github.com/garth-wells)

Collapsing a vector-valued subspace of a mixed space gave a wrong dofmap when
the element permutes its dofs, e.g. Lagrange elements of degree 3 or higher.
Functions in the collapsed space, such as the velocity of a P3–P2 Taylor–Hood
pair, were silently wrong. Versions 0.2.0 to 0.12.0 are affected.

**Breaking changes**

- The C++ function `fem::DofMap::collapse` has a new required argument,
  `permute_inv`, after `topology`. Pass `nullptr` if the element does not
  permute its dofs. `FunctionSpace::collapse` is unchanged.
- The C++ functions `fem::create_dofmap` and `fem::create_dofmaps` take a
  `const` topology and no longer create the mesh entities and cell
  permutations that they need. Call the new `fem::create_dof_entities`
  first, and `mesh::Topology::create_cell_permutations` if the element
  permutes its dofs. `fem::create_functionspace` and the Python interface
  are unchanged.

[#4840](https://github.com/FEniCS/dolfinx/pull/4840).

### Complex numbers on Windows

**Authors**: [Garth N. Wells](https://github.com/garth-wells)

Forms and expressions with complex scalar types are supported on
Windows. The Microsoft compiler does not support the C99 complex types,
so on Windows the Python interface generates and compiles complex
kernels as C++. Pass `--language C++` when running `ffcx` directly to
generate complex kernels for this compiler. On all platforms, C++
kernels can be selected for any scalar type with
`form_compiler_options={"language": "C++"}`.

**Breaking changes**

- `has_complex_ufcx_kernels` (C++ and Python) and the C++ macro
  `DOLFINX_NO_STDC_COMPLEX_KERNELS` have been removed.

[#4822](https://github.com/FEniCS/dolfinx/pull/4822).

### Intel macOS wheels

DOLFINx has stopped building wheels for Intel Macs (`macosx_x86_64`).
On Intel Macs, follow the [source installation
instructions](https://github.com/FEniCS/dolfinx#from-source).
See [#4757](https://github.com/FEniCS/dolfinx/issues/4757).

### Matrix insertion callbacks

C++ matrix insertion callbacks (`la::MatSet`) are called as
`(rows, bs0, cols, bs1, values)`, with the data block sizes supplied by the
caller (assemblers, discrete operators and `set_diagonal`). Three-argument
callbacks are no longer supported. `MatrixCSR::mat_add_values()` and
`MatrixCSR::mat_set_values()` no longer take block sizes. `MatrixCSR::add` and
`MatrixCSR::set` take their arguments in the same order as the callbacks.
`la::petsc::Matrix::set_fn` accepts data of any block size, whatever the block
size of the matrix, and replaces `set_block_fn` and `set_block_expand_fn`,
which are removed.
In Python, `MatrixCSR.add(x, rows, cols, bs)` is now
`MatrixCSR.add(rows, bs0, cols, bs1, x)`, and likewise for `MatrixCSR.set`.
Row and column data block sizes may differ, and `x` may be a flat array or
have shape `(len(rows) * bs0, len(cols) * bs1)`.
A `fem.assemble_matrix_fn` callback is now called as
`fn(rows, bs0, cols, bs1, vals)` rather than `fn(rows, cols, vals)` (see
`fem.MatrixInsertionCallback`), and `vals` has shape
`(len(rows) * bs0, len(cols) * bs1)`. The shape was
`(len(rows), len(cols))`, which was wrong for block sizes greater than 1.
Matrix insertion callbacks, in C++ and in Python, should report errors by
throwing or raising an exception. A C++ callback must return `void`; the return
value of a Python callback is ignored.
`la::petsc::Matrix::set_fn` callbacks now also throw on a PETSc error in Release
builds.
`fem.petsc.assemble_matrix` now assembles a form correctly into a matrix with
different block sizes; previously the result could be silently wrong.
See [#4801](https://github.com/FEniCS/dolfinx/issues/4801).

### PETSc C-function bindings moved to `dolfinx.la.petsc`

**Authors**: [Garth N. Wells](https://github.com/garth-wells)

`numba_utils`, `ctypes_utils` and `cffi_utils`, which expose PETSc's
`MatSetValuesLocal` and `MatSetValuesBlockedLocal` to compiled kernels,
have moved from `dolfinx.fem.petsc` to `dolfinx.la.petsc`. They are
loaded on first access, so importing `dolfinx.fem.petsc` or
`dolfinx.la.petsc` no longer loads the PETSc library through ctypes and
CFFI or imports Numba.

**Breaking changes**

- The `dolfinx.fem.petsc` names are deprecated. They emit a
  `DeprecationWarning` and return the classes from `dolfinx.la.petsc`.
- Importing `dolfinx.fem.petsc` no longer registers CFFI's
  `float _Complex` and `double _Complex` types with Numba; this now
  happens when one of the three classes is first accessed. With cffi
  older than 1.17, Numba kernels that pass complex data through CFFI
  and do not use these classes must register the types themselves:

  ```python
  import cffi
  import numba
  import numba.core.typing.cffi_utils as cffi_support

  ffi = cffi.FFI()
  cffi_support.register_type(ffi.typeof("float _Complex"), numba.types.complex64)
  cffi_support.register_type(ffi.typeof("double _Complex"), numba.types.complex128)
  ```

[#4750](https://github.com/FEniCS/dolfinx/pull/4750).

### Debug mode queries

**Authors**: [Garth N. Wells](https://github.com/garth-wells)

`has_debug` reports whether the DOLFINx C++ library was built with
assertions on, in C++ and Python. Checks in C++ header (template) code
follow the build mode of the code that includes it, which can differ.
This mode is reported by `dolfinx::has_debug_caller` in C++, and for the
Python wrappers by `dolfinx.has_debug_wrappers`.
[#4833](https://github.com/FEniCS/dolfinx/pull/4833).

**Breaking changes**

- `dolfinx.has_debug` in Python previously reported the build mode of
  the wrappers. Use `dolfinx.has_debug_wrappers` for this.
- In C++, `dolfinx::has_debug` is no longer `consteval`.

### Removed low-level dofmap binding

**Authors**: [Garth N. Wells](https://github.com/garth-wells)

**Breaking changes**

- `dolfinx.cpp.fem.build_dofmap` is removed. It did not correct the dof
  ordering on each cell for elements that need it, e.g. Lagrange elements
  of degree 3 or higher. Use `dolfinx.fem.functionspace` and its `dofmap`
  instead.

[#4848](https://github.com/FEniCS/dolfinx/pull/4848).

## v0.12.0

Since v0.11.0 we have merged 371 pull requests into DOLFINx, with contributions from 17 people.

See the [full diff from v0.11.0 to v0.12.0](https://github.com/FEniCS/dolfinx/compare/v0.11.0...v0.12.0).

### Experimental binary wheels

**Authors**: [Jack S. Hale](https://github.com/jhale) and [Garth N.
Wells](https://github.com/garth-wells)

[Test PyPI](https://test.pypi.org) now carries development binary wheels of
`fenics-dolfinx` for CPython 3.12 and later on Linux, macOS and Windows. The
wheels include SuperLU_DIST for sparse direct solves and are built without
PETSc. The macOS wheel for the 0.12.0 release targets Apple silicon.
Follow the platform-specific instructions to install a compatible MPI
runtime alongside the wheel. [Per-platform pip
commands](https://github.com/FEniCS/dolfinx/blob/f867adaac6/README.md#pip-beta),
[wheels on Test PyPI](https://test.pypi.org/project/fenics-dolfinx/),
[#4248](https://github.com/FEniCS/dolfinx/pull/4248),
[#4570](https://github.com/FEniCS/dolfinx/pull/4570),
[#4652](https://github.com/FEniCS/dolfinx/pull/4652).

Posting to PyPI is blocked by the name `fenics-dolfinx` not being reservable,
see [this issue](https://github.com/pypi/support/issues/12788).

### Geometric and hybrid mesh partitioning, partition balancing

**Authors**: [Chris Richardson](https://github.com/chrisrichardson), [Garth N.
Wells](https://github.com/garth-wells), and [Jørgen S.
Dokken](https://github.com/jorgensd)

Meshes can be partitioned with a geometric partitioner of Morton or Hilbert
type, or with a hybrid geometric and graph partitioner. Pass `(partitioner,
cell_weights)` to `mesh.create_mesh` to balance unequal per-cell work with
PT-SCOTCH or ParMETIS. The {doc}`partitioning demo <demos/demo_partition>`
compares load imbalance and the number of facets cut by each partition. Use
`dolfinx.graph.partition` to partition a graph directly from Python.
[#4439](https://github.com/FEniCS/dolfinx/pull/4439),
[#4403](https://github.com/FEniCS/dolfinx/pull/4403),
[#4635](https://github.com/FEniCS/dolfinx/pull/4635).

### Custom local cell ordering

**Authors**: [Garth N. Wells](https://github.com/garth-wells)

After partitioning, DOLFINx orders each rank’s cells using reverse
Cuthill–McKee by default. Pass `reorder_fn` to `mesh.create_mesh` to select a
space-filling curve or your own ordering. An identity callback preserves the
local input order. [#4286](https://github.com/FEniCS/dolfinx/pull/4286),
[#4473](https://github.com/FEniCS/dolfinx/pull/4473),
[#4474](https://github.com/FEniCS/dolfinx/pull/4474).

### Domain decomposition with PETSc

**Authors**: [Garth N. Wells](https://github.com/garth-wells) and [Stefano
Zampini](https://github.com/stefanozampini)

Request matrix kind `"is"` on a mesh with `GhostMode.none` to assemble a PETSc
`MATIS` operator for Balanced-Domain Decomposition (BDDC) preconditioning. The
{doc}`domain decomposition demo <demos/demo_dd-solvers>` shows how to supply
rigid body modes for elasticity and a discrete gradient for an H(curl) problem.
The {doc}`mixed Poisson demo <demos/demo_mixed-poisson>` applies BDDC to a
coupled flux–pressure system.
[#4580](https://github.com/FEniCS/dolfinx/pull/4580),
[#4591](https://github.com/FEniCS/dolfinx/pull/4591),
[#4605](https://github.com/FEniCS/dolfinx/pull/4605).

### Higher-order Gmsh meshes

**Authors**: [Garth N. Wells](https://github.com/garth-wells) and [Jørgen S.
Dokken](https://github.com/jorgensd)

The Gmsh reader now imports complete Lagrange intervals, triangles,
quadrilaterals and tetrahedra to 'very high' orders. The tested range extends
through degree 9 for hexahedra and prisms and degree 8 for pyramids. Facet tags
on prism and pyramid meshes remain unsupported.
[#4617](https://github.com/FEniCS/dolfinx/pull/4617),
[#4711](https://github.com/FEniCS/dolfinx/pull/4711).

### VTKHDF mesh round trips

**Authors**: [Garth N. Wells](https://github.com/garth-wells) and [Jørgen S.
Dokken](https://github.com/jorgensd)

VTKHDF preserves single- and double-precision coordinates on write. Linear and
quadratic prisms now round-trip with their coordinate element. The same holds
for quadratic serendipity quadrilaterals and hexahedra.
[#4613](https://github.com/FEniCS/dolfinx/pull/4613),
[#4616](https://github.com/FEniCS/dolfinx/pull/4616),
[#4623](https://github.com/FEniCS/dolfinx/pull/4623),
[#4630](https://github.com/FEniCS/dolfinx/pull/4630),
[#4670](https://github.com/FEniCS/dolfinx/pull/4670).

### H(div) spaces on manifolds

**Authors**: [Jørgen S. Dokken](https://github.com/jorgensd) and [Garth N.
Wells](https://github.com/garth-wells)

Raviart–Thomas and Brezzi–Douglas–Marini spaces and their quadrilateral
counterparts now work on surfaces, including a non-orientable {doc}`Möbius
strip <demos/demo_mobius>`. Call `mesh.topology.create_facet_orientations()`
before creating the space so adjacent cells agree on the sign of shared facet
degrees of freedom. Recomputing the orientations later invalidates existing
function data on those spaces.
[#4574](https://github.com/FEniCS/dolfinx/pull/4574),
[#4625](https://github.com/FEniCS/dolfinx/pull/4625).

### Consistent surface normals

**Authors**: [Jørgen S. Dokken](https://github.com/jorgensd) and [Jack S.
Hale](https://github.com/jhale)

`mesh.compute_cell_orientations` returns one sign per cell of an orientable
surface. Multiply `ufl.CellNormal` by these signs, stored in a piecewise
constant function, to obtain a consistent normal. The {doc}`vorticity demo
<demos/demo_manifold_vorticity>` uses it to compute a surface curl on the
sphere. [#4668](https://github.com/FEniCS/dolfinx/pull/4668).

### Cell marking for adaptive refinement

**Authors**: [Paul T. Kühner](https://github.com/schnellerhase) and [Jack S.
Hale](https://github.com/jhale)

`mesh.mark_equidistribution` selects squared error indicators above `theta**2`
times their global mean. `mesh.mark_maximum` compares against `theta` times the
global maximum. Both compute thresholds from owned entries and return local
indices, so update ghost values before marking.
[#4476](https://github.com/FEniCS/dolfinx/pull/4476),
[#4187](https://github.com/FEniCS/dolfinx/pull/4187).

### Discontinuous mesh geometry

**Authors**: [Jørgen S. Dokken](https://github.com/jorgensd)

With a discontinuous coordinate element, each cell has its own coordinate
degrees of freedom. To use one on an existing mesh, create a coordinate element
with `discontinuous=True` and pass it to `fem.interpolate_geometry`. The
resulting mesh retains the original topology, and forms can be assembled using
each cell’s geometry. [#4544](https://github.com/FEniCS/dolfinx/pull/4544).

### Expressions and forms on lower-dimensional entities

**Authors**: [Jørgen S. Dokken](https://github.com/jorgensd)

`fem.Expression.eval` can now evaluate on ridges and peaks using `(cell, local
entity index)` pairs and points on the reference entity. The new `entity_dim`
and `num_points` properties describe the evaluation domain and point count.
Forms integrated over ridges with `ufl.dR` can also take an argument or
coefficient defined on a codimension-two submesh.
[#4562](https://github.com/FEniCS/dolfinx/pull/4562),
[#4501](https://github.com/FEniCS/dolfinx/pull/4501).

### Symmetric tensor interpolation

**Authors**: [Garth N. Wells](https://github.com/garth-wells) and [Paul T.
Kühner](https://github.com/schnellerhase)

`Function.interpolate` now transfers fields directly between blocked symmetric
and full tensor representations, including Regge and Hellan–Herrmann–Johnson
elements. A Python or C++ callable may supply just the lower triangle in row
order, giving six components for a symmetric 3 × 3 tensor. Full tensor input is
still accepted and should be symmetric when interpolating into a symmetric
space. [#4593](https://github.com/FEniCS/dolfinx/pull/4593),
[#4644](https://github.com/FEniCS/dolfinx/pull/4644),
[#4680](https://github.com/FEniCS/dolfinx/pull/4680).

### Interpolation on partially overlapping meshes

**Authors**: [Jørgen S. Dokken](https://github.com/jorgensd) and [Garth N.
Wells](https://github.com/garth-wells)

`fem.create_interpolation_data` now accepts `allow_extrapolation`. Set it to
`False` to leave target points outside the source mesh unowned. The default
assigns such a point to the closest candidate cell found by the search.
[#4453](https://github.com/FEniCS/dolfinx/pull/4453).

### Components of Real spaces

**Authors**: [Jørgen S. Dokken](https://github.com/jorgensd), [Paul T.
Kühner](https://github.com/schnellerhase), and [Garth N.
Wells](https://github.com/garth-wells)

`V.sub(i)` now extracts one component of a vector- or tensor-valued Real space.
Tensor components use a single flattened index. This lets applications address
individual global Lagrange multipliers in a blocked space.
[#4260](https://github.com/FEniCS/dolfinx/pull/4260).

### Nonlinear solves with PETSc SNES

**Authors**: [Jack S. Hale](https://github.com/jhale), [Ottar
Hellan](https://github.com/ottarph), and [Jørgen S.
Dokken](https://github.com/jorgensd)

The deprecated Newton solver has been removed from both interfaces. C++ users
can pass residual and Jacobian callbacks to `nls::petsc::SNESSolver`, as in the
hyperelasticity demo. In Python, `fem.petsc.NonlinearProblem.set_update`
registers a callback before each nonlinear iteration, and nested problems
support field-split preconditioning with the Jacobian itself.
[#4433](https://github.com/FEniCS/dolfinx/pull/4433),
[#4462](https://github.com/FEniCS/dolfinx/pull/4462),
[#4689](https://github.com/FEniCS/dolfinx/pull/4689).

### Cahn–Hilliard block preconditioning demo

**Authors**: [Garth N. Wells](https://github.com/garth-wells)

The {doc}`Cahn–Hilliard demo with block preconditioning
<demos/demo_cahn-hilliard-block>` solves for concentration and chemical
potential using a PETSc field split. It shows how to assemble the Jacobian as a
nested block matrix and supply a Schur complement approximation in Python. The
Krylov iteration count stays nearly constant as the mesh is refined in this
example. [#4627](https://github.com/FEniCS/dolfinx/pull/4627).

### Acoustic scattering demo

**Authors**: [Garth N. Wells](https://github.com/garth-wells)

The revised {doc}`Helmholtz demo <demos/demo_helmholtz>` models a sound wave
scattering from rigid obstacles on a curved Gmsh mesh. For a circular cylinder,
it compares the computed pressure field with an analytical solution. It also
shows how to solve the complex-valued problem with a real-scalar PETSc build.
[#4631](https://github.com/FEniCS/dolfinx/pull/4631).

### Snap-through buckling demo

**Authors**: [Garth N. Wells](https://github.com/garth-wells)

The {doc}`snap-through demo <demos/demo_snap-through>` follows a shallow
hyperelastic arch as it buckles under pressure. It uses PETSc’s arc-length
solver to trace the equilibrium path through a limit point. The example plots
the load–displacement curve and the corresponding deformed shapes.
[#4615](https://github.com/FEniCS/dolfinx/pull/4615).

### Blocked sparse matrices

**Authors**: [Chris Richardson](https://github.com/chrisrichardson)

`la.MatrixCSR.matmul` now multiplies matrices with matching square block sizes.
After the final reverse scatter, `A.eliminate_zeros()` removes all-zero blocks
and ends further assembly into the matrix. Pass a tolerance to drop blocks in
which every entry has magnitude at most that value.
[#4411](https://github.com/FEniCS/dolfinx/pull/4411),
[#4647](https://github.com/FEniCS/dolfinx/pull/4647).

### SuperLU_DIST

**Authors**: [Jack S. Hale](https://github.com/jhale)

SuperLU_DIST now accepts blocked matrices, including different row and column
block sizes. The default column ordering is ParMETIS. Parallel symbolic
factorization is enabled by default and can be controlled with `ParSymbFact`.
Various bugs have been found and fixed upstream in SuperLU_DIST, and so we
require SuperLU_DIST 9.4.0 and above.
[#4252](https://github.com/FEniCS/dolfinx/pull/4252),
[#4665](https://github.com/FEniCS/dolfinx/pull/4665).

### Threaded mesh construction and geometry queries

**Authors**: [Garth N. Wells](https://github.com/garth-wells),
[MariusCausemann](https://github.com/MariusCausemann), [Chris
Richardson](https://github.com/chrisrichardson), and [Jørgen S.
Dokken](https://github.com/jorgensd)

Mesh reading and construction uses threaded topology and permutation routines
and more efficient sorting for large meshes. Both `XDMFFile.read_mesh` and
`dolfinx.io.vtkhdf.read_mesh` now accept `num_threads`. Set it to the number of
threads per MPI rank to use when building the imported mesh. The same option is
available for `Mesh.h`, `cell_normals`, `compute_midpoints`, and
`entities_to_geometry`. [#4302](https://github.com/FEniCS/dolfinx/pull/4302),
[#4319](https://github.com/FEniCS/dolfinx/pull/4319),
[#4396](https://github.com/FEniCS/dolfinx/pull/4396),
[#4527](https://github.com/FEniCS/dolfinx/pull/4527),
[#4380](https://github.com/FEniCS/dolfinx/pull/4380),
[#4746](https://github.com/FEniCS/dolfinx/pull/4746).

### Faster repeated assembly

**Authors**: [Garth N. Wells](https://github.com/garth-wells)

Matrix and vector assembly now reuse scratch storage inside cell loops. PETSc
matrix assembly also skips redundant index translations when row and column
maps coincide. [#3915](https://github.com/FEniCS/dolfinx/pull/3915),
[#4376](https://github.com/FEniCS/dolfinx/pull/4376),
[#4438](https://github.com/FEniCS/dolfinx/pull/4438),
[#4549](https://github.com/FEniCS/dolfinx/pull/4549).

### Updating Dirichlet conditions

**Authors**: [Garth N. Wells](https://github.com/garth-wells) and [Jack S.
Hale](https://github.com/jhale)

PETSc `LinearProblem` and `NonlinearProblem` cache the constrained degrees of
freedom. For time-dependent data, update the boundary values in place before
the next solve or nonlinear step. Assign `problem.bcs = new_bcs` when the set
of constraints changes. [#4583](https://github.com/FEniCS/dolfinx/pull/4583),
[#4589](https://github.com/FEniCS/dolfinx/pull/4589).

### Ghost exchange for distributed vectors

**Authors**: [Jack S. Hale](https://github.com/jhale) and [Garth N.
Wells](https://github.com/garth-wells)

Vectors with the same `common.IndexMap` can reuse a communication plan through
the `scatterer` argument to `la.vector`. `common.Scatterer` exposes begin and
end operations for forward and reverse exchange. Start the exchange, compute
using owned values, then complete the exchange before reading the receive
buffer. [#4487](https://github.com/FEniCS/dolfinx/pull/4487),
[#4489](https://github.com/FEniCS/dolfinx/pull/4489),
[#4496](https://github.com/FEniCS/dolfinx/pull/4496).

### Exception types in Python and C++

**Authors**: [Jack S. Hale](https://github.com/jhale) and [Garth N.
Wells](https://github.com/garth-wells)

Code that catches `RuntimeError` for invalid input may need a more specific
handler. A wrong output shape for `Expression.eval` raises `ValueError`, and an
out-of-range subspace index raises `IndexError`. In C++ catch
`std::invalid_argument` for invalid arguments and `std::out_of_range` for
out-of-range indices. Python raises `TypeError` for an unsupported mesh
coordinate dtype and `KeyError` for a missing coefficient or constant in
`fem.create_form`. [#4443](https://github.com/FEniCS/dolfinx/pull/4443),
[#4519](https://github.com/FEniCS/dolfinx/pull/4519),
[#4628](https://github.com/FEniCS/dolfinx/pull/4628).

### Modernized CMake build

**Authors**: [Jack S. Hale](https://github.com/jhale), [Garth N.
Wells](https://github.com/garth-wells), and [Jonathan
Shimwell](https://github.com/shimwell)

After `find_package(DOLFINX REQUIRED)`, link your C++ application to
`dolfinx::dolfinx` to inherit the library’s include paths and link
dependencies. When building DOLFINx, set optional dependencies such as
`DOLFINX_ENABLE_PETSC` to `AUTO` to use them if found, `ON` to require them, or
`OFF` to disable them. CMake can locate pip-installed PETSc and SLEPc through
Python, with `PETSC_DIR` and `SLEPC_DIR` available as overrides. Set
`DOLFINX_BUILD_DEMOS=ON` to build the C++ demos alongside the library, or build
an individual demo against an installed DOLFINx.
[#4274](https://github.com/FEniCS/dolfinx/pull/4274),
[#4340](https://github.com/FEniCS/dolfinx/pull/4340),
[#4469](https://github.com/FEniCS/dolfinx/pull/4469),
[#4541](https://github.com/FEniCS/dolfinx/pull/4541).

### Optional HDF5 support

**Authors**: [Paul T. Kühner](https://github.com/schnellerhase)

HDF5 is now optional. CMake detects HDF5 by default, and
`DOLFINX_ENABLE_HDF5=ON` or `OFF` explicitly requires or disables it. XDMF and
VTKHDF I/O require an HDF5-enabled build. Python applications can check
`dolfinx.has_hdf5` before using either format and C++ applications can check
`HAS_HDF5` [#4727](https://github.com/FEniCS/dolfinx/pull/4727).

### Entity permutations by dimension

**Authors**: [Jørgen S. Dokken](https://github.com/jorgensd) and [Garth N.
Wells](https://github.com/garth-wells)

Use `topology.create_entity_permutations(dim)` and
`get_entity_permutations(dim)` for a single entity dimension. Call
`create_cell_permutations()` before `get_cell_permutation_info()` when you need
packed cell orientations. Both computations now work directly from cell
vertices, so call `create_entities(dim)` explicitly if later code needs those
entities. [#3904](https://github.com/FEniCS/dolfinx/pull/3904),
[#4620](https://github.com/FEniCS/dolfinx/pull/4620).

### Smaller Changes

- Distance queries between convex bodies now need fewer dot products when the
  GJK search reaches a tetrahedron.
  [#4712](https://github.com/FEniCS/dolfinx/pull/4712).
- Python type stubs cover the compiled bindings, and type checkers can infer
  whether `fem.form` returns a single form or a nested list.
  [#4342](https://github.com/FEniCS/dolfinx/pull/4342),
  [#4383](https://github.com/FEniCS/dolfinx/pull/4383),
  [#4419](https://github.com/FEniCS/dolfinx/pull/4419).
- Pass `cell_to_parent` before `vertex_to_parent` in
  `mesh.transfer_meshtags_to_submesh`, matching the order returned by
  `mesh.create_submesh`. [#4518](https://github.com/FEniCS/dolfinx/pull/4518).
- On Linux and macOS, load PETSc symbols with `ctypes.CDLL(PETSc.__file__)`
  after `from petsc4py import PETSc` to replace `get_petsc_lib()`.
  [#4735](https://github.com/FEniCS/dolfinx/pull/4735).
- The C++ PETSc and SLEPc solver wrappers return the convergence reason from
  `solve()`. [#4448](https://github.com/FEniCS/dolfinx/pull/4448).
- Sparsity-pattern construction stores cell contributions as blocks until
  finalization, reducing temporary memory use.
  [#4556](https://github.com/FEniCS/dolfinx/pull/4556).
- `common::Scatterer` now exchanges ghost data using MPI neighbourhood
  collectives. [#4478](https://github.com/FEniCS/dolfinx/pull/4478).
- HDF5 reads now size their buffers correctly when a rank reads more than 2³¹
  elements. [#4612](https://github.com/FEniCS/dolfinx/pull/4612).
- C++ applications can include individual FEM headers for form creation,
  sparsity patterns and geometry interpolation, or continue to include
  `dolfinx/fem/utils.h`. [#4548](https://github.com/FEniCS/dolfinx/pull/4548).
- The C++ custom kernel demo shows how to inline handwritten and FFCx-generated
  kernels in the assembly loop.
  [#4473](https://github.com/FEniCS/dolfinx/pull/4473),
  [#4553](https://github.com/FEniCS/dolfinx/pull/4553).
- After `dolfinx::init_logging`, use `dolfinx::logger()` to set the library’s
  log level independently of the application’s.
  [#4650](https://github.com/FEniCS/dolfinx/pull/4650).

### Bug fixes

Bug fixes cover assembly, interpolation, mesh refinement, parallel
communication, solver interfaces, file I/O, memory handling, and many other
areas.

[#4258](https://github.com/FEniCS/dolfinx/pull/4258),
[#4281](https://github.com/FEniCS/dolfinx/pull/4281),
[#4296](https://github.com/FEniCS/dolfinx/pull/4296),
[#4299](https://github.com/FEniCS/dolfinx/pull/4299),
[#4325](https://github.com/FEniCS/dolfinx/pull/4325),
[#4326](https://github.com/FEniCS/dolfinx/pull/4326),
[#4328](https://github.com/FEniCS/dolfinx/pull/4328),
[#4329](https://github.com/FEniCS/dolfinx/pull/4329),
[#4333](https://github.com/FEniCS/dolfinx/pull/4333),
[#4343](https://github.com/FEniCS/dolfinx/pull/4343),
[#4352](https://github.com/FEniCS/dolfinx/pull/4352),
[#4357](https://github.com/FEniCS/dolfinx/pull/4357),
[#4368](https://github.com/FEniCS/dolfinx/pull/4368),
[#4379](https://github.com/FEniCS/dolfinx/pull/4379),
[#4381](https://github.com/FEniCS/dolfinx/pull/4381),
[#4393](https://github.com/FEniCS/dolfinx/pull/4393),
[#4399](https://github.com/FEniCS/dolfinx/pull/4399),
[#4405](https://github.com/FEniCS/dolfinx/pull/4405),
[#4413](https://github.com/FEniCS/dolfinx/pull/4413),
[#4425](https://github.com/FEniCS/dolfinx/pull/4425),
[#4428](https://github.com/FEniCS/dolfinx/pull/4428),
[#4432](https://github.com/FEniCS/dolfinx/pull/4432),
[#4446](https://github.com/FEniCS/dolfinx/pull/4446),
[#4461](https://github.com/FEniCS/dolfinx/pull/4461),
[#4464](https://github.com/FEniCS/dolfinx/pull/4464),
[#4465](https://github.com/FEniCS/dolfinx/pull/4465),
[#4468](https://github.com/FEniCS/dolfinx/pull/4468),
[#4479](https://github.com/FEniCS/dolfinx/pull/4479),
[#4481](https://github.com/FEniCS/dolfinx/pull/4481),
[#4486](https://github.com/FEniCS/dolfinx/pull/4486),
[#4491](https://github.com/FEniCS/dolfinx/pull/4491),
[#4506](https://github.com/FEniCS/dolfinx/pull/4506),
[#4510](https://github.com/FEniCS/dolfinx/pull/4510),
[#4511](https://github.com/FEniCS/dolfinx/pull/4511),
[#4515](https://github.com/FEniCS/dolfinx/pull/4515),
[#4524](https://github.com/FEniCS/dolfinx/pull/4524),
[#4537](https://github.com/FEniCS/dolfinx/pull/4537),
[#4545](https://github.com/FEniCS/dolfinx/pull/4545),
[#4546](https://github.com/FEniCS/dolfinx/pull/4546),
[#4547](https://github.com/FEniCS/dolfinx/pull/4547),
[#4558](https://github.com/FEniCS/dolfinx/pull/4558),
[#4568](https://github.com/FEniCS/dolfinx/pull/4568),
[#4569](https://github.com/FEniCS/dolfinx/pull/4569),
[#4577](https://github.com/FEniCS/dolfinx/pull/4577),
[#4584](https://github.com/FEniCS/dolfinx/pull/4584),
[#4600](https://github.com/FEniCS/dolfinx/pull/4600),
[#4609](https://github.com/FEniCS/dolfinx/pull/4609),
[#4610](https://github.com/FEniCS/dolfinx/pull/4610),
[#4612](https://github.com/FEniCS/dolfinx/pull/4612),
[#4613](https://github.com/FEniCS/dolfinx/pull/4613),
[#4616](https://github.com/FEniCS/dolfinx/pull/4616),
[#4618](https://github.com/FEniCS/dolfinx/pull/4618),
[#4621](https://github.com/FEniCS/dolfinx/pull/4621),
[#4623](https://github.com/FEniCS/dolfinx/pull/4623),
[#4630](https://github.com/FEniCS/dolfinx/pull/4630),
[#4641](https://github.com/FEniCS/dolfinx/pull/4641),
[#4663](https://github.com/FEniCS/dolfinx/pull/4663),
[#4664](https://github.com/FEniCS/dolfinx/pull/4664),
[#4670](https://github.com/FEniCS/dolfinx/pull/4670),
[#4672](https://github.com/FEniCS/dolfinx/pull/4672),
[#4673](https://github.com/FEniCS/dolfinx/pull/4673),
[#4689](https://github.com/FEniCS/dolfinx/pull/4689),
[#4708](https://github.com/FEniCS/dolfinx/pull/4708),
[#4710](https://github.com/FEniCS/dolfinx/pull/4710),
[#4714](https://github.com/FEniCS/dolfinx/pull/4714),
[#4718](https://github.com/FEniCS/dolfinx/pull/4718),
[#4719](https://github.com/FEniCS/dolfinx/pull/4719),
[#4720](https://github.com/FEniCS/dolfinx/pull/4720),
[#4722](https://github.com/FEniCS/dolfinx/pull/4722),
[#4723](https://github.com/FEniCS/dolfinx/pull/4723),
[#4726](https://github.com/FEniCS/dolfinx/pull/4726),
[#4728](https://github.com/FEniCS/dolfinx/pull/4728),
[#4737](https://github.com/FEniCS/dolfinx/pull/4737),
[#4743](https://github.com/FEniCS/dolfinx/pull/4743)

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

