.. DOLFINx demos

Demos
=====

These demos illustrate the use of DOLFINx. Each is available as a Python
script and as a Jupyter notebook (see the "Download sources" box at the
top of each demo page). If you are new to DOLFINx, start with
:doc:`demos/demo_poisson` and then work through *Getting started*.

The remaining sections are organised by topic rather than by difficulty,
and a demo that illustrates more than one topic is listed in more than
one section. Some demos have additional requirements, noted below: the
electromagnetics demos require DOLFINx to be built with complex PETSc
scalars, and a few demos only run in serial.


Getting started
---------------

* :doc:`demos/demo_poisson` -- the recommended starting point: solve the
  Poisson equation with mixed Dirichlet/Neumann boundary conditions.
* :doc:`demos/demo_biharmonic` -- solve the biharmonic equation using an
  interior penalty discontinuous Galerkin method.


Interpolation, IO and visualisation
-----------------------------------

* :doc:`demos/demo_pyvista` -- visualise finite element functions with
  PyVista, including warp-by-scalar and warp-by-vector plots.
* :doc:`demos/demo_interpolation-io` -- interpolate into an
  :math:`H(\mathrm{curl})` Nédélec space and visualise it via a
  discontinuous Lagrange space.


Mixed and hybridised formulations
---------------------------------

* :doc:`demos/demo_mixed-poisson` -- solve the Poisson equation in mixed
  (flux, potential) form with a block-preconditioned iterative solver.
* :doc:`demos/demo_stokes` -- solve the Stokes equations with Taylor-Hood
  elements, comparing five block and monolithic solver strategies.
* :doc:`demos/demo_navier-stokes` -- solve the Navier-Stokes equations
  with a divergence-conforming discontinuous Galerkin method.
* :doc:`demos/demo_hdg` -- solve the Poisson equation with a hybridised
  discontinuous Galerkin (HDG) scheme, using a submesh of facets.
* :doc:`demos/demo_static-condensation` -- solve a mixed linear
  elasticity formulation with static condensation of the stress
  degrees-of-freedom, using a numba-generated kernel.


Problems on manifolds
---------------------

* :doc:`demos/demo_manifold` -- solve the Poisson equation in mixed form
  on the sphere, with Raviart-Thomas elements on a surface taken from a
  Gmsh volume mesh, signing the facets whose cells disagree on the
  normal.
* :doc:`demos/demo_manifold_vorticity` -- solve the mixed Poisson
  problem of :doc:`demos/demo_manifold` with a Nédélec flux rotated by a
  consistently oriented cell normal, as in vorticity formulations.
* :doc:`demos/demo_mobius` -- solve the same equation on a Möbius strip,
  where no consistent orientation of the cells exists, on a higher-order
  mesh built by hand, with a cylinder as a control.
* :doc:`demos/demo_mobius_eikonal` -- compute the distance to the
  boundary of a Möbius strip, solving the eikonal equation with the
  latent variable proximal point algorithm in mixed form.
* :doc:`demos/demo_branching_manifold` -- solve the Poisson equation in
  mixed form on three sheets meeting along a line, with a
  Raviart-Thomas space on each sheet, coupled by a Lagrange multiplier
  on the joint, transferring mesh tags to the submeshes of the sheets.


Time-dependent and nonlinear problems
-------------------------------------

* :doc:`demos/demo_cahn-hilliard` -- solve the time-dependent, nonlinear
  Cahn-Hilliard equation with a Newton solver.
* :doc:`demos/demo_cahn-hilliard-block` -- solve the same equation with
  a Schur complement block preconditioner, driving PETSc's ``SNES`` directly.
* :doc:`demos/demo_snap-through` -- trace the snap-through buckling of a
  hyperelastic arch past a limit point, using PETSc's ``SNESNEWTONAL``
  arc-length continuation solver.
* :doc:`demos/demo_navier-stokes` -- time-step the semi-implicit
  divergence-conforming Navier-Stokes scheme (see also *Mixed and
  hybridised formulations*).


Linear solvers, preconditioners and matrix-free methods
----------------------------------------------------------

* :doc:`demos/demo_elasticity` -- solve the linear elasticity equations
  using a smoothed aggregation algebraic multigrid solver.
* :doc:`demos/demo_pyamg` -- solve the Poisson and linearised elasticity
  equations using algebraic multigrid from `pyamg
  <https://github.com/pyamg/pyamg>`_ (serial only).
* :doc:`demos/demo_stokes` -- see *Mixed and hybridised formulations*:
  five Stokes solver configurations, from block-preconditioned to fully
  monolithic.
* :doc:`demos/demo_mixed-poisson` -- see *Mixed and hybridised
  formulations*: a block-preconditioned solver, including a Hypre AMS
  preconditioner for :math:`H(\mathrm{div})`.
* :doc:`demos/demo_cahn-hilliard-block` -- see *Time-dependent and
  nonlinear problems*: a Schur complement block preconditioner for the
  Cahn-Hilliard equation, with a user-supplied PETSc Python
  preconditioner.
* :doc:`demos/demo_dd-solvers` -- solve the Poisson, linearised
  elasticity and curl-curl equations with BDDC and PCHPDDM domain
  decomposition preconditioners, using PETSc's unassembled ``MATIS``
  matrix format.
* :doc:`demos/demo_poisson-matrix-free` -- solve the Poisson equation
  with a matrix-free conjugate gradient solver.
* :doc:`demos/demo_matrix-free-petsc` -- solve a blocked projection
  problem with a matrix-free PETSc ``SHELL`` operator.
* :doc:`demos/demo_types` -- solve the Poisson equation using different
  scalar types (single/double precision, real/complex) and SciPy sparse
  solvers.
* :doc:`demos/demo_helmholtz_schwarz` -- see *Acoustics and wave
  scattering*: precondition the Helmholtz equation with a two-level
  overlapping Schwarz method that runs in parallel, using impedance
  transmission between subdomains and a Dirichlet-to-Neumann coarse
  space (with real PETSc scalars it runs on one process only).


Custom and advanced finite elements
--------------------------------------

* :doc:`demos/demo_lagrange-variants` -- create Lagrange elements with
  different node placements (equispaced versus Gauss--Lobatto--Legendre)
  using Basix.
* :doc:`demos/demo_tnt-elements` -- define a custom finite element (a
  tiniest tensor element) using Basix's custom element interface.


Mesh generation, partitioning and parallel data
---------------------------------------------------

* :doc:`demos/demo_gmsh` -- generate and tag meshes using the Gmsh
  Python interface.
* :doc:`demos/demo_partition` -- compare graph and geometric mesh
  partitioning strategies and measure partition quality.
* :doc:`demos/demo_comm-pattern` -- build and analyse the parallel
  communication pattern of a distributed mesh with NetworkX.
* :doc:`demos/demo_mixed-topology` -- solve a Helmholtz problem on a
  mesh with mixed cell topology (in development, serial only).
* :doc:`demos/demo_manifold` -- see *Problems on manifolds*: take the
  boundary of a Gmsh volume mesh as a submesh.
* :doc:`demos/demo_mobius` -- see *Problems on manifolds*: build a
  non-orientable higher-order surface mesh by hand.
* :doc:`demos/demo_helmholtz` -- see *Acoustics and wave scattering*:
  build an exterior scattering domain with Gmsh from Boolean geometry,
  using a mesh size field and curved cells.


Acoustics and wave scattering
-----------------------------

* :doc:`demos/demo_helmholtz` -- solve the Helmholtz equation for the
  sound scattered by rigid obstacles, with a complex-valued formulation
  and an approximate radiation condition on the truncated domain, and
  verify it against a series solution (requires Gmsh).
* :doc:`demos/demo_helmholtz_schwarz` -- solve the same scattering
  problem with GMRES and a two-level overlapping Schwarz preconditioner,
  in parallel (requires Gmsh and a graph partitioner).


Structural mechanics
--------------------

* :doc:`demos/demo_elasticity` -- see *Linear solvers, preconditioners
  and matrix-free methods*: solve three-dimensional linear elasticity.
* :doc:`demos/demo_shell` -- solve a parametrised cylindrical shell
  with the linear Naghdi and TDNNS formulations and verify the Naghdi
  solution against a manufactured displacement.
* :doc:`demos/demo_shell_gmsh` -- solve a flared, perforated shell on an
  embedded mesh using drilling stabilisation in the displacement
  formulation and Regge interpolation in TDNNS (requires Gmsh).


Electromagnetics
----------------

All demos in this section require DOLFINx to be built with complex
PETSc scalars.

* :doc:`demos/demo_half-loaded-waveguide` -- compute eigenmodes of a
  half-loaded rectangular waveguide using SLEPc.
* :doc:`demos/demo_scattering-boundary-conditions` -- simulate
  electromagnetic scattering from a wire using scattering boundary
  conditions.
* :doc:`demos/demo_pml` -- simulate electromagnetic scattering from a
  wire using a perfectly matched layer (PML).
* :doc:`demos/demo_axis` -- simulate axisymmetric electromagnetic
  scattering from a sphere using an axisymmetric PML.


..
   The hidden toctrees below are the master site map for Sphinx, and
   group the left sidebar by the same topics as the sections above.
   Each demo appears in exactly one of them -- a demo that illustrates
   several topics is cross-referenced in the text rather than listed
   twice, since a second toctree entry would make the sidebar
   ambiguous.

.. toctree::
   :hidden:
   :maxdepth: 1
   :caption: Getting started

   demos/demo_poisson.md
   demos/demo_biharmonic.md

.. toctree::
   :hidden:
   :maxdepth: 1
   :caption: Interpolation, IO and visualisation

   demos/demo_pyvista.md
   demos/demo_interpolation-io.md

.. toctree::
   :hidden:
   :maxdepth: 1
   :caption: Mixed and hybridised formulations

   demos/demo_mixed-poisson.md
   demos/demo_manifold.md
   demos/demo_manifold_vorticity.md
   demos/demo_mobius.md
   demos/demo_mobius_eikonal.md
   demos/demo_branching_manifold.md
   demos/demo_stokes.md
   demos/demo_navier-stokes.md
   demos/demo_hdg.md
   demos/demo_static-condensation.md

.. toctree::
   :hidden:
   :maxdepth: 1
   :caption: Time-dependent and nonlinear problems

   demos/demo_cahn-hilliard.md
   demos/demo_cahn-hilliard-block.md
   demos/demo_snap-through.md

.. toctree::
   :hidden:
   :maxdepth: 1
   :caption: Linear solvers and matrix-free methods

   demos/demo_elasticity.md
   demos/demo_pyamg.md
   demos/demo_dd-solvers.md
   demos/demo_poisson-matrix-free.md
   demos/demo_matrix-free-petsc.md
   demos/demo_types.md

.. toctree::
   :hidden:
   :maxdepth: 1
   :caption: Custom and advanced finite elements

   demos/demo_lagrange-variants.md
   demos/demo_tnt-elements.md

.. toctree::
   :hidden:
   :maxdepth: 1
   :caption: Mesh generation, partitioning and parallel data

   demos/demo_gmsh.md
   demos/demo_partition.md
   demos/demo_comm-pattern.md
   demos/demo_mixed-topology.md

.. toctree::
   :hidden:
   :maxdepth: 1
   :caption: Acoustics and wave scattering

   demos/demo_helmholtz.md
   demos/demo_helmholtz_schwarz.md

.. toctree::
   :hidden:
   :maxdepth: 1
   :caption: Structural mechanics

   demos/demo_shell.md
   demos/demo_shell_gmsh.md

.. toctree::
   :hidden:
   :maxdepth: 1
   :caption: Electromagnetics

   demos/demo_half-loaded-waveguide.md
   demos/demo_scattering-boundary-conditions.md
   demos/demo_pml.md
   demos/demo_axis.md
