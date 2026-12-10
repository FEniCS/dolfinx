.. DOLFINx installation docs

Installation
============

DOLFINx can be installed using various packages managers, run using
containers, or built manually from source.

Binaries
--------

See the `README.md <https://github.com/FEniCS/dolfinx/blob/main/README.md#installation>`_
for recommendations and instructions.

Source
------

Installation of DOLFINx requires installation of the C++ core. Most
users will also want the Python interface.

Dependencies
^^^^^^^^^^^^

C++
***

.. rubric:: Required

- C++ compiler (supporting the C++20 standard)
- `Basix <https://github.com/FEniCS/basix>`_ (C++ interface)
- `Boost <https://www.boost.org>`_
- `CMake <https://cmake.org>`_ (3.26 or later) [build dependency]
- MPI (MPI-3 or later)
- `pkg-config <https://www.freedesktop.org/wiki/Software/pkg-config/>`_ [build dependency via CMake]
- `pugixml <https://pugixml.org/>`_
- `spdlog <https://github.com/gabime/spdlog/>`_
- UFCx [``ufcx.h``, provided by FFCx Python package or FFCx UFCx CMake install
  at ``ffcx/cmake/*``]
- At least one of ParMETIS [2]_, KaHIP or PT-SCOTCH [2]_

From ParMETIS, KaHIP or PT-SCOTCH, ParMETIS is recommended.

.. rubric:: Optional

- `ADIOS2 <https://github.com/ornladios/ADIOS2/>`_ (additional parallel
  IO support)
- `HDF5 <https://www.hdfgroup.org/HDF5>`_ (with MPI support enabled; XDMF
  and VTKHDF file IO)
- `PETSc <https://petsc.org/>`_ [1]_ (linear and non-linear problems)
- `SLEPc <https://slepc.upv.es/>`_ (eigenvalue problems)
- `SuperLU_DIST (>= 9.3.2) <https://github.com/xiaoyeli/superlu_dist/>`_ [2]_
  (linear problems with ``dolfinx::la::MatrixCSR``). Configure SuperLU_DIST
  with ``-DTPL_ENABLE_PARMETISLIB=ON`` and link it against either ParMETIS
  or PT-SCOTCH's ParMETIS compatibility library (``libptscotchparmetisv3``).

.. rubric:: Optional for demos

- FFCx

HDF5, PETSc and FFCx are optional but recommended.

Python interface
****************

Requirements for the Python interface. Please see ``python/pyproject.toml`` for
precise specification. Below we use the `pypi <https://pypi.org>`_ package names.

.. rubric:: Build system requirements

- Python
- DOLFINx C++ interface and all requirements
- `scikit-build-core[pyproject] <https://scikit-build-core.readthedocs.io>`_
- `mpi4py <https://mpi4py.readthedocs.io/>`_
- `nanobind <https://github.com/wjakob/nanobind>`_ (static linking)
- petsc4py (recommended, optional)

.. rubric:: Required runtime dependencies

- Python
- fenics-basix, fenics-ffcx and fenics-ufl
- `cffi <https://cffi.readthedocs.io/>`_
- `mpi4py <https://mpi4py.readthedocs.io/>`_
- `numpy <https://www.numpy.org>`_

.. rubric:: Optional runtime dependencies

- petsc4py (linear and non-linear problems, recommended)
- numba (custom kernels and assemblers)
- `pyamg <https://github.com/pyamg/pyamg>`_ + scipy (serial linear problems)

.. rubric:: Optional for demos

- gmsh
- networkx 
- numba
- matplotlib
- petsc4py
- pyamg
- pyvista
- scipy
- slepc4py

Building and installing
^^^^^^^^^^^^^^^^^^^^^^^

C++
***

The C++ library is built using CMake. Create a build directory in
``cpp/``, e.g. ``mkdir -p build/`` and in the build run directory::

    cmake ../
    make install

To set the installation prefix::

    cmake -DCMAKE_INSTALL_PREFIX=<my-install-path> ../
    make install


.. rubric:: PETSc and SLEPc installed as a Python package

PETSc and SLEPc are located with ``pkg-config``. If ``PETSC_DIR``
(``SLEPC_DIR``) is not set in the environment, the Python interpreter is
asked for the prefix of an importable ``petsc`` (``slepc``) package,
however it was installed. PETSc 3.25.5 or later is required, as earlier
versions did not ship ``pkg-config`` files in the Python package tree.
For example, with pip::

    PETSC_CONFIGURE_OPTIONS="--download-parmetis --download-metis" \
        pip install petsc petsc4py
    cmake ../
    make install

PETSc installs the required graph partitioner into the same prefix,
where it is picked up alongside PETSc itself.


Python
******

After installation of the C++ interface, from the ``python/`` directory
the Python interface can be installed using::

    pip install --group pyproject.toml:build
    pip install --check-build-dependencies --no-build-isolation .


.. rubric:: Footnotes

.. [1] Its is recommended to configure with ParMETIS, PT-SCOTCH,
       MUMPS and Hypre using
       ``--download-parmetis --download-ptscotch --download-suitesparse
       --download-mumps --download-hypre``. macOS users should
       additionally configure MUMPS via PETSc with
       ``--download-mumps-avoid-mpi-in-place``.

.. [2] PETSc can also download, configure and build these libraries.
