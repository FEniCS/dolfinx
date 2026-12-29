# PETSc overlay port

This is a CI-oriented native x64 MSVC Windows port of PETSc 3.26.2. It currently
supports only Release builds with shared libraries and the dynamic CRT. It
builds real, double-precision PETSc with 32-bit indices, C and C++ support,
Intel MPI, and the BLAS/LAPACK implementations selected by vcpkg. Fortran and
optional solver packages are disabled.

PETSc's native Windows build uses its `win32fe` wrappers around MSVC. The port
uses `vcpkg_acquire_msys` for build tools only; the resulting DLL does not depend
on an MSYS or Cygwin runtime. Native Python runs PETSc's configure and metadata
scripts. The required `win32fe` tools are installed under `tools/petsc`, not
`lib`, and installed metadata points to that location.

On Windows shared-library builds, `PETSC_DIR` and `PETSC_LIB_DIR` expand to
exported runtime accessors. Valid installed and in-place layouts are resolved
from the loaded DLL and checked for the expected installation markers. Incomplete
or unrecognized layouts fall back to the environment. A nonempty `PETSC_LIB_DIR`
overrides the derived library directory; `PETSC_DIR` is an environment fallback
so a stale build path cannot defeat a valid relocation. These are not
string-literal constants and cannot be used in constant initializers or literal
concatenation. Generated configuration and machine-information strings are
emptied before compilation to avoid embedding build paths.

The Windows configure patches and the initial build/metadata scripts were
adapted from https://github.com/conda-forge/petsc-feedstock (PETSc 3.26.2),
whose recipe carries the BSD-3-Clause license reproduced in
`LICENSE-conda-forge.txt`. PETSc itself is BSD-2-Clause licensed, while
perfstubs and the recipe use BSD-3-Clause and the bundled LibYAML uses MIT; all
four notices are included in `share/petsc/copyright`. Several of the patches
have been proposed upstream and are summarised, together with the remaining
Windows work, in
[PETSc work item #2024](https://gitlab.com/petsc/petsc/-/work_items/2024).
Remove patches when they are no longer needed.

The package metadata is normalized to remove source, build-tool, and staging
paths. `PETSc.pc` is relative to its installed location, while PETSc's make
metadata uses `${PETSC_DIR}`. This is required for both binary-cache relocation
and building petsc4py against the restored package.
