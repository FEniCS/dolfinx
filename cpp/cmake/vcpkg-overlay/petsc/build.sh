#!/usr/bin/env bash
# Copyright (C) 2015-2026 conda-forge contributors
# Copyright (C) 2026 Eric Prestat
#
# SPDX-License-Identifier: BSD-3-Clause
# Adapted from conda-forge/petsc-feedstock's recipe/build_win.sh.

set -euo pipefail

source_dir="${PETSC_SOURCE_DIR:?PETSC_SOURCE_DIR is not set}"
prefix="${PETSC_PACKAGE_DIR:?PETSC_PACKAGE_DIR is not set}"
installed="${PETSC_INSTALLED_DIR:?PETSC_INSTALLED_DIR is not set}"
port_dir="${PETSC_PORT_DIR:?PETSC_PORT_DIR is not set}"
msys_root="${PETSC_MSYS_ROOT:?PETSC_MSYS_ROOT is not set}"
python="${PETSC_PYTHON:?PETSC_PYTHON is not set}"
blas_lib="${PETSC_BLAS_LIBRARY:?PETSC_BLAS_LIBRARY is not set}"
lapack_lib="${PETSC_LAPACK_LIBRARY:?PETSC_LAPACK_LIBRARY is not set}"
mpi_include="${PETSC_MPI_INCLUDE_DIR:?PETSC_MPI_INCLUDE_DIR is not set}"
mpi_lib="${PETSC_MPI_LIBRARY:?PETSC_MPI_LIBRARY is not set}"
mpi_exec="${PETSC_MPIEXEC:?PETSC_MPIEXEC is not set}"
cpu_count="${PETSC_MAKE_NP:-2}"

# vcpkg supplies forward-slash paths. Keep native Python and MSYS2 tools in a
# predictable temporary directory inside the build tree.
source_dir="${source_dir//\\//}"
prefix="${prefix//\\//}"
installed="${installed//\\//}"
port_dir="${port_dir//\\//}"
msys_root="${msys_root//\\//}"
python="${python//\\//}"
blas_lib="${blas_lib//\\//}"
lapack_lib="${lapack_lib//\\//}"
mpi_include="${mpi_include//\\//}"
mpi_lib="${mpi_lib//\\//}"
mpi_exec="${mpi_exec//\\//}"

cygpath="$msys_root/usr/bin/cygpath.exe"
python_path="$("$cygpath" -u "$python")"
# Strip the parent after conversion so C:/python.exe cannot become C:.
python_dir="${python_path%/*}"
if test -z "$python_dir"; then
  python_dir="/"
fi
installed_bin="$("$cygpath" -u "$installed/bin")"
installed_mpi_bin="$("$cygpath" -u "$installed/tools/intel-mpi")"
msys_bin="$("$cygpath" -u "$msys_root/usr/bin")"
export PATH="$python_dir:$installed_bin:$installed_mpi_bin:$msys_bin:$PATH"

configure_tmp="$source_dir/.petsc-tmp"
mkdir -p "$configure_tmp" "$prefix"
export TMPDIR="$configure_tmp" TEMP="$configure_tmp" TMP="$configure_tmp"
export PETSC_ALLOW_WIN32_PYTHON=1
export OPENBLAS_NUM_THREADS=1

for path in \
  "$python" \
  "$mpi_include/mpi.h" \
  "$mpi_lib" \
  "$mpi_exec" \
  "$blas_lib" \
  "$lapack_lib" \
  "$msys_root/usr/bin/true.exe"; do
  test -f "$path" || { echo "Missing Windows PETSc input: $path" >&2; exit 1; }
done

cd "$source_dir"
export PETSC_DIR="$source_dir"
export PETSC_ARCH=arch-vcpkg-win64

echo "Configuring PETSc in $source_dir"
echo "Installing PETSc to $prefix"
if ! "$python" ./configure \
  --with-cc="$PETSC_DIR/lib/petsc/bin/win32fe/win32fe.exe cl" \
  --with-ar="$PETSC_DIR/lib/petsc/bin/win32fe/win32fe.exe lib" \
  --with-ranlib="$msys_root/usr/bin/true.exe" \
  --with-cxx="$PETSC_DIR/lib/petsc/bin/win32fe/win32fe.exe cl" \
  --with-fc=0 \
  --with-debugging=0 \
  --CFLAGS+="$PETSC_C_FLAGS" \
  --CXXFLAGS+="$PETSC_CXX_FLAGS" \
  --CPPFLAGS="$PETSC_CPP_FLAGS" \
  --CXXPPFLAGS="$PETSC_CPP_FLAGS" \
  --COPTFLAGS="-O2" \
  --CXXOPTFLAGS="-O2" \
  --with-shared-libraries=1 \
  --with-scalar-type=real \
  --with-precision=double \
  --with-64-bit-indices=0 \
  --with-mpi=1 \
  --with-mpi-include="$mpi_include" \
  --with-mpi-lib="$mpi_lib" \
  --with-mpiexec="$mpi_exec -localonly" \
  --with-blas-lib="$blas_lib" \
  --with-lapack-lib="$lapack_lib" \
  --with-cuda=0 \
  --with-hdf5=0 \
  --with-fftw=0 \
  --with-cmake=0 \
  --with-x=0 \
  --with-ssl=0 \
  --prefix="$prefix"; then
  cat configure.log
  exit 1
fi

"$python" "$port_dir/fix_compile_metadata.py"

# MSYS shell consumes backslashes in make recipes and lists.
confdir="$PETSC_DIR/$PETSC_ARCH/lib/petsc/conf"
(cd "$PETSC_DIR" && PETSC_ARCH="$PETSC_ARCH" "$python" config/gmakegen.py)
sed -i 's|\\|/|g' "$confdir/petscvariables" "$confdir/petscrules" "$confdir/files"

make MAKE_NP="$cpu_count"
PETSC_BUILDING_WHEEL=1 make install

# Windows runtime and setuptools/pkg-config library layout.
mkdir -p "$prefix/bin"
test -f "$prefix/lib/libpetsc.dll"
mv "$prefix/lib/libpetsc.dll" "$prefix/bin/libpetsc.dll"
if test -f "$prefix/lib/libpetsc.pdb"; then
  mv "$prefix/lib/libpetsc.pdb" "$prefix/bin/libpetsc.pdb"
fi
cp "$prefix/lib/libpetsc.lib" "$prefix/lib/petsc.lib"

# Keep build tools out of lib, where vcpkg rejects DLLs.
if test -d "$prefix/lib/petsc/bin"; then
  mkdir -p "$prefix/tools"
  mv "$prefix/lib/petsc/bin" "$prefix/tools/petsc"
fi

rm -f "$prefix/lib/petsc/conf/configure-hash"
find "$prefix/lib/petsc" -name '*.pyc' -delete
rm -rf "$prefix/share/petsc"
find "$prefix" -type f \( -name gmakegen.py -o -name gmakegentest.py \) -delete
"$python" "$port_dir/fix_metadata.py"
if test -d "$prefix/lib/petsc/bin"; then
  echo "Obsolete PETSc tool directory remains: $prefix/lib/petsc/bin" >&2
  exit 1
fi

for path in \
  "$prefix/include/petsc.h" \
  "$prefix/lib/libpetsc.lib" \
  "$prefix/lib/petsc.lib" \
  "$prefix/bin/libpetsc.dll" \
  "$prefix/tools/petsc/win32fe/win32fe.exe" \
  "$prefix/tools/petsc/win32fe/win32feutils.dll" \
  "$prefix/lib/pkgconfig/PETSc.pc"; do
  if ! test -f "$path"; then
    echo "Missing packaged file: $path" >&2
    find "$prefix" -maxdepth 4 -type f | sort >&2
    exit 1
  fi
done
echo "Windows PETSc package layout and metadata checks passed"
