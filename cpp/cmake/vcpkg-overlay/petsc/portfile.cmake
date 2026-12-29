# Copyright (C) 2026 Eric Prestat
#
# This file is part of DOLFINx (https://www.fenicsproject.org)
#
# SPDX-License-Identifier:    LGPL-3.0-or-later

vcpkg_check_linkage(ONLY_DYNAMIC_LIBRARY ONLY_DYNAMIC_CRT)

if(NOT VCPKG_TARGET_IS_WINDOWS OR VCPKG_TARGET_IS_UWP OR VCPKG_TARGET_IS_MINGW)
  message(
    FATAL_ERROR
    "This PETSc port currently supports native MSVC Windows only"
  )
endif()
if(
  NOT "${VCPKG_BUILD_TYPE}" STREQUAL ""
  AND NOT "${VCPKG_BUILD_TYPE}" STREQUAL "release"
)
  message(
    FATAL_ERROR
    "This CI PETSc port currently supports Release builds only"
  )
endif()
# Avoid a second Debug build when vcpkg would otherwise build both types.
set(VCPKG_BUILD_TYPE release)

vcpkg_download_distfile(
  ARCHIVE
  URLS "https://pypi.org/packages/source/p/petsc/petsc-${VERSION}.tar.gz"
  FILENAME "petsc-${VERSION}.tar.gz"
  SHA512 9b434d56ae99902ac0eb4be4508d8f8cb4a10f6336db527513b11085fec32dbb393693f9f9c284257c3be0fd5dde7c84ce978e1d52de096bd7d3735f682312f6
)
vcpkg_extract_source_archive(
  SOURCE_PATH
  ARCHIVE "${ARCHIVE}"
  SOURCE_BASE "petsc-${VERSION}"
  PATCHES
    "patches/ignore-not-invalid.patch"
    "patches/no-cppflags-in-pkgconfig-cflags.patch"
    "patches/p1-win32-python.patch"
    "patches/p2-function-name-cxx.patch"
    "patches/p3-nargs-pathsep.patch"
    "patches/p4-check-exe-ext.patch"
    "patches/p5-symlink-fallback.patch"
    "patches/p6-win32fe-exe-regex.patch"
    "patches/p7-win32fe-gnu-flags.patch"
    "patches/p8-install-unlock.patch"
    "patches/p9-sedinplace-probe.patch"
    "patches/p10-runtime-paths.patch"
)

vcpkg_acquire_msys(MSYS_ROOT PACKAGES findutils tar which)
vcpkg_find_acquire_program(PYTHON3)

find_file(
  PETSC_BLAS_LIBRARY
  NAMES openblas.lib libopenblas.lib blas.lib libblas.lib
  PATHS "${CURRENT_INSTALLED_DIR}/lib"
  NO_DEFAULT_PATH
  NO_CACHE
  REQUIRED
)
find_file(
  PETSC_LAPACK_LIBRARY
  NAMES lapack.lib liblapack.lib lapack-reference.lib
  PATHS "${CURRENT_INSTALLED_DIR}/lib"
  NO_DEFAULT_PATH
  NO_CACHE
  REQUIRED
)
find_file(
  PETSC_MPI_INCLUDE
  NAMES mpi.h
  PATHS "${CURRENT_INSTALLED_DIR}/include"
  NO_DEFAULT_PATH
  NO_CACHE
  REQUIRED
)
find_file(
  PETSC_MPI_LIBRARY
  NAMES impi.lib
  PATHS "${CURRENT_INSTALLED_DIR}/lib"
  NO_DEFAULT_PATH
  NO_CACHE
  REQUIRED
)
find_file(
  PETSC_MPIEXEC
  NAMES mpiexec.exe
  PATHS
    "${CURRENT_INSTALLED_DIR}/tools/intel-mpi"
    "${CURRENT_INSTALLED_DIR}/bin"
  NO_DEFAULT_PATH
  NO_CACHE
  REQUIRED
)
cmake_path(GET PETSC_MPI_INCLUDE PARENT_PATH PETSC_MPI_INCLUDE_DIR)

set(ENV{PETSC_SOURCE_DIR} "${SOURCE_PATH}")
set(ENV{PETSC_PACKAGE_DIR} "${CURRENT_PACKAGES_DIR}")
set(ENV{PETSC_INSTALLED_DIR} "${CURRENT_INSTALLED_DIR}")
set(ENV{PETSC_PORT_DIR} "${CMAKE_CURRENT_LIST_DIR}")
set(ENV{PETSC_MSYS_ROOT} "${MSYS_ROOT}")
set(ENV{PETSC_PYTHON} "${PYTHON3}")
set(ENV{PETSC_BLAS_LIBRARY} "${PETSC_BLAS_LIBRARY}")
set(ENV{PETSC_LAPACK_LIBRARY} "${PETSC_LAPACK_LIBRARY}")
set(ENV{PETSC_MPI_INCLUDE_DIR} "${PETSC_MPI_INCLUDE_DIR}")
set(ENV{PETSC_MPI_LIBRARY} "${PETSC_MPI_LIBRARY}")
set(ENV{PETSC_MPIEXEC} "${PETSC_MPIEXEC}")
set(ENV{PETSC_MAKE_NP} "2")
set(ENV{MSYS2_PATH_TYPE} "inherit")

string(REPLACE ";" " " _petsc_vcpkg_c_flags "${VCPKG_C_FLAGS}")
string(REPLACE ";" " " _petsc_vcpkg_cxx_flags "${VCPKG_CXX_FLAGS}")
set(ENV{PETSC_C_FLAGS} "-MD -W3 -utf-8 -MP ${_petsc_vcpkg_c_flags}")
set(
  ENV{PETSC_CXX_FLAGS}
  "-MD -W3 -utf-8 -GR -EHsc -MP ${_petsc_vcpkg_cxx_flags}"
)
set(ENV{PETSC_CPP_FLAGS} "-DNDEBUG -DWIN32 -D_WINDOWS")

vcpkg_execute_required_process(
  COMMAND
    "${MSYS_ROOT}/usr/bin/bash.exe" --noprofile --norc
    "${CMAKE_CURRENT_LIST_DIR}/build.sh"
  WORKING_DIRECTORY "${SOURCE_PATH}"
  LOGNAME "build-${TARGET_TRIPLET}-rel"
  TIMEOUT 3600
  SAVE_LOG_FILES configure.log
)

foreach(
  _petsc_file
  IN
  ITEMS
    include/petsc.h
    lib/libpetsc.lib
    lib/petsc.lib
    bin/libpetsc.dll
    lib/pkgconfig/PETSc.pc
)
  if(NOT EXISTS "${CURRENT_PACKAGES_DIR}/${_petsc_file}")
    message(FATAL_ERROR "PETSc package is missing ${_petsc_file}")
  endif()
endforeach()

vcpkg_fixup_pkgconfig()
vcpkg_copy_pdbs()
file(REMOVE_RECURSE "${CURRENT_PACKAGES_DIR}/debug")
vcpkg_install_copyright(
  FILE_LIST
    "${SOURCE_PATH}/LICENSE"
    "${SOURCE_PATH}/src/sys/perfstubs/LICENSE"
    "${SOURCE_PATH}/src/sys/yaml/License"
    "${CMAKE_CURRENT_LIST_DIR}/LICENSE-conda-forge.txt"
)
file(READ "${CURRENT_PACKAGES_DIR}/share/petsc/copyright" _petsc_copyright)
foreach(_notice IN ITEMS "Ingy" "Kirill Simonov")
  string(FIND "${_petsc_copyright}" "${_notice}" _notice_position)
  if(_notice_position EQUAL -1)
    message(
      FATAL_ERROR
      "PETSc copyright is missing the LibYAML notice: ${_notice}"
    )
  endif()
endforeach()
