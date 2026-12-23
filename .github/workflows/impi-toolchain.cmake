# CMake toolchain for finding conda-forge Intel MPI on Windows

set(_LIBRARY_PREFIX "$ENV{LIBRARY_PREFIX}")

set(
  MPI_C_ADDITIONAL_INCLUDE_DIRS
  "${_LIBRARY_PREFIX}/include"
  CACHE STRING
  "MPI C additional include directories"
)
set(
  MPI_CXX_ADDITIONAL_INCLUDE_DIRS
  "${_LIBRARY_PREFIX}/include"
  CACHE STRING
  "MPI CXX additional include directories"
)

set(MPI_C_LIB_NAMES "IMPI" CACHE STRING "MPI C lib name")
set(MPI_CXX_LIB_NAMES "IMPI" CACHE STRING "MPI CXX lib name")
set(
  MPI_IMPI_LIBRARY
  "${_LIBRARY_PREFIX}/lib/impi.lib"
  CACHE STRING
  "MPI C/CXX libraries"
)

set(MPI_ASSUME_NO_BUILTIN_MPI TRUE CACHE BOOL "")
set(MPI_SKIP_COMPILER_WRAPPER TRUE CACHE BOOL "")
set(MPI_SKIP_GUESSING TRUE CACHE BOOL "")
