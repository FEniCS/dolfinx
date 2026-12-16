set(INTELMPI_VERSION "latest")
set(SOURCE_PATH "${CURRENT_BUILDTREES_DIR}/src/intel-mpi-${INTELMPI_VERSION}")

cmake_path(SET SDK_SOURCE_DIR "C:/Program Files (x86)/Intel/oneAPI")

message(STATUS "Using Intel MPI source SDK at ${SDK_SOURCE_DIR}")

set(SDK_SOURCE_MPI_DIR "${SDK_SOURCE_DIR}/mpi/${INTELMPI_VERSION}")

set(SOURCE_INCLUDE_PATH "${SDK_SOURCE_MPI_DIR}/include")
set(SOURCE_LIB_PATH "${SDK_SOURCE_MPI_DIR}/lib")
set(SOURCE_DEBUG_LIB_PATH "${SDK_SOURCE_MPI_DIR}/lib/mpi/debug")
set(SOURCE_BIN_PATH "${SDK_SOURCE_MPI_DIR}/bin")
set(SOURCE_DEBUG_BIN_PATH "${SDK_SOURCE_MPI_DIR}/bin/mpi/debug")
set(SOURCE_TOOLS_PATH "${SDK_SOURCE_MPI_DIR}/bin")

# Intel MPI 2021.19 ships libfabric as a separate oneAPI component.
find_file(
  SOURCE_LIBFABRIC_DLL
  NAMES libfabric.dll
  PATHS
    "${SDK_SOURCE_MPI_DIR}/opt/mpi/libfabric/bin"
    "${SDK_SOURCE_DIR}/libfabric/latest/bin"
  NO_DEFAULT_PATH
  NO_CACHE
)
if(NOT SOURCE_LIBFABRIC_DLL)
  file(GLOB_RECURSE libfabric_files "${SDK_SOURCE_DIR}/libfabric.dll")
  if(NOT libfabric_files)
    message(FATAL_ERROR "libfabric.dll not found under ${SDK_SOURCE_DIR}")
  endif()
  list(GET libfabric_files 0 SOURCE_LIBFABRIC_DLL)
endif()
message(STATUS "Using libfabric at ${SOURCE_LIBFABRIC_DLL}")

# Get files in include directory
file(
  GLOB_RECURSE SOURCE_INCLUDE_FILES
  LIST_DIRECTORIES TRUE
  "${SOURCE_INCLUDE_PATH}/*"
)

# Get files in bin directory
file(
  GLOB TOOLS_FILES
  "${SOURCE_TOOLS_PATH}/*.exe"
  "${SOURCE_TOOLS_PATH}/*.dll"
  "${SOURCE_TOOLS_PATH}/*.bat"
)

# Install tools files
file(INSTALL ${TOOLS_FILES} DESTINATION "${CURRENT_PACKAGES_DIR}/tools/${PORT}")

# Also install include files in the tools directory because the compiler
# wrappers (mpicc.bat for example) needs them
file(
  INSTALL ${SOURCE_INCLUDE_FILES}
  DESTINATION "${CURRENT_PACKAGES_DIR}/tools/${PORT}/include"
)

# Install include files
file(
  INSTALL ${SOURCE_INCLUDE_FILES}
  DESTINATION "${CURRENT_PACKAGES_DIR}/include"
)

# Install release library files
file(
  INSTALL "${SOURCE_LIB_PATH}/impi.lib" "${SOURCE_LIB_PATH}/impicxx.lib"
  DESTINATION "${CURRENT_PACKAGES_DIR}/lib"
)

# Install debug library files
file(
  INSTALL
    "${SOURCE_DEBUG_LIB_PATH}/impi.lib"
    "${SOURCE_DEBUG_LIB_PATH}/impicxx.lib"
  DESTINATION "${CURRENT_PACKAGES_DIR}/debug/lib"
)

# 'libfabric.dll' is not needed for the compilation but it is needed for the
# runtime and should be in the PATH for 'mpiexec' to work
file(
  INSTALL "${SOURCE_LIBFABRIC_DLL}" "${SOURCE_BIN_PATH}/impi.dll"
  DESTINATION "${CURRENT_PACKAGES_DIR}/bin"
)

file(
  INSTALL "${SOURCE_LIBFABRIC_DLL}" "${SOURCE_BIN_PATH}/impi.dll"
  DESTINATION "${CURRENT_PACKAGES_DIR}/debug/bin"
)

set(_PDB_FILE "${SOURCE_BIN_PATH}/impi.pdb")

if(EXISTS "${_PDB_FILE}")
  file(INSTALL "${_PDB_FILE}" DESTINATION "${CURRENT_PACKAGES_DIR}/bin")
  file(INSTALL "${_PDB_FILE}" DESTINATION "${CURRENT_PACKAGES_DIR}/debug/bin")
endif()

file(
  INSTALL "${CMAKE_CURRENT_LIST_DIR}/mpi-wrapper.cmake"
  DESTINATION "${CURRENT_PACKAGES_DIR}/share/${PORT}"
)

# Handle copyright
#file(
#  COPY "${SDK_SOURCE_DIR}/licensing/latest/licensing/latest/license.htm"
#  DESTINATION "${CURRENT_PACKAGES_DIR}/share/${PORT}"
#)
#file(WRITE "${CURRENT_PACKAGES_DIR}/share/${PORT}/copyright"
#     "See the licence.htm file in this directory."
#)
