# ------------------------------------------------------------------------------
# Declare the library (target)
add_library(dolfinx)
add_library(dolfinx::dolfinx ALIAS dolfinx)
target_compile_features(dolfinx PUBLIC cxx_std_20)
set_target_properties(dolfinx PROPERTIES CXX_EXTENSIONS OFF)

# ------------------------------------------------------------------------------
# Configure the common/version.h file
configure_file(
  ${CMAKE_CURRENT_SOURCE_DIR}/common/version.h.in
  common/version.h
  @ONLY
)

# ------------------------------------------------------------------------------
# Declare the header file sets
#
# The base directories of a file set are added to the build interface and
# mapped onto the install DESTINATION given in install(TARGETS) below, so
# include directories do not have to be maintained separately.
#
# Three sets are needed because the base directories of a single set may
# not be sub-directories of one another, and the build tree is allowed to
# sit inside the source tree. Base directories of *different* sets may
# nest, which is what keeps this legal for an in-source build directory.
#
# Sub-directories append to the main set with
# target_sources(dolfinx PUBLIC FILE_SET HEADERS FILES ...).
target_sources(dolfinx PUBLIC FILE_SET HEADERS BASE_DIRS ${DOLFINX_SOURCE_DIR})

# Generated headers, so that <dolfinx/common/version.h> resolves in the
# build tree for the library and for anything linking to it.
target_sources(
  dolfinx
  PUBLIC
    FILE_SET generated_headers
      TYPE HEADERS
      BASE_DIRS ${PROJECT_BINARY_DIR}
      FILES ${CMAKE_CURRENT_BINARY_DIR}/common/version.h
)

# The umbrella <dolfinx.h> sits at the root of the include directory rather
# than in dolfinx/, so it needs its own base directory too.
target_sources(
  dolfinx
  PUBLIC
    FILE_SET umbrella_header
      TYPE HEADERS
      BASE_DIRS ${CMAKE_CURRENT_SOURCE_DIR}
      FILES dolfinx.h
)

# ------------------------------------------------------------------------------
# Add sources and headers to the target
add_subdirectory(common)
add_subdirectory(fem)
add_subdirectory(geometry)
add_subdirectory(graph)
add_subdirectory(io)
add_subdirectory(la)
add_subdirectory(mesh)
add_subdirectory(nls)
add_subdirectory(refinement)

# ------------------------------------------------------------------------------
# Set target properties
set_target_properties(
  dolfinx
  PROPERTIES
    VERSION ${DOLFINX_VERSION}
    SOVERSION ${DOLFINX_VERSION_MAJOR}.${DOLFINX_VERSION_MINOR}
    WINDOWS_EXPORT_ALL_SYMBOLS ON
)

# Add git revision and UFCx signature
target_compile_definitions(
  dolfinx
  PUBLIC
    UFCX_SIGNATURE="${UFCX_SIGNATURE}"
    DOLFINX_GIT_COMMIT_HASH="${GIT_COMMIT_HASH}"
)

# ------------------------------------------------------------------------------
# Set compiler options and definitions

# Set 'Developer' build type flags
target_compile_options(
  dolfinx
  PRIVATE
    $<$<AND:$<CONFIG:Developer>,$<COMPILE_LANGUAGE:CXX>>:${DOLFINX_CXX_DEVELOPER_FLAGS}>
)

# Set 'Developer' compile definitions
target_compile_definitions(
  dolfinx
  PRIVATE
    $<$<AND:$<CONFIG:Developer>,$<COMPILE_LANGUAGE:CXX>>:${DOLFINX_CXX_DEVELOPER_DEFINITIONS}>
)

# Add version to definitions (public)
target_compile_definitions(dolfinx PUBLIC DOLFINX_VERSION="${DOLFINX_VERSION}")

# MSVC does not support the optional C99 _Complex type. Consequently, ufcx.h
# does not contain tabulate_tensor_complex* functions when built with MSVC. On
# MSVC this DOLFINX macro is set and this removes all calls to
# tabulate_tensor_complex*.
if(MSVC)
  target_compile_definitions(dolfinx PUBLIC DOLFINX_NO_STDC_COMPLEX_KERNELS)
endif()

# ------------------------------------------------------------------------------
# Add include directories and libraries of required packages

# pugixml (see https://pugixml.org/docs/manual.html#v1.11)
if(TARGET pugixml::pugixml)
  target_link_libraries(dolfinx PUBLIC pugixml::pugixml)
else()
  target_link_libraries(dolfinx PUBLIC pugixml)
endif()

# UFCx
if(TARGET UFCxPython::UFCxPython)
  target_link_libraries(dolfinx PUBLIC UFCxPython::UFCxPython)
elseif(TARGET ufcx::ufcx)
  target_link_libraries(dolfinx PUBLIC ufcx::ufcx)
endif()

# Basix
target_link_libraries(dolfinx PUBLIC Basix::basix)

# Boost
target_link_libraries(dolfinx PUBLIC Boost::headers)

# MPI
target_link_libraries(dolfinx PUBLIC MPI::MPI_CXX)

target_link_libraries(dolfinx PUBLIC spdlog::spdlog)

# ------------------------------------------------------------------------------
# Optional packages

# HDF5
if(_DOLFINX_USE_HDF5 AND HDF5_FOUND)
  target_link_libraries(dolfinx PUBLIC hdf5::hdf5)
  target_compile_definitions(dolfinx PUBLIC HAS_HDF5)
endif()

# ADIOS2
if(_DOLFINX_USE_ADIOS2 AND ADIOS2_FOUND)
  # ADIOS2 2.11 and later
  if(TARGET adios2::cxx_mpi)
    set(_adios2_mpi_target adios2::cxx_mpi)
    # And prior
  elseif(TARGET adios2::cxx11_mpi)
    set(_adios2_mpi_target adios2::cxx11_mpi)
  else()
    message(FATAL_ERROR "ADIOS2 found, but no adios2::cxx*_mpi target found.")
  endif()
  target_link_libraries(dolfinx PUBLIC ${_adios2_mpi_target})
  target_compile_definitions(dolfinx PUBLIC HAS_ADIOS2)
endif()

# PETSc
if(_DOLFINX_USE_PETSC AND TARGET PkgConfig::PETSC)
  target_link_libraries(dolfinx PUBLIC PkgConfig::PETSC)
  target_compile_definitions(dolfinx PUBLIC HAS_PETSC)
endif()

# SLEPC
if(_DOLFINX_USE_SLEPC AND TARGET PkgConfig::SLEPC)
  target_link_libraries(dolfinx PUBLIC PkgConfig::SLEPC)
  target_compile_definitions(dolfinx PUBLIC HAS_SLEPC)
endif()

# SCOTCH
if(_DOLFINX_USE_SCOTCH AND TARGET SCOTCH::ptscotch)
  target_compile_definitions(dolfinx PUBLIC HAS_PTSCOTCH)
  target_link_libraries(dolfinx PRIVATE SCOTCH::ptscotch)
  if(TARGET SCOTCH::scotcherr)
    target_link_libraries(dolfinx PRIVATE SCOTCH::scotcherr)
  endif()
endif()

# ParMETIS
if(_DOLFINX_USE_PARMETIS AND TARGET ParMETIS::ParMETIS)
  target_compile_definitions(dolfinx PUBLIC HAS_PARMETIS)
  target_link_libraries(dolfinx PRIVATE ParMETIS::ParMETIS)
endif()

# KaHIP
if(_DOLFINX_USE_KAHIP AND TARGET KaHIP::KaHIP)
  target_compile_definitions(dolfinx PUBLIC HAS_KAHIP)
  target_link_libraries(dolfinx PRIVATE KaHIP::KaHIP)
endif()

# SuperLU_DIST
if(_DOLFINX_USE_SUPERLU_DIST AND SuperLU_DIST_FOUND)
  target_compile_definitions(dolfinx PUBLIC HAS_SUPERLU_DIST)
  # Partitioners can share a prefix with an older SuperLU_DIST installation.
  target_include_directories(
    dolfinx
    SYSTEM
    BEFORE
    PRIVATE ${SUPERLU_DIST_INCLUDE_DIRS}
  )
  target_link_libraries(dolfinx PRIVATE PkgConfig::SUPERLU_DIST)
endif()

# ------------------------------------------------------------------------------
# Install dolfinx library and header files

# Add all discovered linker paths to install rpath?
set_target_properties(
  dolfinx
  PROPERTIES INSTALL_RPATH_USE_LINK_PATH ${DOLFINX_INSTALL_RPATH_USE_LINK_PATH}
)

install(
  TARGETS dolfinx
  EXPORT DOLFINXTargets
  RUNTIME_DEPENDENCY_SET dependencies
  RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR} COMPONENT RuntimeExecutables
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR} COMPONENT RuntimeLibraries
  ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR} COMPONENT Development
  FILE_SET HEADERS DESTINATION ${CMAKE_INSTALL_INCLUDEDIR} COMPONENT Development
  FILE_SET generated_headers
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
    COMPONENT Development
  FILE_SET umbrella_header
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
    COMPONENT Development
)

if(INSTALL_RUNTIME_DEPENDENCIES AND WIN32)
  install(
    RUNTIME_DEPENDENCY_SET dependencies DESTINATION ${CMAKE_INSTALL_BINDIR}
    PRE_EXCLUDE_REGEXES [[api-ms-win-.*]] [[ext-ms-.*]]
    POST_EXCLUDE_REGEXES [[.*(\\|/)system32(\\|/).*\.dll]]
    # delvewheel puts the Basix wheel dependencies in a sibling .libs directory.
    DIRECTORIES
      $<TARGET_FILE_DIR:Basix::basix>
      $<TARGET_FILE_DIR:Basix::basix>/../fenics_basix.libs
  )
endif()

# Generate DOLFINTargets.cmake
install(
  EXPORT DOLFINXTargets
  NAMESPACE dolfinx::
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/dolfinx
  COMPONENT Development
)

# ------------------------------------------------------------------------------
# Generate CMake config files (DOLFINXConfig{,Version}.cmake)
include(CMakePackageConfigHelpers)
write_basic_package_version_file(
  ${PROJECT_BINARY_DIR}/dolfinx/DOLFINXConfigVersion.cmake
  VERSION ${DOLFINX_VERSION}
  COMPATIBILITY SameMinorVersion
)

configure_package_config_file(
  ${DOLFINX_SOURCE_DIR}/cmake/templates/DOLFINXConfig.cmake.in
  ${PROJECT_BINARY_DIR}/dolfinx/DOLFINXConfig.cmake
  INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/dolfinx
)

# Install CMake helper files
install(
  FILES
    ${PROJECT_BINARY_DIR}/dolfinx/DOLFINXConfig.cmake
    ${PROJECT_BINARY_DIR}/dolfinx/DOLFINXConfigVersion.cmake
    ${DOLFINX_SOURCE_DIR}/cmake/modules/FindUFCxPython.cmake
    ${DOLFINX_SOURCE_DIR}/cmake/modules/DolfinxDeveloperCompilerFlags.cmake
    ${DOLFINX_SOURCE_DIR}/cmake/modules/DolfinxBoostHints.cmake
    ${DOLFINX_SOURCE_DIR}/cmake/modules/DolfinxDemo.cmake
    ${DOLFINX_SOURCE_DIR}/cmake/modules/DolfinxFFCx.cmake
    ${DOLFINX_SOURCE_DIR}/cmake/modules/DolfinxPkgConfigHelpers.cmake
    ${DOLFINX_SOURCE_DIR}/cmake/modules/FindParMETIS.cmake
    ${DOLFINX_SOURCE_DIR}/cmake/modules/FindSuperLU_DIST.cmake
    ${DOLFINX_SOURCE_DIR}/cmake/modules/FindKaHIP.cmake
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/dolfinx
  COMPONENT Development
)

# ------------------------------------------------------------------------------
# Generate pkg-config file and install it

# Dependencies that ship pkg-config metadata.
set(PKG_REQUIRES spdlog basix pugixml)
if(_DOLFINX_USE_PETSC AND TARGET PkgConfig::PETSC)
  list(APPEND PKG_REQUIRES "${PETSC_MODULE_NAME} >= ${DOLFINX_PETSC_VERSION}")
endif()
if(_DOLFINX_USE_SLEPC AND TARGET PkgConfig::SLEPC)
  list(APPEND PKG_REQUIRES "${SLEPC_MODULE_NAME} >= ${DOLFINX_SLEPC_VERSION}")
endif()
set(PKG_REQUIRES_PRIVATE "")
if(_DOLFINX_USE_SUPERLU_DIST AND SuperLU_DIST_FOUND)
  set(PKG_REQUIRES_PRIVATE "superlu_dist >= ${DOLFINX_SUPERLU_DIST_VERSION}")
endif()
list(JOIN PKG_REQUIRES ", " PKG_REQUIRES)

# Use the selected MPI, HDF5 and ADIOS2 artifacts. These dependencies
# can be provided by packages without suitable .pc files. Libraries are
# listed in link order, dependents first.
set(_pkg_libs "")
set(_pkg_include_targets Boost::headers)
if(TARGET UFCxPython::UFCxPython)
  list(APPEND _pkg_include_targets UFCxPython::UFCxPython)
elseif(TARGET ufcx::ufcx)
  list(APPEND _pkg_include_targets ufcx::ufcx)
endif()
if(_DOLFINX_USE_ADIOS2 AND ADIOS2_FOUND)
  string(REPLACE "_mpi" "" _adios2_target "${_adios2_mpi_target}")
  foreach(_target ${_adios2_mpi_target} ${_adios2_target})
    if(TARGET ${_target})
      list(APPEND _pkg_libs "\"$<TARGET_LINKER_FILE:${_target}>\"")
    endif()
  endforeach()
  list(APPEND _pkg_include_targets ${_adios2_mpi_target})
endif()
if(_DOLFINX_USE_HDF5 AND HDF5_FOUND)
  get_target_property(_hdf5_target_type hdf5::hdf5 TYPE)
  if(NOT _hdf5_target_type STREQUAL "INTERFACE_LIBRARY")
    list(APPEND _pkg_libs "\"$<TARGET_LINKER_FILE:hdf5::hdf5>\"")
  endif()
  list(APPEND _pkg_include_targets hdf5::hdf5)
endif()
foreach(_library IN LISTS MPI_CXX_LIBRARIES)
  list(APPEND _pkg_libs "\"${_library}\"")
endforeach()
if(MPI_CXX_LINK_FLAGS)
  list(APPEND _pkg_libs "${MPI_CXX_LINK_FLAGS}")
endif()
list(JOIN _pkg_libs " " PKG_LIBS)

# Keep partitioner dependencies in the static link interface.
set(_pkg_private_libs "")
if(NOT BUILD_SHARED_LIBS)
  set(_pkg_partitioner_targets "")
  if(_DOLFINX_USE_SCOTCH AND TARGET SCOTCH::ptscotch)
    list(
      APPEND _pkg_partitioner_targets
      SCOTCH::ptscotch
      SCOTCH::scotch
      SCOTCH::scotcherr
    )
  endif()
  if(_DOLFINX_USE_PARMETIS AND TARGET ParMETIS::ParMETIS)
    list(
      APPEND _pkg_partitioner_targets
      ParMETIS::ParMETIS
      METIS::METIS
      GKLib::GKLib
    )
  endif()
  if(_DOLFINX_USE_KAHIP AND TARGET KaHIP::KaHIP)
    list(APPEND _pkg_partitioner_targets KaHIP::parhip KaHIP::kahip)
  endif()
  foreach(_target IN LISTS _pkg_partitioner_targets)
    if(TARGET ${_target})
      list(APPEND _pkg_private_libs "\"$<TARGET_LINKER_FILE:${_target}>\"")
    endif()
  endforeach()
endif()
list(JOIN _pkg_private_libs " " PKG_LIBS_PRIVATE)

set(_pkg_includes ${MPI_CXX_INCLUDE_DIRS})
set(_pkg_dependency_definitions "")
foreach(_target IN LISTS _pkg_include_targets)
  get_target_property(_includes ${_target} INTERFACE_INCLUDE_DIRECTORIES)
  if(_includes)
    string(GENEX_STRIP "${_includes}" _includes)
    list(APPEND _pkg_includes ${_includes})
  endif()
  get_target_property(_definitions ${_target} INTERFACE_COMPILE_DEFINITIONS)
  if(_definitions)
    string(GENEX_STRIP "${_definitions}" _definitions)
    list(APPEND _pkg_dependency_definitions ${_definitions})
  endif()
endforeach()
list(REMOVE_DUPLICATES _pkg_includes)
set(_pkg_cflags ${MPI_CXX_COMPILE_OPTIONS})
foreach(_dir IN LISTS _pkg_includes)
  list(APPEND _pkg_cflags "-I\"${_dir}\"")
endforeach()
get_target_property(_pkg_definitions dolfinx INTERFACE_COMPILE_DEFINITIONS)
list(
  APPEND _pkg_definitions
  ${MPI_CXX_COMPILE_DEFINITIONS}
  ${_pkg_dependency_definitions}
)
foreach(_definition IN LISTS _pkg_definitions)
  string(REPLACE "\"" "\\\"" _definition "${_definition}")
  list(APPEND _pkg_cflags "-D${_definition}")
endforeach()
list(JOIN _pkg_cflags " " PKG_CFLAGS)

# Locate our own headers and library relative to the installed .pc file.
cmake_path(
  RELATIVE_PATH CMAKE_INSTALL_PREFIX
  BASE_DIRECTORY "${CMAKE_INSTALL_FULL_LIBDIR}/pkgconfig"
  OUTPUT_VARIABLE _pkg_to_prefix
)
set(PKG_PREFIX "\${pcfiledir}/${_pkg_to_prefix}")
# APPEND discards the prefix if the directory is absolute.
foreach(_dir LIBDIR INCLUDEDIR)
  set(PKG_${_dir} "\${prefix}")
  cmake_path(APPEND PKG_${_dir} "${CMAKE_INSTALL_${_dir}}")
endforeach()
configure_file(
  ${DOLFINX_SOURCE_DIR}/cmake/templates/dolfinx.pc.in
  ${CMAKE_CURRENT_BINARY_DIR}/dolfinx.pc.gen
  @ONLY
)
file(
  GENERATE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/$<CONFIG>/dolfinx.pc"
  INPUT "${CMAKE_CURRENT_BINARY_DIR}/dolfinx.pc.gen"
)
install(
  FILES "${CMAKE_CURRENT_BINARY_DIR}/$<CONFIG>/dolfinx.pc"
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/pkgconfig
  COMPONENT Development
)
