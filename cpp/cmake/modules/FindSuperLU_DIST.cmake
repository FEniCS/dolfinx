# Find SuperLU_DIST with ParMETIS ordering support.
include(CheckCXXSymbolExists)
include(FindPackageHandleStandardArgs)

find_package(PkgConfig QUIET)
if(PkgConfig_FOUND)
  pkg_check_modules(SUPERLU_DIST QUIET IMPORTED_TARGET superlu_dist)
endif()

# Check the selected SuperLU_DIST build independently of DOLFINx's partitioner.
unset(SUPERLU_DIST_HAS_PARMETIS CACHE)
if(SUPERLU_DIST_FOUND)
  block()
    set(CMAKE_REQUIRED_INCLUDES ${SUPERLU_DIST_INCLUDE_DIRS})
    set(CMAKE_TRY_COMPILE_TARGET_TYPE STATIC_LIBRARY)
    check_cxx_symbol_exists(
      HAVE_PARMETIS
      superlu_dist_config.h
      SUPERLU_DIST_HAS_PARMETIS
    )
  endblock()
endif()

find_package_handle_standard_args(
  SuperLU_DIST
  REQUIRED_VARS SUPERLU_DIST_LINK_LIBRARIES SUPERLU_DIST_HAS_PARMETIS
  VERSION_VAR SUPERLU_DIST_VERSION
  REASON_FAILURE_MESSAGE
    "Build SuperLU_DIST with ParMETIS ordering enabled using ParMETIS or PT-SCOTCH's ParMETIS compatibility library."
)
