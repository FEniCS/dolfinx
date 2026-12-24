# Support for building the DOLFINx C++ demos.
#
# The demos double as standalone example projects, so this module is
# installed alongside DOLFINXConfig.cmake and included by each demo.
#
# Provides:
#
#   dolfinx_add_demo(<name> [UFL <file.py>] [NO_COMPLEX])
#
# which builds main.cpp (plus, with UFL, the FFCx output of <file.py>)
# into a demo_<name> executable and registers it with CTest on 1, 2 and 3
# MPI ranks. NO_COMPLEX skips demos that do not support complex scalars.
#
# The cache variable DOLFINX_DEMO_KERNEL_LANGUAGE selects the language of
# the FFCx output: C (default) or C++.

include_guard(GLOBAL)

include(CMakePushCheckState)
include(CheckCCompilerFlag)
include(CheckCXXCompilerFlag)
include(CheckSymbolExists)

set(
  DOLFINX_DEMO_KERNEL_LANGUAGE
  "C"
  CACHE STRING
  "Language of the FFCx-generated demo kernels (C or C++)"
)
set_property(CACHE DOLFINX_DEMO_KERNEL_LANGUAGE PROPERTY STRINGS "C" "C++")

# Set ${out_flag} to the FFCx --scalar_type option matching the PETSc
# scalar type, and ${out_is_complex} to whether that type is complex.
# Without PETSc there is nothing to match and FFCx's default is used.
function(_dolfinx_demo_scalar_type out_flag out_is_complex)
  if(NOT PETSC_INCLUDE_DIRS)
    set(${out_flag} "" PARENT_SCOPE)
    set(${out_is_complex} FALSE PARENT_SCOPE)
    return()
  endif()

  cmake_push_check_state(RESET)
  set(CMAKE_REQUIRED_INCLUDES ${PETSC_INCLUDE_DIRS})
  check_symbol_exists(
    PETSC_USE_COMPLEX
    petscsystypes.h
    DOLFINX_PETSC_SCALAR_COMPLEX
  )
  check_symbol_exists(
    PETSC_USE_REAL_DOUBLE
    petscsystypes.h
    DOLFINX_PETSC_REAL_DOUBLE
  )
  cmake_pop_check_state()

  if(DOLFINX_PETSC_SCALAR_COMPLEX)
    if(DOLFINX_PETSC_REAL_DOUBLE)
      set(${out_flag} "--scalar_type=complex128" PARENT_SCOPE)
    else()
      set(${out_flag} "--scalar_type=complex64" PARENT_SCOPE)
    endif()
  else()
    if(DOLFINX_PETSC_REAL_DOUBLE)
      set(${out_flag} "--scalar_type=float64" PARENT_SCOPE)
    else()
      set(${out_flag} "--scalar_type=float32" PARENT_SCOPE)
    endif()
  endif()
  set(${out_is_complex} ${DOLFINX_PETSC_SCALAR_COMPLEX} PARENT_SCOPE)
endfunction()

function(dolfinx_add_demo name)
  cmake_parse_arguments(PARSE_ARGV 1 ARG "NO_COMPLEX" "UFL" "")
  if(ARG_UNPARSED_ARGUMENTS)
    message(
      FATAL_ERROR
      "dolfinx_add_demo: unrecognised arguments: ${ARG_UNPARSED_ARGUMENTS}"
    )
  endif()

  _dolfinx_demo_scalar_type(_scalar_type _is_complex)
  if(ARG_NO_COMPLEX AND _is_complex)
    message(STATUS "** Demo '${name}' does not support complex mode")
    return()
  endif()

  set(_target demo_${name})
  set(_sources main.cpp)

  # Compile the UFL file with FFCx
  if(ARG_UFL)
    # The language option is passed for C++ only, so that C kernels also
    # build with FFCx versions that have no C++ backend.
    if(DOLFINX_DEMO_KERNEL_LANGUAGE STREQUAL "C")
      set(_language "")
      set(_extension ".c")
    elseif(DOLFINX_DEMO_KERNEL_LANGUAGE STREQUAL "C++")
      set(_language "--language=C++")
      set(_extension ".cpp")
    else()
      message(
        FATAL_ERROR
        "DOLFINX_DEMO_KERNEL_LANGUAGE must be C or C++, not '${DOLFINX_DEMO_KERNEL_LANGUAGE}'"
      )
    endif()

    cmake_path(
      REPLACE_EXTENSION ARG_UFL
      LAST_ONLY
      "${_extension}"
      OUTPUT_VARIABLE _kernel
    )
    add_custom_command(
      OUTPUT ${_kernel}
      COMMAND
        ffcx ${CMAKE_CURRENT_SOURCE_DIR}/${ARG_UFL} ${_scalar_type} ${_language}
      VERBATIM
      DEPENDS ${ARG_UFL}
      COMMENT "Compile ${ARG_UFL} using FFCx"
    )
    list(APPEND _sources ${CMAKE_CURRENT_BINARY_DIR}/${_kernel})

    # FFCx-generated kernels have unused parameters fixed by the UFCx ABI.
    # Probed, as -Wno-comment is below, since MSVC rejects -Wno- flags,
    # with the compiler that builds the kernel.
    if(DOLFINX_DEMO_KERNEL_LANGUAGE STREQUAL "C++")
      check_cxx_compiler_flag(
        "-Wno-unused-parameter"
        DOLFINX_HAVE_CXX_WNO_UNUSED_PARAMETER
      )
      set(_no_unused "${DOLFINX_HAVE_CXX_WNO_UNUSED_PARAMETER}")
    else()
      check_c_compiler_flag(
        "-Wno-unused-parameter"
        DOLFINX_HAVE_WNO_UNUSED_PARAMETER
      )
      set(_no_unused "${DOLFINX_HAVE_WNO_UNUSED_PARAMETER}")
    endif()
    set_source_files_properties(
      ${CMAKE_CURRENT_BINARY_DIR}/${_kernel}
      PROPERTIES COMPILE_OPTIONS $<$<BOOL:${_no_unused}>:-Wno-unused-parameter>
    )
  endif()

  add_executable(${_target} ${_sources})
  target_link_libraries(${_target} PRIVATE dolfinx::dolfinx)
  target_include_directories(${_target} PRIVATE ${CMAKE_CURRENT_BINARY_DIR})
  target_compile_features(${_target} PRIVATE cxx_std_20)
  set_target_properties(${_target} PROPERTIES CXX_EXTENSIONS OFF)

  # Match Linux/macOS's 8 MiB stack (see cpp/test/CMakeLists.txt).
  if(WIN32 AND MSVC)
    target_link_options(${_target} PRIVATE /STACK:8388608)
  endif()

  # Use the DOLFINx Developer compiler flags for Developer build types.
  # Included here rather than at module scope so that the flags land in
  # this function's scope, which is where they are used.
  # CMAKE_CURRENT_FUNCTION_LIST_DIR is the directory of the file defining
  # this function, which holds the other DOLFINx modules in both the
  # source and the install tree (unlike CMAKE_CURRENT_LIST_DIR, which
  # would be the calling CMakeLists.txt).
  include(
    "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/DolfinxDeveloperCompilerFlags.cmake"
  )
  target_compile_options(
    ${_target}
    PRIVATE
      $<$<AND:$<CONFIG:Developer>,$<COMPILE_LANGUAGE:CXX>>:${DOLFINX_CXX_DEVELOPER_FLAGS}>
  )
  target_compile_definitions(
    ${_target}
    PRIVATE
      $<$<AND:$<CONFIG:Developer>,$<COMPILE_LANGUAGE:CXX>>:${DOLFINX_CXX_DEVELOPER_DEFINITIONS}>
  )

  # Do not throw an error for 'multi-line comments' (these are typical in
  # rst, which includes LaTeX). Appended last so that it overrides the
  # -Wcomment implied by -Wall above.
  check_cxx_compiler_flag("-Wno-comment" DOLFINX_HAVE_WNO_COMMENT)
  target_compile_options(
    ${_target}
    PRIVATE $<$<BOOL:${DOLFINX_HAVE_WNO_COMMENT}>:-Wno-comment>
  )

  # Test targets (used by the DOLFINx testing system). To select one
  # number of processes use, e.g.: ctest -R demo_poisson_np_3
  foreach(N 1 2 3)
    add_test(
      NAME ${_target}_np_${N}
      COMMAND
        ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${N} ${MPIEXEC_PREFLAGS}
        $<TARGET_FILE:${_target}> ${MPIEXEC_POSTFLAGS}
    )
    # Tells ctest how many physical cores (i.e., ${N}) are needed for each
    # test, preventing oversubscription when using e.g. `ctest -j2`.
    set_tests_properties(${_target}_np_${N} PROPERTIES PROCESSORS ${N})
  endforeach()
endfunction()
