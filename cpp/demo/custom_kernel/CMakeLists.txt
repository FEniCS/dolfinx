cmake_minimum_required(VERSION 3.26)

project(demo_custom_kernel LANGUAGES C CXX)

if(NOT TARGET dolfinx::dolfinx)
  find_package(DOLFINX REQUIRED)
endif()

if(PROJECT_IS_TOP_LEVEL)
  include(CTest) # enables testing
endif()

if(DOLFINX_DIR)
  list(APPEND CMAKE_MODULE_PATH ${DOLFINX_DIR})
endif()
include(DolfinxDemo)
if(DOLFINX_DIR)
  list(REMOVE_ITEM CMAKE_MODULE_PATH ${DOLFINX_DIR})
endif()

# Compile mass.py by hand rather than via dolfinx_add_demo's UFL option,
# which compiles the generated C as a separate source. Here main.cpp
# includes mass.c so that the kernels can be inlined, and the float64
# kernels are used only by the double instantiation, so the generated
# scalar type must not follow PETSc.
add_custom_command(
  OUTPUT mass.c mass.h
  COMMAND ffcx ${CMAKE_CURRENT_SOURCE_DIR}/mass.py
  VERBATIM
  DEPENDS mass.py
  COMMENT "Compile mass.py using FFCx"
)
dolfinx_add_demo(custom_kernel)

# The kernels from mass_lto.py are compiled as a separate source, which
# main.cpp reaches only through mass_lto.h. They are compiled as C++
# because GCC does not inline a C function into C++ code, even with
# link-time optimisation (LTO).
add_custom_command(
  OUTPUT mass_lto.c mass_lto.h
  COMMAND ffcx ${CMAKE_CURRENT_SOURCE_DIR}/mass_lto.py
  VERBATIM
  DEPENDS mass_lto.py
  COMMENT "Compile mass_lto.py using FFCx"
)
check_cxx_compiler_flag(
  "-Wno-unused-parameter"
  DOLFINX_HAVE_CXX_WNO_UNUSED_PARAMETER
)
set_source_files_properties(
  ${CMAKE_CURRENT_BINARY_DIR}/mass_lto.c
  PROPERTIES
    LANGUAGE CXX
    COMPILE_OPTIONS
      $<$<BOOL:${DOLFINX_HAVE_CXX_WNO_UNUSED_PARAMETER}>:-Wno-unused-parameter>
)
set_source_files_properties(
  main.cpp
  PROPERTIES
    OBJECT_DEPENDS
      "${CMAKE_CURRENT_BINARY_DIR}/mass.c;${CMAKE_CURRENT_BINARY_DIR}/mass_lto.h"
)
target_sources(
  demo_custom_kernel
  PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/mass_lto.c
)

# Enable LTO (e.g. -flto) for every source of the demo and for the link,
# so that the kernels in mass_lto.c can be inlined into main.cpp's cell
# loops. Without LTO support the demo is built as normal and the kernels
# are called, not inlined.
include(CheckIPOSupported)
check_ipo_supported(RESULT DOLFINX_DEMO_HAVE_IPO LANGUAGES CXX)
if(DOLFINX_DEMO_HAVE_IPO)
  set_target_properties(
    demo_custom_kernel
    PROPERTIES INTERPROCEDURAL_OPTIMIZATION ON
  )
endif()
