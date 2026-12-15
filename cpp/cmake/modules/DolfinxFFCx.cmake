include_guard(GLOBAL)

# Generate the C implementation and header of a UFL form.
function(dolfinx_generate_form form output)
  # Reuse the caller's interpreter: each search runs several subprocesses.
  if(NOT Python3_Interpreter_FOUND)
    find_package(Python3 REQUIRED COMPONENTS Interpreter)
  endif()
  get_filename_component(stem "${form}" NAME_WE)
  set(source "${CMAKE_CURRENT_BINARY_DIR}/${stem}.c")
  add_custom_command(
    OUTPUT "${source}" "${CMAKE_CURRENT_BINARY_DIR}/${stem}.h"
    COMMAND
      "${Python3_EXECUTABLE}" -m ffcx "${CMAKE_CURRENT_SOURCE_DIR}/${form}"
      ${ARGN}
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/${form}"
    WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}"
    COMMENT "Compile ${form} using FFCx"
    VERBATIM
  )
  set(${output} "${source}" PARENT_SCOPE)
endfunction()
