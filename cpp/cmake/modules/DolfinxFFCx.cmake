include_guard(GLOBAL)

# dolfinx_generate_form(<form.py> <output> [LANGUAGE <C|C++>] [<option>...])
#
# Generate the implementation, C by default, and header of a UFL form. Sets
# <output> to the implementation file. Other options are passed to FFCx.
function(dolfinx_generate_form form output)
  cmake_parse_arguments(PARSE_ARGV 2 ARG "" "LANGUAGE" "")
  if(NOT DEFINED ARG_LANGUAGE)
    set(ARG_LANGUAGE "C")
  endif()
  if(ARG_LANGUAGE STREQUAL "C")
    set(extension "c")
  elseif(ARG_LANGUAGE STREQUAL "C++")
    set(extension "cpp")
  else()
    message(
      FATAL_ERROR
      "dolfinx_generate_form: language must be C or C++, not '${ARG_LANGUAGE}'"
    )
  endif()

  # Reuse the caller's interpreter: each search runs several subprocesses.
  if(NOT Python3_Interpreter_FOUND)
    find_package(Python3 REQUIRED COMPONENTS Interpreter)
  endif()
  get_filename_component(stem "${form}" NAME_WE)
  set(source "${CMAKE_CURRENT_BINARY_DIR}/${stem}.${extension}")
  add_custom_command(
    OUTPUT "${source}" "${CMAKE_CURRENT_BINARY_DIR}/${stem}.h"
    COMMAND
      "${Python3_EXECUTABLE}" -m ffcx "${CMAKE_CURRENT_SOURCE_DIR}/${form}"
      "--language=${ARG_LANGUAGE}" ${ARG_UNPARSED_ARGUMENTS}
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/${form}"
    WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}"
    COMMENT "Compile ${form} using FFCx"
    VERBATIM
  )
  set(${output} "${source}" PARENT_SCOPE)
endfunction()
