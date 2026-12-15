#=============================================================================
# - Try to find UFCx by interrogating the Python module FFCx
# Once done this will define
#
#  UFCxPython_FOUND       - system has UFCx
#  UFCxPython::UFCxPython - imported interface target
#  UFCX_SIGNATURE         - SHA1 hash of ufcx.h
#  UFCX_VERSION           - version of ufcx.h
#
#=============================================================================
# Copyright (C) 2010-2026 Johannes Ring, Garth N. Wells, Jack S. Hale
# All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions
# are met:
#
# 1. Redistributions of source code must retain the above copyright
#    notice, this list of conditions and the following disclaimer.
# 2. Redistributions in binary form must reproduce the above copyright
#    notice, this list of conditions and the following disclaimer in
#    the documentation and/or other materials provided with the
#    distribution.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
# "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
# LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS
# FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE
# COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT,
# INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING,
# BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
# LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT
# LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN
# ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
# POSSIBILITY OF SUCH DAMAGE.
#=============================================================================

include(FindPackageHandleStandardArgs)
find_package(Python3 COMPONENTS Interpreter QUIET)

if(NOT UFCxPython_FIND_QUIETLY)
  message(STATUS "Asking Python module FFCx for location of ufcx.h...")
endif()

# Get include path
if(Python3_Interpreter_FOUND)
  execute_process(
    COMMAND
      ${Python3_EXECUTABLE} -c
      "import ffcx.codegeneration, sys; sys.stdout.write(ffcx.codegeneration.get_include_path())"
    OUTPUT_VARIABLE _UFCX_INCLUDE_DIR
    RESULT_VARIABLE _UFCX_RESULT
    ERROR_QUIET
    OUTPUT_STRIP_TRAILING_WHITESPACE
  )
  # Converts os native to cmake native path type
  file(TO_CMAKE_PATH "${_UFCX_INCLUDE_DIR}" _UFCX_INCLUDE_DIR)
else()
  set(_UFCX_RESULT 1)
  set(_UFCX_INCLUDE_DIR "")
endif()

# Compute hash of ufcx.h and read its version, which need not match the
# FFCx version
set(UFCX_SIGNATURE "")
set(UFCX_VERSION "")
set(_UFCX_HEADER "${_UFCX_INCLUDE_DIR}/ufcx.h")
if(_UFCX_RESULT EQUAL 0 AND _UFCX_INCLUDE_DIR AND EXISTS "${_UFCX_HEADER}")
  file(SHA1 ${_UFCX_HEADER} UFCX_SIGNATURE)
  file(
    STRINGS ${_UFCX_HEADER}
    _UFCX_VERSION_DEFINES
    REGEX "^#define UFCX_VERSION_(MAJOR|MINOR|MAINTENANCE) +[0-9]+"
  )
  foreach(_part MAJOR MINOR MAINTENANCE)
    string(
      REGEX REPLACE ".*#define UFCX_VERSION_${_part} +([0-9]+).*"
      "\\1"
      _UFCX_VERSION_${_part}
      "${_UFCX_VERSION_DEFINES}"
    )
  endforeach()
  set(
    UFCX_VERSION
    "${_UFCX_VERSION_MAJOR}.${_UFCX_VERSION_MINOR}.${_UFCX_VERSION_MAINTENANCE}"
  )
endif()

mark_as_advanced(UFCX_VERSION UFCX_SIGNATURE)
find_package_handle_standard_args(
  UFCxPython
  REQUIRED_VARS _UFCX_INCLUDE_DIR UFCX_SIGNATURE UFCX_VERSION
  VERSION_VAR UFCX_VERSION
  HANDLE_VERSION_RANGE
  REASON_FAILURE_MESSAGE "UFCx could not be found."
)

if(UFCxPython_FOUND AND NOT TARGET UFCxPython::UFCxPython)
  add_library(UFCxPython::UFCxPython INTERFACE IMPORTED)
  set_target_properties(
    UFCxPython::UFCxPython
    PROPERTIES INTERFACE_INCLUDE_DIRECTORIES "${_UFCX_INCLUDE_DIR}"
  )
endif()
