# BOOST_ROOT predates CMP0144 and remains supported with CMake 3.26.
set(_dolfinx_boost_hints "")
if(DEFINED BOOST_ROOT)
  list(APPEND _dolfinx_boost_hints "${BOOST_ROOT}")
endif()
if(DEFINED ENV{BOOST_ROOT})
  list(APPEND _dolfinx_boost_hints "$ENV{BOOST_ROOT}")
endif()
