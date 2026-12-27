// Copyright (C) 2009-2011 Johan Hake
//
// This file is part of DOLFINx (https://www.fenicsproject.org)
//
// SPDX-License-Identifier:    LGPL-3.0-or-later

#pragma once

#include <string_view>

namespace dolfinx
{

/// Return DOLFINx version string
consteval std::string_view version() { return DOLFINX_VERSION; }

/// Return UFC signature string
consteval std::string_view ufcx_signature() { return UFCX_SIGNATURE; }

/// Return git changeset hash (returns "unknown" if changeset is
/// not known)
consteval std::string_view git_commit_hash() { return DOLFINX_GIT_COMMIT_HASH; }

/// Return true if DOLFINx is compiled in debugging mode,
/// i.e., with assertions on
consteval bool has_debug()
{
#ifndef NDEBUG
  return true;
#else
  return false;
#endif
}

/// Return true if DOLFINx is compiled with PETSc
consteval bool has_petsc()
{
#ifdef HAS_PETSC
  return true;
#else
  return false;
#endif
}

/// Return true if DOLFINx is compiled with SLEPc
consteval bool has_slepc()
{
#ifdef HAS_SLEPC
  return true;
#else
  return false;
#endif
}

/// Return true if DOLFINx is compiled with ParMETIS
consteval bool has_parmetis()
{
#ifdef HAS_PARMETIS
  return true;
#else
  return false;
#endif
}

/// Return true if DOLFINx is compiled with KaHIP
consteval bool has_kahip()
{
#ifdef HAS_KAHIP
  return true;
#else
  return false;
#endif
}

/// Return true if DOLFINX is compiled with ADIOS2
consteval bool has_adios2()
{
#ifdef HAS_ADIOS2
  return true;
#else
  return false;
#endif
}

/// Return true if DOLFINx is compiled with HDF5
consteval bool has_hdf5()
{
#ifdef HAS_HDF5
  return true;
#else
  return false;
#endif
}

/// Return true if DOLFINX is compiled with PT-SCOTCH
consteval bool has_ptscotch()
{
#ifdef HAS_PTSCOTCH
  return true;
#else
  return false;
#endif
}

/// Return true if DOLFINx is compiled with SuperLU_DIST
consteval bool has_superlu_dist()
{
#ifdef HAS_SUPERLU_DIST
  return true;
#else
  return false;
#endif
}

/// Return true if DOLFINx supports complex UFCx kernels. This is the case
/// with all compilers. With MSVC, which does not support C99 _Complex,
/// the kernels must be generated as C++ (FFCx option `language`).
consteval bool has_complex_ufcx_kernels() { return true; }

} // namespace dolfinx
