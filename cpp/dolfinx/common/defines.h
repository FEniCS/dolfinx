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

/// Return true if the calling code is compiled in debugging mode, i.e.,
/// with assertions on. This controls the debug checks in DOLFINx header
/// (template) code, and can differ from has_debug().
consteval bool has_debug_caller()
{
#ifndef NDEBUG
  return true;
#else
  return false;
#endif
}

/// Return true if the linked DOLFINx library was compiled in debugging
/// mode, i.e., with assertions on. Can differ from has_debug_caller().
bool has_debug();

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

/// Return true if DOLFINx supports UFCx kernels with arguments of type C99
/// _Complex. When DOLFINx was built with MSVC this returns false. This
/// returning false does not preclude using DOLFINx with kernels accepting
/// std::complex.
consteval bool has_complex_ufcx_kernels()
{
#ifdef DOLFINX_NO_STDC_COMPLEX_KERNELS
  return false;
#else
  return true;
#endif
}

} // namespace dolfinx
