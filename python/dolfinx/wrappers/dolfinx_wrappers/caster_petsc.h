// Copyright (C) 2017-2023 Chris Richardson and Garth N. Wells
//
// This file is part of DOLFINx (https://www.fenicsproject.org)
//
// SPDX-License-Identifier:    LGPL-3.0-or-later

#pragma once

#if defined(HAS_PETSC) && defined(HAS_PETSC4PY)

#include <cstdint>
#include <dolfinx/common/petsc.h>
#include <nanobind/nanobind.h>
#include <petsc4py/petsc4py.h>
#include <petscis.h>
#include <petscksp.h>
#include <petscmat.h>
#include <petscvec.h>

// nanobind casters for PETSc/petsc4py objects

// Import petsc4py on demand
#define VERIFY_PETSC4PY_FROMPY(func)                                           \
  if (!func)                                                                   \
  {                                                                            \
    if (import_petsc4py() != 0)                                                \
      return false;                                                            \
  }

#define VERIFY_PETSC4PY_FROMCPP(func)                                          \
  if (!func)                                                                   \
  {                                                                            \
    if (import_petsc4py() != 0)                                                \
      return {};                                                               \
  }

// Macro for casting between PETSc and petsc4py objects. PETSc handles are
// passed by value; NB_TYPE_CASTER's reference conversions are ambiguous on
// MSVC.
#define PETSC_CASTER_MACRO(TYPE, P4PYTYPE, NAME)                               \
  template <>                                                                  \
  class type_caster<_p_##TYPE>                                                 \
  {                                                                            \
  public:                                                                      \
    using Value = TYPE;                                                        \
    static constexpr auto Name = const_name(#NAME);                            \
    template <typename T_>                                                     \
    using Cast = Value;                                                        \
    template <typename T_>                                                     \
    static constexpr bool can_cast()                                           \
    {                                                                          \
      return true;                                                             \
    }                                                                          \
    Value value;                                                               \
    bool from_python(handle src, std::uint8_t, cleanup_list*) noexcept         \
    {                                                                          \
      VERIFY_PETSC4PY_FROMPY(PyPetsc##P4PYTYPE##_Get);                         \
      if (PyObject_TypeCheck(src.ptr(), &PyPetsc##P4PYTYPE##_Type) != 0)       \
      {                                                                        \
        value = PyPetsc##P4PYTYPE##_Get(src.ptr());                            \
        return true;                                                           \
      }                                                                        \
      else                                                                     \
        return false;                                                          \
    }                                                                          \
                                                                               \
    static handle from_cpp(TYPE src, rv_policy policy,                         \
                           cleanup_list* /*cleanup*/) noexcept                 \
    {                                                                          \
      VERIFY_PETSC4PY_FROMCPP(PyPetsc##P4PYTYPE##_New);                        \
      if (policy == rv_policy::take_ownership)                                 \
      {                                                                        \
        PyObject* obj = PyPetsc##P4PYTYPE##_New(src);                          \
        dolfinx::common::petsc::check(                                         \
            PetscObjectDereference((PetscObject)src),                          \
            "PetscObjectDereference");                                         \
        return handle(obj);                                                    \
      }                                                                        \
      else if (policy == rv_policy::automatic                                  \
               or policy == rv_policy::automatic_reference                     \
               or policy == rv_policy::reference                               \
               or policy == rv_policy::reference_internal)                     \
      {                                                                        \
        PyObject* obj = PyPetsc##P4PYTYPE##_New(src);                          \
        return handle(obj);                                                    \
      }                                                                        \
      else                                                                     \
      {                                                                        \
        return {};                                                             \
      }                                                                        \
    }                                                                          \
                                                                               \
    operator TYPE() { return value; }                                          \
  }

namespace nanobind::detail
{
PETSC_CASTER_MACRO(Mat, Mat, petsc4py.PETSc.Mat);
PETSC_CASTER_MACRO(Vec, Vec, petsc4py.PETSc.Vec);
PETSC_CASTER_MACRO(IS, IS, petsc4py.PETSc.IS);
PETSC_CASTER_MACRO(KSP, KSP, petsc4py.PETSc.KSP);
} // namespace nanobind::detail
#endif
