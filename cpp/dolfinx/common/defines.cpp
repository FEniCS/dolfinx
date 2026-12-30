// Copyright (C) 2026 Garth N. Wells
//
// This file is part of DOLFINx (https://www.fenicsproject.org)
//
// SPDX-License-Identifier:    LGPL-3.0-or-later

#include "defines.h"

bool dolfinx::has_debug_library()
{
#ifndef NDEBUG
  return true;
#else
  return false;
#endif
}
