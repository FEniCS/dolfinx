# Copyright (C) 2026 Garth N. Wells
#
# This file is part of DOLFINx (https://www.fenicsproject.org)
#
# SPDX-License-Identifier:    LGPL-3.0-or-later
"""P1 mass matrix and load vector forms for link-time inlining.

The same forms as mass.py, with different kernel names. main.cpp
includes the source generated from mass.py, so these kernels, which are
compiled separately and reached through link-time optimisation, need
names of their own.
"""

from basix.ufl import element
from ufl import FunctionSpace, Mesh, TestFunction, TrialFunction, dx, inner

coord_element = element("Lagrange", "triangle", 1, shape=(2,))
mesh = Mesh(coord_element)

e = element("Lagrange", "triangle", 1)
V = FunctionSpace(mesh, e)

u = TrialFunction(V)
v = TestFunction(V)

a = inner(u, v) * dx(metadata={"ffcx_kernel_name": "tabulate_tensor_mass_lto"})
L = inner(1.0, v) * dx(metadata={"ffcx_kernel_name": "tabulate_tensor_load_lto"})
