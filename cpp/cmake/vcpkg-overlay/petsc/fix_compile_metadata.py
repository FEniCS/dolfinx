# Copyright (C) 2026 Eric Prestat
#
# This file is part of DOLFINx (https://www.fenicsproject.org)
#
# SPDX-License-Identifier:    BSD-3-Clause
"""Remove build-specific strings from generated C headers before compilation."""

import os
from pathlib import Path

include = Path(os.environ["PETSC_SOURCE_DIR"]) / os.environ["PETSC_ARCH"] / "include"
contents = {
    "petscconfiginfo.h": 'static const char *petscconfigureoptions = "";\n',
    "petscmachineinfo.h": (
        'static const char *petscmachineinfo = "";\n'
        'static const char *petsccompilerinfo = "";\n'
        'static const char *petsccompilerflagsinfo = "";\n'
        'static const char *petsclinkerinfo = "";\n'
    ),
}

for name, text in contents.items():
    path = include / name
    if not path.is_file():
        raise RuntimeError(f"Generated PETSc header not found: {path}")
    path.write_text(text, encoding="utf-8", newline="\n")

print("Sanitized generated PETSc information headers")
