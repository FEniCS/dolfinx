# Copyright (C) 2015-2026 conda-forge contributors
# Copyright (C) 2026 Eric Prestat
#
# SPDX-License-Identifier: BSD-3-Clause
# Adapted from conda-forge/petsc-feedstock's fix_windows_metadata.py.
"""Make the staged PETSc package independent of its build directories."""

import os
import re
from functools import cache
from pathlib import Path

root = Path(os.environ["PETSC_PACKAGE_DIR"])
source = Path(os.environ["PETSC_SOURCE_DIR"])
installed = Path(os.environ["PETSC_INSTALLED_DIR"])
msys = Path(os.environ["PETSC_MSYS_ROOT"])
python = Path(os.environ["PETSC_PYTHON"])
library_variables = (
    "PETSC_BLAS_LIBRARY",
    "PETSC_LAPACK_LIBRARY",
    "PETSC_MPI_LIBRARY",
)


_VARIABLE = re.compile(r"(\$\{[^}]+\}|\$\([^)]+\)|\$[A-Za-z_][A-Za-z0-9_]*)")


def _path_literal_pattern(path: str) -> str:
    parts = re.split(r"([/\\]+)", path)
    return "".join(
        r"[/\\]+" if re.fullmatch(r"[/\\]+", part) else (f"(?i:{re.escape(part)})" if part else "")
        for part in parts
    )


@cache
def path_pattern(path: str) -> re.Pattern[str]:
    """Match path case and separators without changing make-variable case."""
    pattern = "".join(
        re.escape(part) if _VARIABLE.fullmatch(part) else _path_literal_pattern(part)
        for part in _VARIABLE.split(path)
    )
    if not re.search(r"[/\\]$", path):
        pattern += r"(?![A-Za-z0-9_.-])"
    return re.compile(pattern)


replacements: list[tuple[int, re.Pattern[str], str]] = []


def add_replacement(
    path: str | Path, replacement: str, *, trailing_separator: bool = False
) -> None:
    """Register a separator-agnostic path replacement."""
    pattern = path_pattern(str(path))
    if trailing_separator:
        pattern = re.compile(pattern.pattern + r"[/\\]+")
    replacements.append((len(str(path)), pattern, replacement))


for path in (
    source / "lib" / "petsc" / "bin",
    installed / "lib" / "petsc" / "bin",
    root / "lib" / "petsc" / "bin",
):
    add_replacement(path, "${PETSC_DIR}/tools/petsc")

tool_paths = [
    f"{variable}/lib/petsc/bin" for variable in ("${PETSC_DIR}", "$(PETSC_DIR)", "$PETSC_DIR")
]
for path in tool_paths:
    add_replacement(path, "${PETSC_DIR}/tools/petsc")
add_replacement("lib/petsc/bin", "tools/petsc")
tool_paths.append("lib/petsc/bin")

for variable in library_variables:
    library = Path(os.environ[variable])
    add_replacement(library, f"${{PETSC_DIR}}/lib/{library.name}")

for path in (source, installed, root):
    add_replacement(path, "${PETSC_DIR}")
add_replacement(python, "python")

# Build tools are not part of the package. Let the consumer's PATH resolve them.
for directory in (msys / "usr" / "bin", msys / "usr" / "libexec"):
    add_replacement(directory, "", trailing_separator=True)
add_replacement(msys, "")

headers = list(root.glob("include/petsc*.h"))
private_headers = root / "include" / "petsc"
if private_headers.exists():
    headers.extend(path for path in private_headers.rglob("*") if path.is_file())

# Make-style variables are invalid in C string literals. C headers are handled
# separately below instead of applying these replacements to them.
files = []
for directory in (root / "lib" / "petsc", root / "tools" / "petsc"):
    if directory.exists():
        files.extend(path for path in directory.rglob("*") if path.is_file())
files.append(root / "lib" / "pkgconfig" / "PETSc.pc")

replacements.sort(key=lambda item: item[0], reverse=True)
normalized = 0
for path in files:
    data = path.read_bytes()
    if b"\0" in data:
        continue
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        continue

    for _, pattern, new in replacements:
        text = pattern.sub(new, text)

    if path.parent == root / "lib" / "petsc" / "conf":
        # Consumers such as petsc4py set these variables. Assignments here
        # would either select the build architecture or become self-references.
        text = (
            "\n".join(
                line
                for line in text.splitlines()
                if not re.match(r"^\s*PETSC_(?:DIR|ARCH)\s*[:?+]?=", line)
            )
            + "\n"
        )
        # Windows does not provide a consistent `python3` executable. Use the
        # consumer's Python for both make variables and maintainer recipes.
        text = re.sub(
            r"^([ \t]*PYTHON[ \t]*[:?+]?=).*$",
            r"\1 python",
            text,
            flags=re.MULTILINE,
        )
        text = re.sub(
            r"^([ \t]*PYTHON_EXE[ \t]*[:?+]?=).*$",
            r'\1 "python"',
            text,
            flags=re.MULTILINE,
        )
        text = re.sub(r"\bpython3(?=\s|$)", "python", text)

    if path.name == "PETSc.pc":
        text = text.replace("${PETSC_DIR}", "${pcfiledir}/../..")
        text = text.replace("${PETSC_ARCH}", "")
        lines = []
        for line in text.splitlines():
            key = line.split("=", 1)[0]
            values = {
                "prefix": "${pcfiledir}/../..",
                "exec_prefix": "${prefix}",
                "includedir": "${prefix}/include",
                "libdir": "${prefix}/lib",
                "ccompiler": "cl",
                "cxxcompiler": "cl",
                "mpiexec": "mpiexec.exe -localonly",
            }
            if key in values:
                line = key + "=" + values[key]
            elif line.startswith("Cflags:") and "-Zc:preprocessor" not in line:
                line += " -Zc:preprocessor"
            lines.append(line)
        text = "\n".join(lines) + "\n"

    for path_root in (source, installed, root, msys, python.parent):
        if path_pattern(str(path_root)).search(text):
            raise RuntimeError(f"Build path remains in {path}: {path_root}")
    for tool_path in tool_paths:
        if path_pattern(tool_path).search(text):
            raise RuntimeError(f"Obsolete PETSc tool path remains in {path}: {tool_path}")

    if text.encode("utf-8") != data:
        path.write_text(text, encoding="utf-8", newline="\n")
        normalized += 1

# Supply runtime path accessors even when petscconf.h is included directly.
# Its include guard makes the reverse include from petscmacros.h a no-op.
header = root / "include" / "petscconf.h"
data = header.read_bytes()
text = data.decode("utf-8")
for name, value in (
    ("PETSC_OMAKE", '"make --no-print-directory"'),
    ("PETSC_PYTHON_EXE", '"python"'),
):
    pattern = re.compile(rf"^\s*#\s*define\s+{name}\s+.*$", re.MULTILINE)
    text, count = pattern.subn(f"#define {name} {value}", text)
    if count != 1:
        raise RuntimeError(f"Expected one {name} definition in {header}")
definition = re.compile(r"^\s*#\s*define\s+PETSC_(?:DIR|LIB_DIR)(?:\s|$)")
lines = text.splitlines()
filtered = [line for line in lines if not definition.match(line)]
removed = len(lines) - len(filtered)
if removed not in (0, 2):
    raise RuntimeError(f"Unexpected PETSc path definitions in {header}")
text = "\n".join(filtered) + "\n"
if "#include <petscmacros.h>" not in text:
    if removed != 2:
        raise RuntimeError(f"PETSc path definitions are missing from {header}")
    endif = text.rfind("#endif")
    if endif < 0:
        raise RuntimeError(f"Include guard is missing from {header}")
    text = text[:endif] + "#include <petscmacros.h>\n" + text[endif:]
if text.encode("utf-8") != data:
    header.write_text(text, encoding="utf-8", newline="\n")
    normalized += 1

# Validate C headers without applying make-style replacements to them.
for header in headers:
    data = header.read_bytes()
    if b"\0" in data:
        continue
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        continue
    for path_root in (source, installed, root, msys, python.parent):
        if path_pattern(str(path_root)).search(text):
            raise RuntimeError(f"Build path remains in C header {header}: {path_root}")

# Validate the complete staged package, including metadata outside lib/petsc.
# Binary files are ignored; all UTF-8 text is checked for stale build paths and
# references to tools that are deliberately not installed.
obsolete_references = (
    "gmakegen.py",
    "gmakegentest.py",
    "lib/petsc/bin",
)
for path in root.rglob("*"):
    if not path.is_file():
        continue
    if path.name in ("gmakegen.py", "gmakegentest.py"):
        raise RuntimeError(f"Obsolete PETSc build script remains in package: {path}")
    data = path.read_bytes()
    if b"\0" in data:
        continue
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        continue
    for path_root in (source, installed, root, msys, python.parent):
        if path_pattern(str(path_root)).search(text):
            raise RuntimeError(f"Build path remains in packaged file {path}: {path_root}")
    for reference in obsolete_references:
        if path_pattern(reference).search(text):
            raise RuntimeError(f"Obsolete PETSc reference remains in {path}: {reference}")
    if path.parent == root / "lib" / "petsc" / "conf" and re.search(r"\bpython3(?=\s|$)", text):
        raise RuntimeError(f"Unrelocated Python command remains in {path}")

print(f"Normalized {normalized} PETSc metadata files")
