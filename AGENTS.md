# AGENTS.md

Style and conventions for working in the DOLFINx repository. This
complements [CONTRIBUTING.md](CONTRIBUTING.md), which covers the PR/AI
disclosure process.

## Repository layout

- `cpp/dolfinx/` — the C++ library, organized by sub-namespace
  (`common`, `mesh`, `fem`, `graph`, `la`, `io`, `nls`, `refinement`,
  `geometry`).
- `cpp/test/` — C++ unit tests (Catch2 3).
- `cpp/demo/` — C++ demo programs.
- `python/dolfinx/` — the Python package.
- `python/dolfinx/wrappers/` — nanobind C++/Python bindings.
- `python/demo/`, `python/test/` — Python demos and pytest suite.

## Module dependencies

The C++ modules in `cpp/dolfinx/` depend on each other in one
direction only. A module may include headers from the modules listed
before it, and from none listed after it:

1. `common`
2. `graph`
3. `la`
4. `mesh`
5. `geometry`
6. `fem`
7. `refinement`
8. `io`
9. `nls`

Don't add an include from a module listed later, and don't add to
the two known exceptions (`mesh` → `fem`, `geometry` → `fem`).
Details, the dependency diagram and how to check:
[.agents/modules.md](.agents/modules.md).

## C++ style

- **Standard**: Modern C++20. Use concepts (`std::floating_point T`,
  `std::integral`, `std::ranges` etc.) to constrain templates rather
  than SFINAE. Don't use C-style casts. `const`-correctness is
  encouraged. Use `constexpr` and `consteval` where possible.
- **Avoid overusing the `auto` keyword**: The `auto` keyword should not be
  used on simple-to-reason-about types, e.g. `std::int32_t` and
  `std::vector<T>` as it reduces code readability.
- **Formatting**: enforced by `.clang-format` (LLVM-derived, 2-space
  indent, 80-column limit, Allman braces). Always run `clang-format -i`
  on touched `.cpp`/`.h` files before considering a change done; CI
  runs `clang-format --dry-run --Werror` and will fail otherwise.
- **Braces**: a body may go unbraced only when its control statement
  and the body each fit on one line; otherwise brace it. Details and
  examples: [.agents/cpp-details.md](.agents/cpp-details.md).
- **File header**: every source file starts with

  ```cpp
  // Copyright (C) <years> <author(s)>
  //
  // This file is part of DOLFINx (https://www.fenicsproject.org)
  //
  // SPDX-License-Identifier:    LGPL-3.0-or-later
  ```

  Human contributors should add their name/year to the existing
  copyright line when making a substantive change; don't replace
  existing authors. LLMs must not add themselves, their model names,
  or their providers as copyright owners of code.
- **Headers**: use `#pragma once`, not include guards. Includes are
  sorted (`clang-format`'s `SortIncludes`) — the paired header first
  (in `.cpp` files), then project (`<dolfinx/...>`) headers, then
  standard-library headers, alphabetically within each group.
- **Include What You Use (IWYU)**: follow IWYU best practice down to
  including 'trivial' headers such as `<cstdint>` and `<iterators>`
  directly, rather than relying on transitive includes. A full IWYU run
  is not part of the test suite, so check touched files for missed
  opportunities and suggest fixes. Installed headers do have a
  mechanical check: configure with
  `-DCMAKE_VERIFY_INTERFACE_HEADER_SETS=ON` and build the
  `all_verify_interface_header_sets` target, which compiles each header
  in the target's header sets on its own. Every installed header is
  expected to pass it.
- **Namespaces**: library code lives in `dolfinx::<module>` (e.g.
  `dolfinx::io::hdf5`). In `.cpp` files, prefer `using namespace
  dolfinx;` at the top and qualify definitions with the remaining
  namespace path, e.g. `io::hdf5::open_file(...)` rather than fully
  qualifying every symbol.
- **Naming**: `snake_case` for functions and variables, `PascalCase`
  for types/classes, private/protected data members prefixed with an
  underscore (`_dofmap`, `_index_map_bs`).
- **Integer types**: `std::int32_t` for process-local indices and local
  offsets, `std::int64_t` for global indices and global offsets, `int`
  for MPI ranks, counts and displacements, `std::size_t` for `.size()`
  results. The 32-bit local index is a deliberate commitment — a rank is
  not expected to exceed 2^31 entities, and the narrow type halves index
  array memory traffic — so local indices must not be silently widened
  in storage or interfaces. Type a variable by the role of its value,
  not by the expression that initialises it.
- **Parameters**: pass read-only strings as `std::string_view`, not
  `const std::string&`. Use `std::span` for contiguous read-only array
  views, and `mdspan` for read-only multi-dimensional views. Reserve
  `std::vector`/`std::string` for parameters that are stored, mutated
  in place, or are container element types.
- **Documentation**: Doxygen-style `///` comments above declarations.
  Use `@brief` for anything non-trivial, `@param[in]`/`@param[in,out]`
  per parameter, `@return`, `@note`. Keep `@param` names in sync with
  the actual parameter names — this is checked manually in review, not
  by tooling, so a rename must be applied to the declaration, the
  definition, and any doc comment together.
- **Comments**: LLM-generated comments tend to be rather verbose; after
  the first comment draft, compress comments to their essence using
  concise technical language.
- **Errors and invariants**: For user-facing/API-boundary errors, throw
  `std::invalid_argument` for a bad argument or violated parameter
  precondition, `std::out_of_range` for an index/lookup-key failure, and
  `std::runtime_error` for other runtime/state/IO/MPI failures. Do not
  introduce a custom exception hierarchy. Use descriptive messages.
  Unconditionally perform checks when cost is O(1) and no collective MPI
  operations are used in the check, except in hot loops. Do not add
  exceptions inside hot loops. Guard behind `#ifndef NDEBUG` when the
  check is more expensive or requires MPI communication, so it's skipped
  in release builds. For internal invariants that indicate a library bug
  rather than bad user input, use `assert` when the check fits in a
  single expression, or a `#ifndef NDEBUG`-guarded block with an
  explicit throw/abort when it needs multiple statements. Prefer
  `spdlog::debug`/`info`/`warn` for logging over
  `std::cout`/`std::cerr`.
- **MPI collectives**: every rank in a communicator must reach matching
  collective operations (`MPI_Allreduce`, neighbourhood collectives,
  etc.) in the same order. An early return or exception on one rank must
  not skip a collective that peers still call, or they will deadlock. In
  Release builds, validation must be local: it must not call MPI
  functions that communicate. Consequently, a collective interface
  requires locally valid arguments and consistent participation on every
  rank; invalid input on only some ranks violates this precondition and
  may deadlock. Validate/throw before entering collective code, never
  conditionally between collective operations.
- **Classes**: rules for special member functions, deleting copies
  (never moves), destructors and `noexcept` are in
  [.agents/cpp-classes.md](.agents/cpp-classes.md). Prefer moving to
  copying, and `std::move` incoming `std::shared_ptr` arguments.
- **String formatting**: use `std::format` (`<format>`) to build
  formatted/error strings rather than `printf`-style,
  `std::ostringstream` concatenation, or the `fmt` library.
- **Lambdas**: no `[=]`/`[&]` — list captures explicitly, e.g. `[&v]`.
  Capture by reference for lambdas invoked in place; by value (cheap
  scalars, or `[v = std::move(v)]` to move a container) for lambdas that
  escape the scope, where a captured reference or `span` into a local
  dangles silently. `[this]` only if the lambda cannot outlive the
  object. Never capture a container or `shared_ptr` by value for
  convenience: the copy happens at capture and again whenever the lambda
  or its `std::function` is copied.
  Prefer explicit parameter types over `auto` (`auto&&` in generic code)
  in non-generic code; add an explicit return type when the deduced one
  is non-obvious or must not decay. Avoid `mutable`. Promote long or
  reused lambdas to a free function in an anonymous namespace. A
  by-reference capture is `const` only if the captured variable is, so
  declare read-only locals `const`.
- **Algorithms**: prefer `std::ranges` algorithms (`std::ranges::...`)
  over both hand-written loops and their pre-ranges `<algorithm>`
  equivalents, where it doesn't hurt clarity or performance. Flattened
  row-major storage is the default convention for multi-dimensional
  data passed as flat buffers.
- **PETSc support is optional**: Tests should avoid depending on PETSc
  unless the functionality under test is PETSc-specific; PETSc-related
  functionality in the main library should be isolated so it can be
  excluded from non-PETSc builds. For example, the test suite includes a
  simple conjugate-gradient solver for small problems rather than
  depending on a PETSc `KSP` solver.
- **More C++ rules** for PETSc/SLEPc index types, iterator distances,
  narrowing, `std::distance` on generic ranges, function pointers
  and Windows: [.agents/cpp-details.md](.agents/cpp-details.md).

## Python style

- **Formatting/linting**: `ruff` (both `ruff check` and `ruff format
  --check`), configured in `python/pyproject.toml`. Line length 100,
  4-space indent. Rule set includes pydocstyle (`D`, Google
  convention), pycodestyle, pyflakes, isort, pyupgrade,
  flake8-import-conventions, and NumPy-specific rules.
- **Import order** (via ruff's isort): future → standard-library →
  `mpi4py`/`petsc4py` (own `mpi` section) → third-party → first-party
  (`basix`, `dolfinx`, `ffcx`, `ufl`) → local-folder.
- **Docstrings**: Google style (`Args:`, `Returns:`, etc.), module and
  public API documented; test/demo files are exempt from some
  pydocstyle rules (see `per-file-ignores`).
- **Type hints**: required on the public API; checked with `pyrefly`
  (`python/pyrefly.toml`, run over `dolfinx`, `test`, and `demo`).
  PETSc-related type checking is disabled on a
  per-line basis until upstream petsc4py type work is finished.
- **File header**: same SPDX/copyright block as C++, adapted to `#`
  comments, followed by a module docstring.

## nanobind wrappers (`python/dolfinx/wrappers/`)

- Give no bound argument a Python-visible default (`nb::arg("x") =
  value`); defaults belong in the pure-Python layer.
- `nb::arg` names match the C++ parameter names, in the same order.
- The wrappers are C++, so `clang-format` applies to them.
- More: [.agents/python.md](.agents/python.md).

## CMake

Formatted with `gersemi` (CI runs `gersemi --check .`). A new header
goes in the `FILE_SET HEADERS` list of its module's
`CMakeLists.txt`. Everything else, including adding a demo:
[.agents/cmake.md](.agents/cmake.md).

## Demos

Python demos must not import anything from `dolfinx.cpp`. Format,
and what to check in demo text: [.agents/demos.md](.agents/demos.md).

## Testing

- **Developer vs Release build mode**: Both C++
  `cmake ... -DCMAKE_BUILD_TYPE=Developer` and Python parts
  `pip ... -Ccmake.build-type=Developer` must be built in Developer mode
  which enables hardened debugging/correctness checks. Performance
  profiling must be done on a build built with `Release` mode.
- **C++**: Catch2 3, in `cpp/test/`. FFCx-generated forms are compiled
  as part of the test build (see `cpp/test/CMakeLists.txt`).
- **Python**: `pytest`, in `python/test/`. Use `mpi4py.MPI` fixtures
  for parallel-aware tests where relevant.
- **Python tests that need PETSc**: any test requiring PETSc/petsc4py
  must live in a file with `petsc` in its name (e.g.
  `test_petsc_assembler.py`), so that PETSc-free builds can deselect
  them by filename. Do not add a PETSc-dependent test to a file without
  `petsc` in the name — move it to (or create) a `petsc` file instead.
- Run the relevant formatter/linter and the affected test suite before
  calling a change done — don't rely on CI to catch formatting.
- Dependency groups need `pip >= 25.1`; see
  [.agents/python.md](.agents/python.md#dependency-groups).

## Verifying changes locally

- C++: configure once with CMake+Ninja against an installed Basix,
  then `ninja` in the build directory is enough to catch real
  compilation errors (the project builds with `-Werror`). Don't trust
  editor/clangd diagnostics alone — they're frequently noise from
  incomplete include paths, not real errors.
- Python: To build the Python interface the C++ interface must be
  `ninja install`ed.
- Prefer `clang-format --dry-run --Werror` / `ruff check` / `ruff
  format --check` / `gersemi --check` locally to match exactly what CI
  enforces, rather than eyeballing style.
