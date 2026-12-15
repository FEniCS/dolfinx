# Python packaging and nanobind wrappers

## nanobind wrapper style (`python/dolfinx/wrappers/`)

- One file per C++ module (`fem.cpp`, `mesh.cpp`, `la.cpp`, ...),
  wired together from `dolfinx.cpp`.
- Bind free functions with `m.def(...)`, giving named arguments via
  `nb::arg("name")` matching the C++ parameter name. Check the
  ordering matches as it's easy to make a mistake.
- Wrap C++ types with `nb::class_<T>(m, "Name", "docstring")`, chaining
  `.def(...)`, `.def_prop_ro(...)`, `.def_ro(...)`.
- These files are still C++: `clang-format` applies to them too (CI
  checks `python/dolfinx/wrappers` separately).
- Do not give bound arguments Python-visible default values
  (`nb::arg("x") = value`) in the C++ nanobind wrapping code — defaults
  belong in the pure-Python layer.
- The nanobind wrappers are further wrapped into a pure-Python
  interface which contains the user facing API. Users and developers
  are discouraged from using `dolfinx.cpp` directly.

## Dependency groups

- Dependency groups (`build`, `docs`, `lint`, `test`, `ci` in
  `python/pyproject.toml`) use PEP 735 syntax and require `pip >= 25.1`
  (or another PEP 735-compliant build frontend) for the `--group` flag.
  `demo`, `optional`, `petsc4py`, and `typing` remain real
  `[project.optional-dependencies]` extras since they are user-facing
  runtime features, or (in the case of `test`) are installed against
  built wheels where dependency groups are unavailable.
