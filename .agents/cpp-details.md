# C++ style: details

Less common C++ rules. The general ones are in
[AGENTS.md](../AGENTS.md#c-style).

- **Braces**: braces may be omitted around the body of a control
  statement when every control statement involved occupies a single
  line and the body directly following occupies a single line. A chain
  of nested control statements that meets both conditions needs no
  braces at any level, e.g.

  ```cpp
  if (num_nodes == 5)
    return 14;
  else
    return 0;

  for (std::size_t i = 0; i < A.extent(1); ++i)
    for (std::size_t j = 0; j < B.extent(0); ++j)
      C(i, j) += A(j, i);
  ```

  Brace the body otherwise: when the control statement wraps onto a
  second line, or when the body does (a `throw` with a multi-line
  `std::format`, say). The two arms of an `if`/`else` are judged
  separately, so one may be braced and the other not. `clang-format`
  neither adds nor removes these braces, so the choice is checked in
  review; it does split a body off the line its control statement is
  on, so `if (c) return x;` is never the formatted form.
- **PETSc/SLEPc index types**: in the thin PETSc/SLEPc wrappers
  (`la::petsc`, `la::slepc`, `nls::petsc`), an index or count passed to
  or obtained from a PETSc/SLEPc call is `PetscInt`, including where it
  is returned to the caller or passed on to a callback, matching the
  `PetscScalar`/`Mat`/`Vec` already in those signatures. The fixed-width
  types above are for DOLFINx-meaningful quantities, such as the sizes
  and ranges returned by `petsc::Vector`.
- **Iterator distances**: store `std::ranges::distance` results, a
  signed `difference_type`, in `std::size_t` when used as a container
  offset. They are non-negative by construction here, and
  `-Wsign-compare` is `-Werror`, so `std::ptrdiff_t` would force a cast
  at every comparison against `.size()`.
- **Narrowing conversions**: neither `-Wconversion` nor
  `-Wshorten-64-to-32` is enabled, so implicit 64-to-32 narrowing is
  legal and widespread. `static_cast` only where the narrowing is the
  point — a public API returning a local index or count
  (`IndexMap::size_local`, `IndexMap::num_ghosts`) — not elsewhere.
- **`std::distance`/`std::advance`/`std::next`/`std::prev` on a
  generic, template-parameterized range**: these legacy `<iterator>`
  algorithms dispatch on `std::iterator_traits<It>::iterator_category`,
  not the C++20 iterator concepts. Views such as
  `std::ranges::iota_view` satisfy `std::random_access_iterator` but
  not the legacy `LegacyRandomAccessIterator` (`operator*` returns a
  prvalue, not a reference), so their `iterator_category` degrades to
  `input_iterator_tag` and `std::distance` silently falls back to an
  O(n) count instead of an O(1) subtraction, turning an O(n) loop into
  O(n²) in unoptimised (Debug) builds only. When indexing into a
  generic range parameter inside a loop, use
  `std::ranges::distance`/`std::ranges::advance`, which dispatch on
  the C++20 concept and stay O(1) for these views, or track the index
  with a plain counter incremented alongside the iterator.
- **Function pointers over lambdas**: when a free function's signature
  already matches a callback/`std::function` parameter exactly, pass
  the function directly (e.g. `graph::reorder_rcm`) rather than
  wrapping it in a trivial forwarding lambda.
- **Windows**: Windows is continuously tested on GitHub with the most
  important missing feature being the lack of C99 `_Complex` support
  denoted by existence of `DOLFINX_NO_STDC_COMPLEX_KERNELS` macro
  variable.
