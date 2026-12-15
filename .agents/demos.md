# Demos

- C++ demos are written with Markdown comments for subsequent
  postprocessing with jupytext and sphinx.
- Python demos are written with light format and Markdown for
  subsequent postprocessing with jupytext and sphinx.
- Python demos must not import anything from `dolfinx.cpp`, directly or
  via `dolfinx.cpp`-qualified attribute access. Demos show the intended
  user-facing API, so everything a demo needs must be reachable from the
  pure-Python interface; if it is not, extend that interface rather than
  reaching into the nanobind layer.
- Demo text should be checked for clarity, brevity, mathematical
  correctness (e.g. missing definitions) and misalignment with the
  presented solver code.
