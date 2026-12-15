# CMake style

- **Minimum version**: set by the `cmake_minimum_required` in
  `cpp/CMakeLists.txt` and repeated identically by every other
  `cmake_minimum_required` in the tree; don't restate it elsewhere.
  Features up to that version may be used freely; a policy introduced
  after it still needs an `if(POLICY CMPxxxx)` guard.
- Formatted with `gersemi` (2-space indent, see `.gersemirc`); CI runs
  `gersemi --check .`. `.gersemirc` points `gersemi` at the directories
  holding the project's own command definitions so that calls to them
  are formatted rather than reported as unknown.
- **Adding a header**: add it to the `FILE_SET HEADERS` list in the
  `target_sources` call of its `cpp/dolfinx/<module>/CMakeLists.txt`.
  The file set drives both the include directories and the install
  rules, so nothing else needs updating. Sources go in the `PRIVATE`
  `target_sources` call in the same file.
- **Adding a C++ demo**: create `cpp/demo/<name>/` and a short
  `CMakeLists.txt` calling `dolfinx_add_demo(<name> [UFL <file>.py]
  [NO_COMPLEX])`, then register it in `cpp/demo/CMakeLists.txt`. The
  helper lives in `cpp/cmake/modules/DolfinxDemo.cmake` and is
  installed, so the demos also build standalone against an installed
  DOLFINx.
- Helper modules shared with consumers of an installed DOLFINx
  (`DolfinxDemo.cmake`, `DolfinxDeveloperCompilerFlags.cmake`,
  `DolfinxPkgConfigHelpers.cmake`) live in
  `cpp/cmake/modules/` and are installed next to `DOLFINXConfig.cmake`.
  Anything `DOLFINXConfig.cmake` needs at consume time belongs there
  rather than being duplicated into the config template.
