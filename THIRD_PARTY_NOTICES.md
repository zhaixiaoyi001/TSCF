# Third-party source archives

TSCF bundles the following unmodified upstream source archives in
`deps/archives/`. Each retains its own license and copyright notices.
The links below identify the exact upstream downloads. The source distribution
records their SHA-256 digests in `cmake/Dependencies.cmake`.

| Upstream source | License | Included notices and terms |
| --- | --- | --- |
| [Eigen 5.0.1](https://gitlab.com/libeigen/eigen/-/archive/5.0.1/eigen-5.0.1.tar.gz) | Primarily MPL-2.0, with separate terms for some files | [Eigen notices](deps/licenses/Eigen/COPYING.README) and [license texts](deps/licenses/Eigen/) |
| [Libecpint 1.1.0](https://codeload.github.com/robashaw/libecpint/tar.gz/refs/tags/v1.1.0) | MIT | [Copyright and license](deps/licenses/Libecpint/LICENSE) |
| [Libint2 2.14.1](https://codeload.github.com/evaleev/libint/tar.gz/refs/tags/v2.14.1) | GPL-3.0 for most of the generator, LGPL-3.0 for the library including generated code | [Scope and copyright](deps/licenses/Libint2/LICENSE), [GPL](deps/licenses/Libint2/COPYING), [LGPL](deps/licenses/Libint2/COPYING.LESSER) |
| [IntegratorXX 2620fbf3ec6c1556e28f90113e82017c63e6eafb](https://codeload.github.com/wavefunction91/IntegratorXX/tar.gz/2620fbf3ec6c1556e28f90113e82017c63e6eafb) | BSD-3-Clause | [Copyright and license](deps/licenses/IntegratorXX/LICENSE.txt) |

Individual files may carry additional notices. Consult the files in the
original archives for details. Builds using external installations may use
different versions. Check the CMake configuration output for the selected
packages.
