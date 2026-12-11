# TSCF

TSCF is a C++ quantum chemistry program for molecular single-point energy calculations. It supports restricted Hartree–Fock (RHF), second-order Møller–Plesset perturbation theory (MP2), and closed-shell coupled cluster with singles and doubles (CCSD) and perturbative triples [CCSD(T)] with Gaussian basis sets.

## License

TSCF is distributed under the [GNU General Public License, version 3](LICENSE) (`GPL-3.0-only`), without any warranty, including the implied warranties of merchantability or fitness for a particular purpose. The bundled basis set data are covered by [their own license](basis/LICENSE).

Xiaoyi Zhai adapted Libint2's `hartree-fock++.cc` example for MP2 and developed it into TSCF in November 2026. The original example is copyright (C) 2004–2026 Edward F. Valeev.

## Installation

On Linux, install CMake 3.18 or later, a C++17 compiler with OpenMP support, and the OpenMP runtime. CMake looks for Libint2, Libecpint 1.1 or later, and Eigen. By default it checks that Libint2 provides its C++ API and supports g shells through second derivatives for overlap, kinetic, nuclear attraction, and two-, three-, and four-center Coulomb integrals. For a smaller development build, pass `-DTSCF_LIBINT2_F_SHELLS=ON` to build or check Libint2 through f shells and first derivatives. The Libint2 test uses the same limits.

CMake checks explicitly supplied paths first, then completed installations under the project's `deps/install/`, then system installations. If no installation passes the checks, CMake builds the dependency during configuration. Source builds use the pinned stable releases Eigen 5.0.1, Libecpint 1.1.0, and Libint2 2.14.1. CMake reuses sources and verified archives in `deps/src/` and downloads release archives when needed. Both downloading and building from these archives work without Git.

A first Libint2 build can take substantial time and disk space. Building it from source requires CMake 3.19 or later, a C compiler, Boost headers, and GMP with its C++ interface. Building Libecpint from source requires a Python interpreter and its standard library. Compatible build directories share the source and installation caches, which can also be used offline.

Point CMake to custom dependency installations with `Libint2_ROOT`, `ecpint_ROOT`, `Eigen_ROOT`, or `CMAKE_PREFIX_PATH`. Use `Libint2_DIR`, `ecpint_DIR`, or `Eigen_DIR` to select a package configuration directory directly. If you set `Eigen_DIR`, configuration requires a usable Eigen package in that directory. For example, set the Libint2 and Libecpint installation prefixes before configuring TSCF.

```sh
export Libint2_ROOT="$HOME/opt/libint2"
export ecpint_ROOT="$HOME/opt/libecpint"
```

Configure the installation prefix, then build and install from the repository root.

```sh
cmake -S . -B build -DCMAKE_INSTALL_PREFIX="$HOME/.local"
cmake --build build --parallel
cmake --install build
```

### BLAS and LAPACK backends

TSCF uses Eigen's built-in routines by default. Enable one of these
options to use an installed backend with 32-bit BLAS and LAPACK integers
(LP64).

| CMake option | Required installation |
| --- | --- |
| `-DTSCF_USE_LAPACK=ON` | OpenMP OpenBLAS and LAPACKE. Set `OpenBLAS_DIR` to the directory containing the OpenMP variant's `OpenBLASConfig.cmake` if needed. |
| `-DTSCF_USE_MKL=ON` | Intel oneAPI C++ compiler (`icpx`), oneMKL LP64 shared libraries, and Intel OpenMP (`libiomp5`). |
| `-DTSCF_USE_AOCL=ON` | AMD AOCC C++ compiler and multithreaded AMD AOCL LP64. Use OpenMP `libblis-mt` and `libflame` providing LAPACKE, or a unified OpenMP `libaocl` with both interfaces. Use the same OpenMP runtime as TSCF. |

Use CMake 3.20 or later and a fresh build directory for oneMKL. Source
the Intel oneAPI environment script before configuring, building, testing,
or running TSCF. The script makes `icpx` available on `PATH`, sets
`MKLROOT`, and adds oneMKL and Intel OpenMP to `LD_LIBRARY_PATH`.
Source it again in each new shell where you run TSCF.

```sh
source "$HOME/intel/oneapi/setvars.sh"
cmake -S . -B build-mkl -DTSCF_USE_MKL=ON
cmake --build build-mkl
./build-mkl/TSCF test/h2o.inp
```

For AOCL, load the AOCC environment and use a fresh build directory. Point
`AOCL_ROOT` to the multithreaded AOCC build of AOCL.

```sh
source /path/to/setenv_AOCC.sh
cmake -S . -B build-aocl -DTSCF_USE_AOCL=ON -DAOCL_ROOT=/path/to/aocl/aocc/MT
```

The default `TSCF_AOCL_ARCH=auto` uses `-march=native` for native builds
on AMD hosts and `-march=znver1` otherwise. Set `-DTSCF_AOCL_ARCH=znver4`,
for example, to target Zen 4 on the deployment machine.

CMake also accepts `AOCL_ROOT` from the environment. Load the AOCL
environment if its shared libraries or their dependencies are outside the
loader's search paths. AOCL uses `EIGEN_USE_BLAS` and
`EIGEN_USE_LAPACKE` to dispatch to BLIS and FLAME. These macros work with
the Eigen 5.0.1 release used by TSCF.

With an external backend, the CLI sets `OMP_NUM_THREADS` from `%np`
before starting the calculation process. Backend work inside a TSCF
OpenMP team uses one thread per worker. The process applies `%mem` after
initializing the backend, so the limit includes its startup allocations.

## Example

Run the bundled [water calculation](test/h2o.inp) with MP2 and the aug-cc-pVDZ basis set.

```sh
"$HOME/.local/bin/TSCF" test/h2o.inp
```

The program prints an MP2 total energy of approximately −76.23581946 hartree and writes the Hartree–Fock orbitals to `hf.molden` in the working directory.

## Per-element basis sets

Use `! METHOD` with a `%basis` block to assign basis sets by element. Each line contains a comma-separated list of element symbols followed by one basis name, for example `C, H, O, N 6-31G*`. Assign each element in the geometry exactly once. You can reuse a group that includes elements absent from the geometry. To use one basis for the entire molecule, put its name on the `!` line.

This HI calculation uses an all-electron basis for hydrogen and the pseudopotential supplied with `cc-pVDZ-PP` for iodine.

```text
! CCSD(T)
%np 1
%mem 2GB
0 1
%basis
    H cc-pVDZ
    I cc-pVDZ-PP
%end
%xyz
H 0 0 0
I 0 0 1.61
%xyz
```

An explicit `%ecp` entry overrides the potential supplied by the chosen basis for that element. If shells at the same angular momentum use both spherical and Cartesian functions, TSCF expands the spherical functions into Cartesian functions for Molden export. The calculation uses each basis set's original convention.

## CCSD and CCSD(T)

Change the first line of the example to `! CCSD aug-cc-pVDZ` for a frozen-core CCSD total energy of approximately −76.24289663 hartree. Use `! CCSD(T) aug-cc-pVDZ` to compute the perturbative triples correction of approximately −0.00642448 hartree and a total energy of approximately −76.24932110 hartree.

Both methods default to frozen core. To correlate all explicitly treated electrons, insert this block before the geometry.

```text
%ccsd
    full
%end
```

CCSD uses the job's `%mem` budget to select storage for the half-transformed integrals and the four-virtual MO integrals. When either spills to disk, TSCF creates a private scratch directory under `tmp/` next to the input file. Scratch files are split into volumes of up to 4 GiB, and I/O blocks target 32 MiB within the available memory. The report shows estimated disk use and actual I/O. Each job cleans up its own scratch directory when it exits normally or reports a calculation error. Amplitudes, DIIS history, and integral blocks containing occupied orbitals need to fit in memory.

CCSD(T) shares the CCSD integral transformation. After CCSD converges, the triples correction uses the converged amplitudes and in-memory integral blocks. The CLI reports the CCSD correlation energy, the triples correction, and the total energy.
