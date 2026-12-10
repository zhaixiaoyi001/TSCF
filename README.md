# TSCF

TSCF is a C++ quantum chemistry program for molecular single-point energy calculations. It supports restricted Hartree–Fock (RHF), second-order Møller–Plesset perturbation theory (MP2), and closed-shell coupled cluster with singles and doubles (CCSD) and perturbative triples [CCSD(T)] with Gaussian basis sets.

## License

TSCF is distributed under the [GNU General Public License, version 3](LICENSE) (`GPL-3.0-only`), without any warranty, including the implied warranties of merchantability or fitness for a particular purpose. The bundled basis set data are covered by [their own license](basis/LICENSE).

Xiaoyi Zhai adapted Libint2's `hartree-fock++.cc` example for MP2 and developed it into TSCF in November 2026. The original example is copyright (C) 2004–2026 Edward F. Valeev.

## Installation

On Linux, install a C++17 compiler with OpenMP support, the OpenMP runtime, CMake 3.18 or later, the Libint2 C++ library, Libecpint 1.1 or later, and Eigen3.

If Libint2 and Libecpint are installed in custom locations, set their installation prefixes before configuring TSCF. Replace the example paths with your actual installation directories.

```sh
export Libint2_ROOT="$HOME/opt/libint2"
export ecpint_ROOT="$HOME/opt/libecpint"
```

You can also pass dependency installation prefixes to CMake through `CMAKE_PREFIX_PATH`.

Configure the installation prefix, then build and install from the repository root.

```sh
cmake -S . -B build -DCMAKE_INSTALL_PREFIX="$HOME/.local"
cmake --build build
cmake --install build
```

CMake prints the compiler and dependency versions during configuration. The installation contains the command-line program in `bin/`, the basis and ECP data with their license in `share/tscf/basis/`, and the program license in `share/doc/TSCF/` by default.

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

CCSD(T) shares the CCSD integral transformation. After CCSD converges, the triples correction uses the converged amplitudes and in-memory integral blocks. The CLI reports the CCSD correlation energy, the triples correction, and the total energy. For C++ callers within the project, `tscf::run_ccsd_t` in `tscf/ccsd.hpp` accepts the same options as `tscf::run_ccsd`. Its `triples_energy` is empty if CCSD reaches the iteration limit without converging.
