# TSCF

TSCF is a C++ quantum chemistry program for molecular single-point energy calculations. It supports restricted Hartree–Fock (RHF), second-order Møller–Plesset perturbation theory (MP2), and closed-shell coupled cluster with singles and doubles (CCSD) with Gaussian basis sets.

## Installation

On Linux, install a C++17 compiler with OpenMP support, the OpenMP runtime, CMake 3.18 or later, the Libint2 C++ library, Libecpint 1.1 or later, and Eigen3.

If Libint2 and Libecpint are installed in custom locations, set their installation prefixes before configuring TSCF. Replace the example paths with your actual installation directories.

```sh
export Libint2_ROOT="$HOME/opt/libint2"
export ecpint_ROOT="$HOME/opt/libecpint"
```

You can also pass dependency installation prefixes to CMake through `CMAKE_PREFIX_PATH`.

Build from the repository root.

```sh
cmake -S . -B build
cmake --build build
```

## Example

Run the bundled [water calculation](test/h2o.inp) with MP2 and the aug-cc-pVDZ basis set.

```sh
./build/TSCF test/h2o.inp
```

The program prints an MP2 total energy of approximately −76.23581946 hartree and writes the Hartree–Fock orbitals to `hf.molden` in the working directory.

## CCSD

Change the first line of the example to `! CCSD aug-cc-pVDZ` for a frozen-core CCSD total energy of approximately −76.24289663 hartree. To correlate all explicitly treated electrons, insert this block before the geometry.

```text
%ccsd
    full
%end
```

CCSD uses the job's `%mem` budget to select storage for the half-transformed integrals and the four-virtual MO integrals. When either spills to disk, TSCF creates a private scratch directory under `tmp/` next to the input file. Scratch files are split into volumes of up to 4 GiB, and I/O blocks target 32 MiB within the available memory. The report shows estimated disk use and actual I/O. Each job cleans up its own scratch directory when it exits normally or reports a calculation error. Amplitudes, DIIS history, and integral blocks containing occupied orbitals need to fit in memory.
