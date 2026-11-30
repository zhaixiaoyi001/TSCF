# TSCF

TSCF is a C++ quantum chemistry program for molecular single-point energy calculations. It supports restricted Hartree–Fock (RHF) and second-order Møller–Plesset perturbation theory (MP2) with Gaussian basis sets.

## Installation

On Linux, install a C++17 compiler, CMake 3.18 or later, the Libint2 C++ library, Libecpint 1.1 or later, and Eigen3. Build from the repository root.

```sh
cmake -S . -B build
cmake --build build --parallel 1
```

For dependencies in custom locations, pass their installation prefixes to CMake through `CMAKE_PREFIX_PATH`.

## Example

Run the bundled [water calculation](test/h2o.inp) with MP2 and the aug-cc-pVDZ basis set.

```sh
./build/TSCF test/h2o.inp
```

The program prints an MP2 total energy of approximately −76.23581946 hartree and writes the Hartree–Fock orbitals to `hf.molden` in the working directory.
