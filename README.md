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
cmake --build build --parallel 1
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

## SCF convergence

All CLI methods default to `NormalSCF` and 125 iterations. All six checks must pass in the same iteration. The only supported mode is `ConvCheckMode 0`. It is optional. Inputs specifying 1 or 2 are rejected.

Select a preset on the method line, for example `! MP2 cc-pVDZ TightSCF`, or add a single `%SCF` block after `%mem` and before `%xyz`, on either side of the charge and multiplicity. This example selects Tight and then tightens the two orbital limits.

```text
%SCF
    Convergence Tight
    MaxIter 200
    TolG 1e-6
    TolX 1e-6
end
```

Keywords ignore case. Both `end` and `%end` close the block. A preset resets all six thresholds, preserving `MaxIter`. The block overrides the header and later settings take precedence. Use positive finite thresholds and a positive integer iteration limit.

The six numerical limits follow [ORCA 7.0, Table 2.33](https://www.faccts.de/docs/orca/7.0/manual/contents/essentials/scf.html). `MediumSCF` is an alias for `NormalSCF`. TSCF applies its all-six rule to every preset, including those for which ORCA selects an energy-based check.

| Keyword | TolE | TolRMSP | TolMaxP | TolErr | TolG | TolX |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SloppySCF | 3e-5 | 1e-5 | 1e-4 | 1e-4 | 3e-4 | 3e-4 |
| LooseSCF | 1e-5 | 1e-4 | 1e-3 | 5e-4 | 1e-4 | 1e-4 |
| NormalSCF | 1e-6 | 1e-6 | 1e-5 | 1e-5 | 5e-5 | 5e-5 |
| StrongSCF | 3e-7 | 1e-7 | 3e-6 | 3e-6 | 2e-5 | 2e-5 |
| TightSCF | 1e-8 | 5e-9 | 1e-7 | 5e-7 | 1e-5 | 1e-5 |
| VeryTightSCF | 1e-9 | 1e-9 | 1e-8 | 1e-8 | 2e-6 | 2e-6 |
| ExtraTightSCF | 1e-10 | 1e-10 | 1e-9 | 1e-9 | 2e-7 | 2e-7 |
| ExtremeSCF | 1e-14 | 1e-14 | 1e-14 | 1e-14 | 1e-9 | 1e-9 |

The report lists the effective thresholds and prints the diagnostics at each iteration. The initial SAD density has no molecular orbital frame, so convergence testing begins with the second Fock build.

- `TolE` limits the absolute total energy change in hartree.
- `TolRMSP` and `TolMaxP` limit the RMS and maximum absolute changes of the spin-summed AO density P.
- `TolErr` limits the largest absolute entry of the DIIS residual FPS − SPF.
- `TolG` limits the largest absolute orbital gradient component in hartree. TSCF uses the closed-shell derivative gₐᵢ = 4Fₐᵢ from the current physical Fock operator in the MO basis, before DIIS extrapolation.
- `TolX` limits the largest principal angle in radians between the current and proposed occupied subspaces. This measure of the AO-DIIS step ignores sign changes and rotations within either subspace.

With no virtual orbitals both orbital diagnostics are zero. Roundoff can prevent convergence at Extreme thresholds. Integral screening, the DLPNO grid and correlation iterations retain their own controls. C++ callers that omit `RhfOptions::criteria` retain the original relative energy and normalized commutator test.

## MP2 correlation methods

All four methods use a conventional four-center RHF reference. The `RI-` prefix selects density fitting for correlation. `DLPNO` selects localized occupied orbitals, projected atomic orbital (PAO) domains and pair natural orbitals (PNOs).

| Input header | Integrals | Virtual space |
| --- | --- | --- |
| `! MP2 cc-pVDZ` | Four-center | Full |
| [`! RI-MP2 cc-pVDZ cc-pVDZ/C`](test/h2o-ri-mp2.inp) | Fitted | Full |
| [`! DLPNO-MP2 cc-pVDZ`](test/h2o-dlpno-mp2.inp) | Four-center | Local PNOs |
| [`! RI-DLPNO-MP2 cc-pVDZ cc-pVDZ/C`](test/h2o-ri-dlpno-mp2.inp) | Fitted | Local PNOs |

Keywords are case-insensitive. Headers accept the method and basis names in any order. RI requires an explicit correlation fitting basis for every atom. A coordinate-line `NewAuxCGTO` takes precedence over an element assignment, which takes precedence over the global `/C` name. An element-only orbital basis block can also contain fitting assignments. Conventional methods reject fitting options.

```text
! RI-DLPNO-MP2 cc-pVDZ cc-pVDZ/C
%np 1
%mem 1GB
%basis
    NewAuxCGTO O "def2-SVP/C" end
%end
%DLPNO
    TightPNO
    TCutPNO 1e-8
%end
0 1
%xyz
O  0.000000000000 0.000000000000 0
H  0.756689922073 0.585891936993 0 NewAuxCGTO "aug-cc-pVDZ/C" end
H -0.756689922073 0.585891936993 0
%xyz
```

After `%mem`, the charge and multiplicity can precede or follow the option blocks. All MP2 methods default to frozen core. A `%mp2` block accepts `full` or `frozen-core`. Add `natural-orbitals` for MP2 or RI-MP2 to write `mp2-no.molden`. All successful methods write `hf.molden`.

### Local controls

The `%DLPNO` block takes one setting per line and ends with `%end`. NormalPNO is the CLI default. Each preset resets the thresholds in its row. Later settings override individual values.

| Preset | TCutDO | TCutPNO | TCutMKN (RI only) |
| --- | ---: | ---: | ---: |
| LoosePNO | 2e−2 | 1e−7 | 1e−3 |
| NormalPNO | 1e−2 | 1e−8 | 1e−3 |
| TightPNO | 5e−3 | 1e−9 | 1e−3 |

- `TCutDO` selects PAOs by differential overlap. All PAOs on a selected atom enter the domain. `TCutMKN` selects fitting atoms by modified Mulliken population. The two occupied orbitals contribute the union of their domains.
- `TCutDOij` (1e−5) and `TCutPre` (1e−6 Eh) jointly screen distant off-diagonal pairs. `TCutDOPre` (3e−2) selects the transition-dipole domain. `TCutPNO` cuts the pair density spectrum. Set `TCutDO`, `TCutDOij`, `TCutPre`, `TCutPNO` and, for RI, `TCutMKN` to zero for a full-space comparison.
- `Localize true` uses Foster–Boys (`LocMet FB`). `Localize false` retains canonical occupied orbitals. The defaults are `LocTol 1e-6`, `LocTolRel 1e-8`, `LocMaxIter 128`, `PAONormThresh 1e-10`, `PAOOverlapThresh 1e-8` and `MaxIter 100`. `FineGrid true` changes 60×18×36 points per atom to 80×28×56.
- The corrected energy includes the iterated retained pairs, the distant-pair estimate and the PNO truncation correction. The C++ API also supports two-pass CC pair preparation through `DlpnoMp2Options::prepare_cc`. Local and RI coupled-cluster solvers remain future work.

### Fitting sets and kernel limits

The [bundled auxiliary data](basis/aux/) come from [Basis Set Exchange](https://www.basissetexchange.org/) 0.12, RIFIT data version 1. Each Gaussian94 file includes its source, references and covered atomic numbers. The [auxiliary license](basis/aux/LICENSE) is installed alongside the files. The orbital basis library remains separate. The table gives inclusive atomic numbers and the highest angular momentum anywhere in each set. The required limit depends on the selected atoms.

| Fitting name (append `/C`) | Atomic numbers | Maximum l |
| --- | --- | ---: |
| cc-pVDZ | 1–18, 31–36 | 4 |
| cc-pVTZ, cc-pVQZ, cc-pV5Z | 1–18, 21–36 | 6, 7, 8 |
| aug-cc-pVDZ | 1–2, 4–10, 12–18, 31–36 | 4 |
| aug-cc-pVTZ, aug-cc-pVQZ | 1–2, 4–10, 12–18, 21–36 | 6, 7 |
| aug-cc-pV5Z | 1–10, 13–18, 21–36 | 8 |
| cc-pV6Z, aug-cc-pV6Z | 1–2, 5–10, 13–18 | 7 |
| def2-SVP, def2-SVPD, def2-TZVP, def2-TZVPD | 1–57, 72–86 | 5 |
| def2-TZVPP, def2-TZVPPD, def2-QZVPP, def2-QZVPPD | 1–57, 72–86 | 6 |
| def2-QZVP | 1–20, 31–38, 49–56, 81–86 | 6 |

`TSCF_LIBINT2_RI_MAX_AM` defaults to the orbital profile (3 for f, 4 for g). To raise the zero-order two-center and three-center fitting limit while keeping the orbital and derivative limits, configure a separate build. Values 4, 5 and 6 enable g, h and i auxiliary shells respectively. Higher values require corresponding Libint2 support. Unsupported shells cause an error identifying the atom, fitting set and required configuration.

```sh
CMAKE_BUILD_PARALLEL_LEVEL=2 cmake -S . -B build-ri -DTSCF_LIBINT2_F_SHELLS=ON -DTSCF_LIBINT2_RI_MAX_AM=6
cmake --build build-ri --parallel 1
ctest --test-dir build-ri --parallel 1 --output-on-failure
```

RI uses a relative Coulomb eigenvalue cutoff of 1e−12 and reports each factorization's dimension, rank, discarded directions and condition number. The local solver factors the metric on the selected atoms. Under memory pressure, the solvers reduce batches, recompute factors or use fewer workers. Workspace estimates exclude library buffers and process overhead. On memory-limited WSL hosts, run single-job builds and serial CTest separately. The input `%mem` applies to the calculation process.

### Water validation and timing

The water examples explicitly request `VeryTight` and `ConvCheckMode 0` for reproducible reference energies. The three linked inputs use the same 0.957 Å, 104.5° water geometry. The original aug-cc-pVDZ example uses a different geometry. With a common tightly converged RHF input, the frozen-core and all-electron RI-MP2 correlation energies for cc-pVDZ, aug-cc-pVDZ and def2-SVP agree with the PySCF references within 1e−9 Eh. [Numerical tests](test/ri.cpp) also compare a mixed fitting basis and a direct local metric solve.

Run `python3 test/benchmark_mp2.py build/TSCF` with GNU time installed. The table shows one-thread medians over seven CLI runs after warm-up, using cc-pVDZ, frozen core, NormalPNO for local jobs and cc-pVDZ/C for RI. Timings are milliseconds on a Core i7-14650HX running WSL, GCC 13.3 and Eigen 5.0.1. Fitting includes metric construction and factorization. The transform column includes the three-center contraction for RI. Total time includes RHF and export.

| Method | Correlation (Eh) | Transform | Fit | Grid | PNO | Iteration | Total | Peak RSS (KiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MP2 | −0.201608962609 | 15.00 | — | — | — | — | 139.14 | 17088 |
| RI-MP2 | −0.201593839820 | 1.88 | 0.45 | — | — | — | 128.01 | 17248 |
| DLPNO-MP2 | −0.201607659788 | 16.70 | — | 58.95 | 0.39 | 3.22 | 203.06 | 23012 |
| RI-DLPNO-MP2 | −0.201592514596 | 1.86 | 0.45 | 59.49 | 0.38 | 3.20 | 193.57 | 17952 |

On the common RHF reference, RI shifts the full-space correlation energy by +15.123 µEh. Local truncation shifts the four-center and fitted energies by +1.303 and +1.325 µEh respectively. Grid evaluation dominates the local correlation time on this small molecule.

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
