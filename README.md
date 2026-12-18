# TSCF

TSCF is a Linux command-line program for **closed-shell molecular single-point energies**.
It uses Gaussian basis sets and a restricted Hartree–Fock (RHF) reference for MP2,
CCSD and CCSD(T). It also supports density fitting, local MP2, local CCSD with
optional triples, effective core potentials (ECPs) and Molden orbital export.

[Quick start](#quick-start) · [Methods](#methods) · [Input format](#input-format) ·
[Basis sets](#basis-sets-and-density-fitting) · [Convergence](#convergence) ·
[Memory](#memory-and-scratch-files) · [Installation](#installation) ·
[Validation](#validation-and-benchmarks) · [Citation](#citation) · [License](#license)

## Quick start

On Linux, install a C++17 compiler with OpenMP support and CMake 3.18 or newer.
CMake can build missing [dependencies](#installation) during
configuration. For this automatic build, use CMake 3.19 or newer and install
a C compiler, Boost headers, GMP with C++ support and Python. The first
Libint2 build can take considerable time and disk space. On machines with
limited memory, set `CMAKE_BUILD_PARALLEL_LEVEL` **before configuring** to
[limit Libint2 generation and compilation](#installation).

Run the standard build and the [water example](test/h2o.inp) from the repository root.

```sh
cmake -S . -B build
cmake --build build --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-$(nproc)}"
./build/TSCF test/h2o.inp
```

This job runs frozen-core MP2/aug-cc-pVDZ on one CPU thread. Look for the following
lines in the output. Energies are in hartree (Eh) and the last digits may vary.

```text
** Hartree-Fock energy = -76.003354058439
** MP2 correction energy = -0.232465398696
** Total energy = -76.235819457136
```

Each successful job writes `hf.molden` in the **current working directory**.
Use a separate working directory for each job to avoid overwriting orbitals.
Run `./build/TSCF --help` for a summary of the input syntax.

## Methods

Use `HF` or `RHF` for a restricted Hartree–Fock calculation. For a correlated
calculation, choose one keyword from the table. Each method starts by converging
the RHF reference and freezes core orbitals by default.

| Calculation | Four-center correlation | Density-fitted correlation |
| --- | --- | --- |
| Second-order Møller–Plesset perturbation theory | [`MP2`](test/h2o.inp) | [`RI-MP2`](test/h2o-ri-mp2.inp) |
| Local MP2 | [`DLPNO-MP2`](test/h2o-dlpno-mp2.inp) | [`RI-DLPNO-MP2`](test/h2o-ri-dlpno-mp2.inp) |
| Coupled cluster with singles and doubles | `CCSD` | — |
| Local CCSD | [`DLPNO-CCSD`](test/h2o-dlpno-ccsd.inp) | [`RI-DLPNO-CCSD`](test/h2o-ri-dlpno-ccsd.inp) |
| CCSD with perturbative triples | `CCSD(T)` | — |
| Local CCSD with semicanonical triples | [`DLPNO-CCSD(T0)`](test/h2o-dlpno-ccsd-t0.inp) | [`RI-DLPNO-CCSD(T0)`](test/h2o-ri-dlpno-ccsd-t0.inp) |
| Local CCSD with iterative triples | [`DLPNO-CCSD(T)`](test/h2o-dlpno-ccsd-t.inp) | [`RI-DLPNO-CCSD(T)`](test/h2o-ri-dlpno-ccsd-t.inp) |

**RI** (resolution of the identity) can be selected independently for the
[self-consistent field (SCF) step](#scf-integrals) and for correlation.
**DLPNO** (domain-based local pair natural orbital)
methods restrict the virtual space for each occupied pair or triple.
Open-shell references, DFT, geometry optimization and vibrational frequencies
are outside the current CLI's scope.

## Input format

Pass one `.inp` file to `TSCF`. This is the complete [quick-start input](test/h2o.inp).

```text
! MP2 aug-cc-pVDZ
%np 1
%mem 4GB
%SCF
    Convergence VeryTight
    ConvCheckMode 0
%end
0 1
%xyz
O   0.00000  -0.07579  0.00000
H   0.86681   0.60144  0.00000
H  -0.86681   0.60144  0.00000
%xyz
```

1. Start with `!`, the method and the orbital basis. Keywords and basis names
   are case-insensitive and can appear in any order on this line.
2. Put `%np` and `%mem` on the next two lines, in that order. Use a thread
   count from 1 to 65536 and a positive integer memory limit such as `512MB` or `4GB`.
3. Give the molecular charge and spin multiplicity as two integers. `0 1`
   specifies a neutral singlet. RHF requires a singlet with a positive, even
   number of explicitly treated electrons.
4. Place optional blocks between `%mem` and the geometry, before or after
   the charge and multiplicity. Close each block with `%end`.
5. Enclose the Cartesian coordinates in two standalone `%xyz` lines.
   Give one element symbol and three coordinates in **ångströms** per atom.
   The closing `%xyz` ends the input.

Add `debug` anywhere on the `!` line to print each atom’s auxiliary basis,
each RI metric factorization, incremental Fock updates, SCF cache block sizes
and detailed grid and workspace statistics. For example, use
`! RI-MP2 RI-JK cc-pVDZ cc-pVDZ/JK cc-pVDZ/C debug`. The default report
keeps convergence tables, stage timings, memory estimates and warnings.

### Core correlation and orbital export

Use `full` to correlate all explicitly treated electrons. Electrons replaced by
an ECP remain excluded. The default `frozen-core` counts follow
[ORCA 6.1, Table 2.69](https://www.faccts.de/docs/orca/6.1/manual/contents/essentialelements/frozencore.html)
through Cn, independent of the orbital basis family. TSCF keeps 55 frozen
pairs for Nh–Og. Sc–Zn, Y–Cd and Lu–Hg contribute 5, 14 and 23 frozen
spatial orbitals per atom. Each atom's count is reduced by its own ECP
electron pairs, with a minimum of zero.

Before frozen-core correlation, TSCF checks for occupied orbitals crossing
the core boundary. It projects each occupied MO onto the lowest states of
each atom’s one-electron Hamiltonian block in the AO overlap metric and
sums the squared projections. TSCF exchanges a nominally frozen MO scoring
below 0.2 with an active occupied MO scoring above 0.8, pairing the clearest
cases first. These thresholds are TSCF choices. Ambiguous orbitals retain
their assignments. The CLI reports each swap using one-based RHF indices.
The original RHF orbitals, virtual space and `full` calculations are unchanged.

For MP2 or RI-MP2, this block also requests natural orbitals in `mp2-no.molden`.
Local MP2 accepts the core setting only.

```text
%mp2
    full
    natural-orbitals
%end
```

For all CC methods, including local triples, use the following block.

```text
%ccsd
    full
%end
```

## Basis sets and density fitting

Use one [orbital basis](basis/) on the `!` line or assign bases by element
in `%basis`. TSCF automatically applies ECPs supplied with the selected bases.

<details>
<summary>Bundled def2 orbital bases and ECPs</summary>

| Orbital basis | Atomic numbers | Maximum ℓ |
| --- | --- | ---: |
| def2-SV(P) | 1–86 | 3 |
| def2-SVP, def2-TZVP, def2-TZVPP, def2-QZVP | 1–86 | 4 |
| def2-QZVPP | 1–86 | 5 |
| def2-SVPD, def2-TZVPD | 1–57, 72–86 | 3 |
| def2-TZVPPD, def2-QZVPD, def2-QZVPPD | 1–57, 72–86 | 4 |
| def2-mTZVP, def2-mTZVPP | 1–86, 90–103 | 4 |

Use the exact punctuation, as in `! HF def2-SV(P)`. Names are case-insensitive.
The table gives the maximum over all elements. Only shells on selected atoms
count toward the Libint2 orbital limit. For example, def2-QZVPP needs f shells
on hydrogen and g shells on oxygen. The RI limit applies separately.

For Rb–Rn, each covered element uses the bundled def2-ECP unless overridden.
For Th–Lr, def2-mTZVP and def2-mTZVPP require an explicit `%ecp` entry for each
such element in the molecule. Selecting either basis alone does not enable
the B97-3c or r²SCAN-3c composite method.

</details>

<details>
<summary>Per-element basis sets and ECPs · hydrogen iodide example</summary>

Omit the orbital basis from the header and assign each element in the geometry
exactly once. Elements may share a line, as in `C, H, O, N 6-31G*`. A group
may include elements absent from the molecule.

The following job uses an all-electron basis for hydrogen and an iodine ECP
that replaces 28 core electrons.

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

To override a potential, add an `%ecp` block with entries such as
`I="potentials/iodine.g94"`. Relative paths start in the input file's directory.

When shells of the same angular momentum mix spherical and Cartesian functions,
TSCF expands the spherical functions into Cartesian functions for Molden export.
The calculation uses each basis set's original convention.

</details>

### SCF integrals

By default, RHF uses four-center Coulomb (J) and exchange (K) integrals.
Add `RI-J` to fit J or `RI-JK` to fit both J and K with **any** method.
The `RI-` prefix on the method controls correlation alone.

| Input header | SCF J | SCF K | Correlation |
| --- | --- | --- | --- |
| `! HF def2-SVP` | Four-center | Four-center | — |
| [`! HF RI-J def2-SVP def2/J`](test/h2o-ri-j.inp) | Fitted | Four-center | — |
| [`! HF RI-JK cc-pVDZ cc-pVDZ/JK`](test/h2o-ri-jk.inp) | Fitted | Fitted | — |
| `! MP2 RI-JK cc-pVDZ cc-pVDZ/JK` | Fitted | Fitted | Four-center |
| [`! RI-MP2 RI-JK cc-pVDZ cc-pVDZ/JK cc-pVDZ/C`](test/h2o-ri-jk-mp2.inp) | Fitted | Fitted | Fitted |
| `! CCSD(T) RI-JK def2-SVP def2/JK` | Fitted | Fitted | Four-center |

Each fit requires a matching [auxiliary basis](basis/aux/) on every atom.
Use `/J` for RI-J, `/JK` for RI-JK and `/C` for fitted correlation.
For water, the quick-start build supports `cc-pVDZ/JK` and `cc-pVDZ/C`.
Oxygen with `def2/J` or `def2/JK` requires an [auxiliary limit](#fitting-sets-and-kernel-limits)
of at least 4.

<details>
<summary>Override auxiliary bases by element or atom</summary>

Use `NewAuxJGTO`, `NewAuxJKGTO` or `NewAuxCGTO` for the corresponding fit.
In `%basis`, write one `KEYWORD ELEMENT NAME` assignment per line without
a trailing `end`. Close the block with `%end`. On a coordinate line, use
`KEYWORD NAME end` for each atom-specific assignment.

An assignment on a coordinate line overrides the element setting in `%basis`,
which overrides the global name. TSCF rejects duplicate assignments at the
same level, mismatched suffixes and settings for inactive fits.

Here `%basis` assigns an augmented JK basis to hydrogen. The first hydrogen
overrides that setting and uses the unaugmented JK basis with an augmented
correlation basis.

```text
! RI-MP2 RI-JK cc-pVDZ cc-pVDZ/JK cc-pVDZ/C
%np 2
%mem 1GB
%basis
    NewAuxJKGTO H "aug-cc-pVDZ/JK"
%end
0 1
%xyz
O 0 0 0
H 0.756689922073 0.585891936993 0 NewAuxJKGTO cc-pVDZ/JK end NewAuxCGTO aug-cc-pVDZ/C end
H -0.756689922073 0.585891936993 0
%xyz
```

</details>

### Fitting sets and kernel limits

`TSCF_LIBINT2_RI_MAX_AM` defaults to the orbital profile (3 for f, 4 for g).
Only the selected atoms determine the required angular momentum. If a shell
exceeds the build limit, TSCF reports the atom, fitting set and required value.

<details>
<summary>Bundled auxiliary bases, element coverage and a build for higher angular momenta</summary>

The tables list inclusive atomic numbers and the largest angular momentum ℓ
anywhere in each fitting set.

**SCF fitting**

| Name | Atomic numbers | Maximum ℓ |
| --- | --- | ---: |
| def2/J, def2/JK | 1–86 | 6 |
| def2-SV(P)/JK | 1–86 | 6 |
| def2-mTZVPP/J | 1–18, 26 | 4 |
| cc-pVDZ/JK, aug-cc-pVDZ/JK | 1, 5–10, 13–18, 31–36 | 3 |
| cc-pVTZ/JK, aug-cc-pVTZ/JK | Same as cc-pVDZ/JK | 4 |
| cc-pVQZ/JK, aug-cc-pVQZ/JK | Same as cc-pVDZ/JK | 5 |
| cc-pV5Z/JK, aug-cc-pV5Z/JK | Same as cc-pVDZ/JK | 6 |

**Correlation fitting**

| Fitting name (append `/C`) | Atomic numbers | Maximum ℓ |
| --- | --- | ---: |
| cc-pVDZ | 1–18, 31–36 | 4 |
| cc-pVTZ, cc-pVQZ, cc-pV5Z | 1–18, 21–36 | 6, 7, 8 |
| aug-cc-pVDZ | 1–2, 4–10, 12–18, 31–36 | 4 |
| aug-cc-pVTZ, aug-cc-pVQZ | 1–2, 4–10, 12–18, 21–36 | 6, 7 |
| aug-cc-pV5Z | 1–10, 13–18, 21–36 | 8 |
| cc-pV6Z, aug-cc-pV6Z | 1–2, 5–10, 13–18 | 7 |
| def2-SV(P), def2-SVP, def2-SVPD, def2-TZVP, def2-TZVPD | 1–57, 72–86 | 5 |
| def2-TZVPP, def2-TZVPPD, def2-QZVPP, def2-QZVPPD | 1–57, 72–86 | 6 |
| def2-QZVP | 1–20, 31–38, 49–56, 81–86 | 6 |

To increase the limit for zero-order two- and three-center integrals while
keeping the f-shell orbital and first-derivative profile, configure a separate
build. Limits 4, 5 and 6 enable g, h and i auxiliary shells. Higher values
require corresponding Libint2 support.

```sh
cmake -S . -B build-ri \
    -DTSCF_LIBINT2_F_SHELLS=ON -DTSCF_LIBINT2_RI_MAX_AM=6
cmake --build build-ri --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-$(nproc)}"
ctest --test-dir build-ri --output-on-failure
```

</details>

## Convergence

### Molecular AO orthogonalization

All RHF references, including those for correlation calculations, use these
defaults. Method names and option keys are case insensitive.

```text
%SCF
    Orthogonalization Auto
    SThreshold 1e-7
    DiffSThresh 1e-6
    MaxCondition 1e10
    CholeskyThreshold 1e-8
    OrthogonalityTol 1e-10
%end
```

TSCF scales the overlap to unit diagonal. For dimension N and largest
eigenvalue λmax, the effective cutoff is
τ = max(SThreshold, λmax / MaxCondition, ε N λmax), where ε is double
precision machine epsilon. All thresholds must be finite. Only `SThreshold`
can be zero, and `MaxCondition` must exceed one.

- `Symmetric` keeps all functions using the Löwdin inverse square root. It
  requires every eigenvalue to reach τ.
- `Canonical` keeps eigenvectors with eigenvalues ≥ τ. Use it to control
  the retained space directly through the spectral cutoff.
- `PartialCholesky` selects AO functions by pivoting until the largest
  remaining diagonal is at most `CholeskyThreshold`, then applies the
  canonical cutoff to that submatrix.
- `Auto` uses Symmetric for a safe full spectrum and Canonical for small
  eigenvalues below τ, including exact zeros and negative values within
  ε N λmax of zero. It retries once with PartialCholesky only if the full
  eigensolve or orthogonality check fails. Explicit methods never switch.
  Clearly indefinite overlaps and insufficient occupied ranks are errors.

When the smallest normalized overlap eigenvalue **before truncation** is
below `DiffSThresh` (default 1e-6), or the full eigensolve fails, RHF limits
the density-weighted direct Fock screening tolerance to 1e-12. Stricter
adaptive tolerances still apply. This affects direct J and K, or only K for
RI-J. RI-JK, atomic SAD, auxiliary fitting and correlation integrals retain
their own settings. Use a finite positive threshold. Set `DiffSThresh -1`
to disable the extra cap.

For reaction energies, use the same thresholds for every species and repeat
with a smaller `SThreshold`. Compare retained ranks and energy differences,
especially if Auto warns of a fallback. Pivot selection can change the
retained space even at equal rank. In debug output, the cutoff and retained
and rejected eigenvalue boundaries for PartialCholesky describe the pivot
submatrix.
See the [overlap validation results](test/overlap-validation.md) for a water
dimer comparison and a reduced-rank H₂ separation test.

TSCF checks max|XᵀSX − I| in the original AO metric against
`OrthogonalityTol`. If necessary it recomputes the residual with compensated
products, applies one symmetric correction and verifies the result. Use
`debug` to inspect the spectrum, retained rank, cutoff, condition numbers,
residual and correction status.

Removing directions can reduce the virtual space and change correlation
energies. The retained space must accommodate all occupied orbitals.
Atomic SAD, PAO and RI cutoffs are independent. To reproduce the previous
relative cutoff for normalized AOs, use the following settings.

```text
%SCF
    Orthogonalization Canonical
    SThreshold 0
    MaxCondition 1e10
    OrthogonalityTol 1e-10
%end
```

### SCF convergence

The CLI uses `NormalSCF` for HF and RHF, `VeryTightSCF` for post-HF methods
and a limit of 125 iterations. All six convergence tests must pass in the
same iteration. To change the preset, use a header such as
`! MP2 cc-pVDZ TightSCF` or add a `%SCF` block.

<details>
<summary>SCF presets, thresholds and diagnostic definitions</summary>

The block overrides the header. Settings apply in input order. A preset resets
all six thresholds and preserves `MaxIter`. This example tightens the two
orbital thresholds after selecting `Tight`.

```text
%SCF
    Convergence Tight
    MaxIter 200
    TolG 1e-6
    TolX 1e-6
%end
```

Use positive finite thresholds and a positive integer limit. Either `end` or
`%end` closes this block. The only supported mode is `ConvCheckMode 0`, which
is optional. The numerical limits follow [ORCA 7.0, Table 2.33](https://www.faccts.de/docs/orca/7.0/manual/contents/essentials/scf.html).
TSCF requires all six checks for every preset. `MediumSCF` aliases `NormalSCF`.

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

The report shows the effective thresholds and per-iteration diagnostics.
Testing starts with the second Fock build because the initial superposition
of atomic densities (SAD) has no molecular orbital frame.

- `TolE` limits the absolute change in total energy (Eh).
- `TolRMSP` and `TolMaxP` limit the RMS and maximum absolute changes in the spin-summed atomic orbital (AO) density P.
- `TolErr` limits the largest absolute entry of the DIIS residual FPS − SPF at full rank. After pruning, DIIS and the convergence test use Xᵀ(FPS − SPF)X in the retained orthonormal basis. After the initial SAD step, TSCF constructs this residual from the occupied orbitals and reuses XᵀFCocc for the orbital gradient.
- `TolG` limits the largest absolute orbital gradient component (Eh). TSCF uses gₐᵢ = 4Fₐᵢ in the molecular orbital basis before DIIS extrapolation.
- `TolX` limits the largest principal angle (radians) between the current and proposed occupied subspaces. It ignores sign changes and rotations within either subspace.

Both orbital diagnostics vanish when there are no virtual orbitals. Roundoff
can prevent convergence with `ExtremeSCF`. Integral screening, the DLPNO grid
and correlation iterations have independent controls. C++ callers that omit
`RhfOptions::criteria` use a relative energy and normalized commutator test.

</details>

### Local correlation

The CLI defaults to `NormalPNO` for all local methods. To test the sensitivity
of an energy to domain and pair truncation, rerun the same input with
`TightPNO`. Keep the geometry, basis sets, frozen core and SCF settings fixed.

```text
%DLPNO
    TightPNO
    Storage Auto
%end
```

`Storage` is case-insensitive and applies to local MP2, CCSD, CCSD(T0) and
CCSD(T), including RI variants. It leaves the SCF RI-J and RI-JK policy unchanged.

| Setting | Local correlation storage |
| --- | --- |
| `Auto` (default) | Reserve the requested team, spill eligible data to scratch and shrink batches, tiles or caches as needed. |
| `Memory` | Keep all data in memory. Fail the stage if its smallest workspace exceeds the remaining budget. |
| `Disk` | Back packed RI rows, local CC factors and coupled triples state with scratch files. Four-center standalone local MP2 needs no scratch. |

The C++ setting is `DlpnoMp2Options::storage` (also accessible through
`ccsd.mp2.storage` for triples). Use `DlpnoStorageMode::automatic`,
`memory` or `disk`. Standalone MP2 uses its own `scratch_directory` and
`volume_bytes`. CC jobs use the enclosing CC settings throughout.
The legacy CC `force_disk` flag selects `disk` and conflicts with `memory`.

<details>
<summary>DLPNO presets, localization and pair selection</summary>

Use one setting per line. The last preset sets the base values. For local
CCSD, (T0) and (T), explicit thresholds take precedence in either order.
For standalone MP2, place individual overrides after the preset.

| Preset | TCutDO | TCutPNO (MP2) | TCutPNO (CCSD) | TCutPairs (CCSD, Eh) | TCutMKN (RI only) |
| --- | ---: | ---: | ---: | ---: | ---: |
| LoosePNO | 2e-2 | 1e-7 | 1e-6 | 1e-3 | 1e-3 |
| NormalPNO | 1e-2 | 1e-8 | 3.33e-7 | 1e-4 | 1e-3 |
| TightPNO | 5e-3 | 1e-9 | 1e-7 | 1e-5 | 1e-3 |
| VeryTightPNO | 5e-3 | 1e-10 | 1e-8 | 1e-6 | 1e-4 |

- `Localize true` selects Foster–Boys localization (`LocMet FB`). `Localize false` retains canonical occupied orbitals. Defaults are `LocTol 1e-6`, `LocTolRel 1e-8` and `LocMaxIter 128`. The final Jacobi sweep must satisfy both the maximum-angle and relative centered-objective tests.
- `LocOptimizer Auto` starts with up to 12 Jacobi sweeps and switches to matrix-free trust-region steps for slow cases. `LocOptimizer Jacobi` keeps cyclic sweeps with periodic extrapolation. `LocOptimizer TrustRegion` starts with the second-order solver. All modes count outer steps, including verification sweeps, against `LocMaxIter`.
- `TCutDO` selects projected atomic orbitals (PAOs) by differential overlap. All PAOs on a selected atom enter the domain. Defaults are `PAONormThresh 1e-10` and `PAOOverlapThresh 1e-8`. `FineGrid false` uses 60 radial shells with up to 302 angular points (12,084 points per atom). `FineGrid true` uses 80 shells with up to 590 angular points (32,236 points per atom).
- `TCutMKN` selects fitting atoms by modified Mulliken population. The pair uses the union of the two occupied orbital domains.
- Before projecting the Fock matrix, TSCF checks the largest absolute entry of QᵀQ − I for each retained PAO domain. If it exceeds 1e-12, TSCF applies one symmetric reorthogonalization and checks again. If the retained metric is numerically singular or the check still fails, the CLI stops and reports the first zero-based PAO index, domain size, retained rank, residual and tolerance on standard error.
- `TCutDOij` (1e-5) and `TCutPre` (1e-6 Eh for NormalPNO) jointly screen distant off-diagonal pairs. `TCutDOPre` (3e-2) selects the transition-dipole domain. `TCutPNO` sets the pair density occupation cutoff.
- `MaxIter` (100) limits local MP2 iterations. The corrected MP2 energy includes the iterated retained pairs, the distant-pair estimate and the PNO truncation correction.

For a full-domain comparison, set `TCutDO`, `TCutDOij`, `TCutPre` and `TCutPNO`
to zero. Also zero `TCutMKN` for fitted correlation and both `TCutPairs` and
`TCutPairsMP2` for local CCSD. Numerical rank checks still apply.

</details>

<details>
<summary>DLPNO-CCSD pair classes, stopping criteria and C++ interfaces</summary>

This example overrides the occupation cutoff and shows the default iteration
limits and CC tolerances.

```text
%DLPNO
    TightPNO
    TCutPNO 1e-8
    MaxIter 100
    CCMaxIter 100
    CCEnergyTol 1e-9
    CCR1Tol 1e-7
    CCR2Tol 1e-7
%end
```

`TCutPairsMP2` (1e-5 Eh for NormalPNO) eliminates off-diagonal pairs with small coarse-domain
energies. `TCutPairs` classifies the retained pairs by the magnitude of their
fine-domain energies, counting both orientations. Diagonal pairs remain strong.

CCSD uses the diagonal pair ii for the singles of occupied orbital i.
For B = 2T − Tᵀ the CC pair density is (BTᵀ + BᵀT)/(1 + δᵢⱼ).
Following the [Psi4 CC construction](https://github.com/psi4/psi4/blob/v1.11/psi4/src/psi4/dlpno/ccsd.cc#L1028-L1042),
both the initial MP2 spaces and the rebuilt CC spaces use 0.03 times
the stage occupation cutoff for diagonal pairs. The initial cutoff is
min(TCutPNO, 1e−10), and the rebuilt cutoff is TCutPNO. Standalone MP2
counts both orientations for all pairs and uses a uniform cutoff.

Weak doubles stay at their projected MP2 values and contribute to singles,
strong doubles and the energy. The final correlation energy includes strong
and weak pair energies, eliminated-pair and dipole estimates, and one PNO
correction computed when rebuilding the CC space.

`CCMaxIter` limits CCSD iterations. The absolute energy change (Eh) and both
unpreconditioned residual norms must pass together. The doubles norm counts
both orientations. Failure to converge in either MP2 or CCSD stops the job.

In the [C++ interface](include/tscf/dlpno.hpp), `DlpnoMp2Options::prepare_cc`
enables two-pass pair preparation. `run_dlpno_ccsd` defaults to full domains
and all strong pairs. Shared options live in `DlpnoCcsdOptions::mp2`. The result
retains projected MP2 doubles and final CC amplitudes. Only a converged job
has a final `corrected_energy`.

</details>

<details>
<summary>Local triples, screening and iteration controls</summary>

`(T0)` uses diagonal occupied Fock elements. `(T)` starts from the same
semicanonical approximation in a separate iteration space and restores the
off-diagonal couplings. Both methods require converged local CCSD. Use
`%ccsd` with `full` for all-electron correlation. RI methods require a
correlation fitting basis such as `cc-pVDZ/C`.

Local CC presets use the coarse pair cutoffs measured with ORCA 6.1.1
for DLPNO-CCSD, DLPNO-CCSD(T) and DLPNO-CCSD(T1). VeryTightPNO is a TSCF
extension. Setting a custom `TCutPairs` retains the previous rules
`TCutPre = min(1e-6, 0.01 × TCutPairs)` and
`TCutPairsMP2 = min(1e-6, 0.1 × TCutPairs)` in Eh. An explicit screen
value, including zero, overrides that screen alone.

| Preset | TCutPre (Eh) | TCutPairsMP2 (Eh) |
| --- | ---: | ---: |
| LoosePNO | 1e-6 | 1e-4 |
| NormalPNO | 1e-6 | 1e-5 |
| TightPNO | 1e-7 | 1e-6 |
| VeryTightPNO | 1e-8 | 1e-7 |

Each candidate requires all three pairs. By default only one of those
pairs may be weak. Changing the preset can therefore change which triples
enter (T0) and (T), as well as the CC amplitudes used to construct triple
natural orbitals (TNOs). All four levels share the
[Psi4 triples cutoffs](https://github.com/psi4/psi4/blob/v1.11/psi4/src/read_options.cc#L2721-L2748).
The refined (T0) cutoff is 1e-9. The iterative strong and weak cutoffs are
1e-8 and 1e-7. The CLI prints both after applying any `%DLPNO` overrides.

| Setting | Default | Effect |
| --- | ---: | --- |
| `TCutTNOPre`, `TCutTNO` | 1e-7, 1e-9 | Preliminary and refined TNO occupation cutoffs |
| `MinTNOs` | 9 | Minimum positive rank, capped by the PAO rank |
| `TriplesMaxWeakPairs` | 1 | Maximum weak edges among ij, ik, jk (0–3), counting repetitions |
| `TCutDOTriplesPre`, `TCutDOTriples` | 2e-2, 1e-2 | PAO differential overlap cutoffs |
| `TCutMKNTriplesPre`, `TCutMKNTriples` | 1e-1, 1e-2 | RI-only fitting population cutoffs |
| `AutoTriplesPre` | true | With nonzero `TCutTriplesWeak`, sample the preliminary pass to decide whether to finish screening. |
| `TCutTriplesWeak` | 1e-8 Eh | Keep only the preliminary contribution below this magnitude. Zero skips the preliminary pass. |
| `TCutTNOStrongScale`, `TCutTNOWeakScale` | 10, 100 | Positive multipliers on `TCutTNO` for iterative strong and weak spaces |
| `FCutT` | 1e-3 Eh | Minimum absolute off-diagonal occupied Fock coupling |
| `TCutIter` | 1e-5 | Pause individual updates below this residual RMS and recheck before convergence |
| `TriplesMaxIter` | 100 | Maximum residual evaluations |
| `TriplesEnergyTol`, `TriplesResidualTol` | 1e-9 Eh, 1e-7 | Absolute energy change and maximum triple residual RMS |

For N > 16 eligible triples, `AutoTriplesPre true` samples
k = min(32, floor(N / 4)) positions in lexicographic order.
The zero-based sample indices are floor(i × N / k) for i from 0 to k − 1. If fewer than 25% of the
sample fall below `TCutTriplesWeak`, all N triples enter the refined pass.
Otherwise screening continues on the unsampled triples and retains the
sample results. This deterministic heuristic can change the energy relative
to fixed screening. Set `AutoTriplesPre false` to reproduce fixed screening. A zero energy threshold skips even the sample.

Only `(T)` accepts the last five rows. Strong triples are the leading
contributors through the first cumulative absolute contribution exceeding
90% of the total. The iterative correction replaces the matching iteration-space
(T0) contribution, preserving the screened and refined (T0) estimates.
Iteration exhaustion stops the job without a final energy.

For a full-domain calculation, use the full pair settings above and zero
`TCutTNO`, `TCutDOTriples` and `TCutTriplesWeak`. Also zero `TCutMKNTriples`
for RI and `FCutT` and `TCutIter` for (T). Use `Localize false` to compare (T0)
against conventional triples in canonical occupied orbitals.

The C++ entry point `run_dlpno_ccsd_t` defaults to unscreened iterative
triples. Set `DlpnoCcsdTOptions::mode` to `DlpnoTriplesMode::t0` for (T0).
The embedded `ccsd` options control the core, integral provider, memory and
scratch directory. To enable the CLI screening defaults, configure the mode
and integral provider first, then call `apply_pno_preset(options, PnoPreset::normal)`.
For a custom pair cutoff, `options.ccsd.mp2.set_cc_pair_cutoff(value)`
also updates both dependent screens. Apply individual overrides last.
The result retains the CCSD solution and diagnostics.
`triples_energy` and `corrected_energy` are present only on convergence.

</details>

#### Differential overlap grids

The default grid uses Treutler–Ahlrichs radial scaling, Lebedev–Laikov
directions, Robust pruning and Becke partitioning with the Treutler radius
correction. IntegratorXX groups nearby points into blocks of at most 512.
TSCF omits a shell from a block when every AO in it is guaranteed to be smaller than 1e-10
in absolute value. The log reports point and block counts, the fraction
of AO values skipped, wall time, accumulated worker time and estimated bytes.

The [C++ grid interface](include/tscf/grid.hpp) also supports Mura–Knowles
radial grids, Treutler pruning, unpruned grids, equal-radius Becke and
Stratmann partitioning. Set `DlpnoMp2Options::grid` to override the preset.
Each traversal shares spatial batches among atoms of the same element.
Under a tight `%mem` limit, the planner reduces template storage, falls back
to streamed radial and angular products, then shrinks the tile.
The chosen quadrature and AO tolerance stay fixed.

## Memory and scratch files

`%mem` caps the **whole process's virtual address space** under Linux
(`RLIMIT_AS`). The units `MB` and `GB` use powers of 1024. The limit includes
libraries and thread stacks and cannot exceed an inherited system limit.
Memory pressure never lowers the requested thread count. Small tasks,
nested calls and stages with fewer independent tasks can use fewer workers.
If the minimum buffers still exceed the budget after blocking and permitted
scratch transfers, the planner reports the stage, requested thread count,
storage mode, limiting data and required and available bytes. Increase
`%mem` or explicitly lower `%np` to retry.

TSCF prints peak memory and disk estimates in GB. Disk estimates count
simultaneously live scratch data, including cached disk rows. Molden estimates
cover the new output file during atomic replacement. Cumulative read and
write counts describe traffic and may exceed the space used.

For DLPNO-CCSD(T0), DLPNO-CCSD(T) and their RI variants, the default report
groups local orbital preparation, PNO-MP2, CCSD and triples by stage.
Convergence tables show the energies evaluated during iteration. Use the
energy summary for the corrected correlation energy and final total.
Add `debug` to the method line (for example, `! DLPNO-CCSD(T) cc-pVDZ debug`)
for all effective thresholds, individual pair and triples energy terms,
per-task memory and timing estimates, and detailed I/O and worker statistics.

Detailed local reports show each domain, batch and iteration before dispatch
and print its elapsed time on completion. An initial estimate can use the full PAO
rank. Later plans use the retained ranks, selected tile widths and storage
mode. Parallel domains share a batch footprint. Nested times include child
tasks and can overlap. Use the final wall-time summary for disjoint totals.
Initialization, input and remaining reporting costs appear under Other overhead.
Local triples report the number of triples and fitting groups before each
dispatch. In detailed reports, TNO construction and metric times are wall seconds. Integral
transforms and contractions sum elapsed seconds across workers, including
their block I/O. Do not add worker seconds to wall times. The initial
LMO/PAO projection is shared across passes and timed separately. When
fitted SCF or coupled cluster data exceed the available memory, the solver
can use private scratch files under `tmp/` **beside the input file**.
Ensure that location is writable and has enough free space. TSCF removes
the job's scratch directory on normal exit and on handled calculation errors.

<details>
<summary>Integral algorithms and memory requirements by method</summary>

- **RHF** uses the per-spin density D = Cocc Coccᵀ and F = H + 2J − K. Atomic SAD calculations always use four-center integrals. RI uses a relative Coulomb metric eigenvalue cutoff of 1e-12 and reports dimension, rank, discarded directions and condition number in `debug` mode.
- **Metric conditioning** uses [adaptive AO orthogonalization](#molecular-ao-orthogonalization) for RHF. RI factors independently use a maximum absolute residual of 1e-8 for WVWᵀ − I, with compensated products, symmetric correction and verification when needed.
- **RI-J** caches raw three-center integrals and applies the inverse metric between contractions. Incremental builds retain screened four-center exchange.
- **RI-JK** caches whitened factors Bₚ. For the first exchange build, TSCF factors the fractional SAD density by atom as D = W Wᵀ and sums (Bₚ W)(Bₚ W)ᵀ. If an atomic block cannot be factored to roundoff, it evaluates Bₚ D Bₚᵀ directly. Subsequent builds use the occupied orbitals in place of W.
- **SCF storage** packs the lower AO triangle. With N basis functions, each auxiliary function (RI-J) or retained metric direction (RI-JK) costs 8 × N(N + 1)/2 bytes. TSCF can reduce panel sizes or spill the cache. It releases the cache before measuring the correlation budget.
- **Four-center correlation** can reuse a packed AO integral cache when it fits in the remaining workspace and occupies at most 64 MiB. With P = N(N + 1)/2 unique AO pairs, the cache costs 8 × P(P + 1)/2 bytes. Larger jobs generate screened shell quartets on demand.
- **MP2** batches the AO-to-MO transformation. When it reduces the number of four-center integral passes, each worker contracts the bra occupied index immediately and accumulates (iμ|jb). RI-MP2 budgets the metric solve, factor construction and output batches separately. If the full factors do not fit, each batch reuses its diagonal factor and passes the next factor to the following batch. Workspace estimates exclude library buffers and process overhead.
- **Local orbital checks** verify the Boys rotation to 1e-10 and reject negative PNO or TNO occupations beyond a scale-dependent roundoff tolerance. Local MP2 and CCSD discard unstable DIIS history and fall back to the Jacobi trial when extrapolation is nonfinite or exceeds 100 times the current Jacobi step plus a roundoff allowance. Iterative triples check the preconditioned Fock spectrum before starting Chebyshev acceleration.
- **Local MP2 and iterative triples** cache overlaps between coupled orbital spaces within the available workspace, up to 64 MiB per solver. Missing overlaps are computed on demand. Local MP2 can reuse the Boys position integrals during dipole screening.
- **CCSD and CCSD(T)** use four-center correlation integrals. With a fitted reference they use the diagonal canonical Fock matrix in the active space. With a conventional reference they rebuild the four-center Fock matrix. Half-transformed and four-virtual integrals can use disk volumes of up to 4 GiB with a target I/O block size of 32 MiB. Amplitudes, DIIS history and blocks with occupied indices must fit in memory. The triples step uses converged CCSD amplitudes and in-memory integral blocks.
- **RI-DLPNO** keeps the full Coulomb metric (8 × Q² bytes for Q auxiliary functions) in memory. Packed three-center rows cost 8 × Q × N(N + 1)/2 bytes for N AOs. The disk path builds rows directly in atom order, targets 32 MiB transfers and uses a bounded least-recently-used cache. Local MP2 and CCSD share the rows and reuse the metric factor within each fitting domain. Local MP2 can use the released metric solver workspace to retain RI factor tiles. Auto can migrate rows to disk if later stages need more workspace.
- **Local CCSD** stores the upper triangle of each half-transformed four-center factor or a full square for each whitened RI factor. Each iteration scans each pair once. Workers read consecutive rows into private buffers on disk. A single pair’s complete factors and transformation workspace must fit during construction. MP2 pair data, CC amplitudes, DIIS history, overlaps and mixed-domain terms stay in memory.
- **Local triples** share normalized CC pair densities across passes when space permits. Each pass solves distinct PAO domains in parallel and reuses the rotations for all matching triples. Consecutive passes with one identical PAO domain share its solution. When the refined and coupled passes also have one fitting domain, they can share its whitening matrix if the intervening TNO construction leaves enough space. TSCF projects RI rows onto active LMOs and the union of required PAOs at each fitting atom. Each atom with q auxiliary functions and frame width M needs 8 × q × M² bytes plus its index map. This orbital cache must fit in memory. Blocked AO storage can be released atom by atom. Each four-center tile or complete RI triple integral block is contracted immediately across the six permutations. Independent (T0) passes write no triples scratch.
- **Coupled (T)** retains W, V and two generations of T₃. Auto moves W/V to disk first. If both generations must also move, the solver caches frequently used current-generation amplitudes and replaces that cache between synchronous sweeps. No storage setting changes precision or truncation thresholds.

AO transfer counters are cumulative through the named stage. Use the last
reported AO counters when totaling traffic. CC factors, W/V and T₃ have
separate counters. Resident payload excludes temporary transformation and
worker buffers, which enter the workspace estimate. A disk-backed store can
have resident cache hits. I/O times sum individual transfers across workers.

</details>

## Installation

To install the standard build under `$HOME/.local`, use a fresh build directory.
The default profile checks Libint2 through g shells and second derivatives.
For a smaller build, pass `-DTSCF_LIBINT2_F_SHELLS=ON` to check through f
shells and first derivatives. These checks exercise integral kernels only.

When CMake builds Libint2 from source, both integral generation and compilation
run during `cmake -S ... -B ...`. Set the **environment variable**
`CMAKE_BUILD_PARALLEL_LEVEL` to a positive integer on that command to limit
both stages and other dependency builds. For example, use two jobs for
dependencies and one for TSCF on a machine with limited memory.

```sh
CMAKE_BUILD_PARALLEL_LEVEL=2 cmake -S . -B build
cmake --build build --parallel 1
```

TSCF passes the value to Libint2 as `LIBINT2_GENERATOR_JOBS` and to dependency
builds as `--parallel`. If the variable is unset or empty, Libint2 2.14.1
generates sources with up to eight processes and dependency compilation uses
the detected processor count (two jobs if detection fails). Each generator
process needs its own memory. The later `cmake --build` command controls
TSCF compilation only. To use the same limit for both commands, run
`export CMAKE_BUILD_PARALLEL_LEVEL=2` before configuring.

For the standard installation, run the following commands.

```sh
cmake -S . -B build-standard \
    -DCMAKE_INSTALL_PREFIX="$HOME/.local"
cmake --build build-standard --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-$(nproc)}"
ctest --test-dir build-standard --output-on-failure
cmake --install build-standard
"$HOME/.local/bin/TSCF" test/h2o.inp
```

The installation includes the CLI, basis and ECP data, and licenses. To select
a different basis library at runtime, set `TSCF_BASIS_DIR` to the directory
containing the orbital `.g94` files and the `aux/` subdirectory. Otherwise
TSCF checks the configured installation directory first, then the build's
`MP2_BASIS_DIR` (defaulting to the repository's `basis/`).

<details>
<summary>Dependency versions, custom installations and offline builds</summary>

TSCF requires CMake 3.18 or newer, a C++17 compiler and the OpenMP runtime.
Building Libint2 from source raises the CMake minimum to 3.19 and requires a C
compiler, Boost headers and GMP with its C++ interface. Building Libecpint
requires a Python interpreter with its standard library.

| Dependency | Version built on a cache miss | Installation prefix | CMake package directory |
| --- | --- | --- | --- |
| Eigen | 5.0.1 | `Eigen_ROOT` | `Eigen_DIR` |
| Libecpint ≥ 1.1 | 1.1.0 | `ecpint_ROOT` | `ecpint_DIR` |
| IntegratorXX | [2620fbf3](https://github.com/wavefunction91/IntegratorXX/commit/2620fbf3ec6c1556e28f90113e82017c63e6eafb) | `IntegratorXX_ROOT` | `IntegratorXX_DIR` |
| Libint2 with C++ API | 2.14.1 | `Libint2_ROOT` | `Libint2_DIR` |

The IntegratorXX recipe builds the compiled C++17 runtime with upstream
tests disabled. Configuration checks the factory and batching interfaces
against `IntegratorXX::IntegratorXX`.

To build all four dependencies from the pinned archives in `deps/archives/`,
enable `TSCF_USE_BUNDLED_DEPS` during configuration.

```sh
CMAKE_BUILD_PARALLEL_LEVEL=2 cmake -S . -B build -DTSCF_USE_BUNDLED_DEPS=ON
cmake --build build --parallel 1
```

This mode skips explicit and system package searches for the four dependencies.
It reuses matching builds in `deps/install/` and extracted sources in `deps/src/`.
If extraction is needed and the bundled archive is missing or fails its SHA-256
check, configuration stops without downloading a replacement. System prerequisites
and optional BLAS/LAPACK backends still follow their usual discovery rules.
For a Libint2 source build, set `GMPDIR` and `BOOST_ROOT` to the respective
installation prefixes if they are outside the standard search paths. The build
also checks `CPATH`, `CPLUS_INCLUDE_PATH`, `C_INCLUDE_PATH`, `LIBRARY_PATH`
and `LD_LIBRARY_PATH`. Eigen sources are extracted to `deps/src/eigen-<sha256>/`.
The CMake package and target remain `Eigen3` and `Eigen3::Eigen`.

With `TSCF_USE_BUNDLED_DEPS=OFF` (the default), CMake checks explicit paths
(including `CMAKE_PREFIX_PATH`), then
`deps/install/`, then system installations. An explicit `Eigen_DIR` must
contain a usable Eigen package. For example, set these variables before
configuring to try existing installations.

```sh
export Libint2_ROOT="$HOME/opt/libint2"
export ecpint_ROOT="$HOME/opt/libecpint"
```

The [dependency recipes](cmake/Dependencies.cmake) check Libint2 support
for overlap, kinetic, nuclear attraction and two-, three- and four-center
Coulomb integrals. If no suitable installation is available, CMake builds
the dependency during configuration. Compatible builds share installations
in `deps/install/`. The four source archives in [deps/archives/](deps/archives/)
allow a first build offline once the system prerequisites above are installed.
CMake reuses extracted sources in `deps/src/` and verifies each archive against
the recipe's SHA-256 before extraction. A corrupt bundled archive stops
configuration. If an archive is absent, CMake checks the download cache in
`deps/src/` before fetching it from upstream. To clear the build cache, remove
only `deps/src/`, `deps/build/` and `deps/install/`.

</details>

### BLAS and LAPACK backends

Eigen supplies the default linear algebra routines. To use an external
LP64 backend (32-bit BLAS and LAPACK integers), enable exactly one option.

| CMake option | Backend |
| --- | --- |
| `-DTSCF_USE_LAPACK=ON` | OpenMP OpenBLAS and LAPACKE |
| `-DTSCF_USE_MKL=ON` | Intel oneMKL with the Intel oneAPI C++ compiler |
| `-DTSCF_USE_AOCL=ON` | Multithreaded AMD AOCL with the AMD AOCC C++ compiler |

<details>
<summary>Compiler environments, library paths and thread settings</summary>

**OpenBLAS** requires the OpenMP variant. Set `OpenBLAS_DIR` to the directory
containing its `OpenBLASConfig.cmake` if CMake cannot find it.

**oneMKL** requires CMake 3.20 or newer, `icpx`, oneMKL LP64 shared libraries
and Intel OpenMP (`libiomp5`). Use a fresh build directory. Load the oneAPI
environment in each shell used to configure, build, test or run TSCF. The
script sets `MKLROOT` and updates `PATH` and `LD_LIBRARY_PATH`.

```bash
source "$HOME/intel/oneapi/setvars.sh"
cmake -S . -B build-mkl -DTSCF_USE_MKL=ON
cmake --build build-mkl --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-$(nproc)}"
./build-mkl/TSCF test/h2o.inp
```

**AOCL** requires OpenMP `libblis-mt` and `libflame` with LAPACKE, or a unified
OpenMP `libaocl` with both interfaces. Use the same OpenMP runtime as TSCF.
Load AOCC and configure a fresh build with the multithreaded AOCL prefix.

```bash
source /path/to/setenv_AOCC.sh
cmake -S . -B build-aocl \
    -DTSCF_USE_AOCL=ON -DAOCL_ROOT=/path/to/aocl/aocc/MT
cmake --build build-aocl --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-$(nproc)}"
```

CMake also reads `AOCL_ROOT` from the environment. Load the AOCL environment
if the shared libraries are outside the loader's search paths.
`TSCF_AOCL_ARCH=auto` selects `-march=native` for native builds on AMD hosts
and `-march=znver1` otherwise. Use `-DTSCF_AOCL_ARCH=znver4` to target Zen 4.

With an external backend, the launcher sets `OMP_NUM_THREADS` from `%np`
before starting the worker. Backend calls inside an OpenMP team use one
thread per worker. The CLI applies `%mem` after backend initialization.

</details>

## Validation and benchmarks

Run the regression suite from the repository root after building.

```sh
ctest --test-dir build --output-on-failure
```

To reproduce these **total energies**, change only the method in the first
line of [test/h2o.inp](test/h2o.inp). Keep the geometry, aug-cc-pVDZ basis,
`VeryTightSCF` reference and four-center integrals unchanged. The correlated
calculations freeze one occupied orbital.

| Input header | Total energy (Eh) |
| --- | ---: |
| `! RHF aug-cc-pVDZ` | −76.00335406 |
| `! MP2 aug-cc-pVDZ` | −76.23581946 |
| `! CCSD aug-cc-pVDZ` | −76.24289662 |
| `! CCSD(T) aug-cc-pVDZ` | −76.24932110 |

The perturbative triples correction is −0.00642448 Eh. The cc-pVDZ examples
use a **different water geometry**. Compare methods at the same coordinates
before interpreting an energy difference.

<details>
<summary>Numerical tests and independent PySCF references</summary>

- [CLI regressions](test/ccsd_cli.cmake) check RHF, MP2, CCSD and CCSD(T) energies, ECPs, input diagnostics and Molden files.
- [Fitted SCF tests](test/scf_ri.cpp) check H₂ and water reference energies to 1e-9 Eh, subject to the compiled auxiliary limit. They also exercise scratch storage and post-HF calculations.
- [RI-MP2 tests](test/ri.cpp) compare frozen-core and full correlation energies with PySCF to 1e-9 Eh for cc-pVDZ, aug-cc-pVDZ and def2-SVP. They also cover mixed fitting bases and local metric solves.
- [Grid tests](test/grid.cpp) check Gaussian moments, partition normalization, rotation, AO screening, low-memory traversal and DOI convergence. See the [grid benchmark](GRID-BENCHMARK.md) for system-by-system comparisons.
- [Local orbital tests](test/dlpno.cpp) and [DLPNO-CCSD tests](test/dlpno_ccsd.cpp) check the domain construction and full-domain limits.
- [Local triples tests](test/dlpno_triples.cpp) compare four-center and fitted corrections to PySCF within 1e-8 Eh for canonical, Boys and rotated occupied orbitals. They exercise repeated indices, cross-domain projections, screening and scratch I/O.

To regenerate comparison values, run the following scripts in a Python
environment with NumPy and PySCF 2.15.1. The SCF script also uses
`basis_set_exchange==0.12`. The CLI and CTest require none of these Python packages.

```sh
python3 test/reference_scf_ri.py
python3 test/reference_dlpno_ccsd.py
```

The [SCF script](test/reference_scf_ri.py) verifies the def2 orbital and ECP
records, all twelve SCF fitting files and def2-SV(P)/C. It also evaluates
post-HF energies at fixed fitted Fock. The
[local CCSD script](test/reference_dlpno_ccsd.py) keeps the conventional
RHF reference fixed while changing the correlation integrals.

</details>

<details>
<summary>SCF and MP2 timings, correlation energies and peak memory</summary>

The benchmarks require Python 3 and GNU time at `/usr/bin/time`. For the SCF
benchmark use a build with auxiliary limit ≥ 4, such as the standard build.

```sh
python3 test/benchmark_scf_ri.py build-standard/TSCF
python3 test/benchmark_mp2.py build/TSCF
python3 test/benchmark_dlpno_ccsd.py build/TSCF
python3 test/benchmark_dlpno_triples.py build/TSCF
```

The tables show one-thread medians of seven CLI runs after one warm-up per
case on a Core i7-14650HX with GCC 13.3 and Eigen 5.0.1. Both use cc-pVDZ and
`VeryTightSCF`. Peak RSS covers the entire process. These measurements depend
on hardware and build settings.

**SCF** used a 1 GB process limit and Libint2 auxiliary kernels through ℓ = 5.
RI-J used def2/J and RI-JK used cc-pVDZ/JK.

| Molecule | SCF | Cache setup (ms) | Fock builds (ms) | SCF iterations (ms) | Peak RSS (KiB) |
| --- | --- | ---: | ---: | ---: | ---: |
| H₂O | Four-center | — | 97.66 | 98.37 | 17,324 |
| H₂O | RI-J | 3.92 | 93.95 | 94.61 | 19,932 |
| H₂O | RI-JK | 3.38 | 2.07 | 2.62 | 20,276 |
| C₂H₄ | Four-center | — | 964.69 | 967.65 | 23,148 |
| C₂H₄ | RI-J | 12.39 | 928.47 | 931.48 | 22,764 |
| C₂H₄ | RI-JK | 22.57 | 20.07 | 22.49 | 24,080 |

Cache setup includes auxiliary loading, metric decomposition and generation
of the packed rows. Iterations include molecular Fock builds, DIIS and
diagonalization. AO preparation and SAD are timed separately. Direct exchange
accounts for most of the RI-J iteration time on both molecules.

**MP2** used the [cc-pVDZ water geometry](test/h2o-dlpno-mp2.inp), frozen core,
`NormalPNO` for local methods and cc-pVDZ/C for RI. Timings are in milliseconds
under WSL. Fitting includes metric construction and factorization. Transformation
includes the RI three-center contraction. Total time includes RHF and export.

| Method | Correlation (Eh) | Transform | Fit | Grid | PNO | Iteration | Total | Peak RSS (KiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MP2 | −0.201608962609 | 15.00 | — | — | — | — | 139.14 | 17088 |
| RI-MP2 | −0.201593839820 | 1.88 | 0.45 | — | — | — | 128.01 | 17248 |
| DLPNO-MP2 | −0.201607659788 | 16.70 | — | 58.95 | 0.39 | 3.22 | 203.06 | 23012 |
| RI-DLPNO-MP2 | −0.201592514596 | 1.86 | 0.45 | 59.49 | 0.38 | 3.20 | 193.57 | 17952 |

On this common RHF reference, fitting shifts the full-space correlation energy
by +15.123 µEh. Local truncation shifts the four-center and fitted energies by
+1.303 and +1.325 µEh, respectively. Grid evaluation dominates the local
correlation time for this molecule.

See the [DLPNO-CCSD implementation notes and benchmarks](docs/dlpno-ccsd-t.md#4-dlpno-ccsd)
(in Chinese) for one- to four-thread water monomer and dimer results.

</details>

<details>
<summary>Local triples screening errors and resource use</summary>

To compare two builds, save a baseline executable and run the following
command from the repository root. Keep the compiler, backend and CPU
affinity fixed and run without competing jobs.

```sh
python3 test/benchmark_dlpno_triples.py build/TSCF --compare build/storage-base \
    --systems water methane dimer --threads 4 --repeat 3
```

The benchmark alternates the binaries and reports median wall time and
peak RSS. It rejects total energy differences above 1e−10 Eh. Full CLI
logs in `build/storage-comparison` include stage timings, transfer counters
and scratch size sampled every 20 ms. Sampling can miss short-lived files.
Use `--ri 1 --full 0 --systems trimer` for a larger screened RI case.
Use `--storage Disk` to compare forced scratch against the baseline.
Choose a separate `--logs` directory to keep results from different runs.

The [triples benchmark](test/benchmark_dlpno_triples.py) compares NormalPNO
with full domains at fixed integral type and Boys orbitals. Each setting ran
once using GCC 13.3, Eigen 5.0.1, four threads, 4 GB, frozen core, cc-pVDZ,
conventional VeryTightSCF and cc-pVDZ/C for RI. The water dimer uses two
parallel copies of the example geometry separated by 3.0 Å along z.

Signed errors are screened minus full-domain energies in µEh. ΔT0 and ΔT
measure the corrections. ΔE includes both CCSD and iterative triples.
Times and memory describe the screened job. Workspace and scratch bytes
cover the triples passes. RSS covers the entire process.

| System | Integrals | ΔT0 | ΔT | ΔE | Job s | Triples s | Workspace B | RSS KiB | Read/write B |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| water | 4-center | +1.2906 | +1.1703 | +8.7873 | 0.63349 | 0.27044 | 5912872 | 50292 | 0/0 |
| water | RI | -5.4321 | -5.8029 | +3.4767 | 0.44529 | 0.1507 | 8190136 | 50588 | 0/0 |
| methane | 4-center | +5.7612 | +5.4093 | +39.6388 | 1.5621 | 0.66044 | 18679912 | 83604 | 0/0 |
| methane | RI | +0.3520 | -0.1315 | +22.7298 | 0.90779 | 0.46903 | 23121752 | 50176 | 0/0 |
| dimer | 4-center | +84.9660 | +89.6489 | +250.1464 | 8.16949 | 4.52895 | 17792760 | 205428 | 0/0 |
| dimer | RI | +70.6896 | +74.8703 | +245.2684 | 1.63404 | 0.66122 | 17608312 | 50644 | 0/0 |

The four-center dimer job took 27.27 s with full domains and 8.17 s with
screening. Screening added overhead for the isolated water and methane
jobs. These timings are machine-specific. The CLI examples with explicit
TightPNO overrides use different settings from this table.

</details>

## Contributing

For a [bug report](https://github.com/zhaixiaoyi001/TSCF/issues), include a
minimal `.inp` file, the expected and observed results, the TSCF commit and
the build configuration printed by CMake. For numerical changes, include
a regression test and describe the reference calculation and tolerance.

## Citation

When reporting calculations, cite the [TSCF repository](https://github.com/zhaixiaoyi001/TSCF)
and identify the exact revision with `git rev-parse HEAD`. Report the orbital
and auxiliary bases, ECPs, frozen-core choice, SCF thresholds and any local
correlation cutoffs. Cite the original method and basis set publications
relevant to your calculation.

<details>
<summary>Method references and basis set provenance</summary>

- For local correlation, see [Riplinger and Neese (2013)](https://doi.org/10.1063/1.4773581), [Riplinger et al. (2016)](https://doi.org/10.1063/1.4939030) and [Jiang et al. (2024)](https://doi.org/10.1063/5.0219963).
- The def2 orbital bases, def2-ECP, def2-SV(P)-JKFIT and def2-mTZVPP-RIJ come from [Basis Set Exchange](https://www.basissetexchange.org/) 0.12, data version 1. The two modified triple-zeta files combine the orbital and def2-ECP records.
- The remaining [SCF fitting files](basis/aux/) are Gaussian94 conversions of PySCF 2.15.1 data. The universal def2 sets derive from Basis Set Exchange v0.8.12, data version 1 (Turbomole 7.3). See Weigend's [Coulomb](https://pubmed.ncbi.nlm.nih.gov/16633586/) and [exchange](https://pubmed.ncbi.nlm.nih.gov/17568435/) fitting papers.
- The correlation-consistent JK sets follow the MOLPRO 2009 data distributed with PySCF, including extrapolated Ne, Ar and Kr, truncated double-zeta sets and even-tempered augmentation.
- The `/C` sets come from [Basis Set Exchange](https://www.basissetexchange.org/) 0.12, RIFIT data version 1. Each auxiliary file lists its source, references and covered elements.

</details>

## License

TSCF is distributed under the [GNU General Public License, version 3](LICENSE)
(`GPL-3.0-only`), without warranty. Separate terms apply to the
[orbital basis library](basis/LICENSE), [Basis Set Exchange data](basis/aux/LICENSE)
and [PySCF data](basis/aux/PYSCF-LICENSE). See also the [PySCF notice](basis/aux/PYSCF-NOTICE).

See [third-party notices](THIRD_PARTY_NOTICES.md) for the bundled source archives and their licenses.
The [atomic grid data](src/integrals/grid_scales.hpp) use PySCF 2.15.1
Treutler scales in bohr and ratios of Bragg radii tabulated in angstrom.
For Z > 103, TSCF extends the last tabulated Treutler scale of 1.5 bohr.
