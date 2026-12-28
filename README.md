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

After [building TSCF](#installation), run the [water example](test/h2o.inp)
from the repository root.

```sh
./build/TSCF test/h2o.inp
```

The frozen-core MP2/aug-cc-pVDZ job should give these energies in hartree (Eh).
The last digits may vary.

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

Add `debug` to the `!` line for detailed basis assignments, convergence
diagnostics, grid statistics, memory estimates, timings and scratch I/O.

### Core correlation and orbital export

Use `full` to correlate all explicitly treated electrons. Electrons replaced by
an ECP remain excluded. The default `frozen-core` counts follow
[ORCA 6.1, Table 2.69](https://www.faccts.de/docs/orca/6.1/manual/contents/essentialelements/frozencore.html)
through Cn, independent of the orbital basis family. TSCF keeps 55 frozen
pairs for Nh–Og. Sc–Zn, Y–Cd and Lu–Hg contribute 5, 14 and 23 frozen
spatial orbitals per atom. Each atom's count is reduced by its own ECP
electron pairs, with a minimum of zero.

TSCF checks for occupied orbitals crossing the frozen-core boundary using
atomic core projections. It swaps frozen orbitals scoring below 0.2 with
active orbitals scoring above 0.8 and reports their one-based RHF indices.
This affects only the frozen-core correlation calculation.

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

`TSCF_LIBINT2_RI_MAX_AM` defaults to 6 (i shells) for both the f and g
orbital profiles. This limit applies to undifferentiated two- and three-center
RI integrals. Derivative kernels retain the orbital profile's limit.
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

To change the auxiliary limit, set `TSCF_LIBINT2_RI_MAX_AM` to an integer
at least as large as the orbital limit (3 for f, 4 for g). The selected
Libint2 build must support that value. For example, to enable ℓ = 7:

```sh
cmake -S . -B build-ri -DTSCF_LIBINT2_RI_MAX_AM=7
cmake --build build-ri --parallel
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

Removing overlap directions can reduce the virtual space and affect
correlation energies. For reaction energies, use the same thresholds for
all species and check sensitivity to a smaller `SThreshold`. Use `debug` to
inspect retained ranks and the orthogonality residual max|XᵀSX − I|.
See the [overlap validation results](test/overlap-validation.md).

### SCF convergence

The CLI uses `NormalSCF` for HF and RHF, `VeryTightSCF` for post-HF methods
and a limit of 125 iterations. All six convergence tests must pass in the
same iteration. To change the preset, use a header such as
`! MP2 cc-pVDZ TightSCF` or add a `%SCF` block.

`Optimizer Auto` starts with DIIS and switches to trust-region augmented
Hessian (TRAH) steps if convergence stalls. Select `Optimizer DIIS` or
`Optimizer TRAH` to use one optimizer throughout.

```text
%SCF
    Optimizer Auto
    AutoTRAHIter 20
    AutoTRAHNInter 10
    AutoTRAHTol 1.125
    MaxIter 125
%end
```

Starting at `AutoTRAHIter`, Auto estimates the gradient reduction factor
over the last `AutoTRAHNInter` determinants (at least two). Three consecutive
estimates below `AutoTRAHTol` trigger TRAH, with up to three extra DIIS steps
if only the density checks remain. Oscillation, divergence or numerical DIIS
failure can trigger an earlier switch. TRAH stays active once selected.
Rejected steps count toward `MaxIter` and leave the determinant unchanged.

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
- `TolErr` limits the largest absolute entry of the DIIS residual FPS − SPF at full rank. After pruning, DIIS and the convergence test use Xᵀ(FPS − SPF)X in the retained orthonormal basis.
- `TolG` limits the largest absolute orbital gradient component (Eh). TSCF uses gₐᵢ = 4Fₐᵢ in the molecular orbital basis before DIIS extrapolation.
- `TolX` limits the largest principal angle (radians) between the current and proposed occupied subspaces. It ignores sign changes and rotations within either subspace.

Both orbital diagnostics vanish when there are no virtual orbitals. Roundoff
can prevent convergence with `ExtremeSCF`. Integral screening, the DLPNO grid
and correlation iterations have independent controls.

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
| `Auto` (default) | Reserve the requested team and try compact RI factors before spilling to scratch. Keep individual CC pairs in memory when space permits. |
| `Memory` | Keep all data in memory. Fail the stage if its smallest workspace exceeds the remaining budget. |
| `Disk` | Use scratch files for packed RI rows, local CC factors and coupled triples state. Frequently used T3 amplitudes can stay in memory. Four-center standalone local MP2 needs no scratch. |

`CCFactorLayout Auto|Dense|Compact` in `%DLPNO` (case-insensitive) selects only
the strong-pair RI factor layout of local CCSD, CCSD(T0) and CCSD(T); weak pairs
stay compact. It is independent of `Storage`, which controls AO/RI row and
triple-state placement and spilling rather than the strong-pair factor shape.
`Auto` (default) lets the memory plan choose between dense and compact resident
strong-pair factors. Explicit `Dense` and `Compact` pin the layout for
reproducible performance comparisons and require an RI local CC method; the
keyword is rejected for standalone local MP2. Explicit `Dense` or `Compact` does
not by itself force memory residency or disable scratch storage. The effective
requested value is printed as `CCFactorLayout` in the local CC report; the
selected layout under `Auto` appears in the `debug` final storage plan.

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
- `TCutDOij` (1e-5) and `TCutPre` (1e-6 Eh for NormalPNO) jointly screen distant off-diagonal pairs. `TCutDOPre` (3e-2) selects the transition-dipole domain. `TCutPNO` sets the pair density occupation cutoff.
- `MaxIter` (100) limits standalone local MP2 iterations. The corrected MP2 energy includes the iterated retained pairs, the distant-pair estimate and the PNO truncation correction.

For a full-domain comparison, set `TCutDO`, `TCutDOij`, `TCutPre` and `TCutPNO`
to zero. Also zero `TCutMKN` for fitted correlation and both `TCutPairs` and
`TCutPairsMP2` for local CCSD. Numerical rank checks still apply.

</details>

<details>
<summary>DLPNO-CCSD pair classes and stopping criteria</summary>

This example overrides the occupation cutoff and shows the default CCSD
iteration limit and convergence tolerances.

```text
%DLPNO
    TightPNO
    TCutPNO 1e-8
    CCMaxIter 100
    CCEnergyTol 1e-9
    CCR1Tol 1e-7
    CCR2Tol 1e-7
%end
```

All four presets use the same CCSD equations for four-center and RI
calculations, including the CCSD stage of (T0) and (T). They differ in the
domains, pairs and PNOs retained.

- The coarse semicanonical MP2 pass uses 2 × `TCutDO` and, for RI,
  10 × `TCutMKN`. It compares the absolute pair energy, counting both
  orientations, with `TCutPairsMP2` for elimination and `TCutPairs` for
  strong-pair selection. Diagonal pairs remain strong. Setting
  `TCutPairsMP2 0` keeps all pairs that pass the distant-pair screen.
- The fine pass builds spin-summed pair densities from semicanonical MP2
  amplitudes. All doubles use `TCutPNO`. Each occupied orbital has an
  independent singles space with cutoff 0.03 × `TCutPNO`. The CCSD
  preparation skips MP2 iterations, so `MaxIter` has no effect here.
- For Sc through Zn, TSCF selects whole occupied columns by their projected
  3s and 3p semicore character and localizes the two blocks separately.
  `TScalePNOCore` (0.01) multiplies both cutoffs for semicore orbitals and
  pairs involving them. Set it to 1 to disable the separation and scaling.
  With `Localize false`, the occupied columns retain their input form.
- Only strong pairs supply CCSD integral and amplitude updates. Occupied
  sums cover all active orbitals. The linear singles interaction uses
  strong-pair PNOs. The T₁-dependent virtual and occupied-virtual Fock
  terms for singles use diagonal pair PNOs.

The final correlation energy sums the strong-pair CCSD energy, the
untruncated fine-domain MP2 energy of weak pairs, eliminated-pair and
dipole estimates, and the strong-pair PNO truncation correction.
`CCMaxIter` limits CCSD iterations. The absolute energy change (Eh) and
both unpreconditioned residual norms must pass together. The doubles
norm counts both orientations.

The C++ options start with full domains, all PNOs and all pairs strong.
Set the integral type and, for triples, the mode. Then call
`apply_pno_preset(options, PnoPreset::normal)` on the complete
`DlpnoCcsdOptions` or `DlpnoCcsdTOptions` before applying individual
overrides. The [RI-JK comparison cases](test/orca_normal_pno/README.md)
include separate CCSD and semicanonical triples results for NormalPNO.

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

| Preset | TCutPre (Eh) | TCutPairsMP2 (Eh) | TCutDOTriplesPre | TCutDOTriples |
| --- | ---: | ---: | ---: | ---: |
| LoosePNO | 1e-6 | 1e-4 | 8e-2 | 4e-2 |
| NormalPNO | 1e-6 | 1e-5 | 4e-2 | 2e-2 |
| TightPNO | 1e-7 | 1e-6 | 2e-2 | 1e-2 |
| VeryTightPNO | 1e-8 | 1e-7 | 2e-2 | 1e-2 |

The preliminary and refined triples cutoffs are 4 and 2 times the preset
`TCutDO`, respectively. Overriding `TCutDO` changes pair domains only.
Set `TCutDOTriplesPre` and `TCutDOTriples` to change the triples domains.

Each candidate requires all three pairs. By default only one of those
pairs may be weak. Changing the preset can therefore change which triples
enter (T0) and (T), as well as the CC amplitudes used to construct triple
natural orbitals (TNOs). All four levels share the
[Psi4 TNO occupation cutoffs](https://github.com/psi4/psi4/blob/v1.11/psi4/src/read_options.cc#L2721-L2748).
The refined (T0) cutoff is 1e-9. The iterative strong and weak cutoffs are
1e-8 and 1e-7. The CLI prints both after applying any `%DLPNO` overrides.

| Setting | Default | Effect |
| --- | ---: | --- |
| `TCutTNOPre`, `TCutTNO` | 1e-7, 1e-9 | Preliminary and refined TNO occupation cutoffs |
| `MinTNOs` | 9 | Minimum positive rank, capped by the PAO rank |
| `TriplesMaxWeakPairs` | 1 | Maximum weak edges among ij, ik, jk (0–3), counting repetitions |
| `TCutDOTriplesPre`, `TCutDOTriples` | 4e-2, 2e-2 (NormalPNO) | PAO differential overlap cutoffs |
| `TCutMKNTriplesPre`, `TCutMKNTriples` | 1e-1, 1e-2 | RI-only fitting population cutoffs |
| `AutoTriplesPre` | true | With nonzero `TCutTriplesWeak`, sample the preliminary pass to decide whether to finish screening. |
| `TCutTriplesWeak` | 1e-8 Eh | Keep only the preliminary contribution below this magnitude. Zero skips the preliminary pass. |
| `TCutTNOStrongScale`, `TCutTNOWeakScale` | 10, 100 | Positive multipliers on `TCutTNO` for iterative strong and weak spaces |
| `FCutT` | 1e-3 Eh | Minimum absolute off-diagonal occupied Fock coupling |
| `TCutIter` | 1e-5 | Pause individual updates below this residual RMS and recheck before convergence |
| `TriplesMaxIter` | 100 | Maximum residual evaluations |
| `TriplesEnergyTol`, `TriplesResidualTol` | 1e-9 Eh, 1e-7 | Absolute energy change and maximum triple residual RMS |

For more than 16 eligible triples, automatic screening sends all triples
to the refined pass if fewer than 25% of the sample fall below
`TCutTriplesWeak`. This can affect the energy. Set `AutoTriplesPre false`
for fixed screening.

Only `(T)` accepts the last five rows. Strong triples are the leading
contributors through the first cumulative absolute contribution exceeding
90% of the total. The iterative correction replaces the matching iteration-space
(T0) contribution, preserving the screened and refined (T0) estimates.
Iteration exhaustion stops the job without a final energy.

For a full-domain calculation, use the full pair settings above and zero
`TCutTNO`, `TCutDOTriples` and `TCutTriplesWeak`. Also zero `TCutMKNTriples`
for RI and `FCutT` and `TCutIter` for (T). Use `Localize false` to compare (T0)
against conventional triples in canonical occupied orbitals.

</details>

#### Differential overlap grids

The default grid uses Treutler–Ahlrichs radial scaling, Lebedev–Laikov
directions, Robust pruning and Becke partitioning with the Treutler radius
correction. Use `FineGrid true` in `%DLPNO` to check grid sensitivity.

## Memory and scratch files

`%mem` caps the **whole process's virtual address space** under Linux
(`RLIMIT_AS`). The units `MB` and `GB` use powers of 1024. The limit includes
libraries and thread stacks and cannot exceed an inherited system limit.
If a stage exceeds its memory budget, increase `%mem` or lower `%np`.
TSCF keeps the requested thread count under memory pressure.
For DLPNO, a lower OpenMP thread limit than `%np` is an error. A pass with
fewer independent tasks than threads can leave workers idle.

Fitted SCF and correlation calculations can create scratch files under
`tmp/` **beside the input file**. Ensure the directory is writable and has
enough free space. TSCF removes job scratch files on normal exit and
handled errors. Use the peak disk estimate to size scratch storage.
Cumulative I/O can exceed the peak space used.

<details>
<summary>Memory requirements by method</summary>

- **RI-J and RI-JK** need 8 × N(N + 1)/2 bytes per auxiliary function or retained metric direction, respectively, for N atomic orbitals. The cache can spill to disk and is released before correlation.
- **MP2 and RI-MP2** batch the integral transformation to fit the available memory.
- **CCSD and CCSD(T)** can store half-transformed and four-virtual integrals on disk. Amplitudes, DIIS history and integral blocks with occupied indices must fit in memory.
- **RI-DLPNO** keeps the Coulomb metric in memory (8 × Q² bytes for Q auxiliary functions). The disk cache generates complete auxiliary shells when space permits and groups multiple read blocks for parallel contraction.
- **RI-DLPNO-CCSD preparation** reserves workspace for the requested team and the shared occupied–PAO projection when screening pairs. CC planning jointly considers occupied projections, expanded AO rows and packed-AO migration for the fitting atoms used by CC pairs.
- **Local CCSD** needs memory for amplitudes, DIIS history, pair data and at least one pair’s complete factors and transformation workspace. For RI strong pairs, `CCFactorLayout Dense` stores the full virtual block, whereas `Compact` keeps the two required occupied columns, the occupied–virtual rectangle and one triangle of the virtual block. `CCFactorLayout Auto` (default) compares dense and compact candidates together with shared projection, AO migration and scratch fallbacks, favoring resident factors and less repeated transformation. This factor choice is independent of `Storage` and does not change local triples storage.
- **Local triples** require the RI orbital cache in memory for fitted jobs. Iterative (T) can reuse fitting metrics from the refined (T0) pass. The disk solver caches both generations of frequently used amplitudes together and skips writes for frozen triples.

The local storage statistics report cumulative logical bytes read and written.
These include requests served by the operating system’s page cache. Use
`debug` for individual batch timings, workspace estimates and cache sizes.
For repeatable `CCFactorLayout Dense` versus `Compact` timings, keep `Storage`
fixed and compare the `debug` final storage plan alongside the local CC wall breakdown.

See [local correlation](#local-correlation) for `Storage` and `CCFactorLayout` options.
Storage and factor-layout choices preserve precision and truncation thresholds.

</details>

## Installation

TSCF requires Linux, CMake ≥ 3.18 and a C++17 compiler with OpenMP.
CMake builds missing dependencies during configuration.
For a full source build, install CMake ≥ 3.19, a C compiler, Boost headers,
GMP with C++ support and Python.

From the repository root, configure and build TSCF.

```sh
cmake -S . -B build
cmake --build build --parallel
```

Set the `CMAKE_BUILD_PARALLEL_LEVEL` environment variable during configuration
to control parallelism for dependency builds and Libint2 integral source
generation. Use a positive integer to specify the maximum number of jobs.
The following example allows up to four jobs.

```sh
CMAKE_BUILD_PARALLEL_LEVEL=4 cmake -S . -B build
```

If the variable is unset or empty, dependency builds use the detected
processor count (falling back to two), and Libint2 chooses its own
parallelism for source generation.

Run the regression tests and install TSCF.

```sh
ctest --test-dir build --output-on-failure
cmake --install build
```

To choose an installation prefix, add `-DCMAKE_INSTALL_PREFIX=/path/to/prefix`
when configuring. The default Libint2 profile checks through g orbital shells
and second derivatives. Use `-DTSCF_LIBINT2_F_SHELLS=ON` for f orbital shells
and first derivatives. Both profiles default to [RI auxiliary shells through
ℓ = 6](#fitting-sets-and-kernel-limits).

The installation includes the CLI, basis and ECP data, and licenses. To select
a different basis library at runtime, set `TSCF_BASIS_DIR` to the directory
containing the orbital `.g94` files and the `aux/` subdirectory. Otherwise
TSCF checks the configured installation directory (normally
`<prefix>/share/tscf/basis/`) first, then the source tree's `basis/` directory.

<details>
<summary>Dependency versions, custom installations and offline builds</summary>

By default, CMake searches explicit paths (including `CMAKE_PREFIX_PATH`),
then `deps/install/`, then system installations. It builds missing dependencies
from the [pinned sources](cmake/Dependencies.cmake).

| Dependency | Pinned version | Installation prefix | CMake package directory |
| --- | --- | --- | --- |
| Eigen | 5.0.1 | `Eigen_ROOT` | `Eigen_DIR` |
| Libecpint ≥ 1.1 | 1.1.0 | `ecpint_ROOT` | `ecpint_DIR` |
| IntegratorXX | [2620fbf3](https://github.com/wavefunction91/IntegratorXX/commit/2620fbf3ec6c1556e28f90113e82017c63e6eafb) | `IntegratorXX_ROOT` | `IntegratorXX_DIR` |
| Libint2 with C++ API | 2.14.1 | `Libint2_ROOT` | `Libint2_DIR` |

For nonstandard installations, pass a prefix or package directory from
the table to CMake, for example `-DLibint2_ROOT=/path/to/libint2`. For a
Libint2 source build, set `GMPDIR` and `BOOST_ROOT` if needed.

Use the [bundled archives](deps/archives/) for an offline build.

```sh
cmake -S . -B build-offline -DTSCF_USE_BUNDLED_DEPS=ON
cmake --build build-offline --parallel
```

This mode reuses matching cached builds and skips external searches for
the four dependencies. Configuration fails if a required archive is missing
or fails SHA-256 verification. Install the system prerequisites and any
selected math backend separately.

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
environment in each shell used to configure, build, test or run TSCF.

```bash
source /path/to/oneapi/setvars.sh
cmake -S . -B build-mkl -DTSCF_USE_MKL=ON
cmake --build build-mkl --parallel
```

**AOCL** requires OpenMP `libblis-mt` and `libflame` with LAPACKE, or a unified
OpenMP `libaocl` with both interfaces. Use the same OpenMP runtime as TSCF.
Load AOCC and configure a fresh build with the multithreaded AOCL prefix.

```bash
source /path/to/setenv_AOCC.sh
cmake -S . -B build-aocl \
    -DTSCF_USE_AOCL=ON -DAOCL_ROOT=/path/to/aocl/aocc/MT
cmake --build build-aocl --parallel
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
- [Grid tests](test/grid.cpp) check Gaussian moments, partition normalization, rotation, AO screening, low-memory traversal and DOI convergence.
- [Local orbital tests](test/dlpno.cpp) and [DLPNO-CCSD tests](test/dlpno_ccsd.cpp) check the domain construction and full-domain limits.
- [Local triples tests](test/dlpno_triples.cpp) compare four-center and fitted corrections to PySCF within 1e-8 Eh for canonical, Boys and rotated occupied orbitals. They exercise repeated indices, cross-domain projections, screening and scratch I/O.

To regenerate comparison values, run the following scripts in a Python
environment with NumPy and PySCF 2.15.1. The SCF script also uses
`basis_set_exchange==0.12`. The CLI and CTest require none of these Python packages.

```sh
python3 test/reference_scf_ri.py
python3 test/reference_dlpno_ccsd.py
```

</details>

Benchmark scripts cover [SCF](test/benchmark_scf_ri.py), [MP2](test/benchmark_mp2.py),
[DLPNO-CCSD](test/benchmark_dlpno_ccsd.py) and
[local triples](test/benchmark_dlpno_triples.py).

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
