# Molecular overlap validation

The local Release build used Eigen, the f-shell profile and one thread.
The baseline was the working tree immediately before the Auto selection
and DiffSThresh changes.

## Energy checks

Run `python3 test/overlap_sensitivity.py build/TSCF` to compare the example
water geometry with two identical copies separated by 3 Å along z.
The calculations use aug-cc-pVDZ, VeryTightSCF, four-center integrals and
frozen cores. The interaction energy is the dimer total minus twice the
monomer total, without counterpoise correction. This orientation has a
positive interaction energy.

| System | Rank | RHF (Eh) | MP2 (Eh) | DLPNO-CCSD (Eh) |
|---|---:|---:|---:|---:|
| Water | 41 | -76.003354058440 | -76.235819457136 | -76.242839855232 |
| Dimer | 82 | -151.998993852995 | -152.465545837150 | -152.479615248972 |
| Interaction | | +0.007714263885 | +0.006093077122 | +0.006064461492 |

The table uses Auto at 1e-7. Canonical at 1e-7 and 1e-8 and explicit
PartialCholesky at 1e-7 retained the same ranks. Across all four settings, interaction energies
agreed within 3e-12 Eh. The smallest normalized
eigenvalues were 0.00362 and 0.00181. PySCF with the bundled basis and
matching frozen cores gave RHF and MP2 totals within 2e-9 Eh.

The `scf_ri` regression also checks two parallel H₂ molecules 100 Å apart
at a bond length of 1.4 bohr with cc-pVDZ. Changing SThreshold from 1e-7
to 0.1 reduces each monomer rank from 10 to 8. The PySCF monomer MP2
total changes from −1.155088688268 to −1.150916715597 Eh. At both ranks,
TSCF checks additivity to 1e-9 Eh for RHF and 1e-8 Eh for MP2.

## Performance

The matrix probe formed AAᵀ from an Eigen random square matrix with its
last row copied from its first. At dimension 1024 the spectral cutoff
removed a second small direction. Auto now uses the full eigensolve
directly, skipping pivot selection and the pivot submatrix eigensolve.
Measurements are medians of three runs pinned to CPU 4. RSS is the peak
for the whole process, including matrix generation.

| Dimension | Rank | Baseline PartialCholesky (s) | Auto Canonical (s) | Baseline / new RSS (KiB) |
|---|---:|---:|---:|---:|
| 512 | 511 | 0.140 | 0.080 | 18324 / 18284 |
| 1024 | 1022 | 1.135 | 0.654 | 51072 / 50660 |

The water dimer timing runs also used CPU 4 and three repetitions, interleaving
the baseline and new executable after the other calculations finished. The
default threshold leaves screening unchanged for this geometry. Raising
DiffSThresh to 0.01 activates the cap without changing the overlap cutoff.
All four cases took 18 iterations and agreed within 2e-12 Eh.

| RHF setting | Median Fock time (s) | Median peak RSS (KiB) |
|---|---:|---:|
| Baseline | 2.834 | 25160 |
| Default | 2.856 | 24512 |
| DiffSThresh 0.01 | 3.084 | 24508 |
| DiffSThresh −1 | 2.845 | 24272 |
