# Differential overlap grid benchmark

The normal and fine presets keep Robust pruning and the radius-corrected Becke partition.
They reduce the grid from 38,880 to 12,084 points per atom (68.9%) and from
125,440 to 32,236 (74.3%). Both meet the DOI and energy targets on this suite.

## Reproduction

Run `./build/tscf_grid_test benchmark` after a Release build. The [driver](test/grid.cpp)
defines the geometries in bohr, the grid variants and the energy checks.
The measurements below used one worker on an Intel Core i7-14650HX with GCC 13.3,
Eigen 5.0.1 and the Libint2 f-shell profile. Each timing is a single grid-stage
wall time, including generation, partitioning, AO evaluation and contraction.
The [legacy grid](test/legacy_grid.cpp) uses tensor products, equal-radius Becke
and the full AO evaluator. Each comparison uses the same localized orbitals.
Other work ran on the machine during the benchmark. Treat small timing differences
as noise. Speedups apply only to the DOI stage.

The driver prints system, variant, point count, block count, estimated workspace
bytes, seconds, maximum absolute DOI error, fraction of AO values skipped and
a domain-change flag. MP2 rows give the fine flag, strong and distant pair counts
and absolute energy difference in Eh. Chain rows give the fine flag, retained
pair count, candidate, excluded and screened triple counts and absolute energy
difference in Eh.

## Accuracy and speed

The reference uses 150 radial points and 2,030 angular points without pruning
or AO screening. The largest difference from the 120 × 1,454 unpruned rule
was 2.98e-11 or less across occupied–occupied and occupied–PAO DOI entries.
Changing that smaller reference to Mura–Knowles gave at most 2.20e-11 error.
Using equal-radius Becke instead gave at most 2.02e-10 error.
All systems use cc-pVDZ except diffuse water (aug-cc-pVDZ) and HI (LANL2DZ ECP).
The dimer and trimer are translated copies of water spaced 5.6 bohr apart.

| System | Normal error | Fine error | Normal ms, old → new | Speedup | Fine ms, old → new | Speedup | AO values skipped, normal / fine |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Water | 1.77e-07 | 7.82e-09 | 70.2 → 21.2 | 3.31× | 217.2 → 52.5 | 4.14× | 4.9% / 5.5% |
| Diffuse water | 2.07e-07 | 7.99e-09 | 135.4 → 26.8 | 5.05× | 301.4 → 70.2 | 4.29× | 2.9% / 3.4% |
| HF | 1.56e-07 | 2.27e-09 | 37.0 → 11.3 | 3.27× | 116.8 → 29.7 | 3.94× | 6.4% / 6.9% |
| HCl | 1.32e-07 | 2.78e-09 | 69.6 → 21.1 | 3.30× | 212.1 → 56.1 | 3.78× | 2.1% / 2.8% |
| HI | 5.50e-07 | 1.35e-08 | 14.1 → 5.1 | 2.75× | 45.6 → 13.5 | 3.37× | 2.1% / 3.6% |
| Ammonia | 1.06e-07 | 1.38e-09 | 108.8 → 32.4 | 3.36× | 368.2 → 79.8 | 4.61× | 3.4% / 4.1% |
| Ethylene | 1.72e-07 | 4.63e-09 | 284.8 → 80.5 | 3.54× | 879.3 → 207.5 | 4.24× | 5.0% / 6.2% |
| Dimer | 1.83e-07 | 7.87e-09 | 345.1 → 83.1 | 4.16× | 1027.4 → 204.1 | 5.03× | 14.8% / 17.2% |
| Trimer | 1.83e-07 | 7.87e-09 | 886.6 → 210.3 | 4.21× | 2648.8 → 600.4 | 4.41× | 28.6% / 31.5% |

## Water grid variants

Workspace is the planner's estimated payload in decimal MB. The legacy rows use
the previous memory formula. Cached spatial blocks increase the estimate.
The streamed version uses the same pruned quadrature, forming products on demand.
For this small molecule, spatial batching and shell screening add overhead.
The trimer benefits more from screening because more shells lie outside a block.

| Variant | Points | Blocks | MB | ms | DOI error |
| --- | ---: | ---: | ---: | ---: | ---: |
| Legacy normal | 116,640 | 228 | 0.604 | 70.22 | 2.31e-07 |
| Legacy fine | 376,320 | 735 | 0.604 | 217.22 | 2.15e-09 |
| Robust, equal radii | 36,252 | 393 | 2.692 | 20.54 | 9.33e-07 |
| Robust, SSF | 36,252 | 393 | 2.692 | 20.33 | 4.86e-07 |
| Treutler pruning, corrected radii | 29,412 | 315 | 2.327 | 17.13 | 3.19e-05 |
| Robust, corrected, streamed | 36,252 | 75 | 0.780 | 18.48 | 1.77e-07 |
| Robust, corrected, spatial batches | 36,252 | 393 | 2.692 | 20.47 | 1.77e-07 |
| Normal with screening | 36,252 | 393 | 2.692 | 21.21 | 1.77e-07 |
| Fine with screening | 96,708 | 771 | 5.916 | 52.52 | 7.82e-09 |
| 120 × 1,454, equal radii | 523,440 | 4,200 | 28.675 | 375.10 | 1.37e-10 |
| 120 × 1,454, Mura–Knowles | 523,440 | 4,284 | 28.675 | 404.09 | 1.58e-11 |
| 120 × 1,454, corrected | 523,440 | 4,200 | 28.675 | 305.50 | 1.59e-11 |
| 150 × 2,030, corrected | 913,500 | 6,462 | 49.479 | 583.61 | 0.00e+00 |

At 60 × 302 with screening disabled, the worst errors across the suite were
1.12e-6 for equal radii, 1.73e-6 for SSF and 5.50e-7 for corrected radii.
Changing Robust to Treutler pruning raised the maximum to 3.22e-5, above
the 1e-5 normal target. No negative weights occurred in the tested production
or reference grids. The angular rules include 26, 50, 194, 302, 434, 590,
1,454 and 2,030 directions. The automated tests also cover Gaussian moments,
rotation and permutation, SSF saturation, a symmetric 1,100-center partition,
the AO bound and three-worker versus 300,000-byte streamed water results.

## Local correlation

For both presets, atom-complete PAO domains agreed with the reference at
the NormalPNO cutoff. The nine four-center DLPNO-MP2 comparisons retained
the same strong and distant pair counts and total PNO ranks. Corrected
correlation energies matched exactly in these runs. This reflects identical
discrete selections. A system near a threshold can change domains.

The iterative DLPNO-CCSD(T) comparisons checked pair identities, weak flags,
PAO lists, neighbors, triples screening counts and total TNO ranks at each
stage. Water and HI each retained 10 pairs and 16 candidate triples.
The STO-3G dimer retained 32 pairs and excluded 52 of 84 candidate triples.
Both presets gave zero observed energy difference from the reference in
all three cases. The chain checks compare triples counts and ranks in aggregate.
The CLI and in-process CTest suites additionally cover RI, T0 and scratch I/O.
