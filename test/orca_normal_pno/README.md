# NormalPNO comparison cases

Run each input with TSCF from a separate working directory. Use the neutral
singlet geometries in the inputs unchanged. ED01, ED02 and CO use MOR41
coordinates in Å. H2O uses the repository water geometry. Each job runs its
own RI-JK reference, frozen-core selection and Boys localization.
Each input explicitly selects `NormalPNO`, the CLI default. Omitting that
line leaves the calculation unchanged. The ORCA data serve only as
references for comparing the output.

Run the ED01 case from the repository root with the executable built in `build`.

```sh
./build/TSCF test/orca_normal_pno/ED01.inp
```

For a machine-readable breakdown, build the optional diagnostic target
with testing enabled. Run it with the math backend environment configured
and the OpenMP thread count matching the input.

```sh
cmake --build build --target tscf_dlpno_alignment
./build/tscf_dlpno_alignment test/orca_normal_pno/ED01.inp build/ed01-comparison
```

The ORCA 6.1.1 reference calculations use the same geometry, charge,
multiplicity and basis assignments with this keyword line.

```text
! RHF DLPNO-CCSD RIJK def2-SVP def2/JK def2-SVP/C NormalPNO FrozenCore VeryTightSCF NoAutoStart
```

[energies.csv](energies.csv) gives the reference energy and five additive
CCSD contributions in hartree. The weak column excludes screened pairs
and the PNO loss. The signed difference is TSCF minus ORCA. The comparison
targets are 0.5 mEh for the CCSD correlation energy of ED01, H2O and CO,
and 1 mEh for ED02. Compare ED01 strong pairs and the remaining sum separately
at 1 and 0.5 mEh. The RHF energies should agree within 1e-7 Eh. Results at
other geometries or truncations can differ.

[ED01-pairs.csv](ED01-pairs.csv) covers all 256 strong pairs. TSCF labels
`i,j` are zero-based local active indices. The `replay` labels are in the
ORCA active order. The `orca` labels come from an ORCA LED calculation with
Cr as the first fragment and the ligands as the second. All indices start
at zero. The two overlap columns refer to the occupied orbital matches
for TSCF indices `i` and `j`, respectively. Assignment maximizes the sum of
absolute occupied overlaps. The calculation itself uses native orbitals. The energy of each
off-diagonal pair includes both orientations. The difference column uses
microhartree. The LED sum can differ from the printed strong total through
rounding and the separately reported singles energy.

[ED01-t0.inp](ED01-t0.inp) requests semicanonical triples. In ORCA 6.1.1
use `DLPNO-CCSD(T)` for this comparison. [ED01-t0.csv](ED01-t0.csv)
reports the increment and total energy in hartree. The acceptance limits
are 0.5 mEh for the increment and 1 mEh for the total energy. The two
programs retain the same numbers of triples with zero and one weak edge.
Their mean TNO ranks differ.

The comparison uses independent program implementations. Occupied labels
can change between builds and rotations within mixed subspaces can change
individual pair assignments. Compare energies before using pair labels.
