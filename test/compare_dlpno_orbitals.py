"""Verify ORCA's public Molden export and prepare a TSCF occupied replay.

Run with PySCF and SciPy. Inputs are TSCF's hf.molden and two Molden files
exported by orca_2mkl -molden from the canonical .gbw and a copy of .loc
named localized.gbw. All exported indices and CSV indices are zero-based.
"""

import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from pyscf import gto
from pyscf.tools import molden
from scipy.optimize import linear_sum_assignment


def load(path, orca):
    """Convert primitive/contracted normalization and the ORCA f ±3 phases."""
    lines = path.read_text().splitlines()
    pos = lines.index("[GTO]") + 1
    norms = []
    while not lines[pos].startswith("["):
        tokens = lines[pos].split()
        if tokens and tokens[0] in ("s", "p", "d", "f", "g"):
            l = "spdfg".index(tokens[0])
            n = int(tokens[1])
            a, c = np.array([list(map(float, row.split())) for row in lines[pos + 1:pos + n + 1]]).T
            if orca:
                if l >= 4:
                    raise ValueError("This diagnostic is verified through f shells")
                c /= gto.gto_norm(l, a)
                for k, (x, y) in enumerate(zip(a, c), pos + 1):
                    lines[k] = f"{x:.16e} {y:.16e}"
            else:
                primitive_overlap = 2 * np.sqrt(np.outer(a, a)) / np.add.outer(a, a)
                norms.extend([np.sqrt(c @ (primitive_overlap ** (l + 1.5)) @ c)] * (2 * l + 1))
            pos += n
        pos += 1
    with TemporaryDirectory() as directory:
        converted = Path(directory) / "orbitals.molden"
        converted.write_text("\n".join(lines) + "\n")
        molecule, energies, coefficients, occupations, *_ = molden.load(str(converted))
    if orca:
        for k, label in enumerate(molecule.ao_labels()):
            if label.strip().endswith(("f-3", "f+3")):
                coefficients[k] *= -1
    else:
        coefficients *= np.array(norms)[:, None]
    metric = molecule.intor("int1e_ovlp")
    error = abs(coefficients.T @ metric @ coefficients - np.eye(len(energies))).max()
    if error > 5e-8:
        raise ValueError(f"{path}: CᵀSC error {error:g}")
    return molecule, energies, coefficients, occupations, float(error)


def raw_coefficients(path, shape):
    """Read original TSCF coefficients in file order without AO rescaling."""
    c = np.zeros(shape)
    col = -1
    for line in path.read_text().split("[MO]", 1)[1].splitlines():
        if "Ene=" in line:
            col += 1
        elif line.strip() and "=" not in line:
            i, value = line.split()
            c[int(i) - 1, col] = float(value)
    return c


def cross(left, right):
    """Overlap between orbitals sharing the same physical geometry."""
    s = gto.intor_cross("int1e_ovlp", left[0], right[0])
    return left[2].T @ s @ right[2]


def audit_block(overlap, rows, cols):
    """Use the worst principal angle to measure subspace leakage."""
    u, s, vh = np.linalg.svd(overlap[np.ix_(rows, cols)])
    outside = np.delete(overlap[:, cols], rows, axis=0)
    return u @ vh, dict(min_singular_value=float(s.min()),
                        max_singular_value=float(s.max()), leakage=float(np.linalg.norm(outside)))


def verify(tscf, canonical, localized, directory, frozen, semicore):
    """Audit canonical/core/localized spans and save a polar-aligned TSCF target."""
    t = load(tscf, False)
    o = load(canonical, True)
    loc = load(localized, True)
    nocc = int(np.count_nonzero(t[3] > 1))
    if any(int(np.count_nonzero(x[3] > 1)) != nocc for x in (o, loc)):
        raise ValueError("Occupied counts differ")
    ord_t = np.arange(nocc)
    if (directory / "tscf_core_order.txt").exists():
        ord_t = np.loadtxt(directory / "tscf_core_order.txt", dtype=int)
    occ = np.arange(nocc)
    core = occ[:frozen]
    active = occ[frozen:]
    semi = active[:semicore]
    audit = {"orthogonality_max": [t[4], o[4], loc[4]], "frozen": frozen, "semicore": semicore}
    tl = cross(t, loc)
    ol = cross(o, loc)
    to = cross(t, o)
    for name, overlap, left in (("orca_canonical_to_local", ol, occ),
                                ("tscf_to_orca_canonical", to, ord_t),
                                ("tscf_to_orca_local", tl, ord_t)):
        for label, ids in (("occupied", occ), ("frozen", core), ("semicore", semi),
                           ("active", active), ("valence", active[semicore:])):
            if ids.size:
                _, audit[f"{name}_{label}"] = audit_block(overlap, left[ids], ids)
    u, proof = audit_block(tl, ord_t[active], active)
    if proof["min_singular_value"] < 1 - 1e-8 or proof["leakage"] > 5e-4:
        raise ValueError(f"Active occupied subspaces differ: {proof}")
    if audit["orca_canonical_to_local_active"]["leakage"] > 1e-6:
        raise ValueError("The .loc occupied space disagrees with the ORCA .gbw")
    occ_mix = ol[np.ix_(active, active)]
    audit["orca_localized_offdiagonal_norm"] = float(np.linalg.norm(
        occ_mix - np.diag(np.diag(occ_mix))))
    fock = occ_mix.T @ np.diag(o[1][active]) @ occ_mix
    audit["orca_localized_fock_offdiagonal_norm_Eh"] = float(np.linalg.norm(
        fock - np.diag(np.diag(fock))))
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "orbital_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    raw = raw_coefficients(tscf, t[2].shape)
    target = raw[:, ord_t[active]] @ u
    with (directory / "replay.txt").open("w") as output:
        output.write(f"{target.shape[0]} {target.shape[1]}\n")
        np.savetxt(output, target, fmt="%.17g")
    with (directory / "canonical_mapping.csv").open("w") as output:
        writer = csv.writer(output)
        writer.writerow(("tscf_canonical_index", "orca_canonical_index", "overlap", "verified_unique"))
        for index in (core, semi, active[semicore:]):
            if not index.size:
                continue
            overlap = to[np.ix_(ord_t[index], index)]
            rows, cols = linear_sum_assignment(-abs(overlap))
            for i, j in zip(rows, cols):
                writer.writerow((ord_t[index[i]], index[j], overlap[i, j], abs(overlap[i, j]) > 0.999))


def main():
    """Validate and produce artifacts for one molecule."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tscf", type=Path)
    parser.add_argument("canonical", type=Path)
    parser.add_argument("localized", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--frozen", type=int, required=True)
    parser.add_argument("--semicore", type=int, default=0)
    args = parser.parse_args()
    verify(args.tscf, args.canonical, args.localized, args.directory, args.frozen, args.semicore)


if __name__ == "__main__":
    main()
