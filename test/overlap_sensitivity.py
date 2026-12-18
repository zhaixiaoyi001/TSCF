"""Compare aug-cc-pVDZ water interaction energies across RHF overlap methods.

Run python test/overlap_sensitivity.py build/TSCF from the repository root.
This single-thread DLPNO-CCSD sweep is separate from the fast CTest suite.
"""

import re
import subprocess
import sys
import tempfile
from pathlib import Path


def calculate(executable, directory, geometry, settings, method):
    """Run a frozen-core job and return its rank, RHF and total energies."""
    job = directory / "water.inp"
    job.write_text(f"""! debug {method} aug-cc-pVDZ VeryTightSCF
%np 1
%mem 4GB
%SCF Orthogonalization {settings} end
0 1
%xyz
{geometry}
%xyz
""")
    output = subprocess.check_output([executable, job.name], cwd=directory, text=True)
    return read_result(output)


def read_result(output):
    """Extract the molecular rank and energies from a successful debug log."""
    rank = int(re.search(r"Retained dimension +(\d+)", output)[1])
    hf = float(re.search(r"Hartree-Fock energy = (\S+)", output)[1])
    total = float(re.search(r"Total energy = (\S+)", output)[1])
    return rank, hf, total


def compare(executable, directory):
    """Print all totals and check equivalent Auto and Canonical spaces."""
    water = Path(__file__).with_name("h2o.inp").read_text().split("%xyz")[1].strip()
    shifted = []
    for row in water.splitlines():
        atom, x, y, z = row.split()
        shifted.append(f"{atom} {x} {y} {float(z) + 3.0}")
    dimer = "\n".join([water, *shifted])
    print("Method   SThreshold   System   Rank   RHF   MP2   DLPNO-CCSD (Eh)")
    reference = {}
    for settings in ("Auto SThreshold 1e-7", "Canonical SThreshold 1e-7",
                     "Canonical SThreshold 1e-8", "PartialCholesky SThreshold 1e-7"):
        for name, geometry in (("water", water), ("dimer", dimer)):
            rank, hf, mp2 = calculate(executable, directory, geometry, settings, "MP2")
            n, rhf, cc = calculate(executable, directory, geometry, settings, "DLPNO-CCSD")
            if rank != n or abs(hf - rhf) > 1e-9:
                raise ValueError(f"Inconsistent reference for {settings} {name}")
            energies = (hf, mp2, cc)
            print(settings, name, rank, *energies, flush=True)
            if settings.startswith("Auto"):
                reference[name] = rank, energies
            elif settings.startswith("Canonical") and rank == reference[name][0]:
                for value, expected, tol in zip(energies, reference[name][1], (1e-9, 1e-8, 1e-8)):
                    if abs(value - expected) > tol:
                        raise ValueError(f"{settings} {name} differs from Auto by {value - expected}")
            if name == "water":
                monomer = energies
            else:
                print(settings, "interaction", "-", *(b - 2 * a for a, b in zip(monomer, energies)))


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as work:
        compare(Path(sys.argv[1]).resolve(), Path(work))
