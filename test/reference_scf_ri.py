"""Verify the bundled def2 and SCF fitting data and reproduce PySCF references."""

from pathlib import Path
import re

import basis_set_exchange as bse
import numpy as np
import pyscf
from pyscf import cc, gto, mp, scf
from pyscf.gto.basis import parse_gaussian


def verify_def2(directory):
    """Compare orbital, ECP and specialized auxiliary records with BSE 0.12."""
    specialized = {"def2-sv(p)-jkfit": "def2-SV(P)-JKFIT",
                   "def2-sv(p)-ri": "def2-SV(P)-RIFIT",
                   "def2-mtzvpp-jfit": "def2-mTZVPP-RIJ"}
    orbitals = sorted(directory.glob("def2-*.g94"))
    assert len(orbitals) == 13
    sources = {path: path.stem for path in orbitals}
    sources.update({directory / "aux" / (stem + ".g94"): name
                    for stem, name in specialized.items()})
    for path, name in sources.items():
        expected = bse.get_basis(name, version=1, fmt="gaussian94", header=False)
        if name in ("def2-mtzvp", "def2-mtzvpp"):
            expected += bse.get_basis("def2-ECP", version=1, fmt="gaussian94", header=False)
        records = [line for line in path.read_text().splitlines()
                   if line.strip() and not line.startswith("!")]
        assert records == [line for line in expected.splitlines() if line.strip()], path
        print(path.name, "verified against BSE")
    return specialized


def verify_data():
    """Check BSE data and the remaining SCF fitting files supplied by PySCF."""
    source = Path(pyscf.__file__).parent / "gto" / "basis"
    auxiliary = Path(__file__).resolve().parents[1] / "basis" / "aux"
    specialized = verify_def2(auxiliary.parent)
    files = sorted(p for p in auxiliary.glob("*-j*fit.g94") if p.stem not in specialized)
    assert len(files) == 10
    for path in files:
        name = path.stem.replace("def2-", "def2-universal-")
        text = (source / (name + ".dat")).read_text()
        elements = set(re.findall(r"^([A-Za-z]{1,2})\s+[SPDFGHI]\s*$", text, re.M))
        blocks = path.read_text().split("****")
        assert len(blocks) == len(elements) + 1
        highest = 0
        for block in blocks[:-1]:
            data = "\n".join(line for line in block.splitlines() if line and not line.startswith("!"))
            symbol = data.split()[0]
            elements.remove(symbol)
            shells = parse_gaussian.parse(data, optimize=False)
            assert shells == gto.basis.load(name, symbol, optimize=False), (path, symbol)
            highest = max(highest, max(shell[0] for shell in shells))
        assert not elements
        expected = 6 if name.startswith("def2") else 3 + "dtq5".index(name.split("pv")[1][0])
        assert highest == expected
        print(path.name, len(blocks) - 1, "elements verified, maximum l =", highest)


def reference(atoms, basis, auxiliary, only_j=False):
    """Converge one fitted reference in bohr with per-spin exact or fitted exchange."""
    mol = gto.M(atom=atoms, basis=basis, unit="Bohr", verbose=0)
    fitted = scf.RHF(mol).density_fit(auxbasis=auxiliary, only_dfj=only_j)
    fitted.run(conv_tol=1e-13, conv_tol_grad=1e-10)
    assert fitted.converged
    print(mol.atom_symbol(0), basis, auxiliary, fitted.e_tot)
    return fitted


def energies():
    """Reproduce the four RHF energies and hold the fitted Fock fixed for correlation."""
    x, y = 1.429936713982118, 1.1071752995432071
    water = [("O", (0, 0, 0)), ("H", (x, y, 0)), ("H", (-x, y, 0))]
    reference("H 0 0 0; H 0 0 1.4", "cc-pvdz", "def2-universal-jfit", True)
    reference(water, "def2-svp", "def2-universal-jfit", True)
    reference(water, "def2-svp", "def2-universal-jkfit")
    fitted = reference(water, "cc-pvdz", "cc-pvdz-jkfit")
    mol = fitted.mol
    ref = scf.RHF(mol)
    ref.mo_energy, ref.mo_coeff = fitted.mo_energy, fitted.mo_coeff
    ref.mo_occ, ref.e_tot, ref.converged = fitted.mo_occ, fitted.e_tot, True
    sc = ref.get_ovlp() @ ref.mo_coeff
    fock = (sc * ref.mo_energy) @ sc.T
    ref.get_fock = lambda *args, **kwargs: fock
    ref.get_veff = lambda *args, **kwargs: fock - ref.get_hcore()
    for frozen in (1, 0):
        pt = mp.MP2(ref, frozen=frozen).run()
        coupled = cc.CCSD(ref, frozen=frozen).run(conv_tol=1e-12, conv_tol_normt=1e-9, max_cycle=150)
        assert coupled.converged
        print(frozen, "frozen, MP2, CCSD, (T)", pt.e_corr, coupled.e_corr, coupled.ccsd_t())


if __name__ == "__main__":
    print("PySCF", pyscf.__version__)
    verify_data()
    energies()
