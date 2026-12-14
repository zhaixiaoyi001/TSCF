"""Regenerate water CCSD and (T) references for local correlation tests."""

from pathlib import Path

import numpy as np
import pyscf
from pyscf import cc, df, gto, scf
from pyscf.gto.basis import parse_gaussian


def basis(name):
    """Read the project's Gaussian94 contractions without basis aliases."""
    path = Path(__file__).resolve().parents[1] / "basis" / f"{name}.g94"
    return {s: parse_gaussian.load(str(path), s) for s in ("H", "O")}


def solve(reference, frozen):
    """Return the dense CCSD correlation and triples energies for a given core count."""
    solver = cc.CCSD(reference, frozen=frozen)
    solver.conv_tol = 1e-12
    solver.conv_tol_normt = 1e-9
    solver.kernel()
    if not solver.converged:
        raise RuntimeError("PySCF CCSD failed to converge")
    return solver.e_corr, solver.ccsd_t()


def water():
    """Replace the ERIs for correlation only, holding the conventional Fock fixed."""
    molecule = gto.M(
        atom="O 0 0 0; H 0.756689922073 0.585891936993 0; H -0.756689922073 0.585891936993 0",
        basis=basis("cc-pvdz"),
    )
    reference = scf.RHF(molecule).run(conv_tol=1e-14)
    if not reference.converged:
        raise RuntimeError("PySCF RHF failed to converge")
    for frozen in [1, 0]:
        print("PySCF", pyscf.__version__, "four-center", frozen, solve(reference, frozen))
    aux = df.addons.make_auxmol(molecule, basis("aux/cc-pvdz-ri"))
    metric = aux.intor("int2c2e")
    b = df.incore.aux_e2(molecule, aux, aosym="s2ij")
    fock, veff = reference.get_fock(), reference.get_veff()
    reference.get_fock = lambda *args, **kwargs: fock
    reference.get_veff = lambda *args, **kwargs: veff
    reference._eri = b @ np.linalg.solve(metric, b.T)
    for frozen in [1, 0]:
        print("PySCF", pyscf.__version__, "RI", frozen, solve(reference, frozen))


if __name__ == "__main__":
    water()
