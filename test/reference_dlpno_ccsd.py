"""Regenerate water CC and truncated two-electron FCI references."""

import argparse
from pathlib import Path

import numpy as np
import pyscf
from pyscf import ao2mo, cc, df, fci, gto, scf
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


def hydrogen():
    """Solve H2 by FCI in the truncated diagonal pair space, including singles."""
    mol = gto.M(atom="H 0 0 0; H 0 0 1.4", unit="Bohr", basis=basis("cc-pvdz"))
    mf = scf.RHF(mol).run(conv_tol=1e-14)
    if not mf.converged:
        raise RuntimeError("PySCF RHF failed to converge")
    occ, virt = mf.mo_coeff[:, :1], mf.mo_coeff[:, 1:]
    k = ao2mo.general(mol, (occ, virt, occ, virt), compact=False)
    gaps = mf.mo_energy[0] - mf.mo_energy[1:]
    t = k / np.add.outer(gaps, gaps)
    # For one doubly occupied orbital, T is symmetric and D = T Tᵀ.
    u, sigma, _ = np.linalg.svd(t)
    p = u[:, sigma**2 >= 0.03 * 1e-3]
    loss = np.sum(k * t) - np.sum((p.T @ k @ p) * (p.T @ t @ p))
    orbitals = np.column_stack((occ, virt @ p))
    solver = fci.FCI(mol, orbitals)
    solver.conv_tol = 1e-14
    energy, _ = solver.kernel()
    if not solver.converged:
        raise RuntimeError("PySCF FCI failed to converge")
    print("H2 rank, FCI correlation, projection loss", p.shape[1], energy - mf.e_tot, loss)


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


def fixed_rijk(molden, frozen, auxfile):
    """Use the exported TSCF RIJK Fock and independent PySCF RI /C integrals."""
    from compare_dlpno_orbitals import load

    mol, energies, c, occ, _ = load(molden, False)
    s = mol.intor("int1e_ovlp")
    fock = s @ ((c * energies) @ c.T) @ s
    aux_basis = {mol.atom_pure_symbol(i): parse_gaussian.load(str(auxfile), mol.atom_pure_symbol(i))
                 for i in range(mol.natm)}
    aux = df.addons.make_auxmol(mol, aux_basis)
    b = df.incore.aux_e2(mol, aux, aosym="s2ij")
    reference = scf.RHF(mol)
    reference.mo_coeff, reference.mo_energy, reference.mo_occ = c, energies, occ
    reference.converged = True
    reference.get_fock = lambda *args, **kwargs: fock
    reference.get_veff = lambda *args, **kwargs: fock - reference.get_hcore()
    reference._eri = b @ np.linalg.solve(aux.intor("int2c2e"), b.T)
    solver = cc.CCSD(reference, frozen=frozen)
    solver.conv_tol = 1e-12
    solver.conv_tol_normt = 1e-9
    solver.kernel()
    if not solver.converged:
        raise RuntimeError("Fixed-reference PySCF CCSD failed")
    print(f"PySCF {pyscf.__version__} RI-CCSD correlation (Eh) {solver.e_corr:.14f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixed-rijk", type=Path)
    parser.add_argument("--frozen", type=int, default=0)
    parser.add_argument("--aux", type=Path,
                        default=Path(__file__).resolve().parents[1] / "basis/aux/def2-svp-ri.g94")
    args = parser.parse_args()
    if args.fixed_rijk:
        fixed_rijk(args.fixed_rijk, args.frozen, args.aux)
    else:
        hydrogen()
        water()
