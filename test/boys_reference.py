"""Build PySCF active occupied dipoles for the MOR41 ED localization benchmark."""

import argparse
from pathlib import Path

import numpy as np
from pyscf import gto, lib, lo, scf
from pyscf.data import elements


def calculate(path, output, memory, compare):
    """Run the closed-shell RI-JK reference and save three row-major matrices."""
    header, xyz, _ = path.read_text().split("%xyz")
    if "def2-TZVP def2/JK" not in header or not header.strip().endswith("0 1"):
        raise ValueError(f"Expected a neutral def2-TZVP/JK singlet in {path}")
    symbols = {line.split()[0] for line in xyz.strip().splitlines()}
    ecp = {s: "def2-tzvp" for s in symbols if gto.charge(s) > 36}
    mol = gto.M(atom=xyz.strip(), basis="def2-tzvp", ecp=ecp, max_memory=memory)
    mf = scf.RHF(mol).density_fit(auxbasis="def2-universal-jkfit")
    mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = 1e-11, 1e-8, 125
    mf.kernel()
    if not mf.converged:
        raise RuntimeError(f"RI-JK failed for {path}")
    active = mf.mo_coeff[:, elements.chemcore(mol):mol.nelectron // 2]
    position = mol.intor("int1e_r", comp=3)
    moments = active.T @ position @ active
    moments.astype(np.float64).tofile(output / (path.stem + ".mom"))
    print(path.stem, mf.e_tot, active.shape, flush=True)
    if compare:
        compare_boys(mol, active, position)


def compare_boys(mol, active, position):
    """Report the independent PySCF solution from the same starting orbitals."""
    solver = lo.Boys(mol, active)
    solver.init_guess = None
    solver.conv_tol_grad = 1e-6
    solver.max_cycle = 128
    localized = solver.kernel()
    dip = localized.T @ position @ localized
    print("PySCF Boys objective", np.sum(np.diagonal(dip, axis1=1, axis2=2)**2),
          "gradient", np.linalg.norm(solver.get_grad()), flush=True)


def main():
    """Process one or more MOR41 inputs sequentially to bound memory use."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, default=Path.cwd())
    parser.add_argument("--memory", type=int, default=3550, help="PySCF memory in MB")
    parser.add_argument("--threads", type=int, default=10)
    parser.add_argument("--compare", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    lib.num_threads(args.threads)
    for path in args.inputs:
        calculate(path, args.output, args.memory, args.compare)


if __name__ == "__main__":
    main()
