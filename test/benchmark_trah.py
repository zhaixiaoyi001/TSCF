"""Measure RHF optimizers on the MOR41 TSCF input tree with an RI ℓ=6 build."""
import argparse
import csv
from pathlib import Path
import re
import subprocess
import time


def measure(args, system, optimizer, tol):
    """Preserve geometry and ECP defaults and save the complete per-job log."""
    source = (args.inputs / system / f"{system}.inp").read_text()
    geometry = source[source.index("0 1\n%xyz"):]
    name = f"{system}-{optimizer}-{tol}"
    job = args.output / f"{name}.inp"
    job.write_text(f"""! RHF RI-JK def2-TZVP def2/JK VeryTightSCF
%np {args.threads}
%mem {args.memory}
%SCF Optimizer {optimizer} AutoTRAHTol {tol} MaxIter 125 end
{geometry}""")
    log = job.with_suffix(".out")
    start = time.monotonic()
    with log.open("w") as out:
        proc = subprocess.run([args.executable.resolve(), job.name], cwd=args.output,
                              stdout=out, stderr=subprocess.STDOUT)
    elapsed = time.monotonic() - start
    text = log.read_text()
    counts = re.findall(r"Fock builds=(\d+)", text)
    energies = re.findall(r"Hartree-Fock energy = ([-.\d]+)", text)
    switched = "TRAH entry=" in text
    ok = proc.returncode == 0 and bool(energies)
    if system == "ED11":
        ok = (ok and abs(float(energies[-1]) + 955.7793311462722) < 1e-8
              and switched == (optimizer == "TRAH"))
    return [system, optimizer, tol, ok, switched, counts[-1] if counts else "",
            round(elapsed, 3), energies[-1] if energies else ""]


def main():
    """Run each candidate independently so timings include all Fock builds."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--threads", type=int, default=12)
    parser.add_argument("--memory", default="5GB")
    parser.add_argument("--systems", nargs="+",
                        default=["ED11", "ED02", "ED03", "ED04", "ED14", "ED15"])
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "results.csv").open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(["system", "optimizer", "tol", "ok", "trah", "builds", "seconds", "Eh"])
        for system in args.systems:
            cases = [("DIIS", 1.11), ("Auto", 1.11), ("Auto", 1.10), ("Auto", 1.125)]
            if system == "ED11":
                cases.append(("TRAH", 1.11))
            for mode, tol in cases:
                writer.writerow(measure(args, system, mode, tol))
                stream.flush()


if __name__ == "__main__":
    main()
