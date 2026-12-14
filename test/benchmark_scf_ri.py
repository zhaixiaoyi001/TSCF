"""Measure cache setup, Fock builds, iteration time and peak RSS using GNU time."""

from pathlib import Path
import re
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory


def sample(executable, directory, fitted):
    """Collect the CLI energy, milliseconds and process peak KiB for one run."""
    job = subprocess.run(
        ["/usr/bin/time", "-f", "%M", executable, "job.inp"],
        cwd=directory, check=True, capture_output=True, text=True,
    )
    rows = re.findall(r"^ *\d+ +-[0-9]+\.\d+ .*? +([0-9.]+)$", job.stdout, re.M)
    if not rows:
        raise RuntimeError("Missing SCF iteration times")

    def field(label):
        """Read a numeric field from the report."""
        return float(re.search(re.escape(label) + r"([-0-9.eE+]+)", job.stdout)[1])

    return (field("Hartree-Fock energy = "), 1000 * field("setup ") if fitted else 0,
            1000 * field("SCF Fock builds = "), 1000 * sum(map(float, rows)),
            int(job.stderr.splitlines()[-1]))


def benchmark(executable):
    """Run one warm-up and seven measured jobs per molecule and algorithm."""
    water = Path(__file__).with_name("h2o-ri-jk.inp").read_text().split("%xyz")[1].strip()
    ethylene = """C -0.669 0 0
C  0.669 0 0
H -1.232  0.928 0
H -1.232 -0.928 0
H  1.232  0.928 0
H  1.232 -0.928 0"""
    print("System SCF E_HF(Eh) setup_ms fock_ms iterations_ms peak_KiB")
    with TemporaryDirectory() as directory:
        for name, atoms in (("H2O", water), ("C2H4", ethylene)):
            for mode in ("", "RI-J def2/J", "RI-JK cc-pVDZ/JK"):
                Path(directory, "job.inp").write_text(
                    f"! HF VeryTightSCF cc-pVDZ {mode}\n%np 1\n%mem 1GB\n0 1\n%xyz\n{atoms}\n%xyz\n"
                )
                sample(executable, directory, mode)
                runs = [sample(executable, directory, mode) for _ in range(7)]
                print(name, (mode or "four-center").split()[0],
                      *(round(median(column), 12) for column in zip(*runs)), flush=True)


if __name__ == "__main__":
    benchmark(Path(sys.argv[1] if len(sys.argv) > 1 else "build/ri5/TSCF").resolve())
