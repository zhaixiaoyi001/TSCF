"""Measure local CCSD energy, timings, peak RSS and parallel efficiency on water."""

from pathlib import Path
import re
from statistics import median
import subprocess
import sys
import tempfile


def sample(binary, directory):
    """Run one prepared job and return its energy and resource counters."""
    job = subprocess.run(
        ["/usr/bin/time", "-f", "%M", str(binary), "job.inp"],
        cwd=directory, capture_output=True, text=True, check=True,
    )

    def field(label):
        """Extract a required decimal field from the CLI report."""
        return float(re.search(re.escape(label) + r"([-0-9.eE+]+)", job.stdout)[1])

    return (
        field("DLPNO-CCSD correlation energy = "),
        field("Total job wall time = "),
        field("Local CC integral transformation = "),
        field("Local CC iterations = "),
        int(field("workspace bytes ")),
        int(field("integral bytes ")),
        int(job.stderr.splitlines()[-1]),
    )


def benchmark(binary):
    """Report three-run medians for NormalPNO with a common frozen-core geometry."""
    xyz = Path(__file__).with_name("h2o-dlpno-ccsd.inp").read_text().split("%xyz")[1]
    shifted = xyz.replace(" 0\n", f" {38 * 0.529177210903:.12f}\n")
    print("waters method workers E_corr job_s transform_s iterations_s workspace_B factors_B RSS_KiB efficiency")
    with tempfile.TemporaryDirectory() as directory:
        for count, atoms in [(1, xyz), (2, xyz + shifted)]:
            for prefix, aux in [("", ""), ("RI-", " cc-pVDZ/C")]:
                method = prefix + "DLPNO-CCSD"
                for workers in (1, 2, 4):
                    Path(directory, "job.inp").write_text(
                        f"! {method} cc-pVDZ{aux}\n%np {workers}\n%mem 4GB\n0 1\n%xyz{atoms}%xyz\n"
                    )
                    runs = [sample(binary, directory) for _ in range(3)]
                    data = [median(column) for column in zip(*runs)]
                    if workers == 1:
                        serial = data[1]
                    print(count, method, workers, *data, round(serial / workers / data[1], 3), flush=True)


if __name__ == "__main__":
    benchmark(Path(sys.argv[1] if len(sys.argv) > 1 else "build/TSCF").resolve())
