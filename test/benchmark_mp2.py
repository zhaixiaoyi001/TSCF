"""Measure median CLI times and Linux peak RSS on the stage 3 water geometry."""

import re
from pathlib import Path
from statistics import median
import subprocess
import sys
import tempfile


def sample(executable, directory, method):
    """Run one water job and return its correlation energy, times in ms and peak KiB."""
    result = subprocess.run(
        ["/usr/bin/time", "-f", "%M", str(executable), "job.inp"],
        cwd=directory, capture_output=True, text=True, check=True,
    )

    def value(label):
        """Read one required numeric report field, failing on missing output."""
        match = re.search(re.escape(label) + r"([-0-9.eE+]+)", result.stdout)
        if not match:
            raise ValueError(f"Missing {label} in {method} output")
        return float(match.group(1))

    local = "DLPNO" in method
    fit = "Local fitting = " if local else "fitting "
    transform = "PNO-MP2 transform = " if local else "MP2 AO-to-MO transformation time = "
    return (
        value("MP2 correction energy = "),
        1000 * value(transform),
        1000 * value(fit) if method.startswith("RI-") else 0,
        1000 * value("Grid and DOI = ") if local else 0,
        1000 * value("PNO construction and reconstruction = ") if local else 0,
        1000 * value("PNO-MP2 iterations = ") if local else 0,
        1000 * value("Total job wall time = "),
        int(result.stderr.splitlines()[-1]),
    )


def benchmark(executable):
    """Warm up each method once and summarize seven separate CLI processes."""
    geometry = Path(__file__).with_name("h2o-dlpno-mp2.inp").read_text().split("\n", 1)[1]
    print("Method E_corr(Eh) transform_ms fit_ms grid_ms PNO_ms iteration_ms job_ms peak_KiB")
    with tempfile.TemporaryDirectory() as directory:
        for method in ("MP2", "RI-MP2", "DLPNO-MP2", "RI-DLPNO-MP2"):
            auxiliary = " cc-pVDZ/C" if method.startswith("RI-") else ""
            # Conventional RI-MP2 reports fitting time only in the metric diagnostic.
            debug = " debug" if method == "RI-MP2" else ""
            Path(directory, "job.inp").write_text(f"! {method} cc-pVDZ{auxiliary}{debug}\n{geometry}")
            sample(executable, directory, method)
            samples = [sample(executable, directory, method) for _ in range(7)]
            print(method, *(round(median(column), 12) for column in zip(*samples)))


if __name__ == "__main__":
    benchmark(Path(sys.argv[1] if len(sys.argv) > 1 else "build/TSCF").resolve())
