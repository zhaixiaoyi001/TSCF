"""Benchmark local cc-pVDZ triples or compare two builds on matching inputs."""

import argparse
from pathlib import Path
import re
from statistics import median
import subprocess
import tempfile
import time


def job_input(atoms, ri, full, threads, storage=None):
    """Construct a frozen-core job, omitting Storage for older binaries."""
    method = "RI-DLPNO-CCSD(T) cc-pVDZ cc-pVDZ/C" if ri else "DLPNO-CCSD(T) cc-pVDZ"
    controls = f"Storage {storage}\n" if storage else ""
    if full:
        keys = ("TCutDO TCutDOij TCutPre TCutPNO TCutPairs TCutPairsMP2 "
                "TCutDOTriples TCutTNO TCutTriplesWeak FCutT TCutIter").split()
        if ri:
            keys.extend(["TCutMKN", "TCutMKNTriples"])
        controls += "".join(f"{key} 0\n" for key in keys)
    if controls:
        controls = "%DLPNO\n" + controls + "%end\n"
    return f"! {method}\n%np {threads}\n%mem 4GB\n{controls}0 1\n%xyz{atoms}%xyz\n"


def run(binary, directory, atoms, ri, full):
    """Return the two triples corrections, total correlation and resource costs."""
    Path(directory, "job.inp").write_text(job_input(atoms, ri, full, 4))
    job = subprocess.run(["/usr/bin/time", "-f", "%M", str(binary), "job.inp"],
                         cwd=directory, capture_output=True, text=True)
    if job.returncode:
        raise RuntimeError(job.stdout[-1500:] + job.stderr)

    def field(label):
        """Read one numerical CLI field."""
        return float(re.search(re.escape(label) + r"([-0-9.eE+]+)", job.stdout)[1])

    t0 = field("** Screened (T0) = ") + field("** Refined (T0) = ")
    times = sum(field(stage + " = ") for stage in
                ("Preliminary (T0)", "Refined (T0)", "Local (T) setup", "Local (T) iterations"))
    if ri:
        times += field(", projection ")
    workspace = re.search(r"Triples workers .*?workspace bytes (\d+)", job.stdout)[1]
    io = re.search(r"Triples bytes read / written = (\d+) / (\d+)", job.stdout)
    return (t0, field("** (T) correction = "), field("DLPNO-CCSD(T) correlation energy = "),
            field("Total job wall time = "), round(times, 5), workspace,
            job.stderr.splitlines()[-1], io[1], io[2])


def systems():
    """Return cc-pVDZ test geometries with adjacent waters 3 angstrom apart."""
    water = Path(__file__).with_name("h2o-dlpno-ccsd.inp").read_text().split("%xyz")[1]
    methane = """
C 0 0 0
H 0.63 0.63 0.63
H 0.63 -0.63 -0.63
H -0.63 0.63 -0.63
H -0.63 -0.63 0.63
"""
    dimer = water + water.replace(" 0\n", " 3.0\n")
    return dict(water=water, methane=methane, dimer=dimer,
                trimer=dimer + water.replace(" 0\n", " 6.0\n"))


def benchmark(binary):
    """Use one frozen-core job per setting and compare at fixed integral type."""
    print("system RI full T0 T Ecorr job_s triples_s workspace_B RSS_KiB read_B written_B")
    with tempfile.TemporaryDirectory() as directory:
        for label, atoms in systems().items():
            if label == "trimer":
                continue
            for ri in [False, True]:
                for full in [True, False]:
                    data = run(binary, directory, atoms, ri, full)
                    print(label, ri, full, *data, flush=True)
                    if full:
                        reference = data
                    else:
                        print("errors (microhartree)", *(round((x-y)*1e6, 4)
                              for x, y in zip(data[:3], reference[:3])), flush=True)


def measure(binary, directory, text, log):
    """Save complete stage timings, I/O and cache counters with sampled scratch usage."""
    Path(directory, "job.inp").write_text(text)
    peak = 0
    with log.open("w") as output:
        with subprocess.Popen(["/usr/bin/time", "-f", "RSS %M", binary, "job.inp"],
                              cwd=directory, stdout=output, stderr=subprocess.STDOUT) as job:
            while job.poll() is None:
                try:
                    peak = max(peak, sum(f.stat().st_size for f in Path(directory, "tmp").glob("*/*")))
                except FileNotFoundError:
                    pass  # A stage released a volume during this sample.
                time.sleep(0.02)
        print("Sampled scratch bytes", peak, file=output)
    if job.returncode:
        raise RuntimeError(f"Calculation failed, see {log}")
    data = log.read_text()
    return tuple(float(re.search(label + r"([-0-9.eE+]+)", data)[1])
                 for label in ("Total energy = ", "Total job wall time = ", "RSS "))


def compare(args):
    """Alternate binaries at fixed input and report median wall time and RSS."""
    args.logs.mkdir(parents=True, exist_ok=True)
    print("system RI full threads max_delta_Eh base_s new_s change_pct base_KiB new_KiB")
    with tempfile.TemporaryDirectory() as directory:
        for system in args.systems:
            for ri in args.ri:
                for full in args.full:
                    for threads in args.threads:
                        runs = [[], []]
                        key = f"{system}-{ri}-{full}-{threads}"
                        for rep in range(args.repeat):
                            for side in ((0, 1) if rep % 2 == 0 else (1, 0)):
                                binary = args.binary if side else args.compare
                                text = job_input(systems()[system], ri, full, threads,
                                                 args.storage if side else None)
                                log = args.logs / f"{key}-{rep}-{side}.log"
                                runs[side].append(measure(binary.resolve(), directory, text, log))
                        energies = [r[0] for group in runs for r in group]
                        delta = max(energies) - min(energies)
                        wall, rss = [[median(r[i] for r in group) for group in runs] for i in (1, 2)]
                        print(system, ri, full, threads, delta, *wall,
                              round(100 * (wall[1] / wall[0] - 1), 2), *rss, flush=True)
                        if delta > 1e-10:
                            raise RuntimeError(f"Energy mismatch for {key}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path, nargs="?", default=Path("build/TSCF"))
    parser.add_argument("--compare", type=Path, help="baseline executable for paired measurements")
    parser.add_argument("--logs", type=Path, default=Path("build/storage-comparison"))
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--threads", type=int, nargs="+", default=[4, 2, 1])
    parser.add_argument("--systems", nargs="+", choices=systems(), default=list(systems()))
    parser.add_argument("--ri", type=int, nargs="+", choices=[0, 1], default=[1, 0])
    parser.add_argument("--full", type=int, nargs="+", choices=[0, 1], default=[0, 1])
    parser.add_argument("--storage", choices=["Auto", "Disk", "Memory"])
    args = parser.parse_args()
    if args.repeat < 1 or min(args.threads) < 1:
        parser.error("repeat and thread counts must be positive")
    if args.compare:
        compare(args)
    else:
        benchmark(args.binary.resolve())
