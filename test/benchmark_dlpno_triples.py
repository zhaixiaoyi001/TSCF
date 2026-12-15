"""Compare NormalPNO with full-domain Boys triples on three cc-pVDZ systems."""

from pathlib import Path
import re
import subprocess
import sys
import tempfile


def run(binary, directory, atoms, ri, full):
    """Return the two triples corrections, total correlation and resource costs."""
    method = "RI-DLPNO-CCSD(T) cc-pVDZ cc-pVDZ/C" if ri else "DLPNO-CCSD(T) cc-pVDZ"
    controls = ""
    if full:
        keys = ("TCutDO TCutDOij TCutPre TCutPNO TCutPairs TCutPairsMP2 "
                "TCutDOTriples TCutTNO TCutTriplesWeak FCutT TCutIter").split()
        if ri:
            keys.extend(["TCutMKN", "TCutMKNTriples"])
        controls = "%DLPNO\n" + "".join(f"{key} 0\n" for key in keys) + "%end\n"
    Path(directory, "job.inp").write_text(
        f"! {method}\n%np 4\n%mem 4GB\n{controls}0 1\n%xyz{atoms}%xyz\n"
    )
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


def benchmark(binary):
    """Use one frozen-core job per setting and compare at fixed integral type."""
    water = Path(__file__).with_name("h2o-dlpno-ccsd.inp").read_text().split("%xyz")[1]
    methane = """
C 0 0 0
H 0.63 0.63 0.63
H 0.63 -0.63 -0.63
H -0.63 0.63 -0.63
H -0.63 -0.63 0.63
"""
    dimer = water + water.replace(" 0\n", " 3.0\n")
    print("system RI full T0 T Ecorr job_s triples_s workspace_B RSS_KiB read_B written_B")
    with tempfile.TemporaryDirectory() as directory:
        for label, atoms in [("water", water), ("methane", methane), ("dimer", dimer)]:
            for ri in [False, True]:
                for full in [True, False]:
                    data = run(binary, directory, atoms, ri, full)
                    print(label, ri, full, *data, flush=True)
                    if full:
                        reference = data
                    else:
                        print("errors (microhartree)", *(round((x-y)*1e6, 4)
                              for x, y in zip(data[:3], reference[:3])), flush=True)


if __name__ == "__main__":
    benchmark(Path(sys.argv[1] if len(sys.argv) > 1 else "build/TSCF").resolve())
