"""Recompute the paper's experiments in a new directory and compare them with the archived results.

    python paper/reproduce.py --out NEW_DIRECTORY

This runs extension/round2/reproduce.py unchanged. The only thing added here is the
location of the flight sources: the archived scripts expect a directory named
cdc26-tube-demo next to sim/, and in this repository that directory is the repository root.
"""
import argparse
import importlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
REPOSITORY = HERE.parent
REPLAY = HERE / "extension" / "round2" / "reproduce.py"
FLIGHT_SOURCES = ("scripts/flight_experiment.py", "scripts/rigidbody_validation.py", "model/waypoint_policy.json")
# Versions recorded with the archived results (extension/round2/experiment/data/run.json and
# extension/round2/flight/results/provenance.json). Pillow is the version of the machine that
# produced the archived PNG files.
RECORDED = {"numpy": "2.2.5", "scipy": "1.15.3", "matplotlib": "3.10.7", "osqp": "1.0.5", "PIL": "12.0.0"}
RECORDED_PYTHON = "3.10.19"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, help="directory to create for all outputs (default: a new temporary directory)")
    args = parser.parse_args()

    demo = Path(os.environ.get("CDC2026_DEMO_SOURCE", REPOSITORY)).resolve()
    missing = [name for name in FLIGHT_SOURCES if not (demo / name).is_file()]
    if missing:
        raise SystemExit(f"Flight sources not found under {demo}: {', '.join(missing)}.\n"
                         "Run this script inside a complete checkout, or set CDC2026_DEMO_SOURCE to one.")

    problems = []
    for module in RECORDED:
        try:
            importlib.import_module(module)
        except ImportError:
            problems.append(f"Python package {module} is not installed (pip install -r {HERE / 'requirements.txt'})")
    compiler = os.environ.get("CXX", "c++")
    for tool, purpose in ((compiler, "C++17 compiler for extension/round2/experiment/kernel.cpp"),
                          ("pdfinfo", "Poppler, used by the figure check"),
                          ("pdftoppm", "Poppler, used by the figure check"),
                          ("pdffonts", "Poppler, used by the figure check")):
        if shutil.which(tool) is None:
            problems.append(f"{tool} not found ({purpose})")
    if problems:
        raise SystemExit("Cannot start the replay:\n  " + "\n  ".join(problems))

    differences = []
    if sys.version.split()[0] != RECORDED_PYTHON:
        differences.append(f"Python {sys.version.split()[0]} (recorded {RECORDED_PYTHON})")
    for module, recorded in RECORDED.items():
        found = importlib.import_module(module).__version__
        if found != recorded:
            differences.append(f"{module} {found} (recorded {recorded})")
    if differences:
        print("This environment differs from the recorded one: " + "; ".join(differences) + ".\n"
              "The replay compares files byte for byte, so a comparison can fail here even when the\n"
              "numbers agree. See 'Other platforms and versions' in paper/README.md.", flush=True)

    out = args.out.resolve() if args.out else Path(tempfile.mkdtemp(prefix="cdc26-replay-")) / "replay"
    if out.exists():
        raise SystemExit(f"{out} already exists. Choose a new directory; nothing is overwritten.")
    environment = dict(os.environ, CDC2026_DEMO_SOURCE=str(demo))
    print(f"Flight sources: {demo}\nOutput: {out}", flush=True)
    status = subprocess.run([sys.executable, str(REPLAY), "--out", str(out)], env=environment).returncode
    if status:
        print(f"\nThe replay stopped at the step shown above (exit status {status}). Outputs so far are in {out}.",
              file=sys.stderr)
    raise SystemExit(status)


if __name__ == "__main__":
    main()
