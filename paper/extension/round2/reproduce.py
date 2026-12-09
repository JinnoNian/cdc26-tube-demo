"""Fresh end-to-end numerical and figure replay. No writes to study data."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

HERE=Path(__file__).resolve().parent

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,required=True)
    out=parser.parse_args().out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE="1",OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",
             VECLIB_MAXIMUM_THREADS="1",MPLCONFIGDIR=str(out/"mpl"),XDG_CACHE_HOME=str(out/"cache"))
    commands=[]
    def run(script,*args,stdout=None):
        start=time.perf_counter()
        subprocess.run([sys.executable,str(HERE/script),*map(str,args)],env=env,check=True,stdout=stdout)
        commands.append({"script":script,"seconds":round(time.perf_counter()-start,3)})
    files=[]
    def equal(a,b):
        assert a.read_bytes()==b.read_bytes(), f"Different output: {a} vs {b}"
        files.append(str(b.relative_to(HERE)))
    run("experiment/regression.py","--out",out/"regression.json")
    equal(out/"regression.json",HERE/"experiment/historical_regression.json")
    run("experiment/formal.py","run","--out",out/"data")
    run("experiment/audit_replay.py","--data",HERE/"experiment/data","--replay",out/"data","--out",out/"validation")
    run("experiment/vertex_diagnostics.py","--data",out/"data","--out",out/"vertex")
    for file in (HERE/"experiment/vertex_analysis").glob("*.csv"): equal(out/"vertex"/file.name,file)
    run("review/independent_masks.py","--data",out/"data","--out",out/"independent")
    equal(out/"independent/independent.json",HERE/"review/results/independent.json")
    for source,script,file in (("theory_geometry","verify_family","geometry_audit"),("theory_filter","audit","audit"),("theory_filter","replay_outage","outage_replay")):
        extra=["--log",out/"data/stress.csv"] if script=="replay_outage" else []
        run(f"{source}/{script}.py",*extra,"--out",out/f"{file}.json")
        equal(out/f"{file}.json",HERE/source/f"{file}.json")
    with (out/"switch.json").open("w") as fd: run("literature/check_switch_history.py",stdout=fd)
    equal(out/"switch.json",HERE/"literature/switch_history_witness.json")
    run("figures/prepare_geometry.py","--out",out/"geom")
    run("figures/plot_geometry.py","--data",out/"geom","--out",out/"figures")
    run("figures/plot_main.py","--data",out/"data","--out",out/"figures")
    run("figures/check_figures.py","--report",out/"pendulum_figures.json")
    for f in (HERE/"figures").glob("fig[1-3]*.*"): equal(out/"figures"/f.name,f)
    run("figures/plot_historical.py","--out",out/"figures")
    for ext in ("pdf","svg","png"):
        name="historical_ablation."+ext
        equal(out/"figures"/name,HERE/"figures"/name)
    run("flight/analyze.py","--out",out/"flight")
    run("flight/plot.py","--results",out/"flight","--out",out/"flight_figures")
    for f in (HERE/"flight/figures").glob("flight_mismatch.*"): equal(out/"flight_figures"/f.name,f)
    arrays=0
    for f in (HERE/"flight/results").glob("*.npz"):
        with np.load(f) as old,np.load(out/"flight"/f.name) as new:
            assert old.files==new.files
            for k in old.files: np.testing.assert_array_equal(old[k],new[k]);arrays+=1
    for f in (HERE/"flight/results").glob("*.csv"): equal(out/"flight"/f.name,f)
    for name in ("checks.json","terminal_gate.json"): equal(out/"flight"/name,HERE/"flight/results"/name)
    result={"checked_identical_files":files,"matched_flight_arrays":arrays,"runs":commands,
            "formal_validation":"validation/audit.json","source":hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (out/"end_to_end.json").write_text(json.dumps(result,indent=2)+"\n")
    print("All comparisons passed.",out/"end_to_end.json")

if __name__=="__main__":main()
