"""Recompute every plotted statistic and rebuild all three figures into an empty directory."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "experiment" / "data"
FIGURES = ["fig1_factorial", "fig2_geometry", "fig3_backup"]
CONFIGS = [s + t for s in ("S0", "S1", "S2") for t in ("T0", "T1")]
HORIZONS = (2, 4, 6, 10)
CONTRASTS = (("S0T1", "S0T0"), ("S1T1", "S0T1"), ("S2T1", "S1T1"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def verify_data():
    stats = {(r["method"], int(r["N"])): r for r in rows(DATA / "static_summary.csv")}
    contrasts = {(r["new"], r["old"], int(r["N"])): r for r in rows(DATA / "contrasts.csv")}
    closed = {(r["method"], int(r["N"])): r for r in rows(DATA / "closed_summary.csv")}
    reg = json.loads((DATA.parent / "preregistration.json").read_text())
    width_error = 0.
    effect_error = 0.
    with np.load(DATA / "static_masks.npz") as archive:
        assert archive["states"].shape == (reg["state_count"], 2) == (2000, 2)
        assert len(archive["grid"]) == 1001
        packed = archive["packed"]
        for hi, n in enumerate(archive["horizons"]):
            for mi, method in enumerate(archive["methods"]):
                if method not in CONFIGS:
                    continue
                bits = np.unpackbits(packed[hi, mi], count=1001, axis=1, bitorder="little")
                row = stats[method, n]
                assert int(row["fresh"]) == bits.any(axis=1).sum()
                assert int(row["pairs"]) == bits.sum()
                width_error = max(width_error, abs(20*bits.mean()-float(row["width_mean"])))
    assert width_error < 2e-14

    for hi, n in enumerate(HORIZONS):
        with np.load(DATA / f"steps_N{n}.npz") as a:
            assert list(a["seeds"]) == reg["seeds"]
            f, i = a["f"], a["a"]
            cols = list(a["float_names"])
            modes = i[..., list(a["int_names"]).index("mode")]
            valid = (modes >= 1) & (modes <= 3)
            d = np.abs(f[..., cols.index("applied")] - f[..., cols.index("desired")])
            methods = list(a["methods"])
            if n == 10:
                for name in CONFIGS:
                    k = methods.index(name)
                    r = closed[name, n]
                    assert int(r["episodes"]) == len(a["seeds"]) == 100
                    assert int(r["initialized"]) == sum(modes[k,:,0] != 4)
                    for code, field in enumerate(("fresh","tail","terminal","init_failed","certificate_loss"),1):
                        assert int(r[field]) == (modes[k] == code).sum()
            for ci, (new, old) in enumerate(CONTRASTS):
                j, k = methods.index(new), methods.index(old)
                common = valid[j].all(axis=1) & valid[k].all(axis=1)
                row = contrasts[new, old, n]
                assert int(row["n_paired"]) == common.sum()
                diff = d[j,common].mean(axis=1)-d[k,common].mean(axis=1)
                rng = np.random.default_rng(863001+100*hi+ci)
                sample = rng.integers(len(diff), size=(20000,len(diff)))
                limits = np.quantile(diff[sample].mean(axis=1), [.025,.975])
                recalculated = [diff.mean(),*limits]
                recorded = [float(row[x]) for x in ("difference","lower95","upper95")]
                effect_error = max(effect_error,float(np.max(np.abs(np.array(recalculated)-recorded))))
    assert effect_error < 3e-14

    drawn = rows(HERE/"data/geometry_vertices.csv")
    measured = rows(DATA/"geometry.csv")
    coord_error = 0.
    for k in ("1","2","3","10"):
        xy = [[float(r["theta"]),float(r["omega"])] for r in drawn if r["age"] == k]
        raw = [[float(r["vtheta"]),float(r["vomega"])] for r in measured if r["k"] == k]
        assert len(xy) == len(raw)
        coord_error = max(coord_error,float(np.max(np.abs(np.array(xy)-raw))))
    assert coord_error < 2e-16
    trace = rows(DATA/"stress.csv")
    assert {(r["seed"],r["case"],r["method"],r["N"]) for r in trace} == {("862000","first_official_seed","S2T1","10")}
    assert [int(r["t"]) for r in trace] == list(range(150))
    assert [int(r["t"]) for r in trace if int(r["skipped"])] == list(range(10,24))
    assert [r["mode"] for r in trace[:25]] == ["fresh"]*10+["tail"]*9+["terminal"]*5+["fresh"]
    for row in trace:
        assert int(row["age"]) == int(row["t"])-int(row["birth"])
    with np.load(DATA/"signals.npz") as s:
        assert int(s["seed"][0]) == 862000
        np.testing.assert_array_equal([float(trace[0][k]) for k in ("theta","omega")],s["initial"][0])
        np.testing.assert_array_equal([float(r["w"]) for r in trace],s["winds"][0])
        np.testing.assert_array_equal([float(r["noise"]) for r in trace],s["proposal_noise"][0])
    return dict(static_cells=24,geometry_finite_ages=[1,2,3,10],contrasts=12,bootstrap_full_episodes=20000,
                natural_mode_tables=6,stress_updates=150,stress_updates_shown=35,
                max_width_abs_error=width_error,max_contrast_or_interval_abs_error=effect_error,
                max_geometry_coordinate_abs_error=coord_error)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    qa = {"sources":verify_data()}
    source_files = ["static_masks.npz","static_summary.csv","geometry.csv","stress.csv","contrasts.csv",
                    "closed_summary.csv","signals.npz"] + [f"steps_N{n}.npz" for n in HORIZONS]
    qa["source_sha256"] = {name:digest(DATA/name) for name in source_files}
    with tempfile.TemporaryDirectory() as tmp:
        fresh = Path(tmp)
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", MPLCONFIGDIR=str(fresh/"mplcache"))
        for script, options in [
            ("prepare_geometry.py", ["--out",fresh/"data"]),
            ("plot_geometry.py", ["--data",fresh/"data","--out",fresh]),
            ("plot_main.py", ["--data",DATA,"--out",fresh]),
        ]:
            subprocess.run([sys.executable,HERE/script,*options],env=env,check=True)
        filenames = ["data/geometry_vertices.csv","data/stage_test_rays.csv","data/geometry.json"]
        filenames += [f"{fig}.{ext}" for fig in FIGURES for ext in ("pdf","svg","png")]
        qa["byte_identical_sha256"] = {}
        for name in filenames:
            sha = digest(fresh/name)
            assert sha == digest(HERE/name), name
            qa["byte_identical_sha256"][name] = sha
        qa["page_checks"] = {}
        for fig in FIGURES:
            pdf = fresh/(fig+".pdf")
            info = subprocess.check_output(["pdfinfo",pdf],text=True)
            size = re.search(r"Page size:\s+([.\d]+) x ([.\d]+) pts",info)
            width, height = map(float,size.groups())
            assert abs(width-7.05*72)<.01
            arrays = []
            for label, source in [("archive",HERE),("rebuilt",fresh)]:
                base = fresh/(fig+label)
                subprocess.run(["pdftoppm","-singlefile","-r","144","-png",source/(fig+".pdf"),base],check=True)
                with Image.open(base.with_suffix(".png")) as img:
                    arrays.append(np.asarray(img.convert("RGB")).copy())
            different = int(np.any(arrays[0]!=arrays[1],axis=-1).sum())
            assert different == 0
            png = np.asarray(Image.open(fresh/(fig+".png")).convert("RGB"))
            assert np.array_equal(png[:,:,0],png[:,:,1]) and np.array_equal(png[:,:,1],png[:,:,2])
            fonts = subprocess.check_output(["pdffonts", pdf],text=True).splitlines()[2:]
            families = [row.split()[0].split("+")[-1] for row in fonts]
            assert families and all(font.startswith("STIX") for font in families), families
            qa["page_checks"][fig] = {"neutral_rgb":True,"pdf_fonts":families,"width_pt":width,"height_pt":height,"dpi":144,
                                        "different_pdf_raster_pixels":different,
                                        "raster_pixels":int(np.prod(arrays[0].shape[:2]))}
    result = json.dumps(qa, indent=2) + "\n"
    if args.report:
        args.report.write_text(result)
    else:
        print(result, end="")


if __name__ == "__main__":
    main()
