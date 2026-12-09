# Experiment code and data for the paper

This directory holds the code and the archived results behind the numbers, tables and figures of

> Jiaxun Sun and Hengyu Xue, **Contraction-Tightened Tube-Free Robust Predictive Safety Filter**, IEEE CDC 2026.
> Extended version: [arXiv:2612.08450](https://arxiv.org/abs/2612.08450).

It covers the inverted-pendulum experiments, the residual diagnostics of the flight study, and the exact-arithmetic checks of the propositions. Figure, table and appendix numbers below refer to the arXiv version. The interactive flight demo is the rest of this repository. The flight study here uses the demo's simulator, planner and trained policy in [`scripts/`](../scripts) and [`model/`](../model).

## Check and reproduce

Run both commands from the repository root.

```sh
python3 paper/verify.py
```

This checks the archive without recomputing anything. It needs only the Python standard library and takes about a second. It compares all 225 files with [`MANIFEST.json`](MANIFEST.json), checks the source hashes that were registered before the experiment was run, and compares the headline numbers of the paper with the archived data.

```sh
python3 -m pip install -r paper/requirements.txt
python3 paper/reproduce.py --out /tmp/cdc26-replay
```

This recomputes the results in a new directory and compares them with the archive. It takes under a minute on an Apple-silicon laptop and ends with `All comparisons passed.` It runs, in order:

1. the regression check of 48,048,000 certification labels against the earlier implementation,
2. the registered pendulum experiment: 2,000 static states and 100 closed-loop seeds of 150 updates, for nine methods and four horizons,
3. a replay that reconstructs every accepted plan and every executed update,
4. an independent implementation of the certification test in physical coordinates (240,240 labels),
5. the exact-arithmetic audits of the polygon family and of the age-indexed certificates,
6. the flight residual analysis, and
7. all five figures.

Besides the Python packages it needs a C++17 compiler (`c++`, or the one named by `CXX`) and Poppler (`pdfinfo`, `pdftoppm`, `pdffonts`). The comparison is byte for byte, which holds on the recorded platform. See [Other platforms and versions](#other-platforms-and-versions) for what to expect elsewhere.

## Where each result comes from

Paths are relative to `paper/extension/round2/` unless they start with `round1/`, `tables/` or `sim/`.

| In the paper | Code | Archived result |
| --- | --- | --- |
| Fig. 1, six configurations at four horizons | `figures/plot_main.py` | `figures/fig1_factorial.{pdf,svg,png}` |
| Fig. 2, error polygons and the quadratic safety test | `figures/prepare_geometry.py`, `figures/plot_geometry.py` | `figures/fig2_geometry.*`, `figures/data/` |
| Fig. 3, stored-plan execution during a planning outage | `figures/plot_main.py` | `figures/fig3_backup.*`, trace in `experiment/data/stress.csv` |
| Fig. 4, model mismatch in the flight simulations | `flight/analyze.py`, `flight/plot.py` | `flight/figures/flight_mismatch.*`, `flight/results/` |
| Fig. 5, fixed-terminal metric ablation (Appendix A) | `figures/plot_historical.py` | `figures/historical_ablation.*`, drawn from `round1/pendulum/` |
| Table I, paired differences in mean intervention | `tables/build_tables.py` | `tables/paired_table.tex`, from `experiment/data/contrasts.csv` |
| Table II, complete results | `tables/build_tables.py` | `tables/full_table.tex`, from `experiment/data/static_summary.csv` and `closed_summary.csv` |
| Paired pendulum experiments (certification kernel, filter, runner) | `experiment/kernel.cpp`, `experiment/mechanics.py`, `experiment/formal.py` | `experiment/data/`, design frozen in `experiment/preregistration.json` |
| Regression check of 48,048,000 labels (Appendix B) | `experiment/regression.py` | `experiment/historical_regression.json` |
| Independent implementation, 240,240 labels (Appendices B and D) | `review/independent_masks.py` | `review/results/independent.json` |
| Replay of accepted plans, updates and stored-plan executions (Appendix B) | `experiment/audit_replay.py` | `experiment/validation/` |
| The 3,736 pairs gained by S2 over S1 and the stage at which S1 first rejects them | `experiment/vertex_diagnostics.py` | `experiment/vertex_analysis/` |
| Finite polygon, its parameter boundary and its limit | `theory_geometry/verify_family.py`, `round1/theory/hexagon.py` | `theory_geometry/geometry_audit.json`, `round1/theory/hexagon.json` |
| Quadratic safety test, age-indexed stored plans and the terminal calculation (Appendix D) | `theory_filter/audit.py`, `theory_filter/replay_outage.py` | `theory_filter/audit.json`, `theory_filter/outage_replay.json` |
| Exact support with a shared mode history against independent histories per disturbance impulse, at $k=4$ (Appendix D) | `literature/check_switch_history.py` | `literature/switch_history_witness.json` |
| Appendix A, intervals of the two earlier 50-episode experiments | `round1/pendulum/control_single.py`, `round1/window/holdout.py` | `round1/pendulum/control_data/intervention_ci.csv`, `round1/window/holdout/summary.json` |
| Flight study: retrained policy, verified local flight records | `round1/demo/audit_demo.py`, `round1/demo/check_flight.py` | `round1/demo/verified/` |
| Rigid-body residual bound (Appendix C) | `flight/analyze.py`, derivation in `flight/TRANSFER_GATE.md` | `flight/results/terminal_gate.json`, `flight/results/checks.json` |
| Conference paper: constants, Monte Carlo sweep, availability, figure | `sim/constants.py`, `sim/run_mc.py`, `sim/availability.py`, `sim/make_figures.py` | `sim/constants.json`, `sim/results.json`, `sim/availability.json` |

The six primary configurations combine a stage certificate with a terminal test. S0 is the scalar contraction bound of the conference paper, S1 the error polygon with a gradient bound on the safety function, and S2 the same polygon with the safety quadratic tested at its vertices. T0 and T1 are the two terminal tests. The controls AT1, IT1 and XT1 are the single-metric, independent and cross-propagated bounds of Appendix A. [`extension/round2/experiment/README.md`](extension/round2/experiment/README.md) defines every method, estimator and output column.

The demo's [README](../README.md) reports 572 of 640 rigid-body updates above the predictor's disturbance bound, and the paper reports 575. The first number comes from the browser export and the second from the local solver records archived here. [`extension/round2/flight/README.md`](extension/round2/flight/README.md) explains the difference.

## Layout

| Path | Contents |
| --- | --- |
| `reproduce.py`, `verify.py` | The two entry points above |
| `requirements.txt`, `MANIFEST.json` | Recorded package versions; SHA-256 and origin of every archived file |
| `sim/` | Pendulum implementation, constants and results of the conference paper. `spec.md` is its specification |
| `extension/round1/` | Earlier experiments of the extension: exact checks (`theory/`), metric-bank design and fixed-terminal comparison (`pendulum/`), terminal ablation on the conference implementation (`original/`), two-step disturbance-history comparator (`window/`), verified flight records (`demo/`) |
| `extension/round2/` | The registered experiment of the extended version (`experiment/`), its figures (`figures/`), the flight diagnostics (`flight/`), the exact checks (`theory_geometry/`, `theory_filter/`, `literature/`) and the independent implementation (`review/`) |
| `extension/round2/REPRODUCE.md` | The guide that Appendix B of the paper refers to |
| `tables/` | Generator and LaTeX source of Tables I and II |

Most subdirectories have their own README with the method, the commands and the results.

## Running the parts separately

The scripts of the extension can be run one at a time. Almost all of them take `--out`. Give it a new directory: a script whose `--out` has a default writes into the archive, and `verify.py` then reports each changed file. For example, from the repository root:

```sh
export CDC2026_DEMO_SOURCE="$PWD" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
r2=paper/extension/round2
out=/tmp/cdc26-parts

python3 $r2/experiment/formal.py run --out $out/data                        # the pendulum experiment
python3 paper/tables/build_tables.py --data $out/data --out $out/tables     # Tables I and II
python3 $r2/figures/plot_main.py --data $out/data --out $out/figures        # Fig. 1 and 3
python3 $r2/figures/prepare_geometry.py --out $out/geometry
python3 $r2/figures/plot_geometry.py --data $out/geometry --out $out/figures   # Fig. 2
python3 $r2/figures/plot_historical.py --out $out/figures                   # Fig. 5
python3 $r2/flight/analyze.py --out $out/flight                             # flight diagnostics
python3 $r2/flight/plot.py --results $out/flight --out $out/figures         # Fig. 4
```

`formal.py run` refuses to start if a registered source or input differs from `experiment/preregistration.json`, and it accepts only a new output directory.

`CDC2026_DEMO_SOURCE` names the directory that contains the flight sources. The flight scripts check `scripts/flight_experiment.py`, `scripts/rigidbody_validation.py` and `model/waypoint_policy.json` against the hashes recorded with the archived flights (commit `cf6cf45` of this repository). If those files change later, point the variable to a checkout in which they match.

The first-round scripts run the same way. The commands are in the READMEs under `extension/round1/`, with the path changes listed [below](#relation-to-the-reproducibility-package). Their timing columns and environment fields differ between runs. With the package versions of `requirements.txt`, the other outputs agreed with the archive, apart from differences near 1e-13 in one column of `original/terminal_ablation/paired_native_seeds.csv` and in the last bit of `window/results/sensitivity_raw.npz`.

## Other platforms and versions

The archived results were computed with Python 3.10.19, NumPy 2.2.5, SciPy 1.15.3, Matplotlib 3.10.7 and OSQP 1.0.5 on macOS (ARM64, Apple clang 21). On that platform `reproduce.py` passes.

On Linux the numbers agree, but not every byte. We ran every stage on Debian 13 (ARM64, GCC 14.2, Python 3.10.22, the package versions above):

- `verify.py` passes.
- Every count is identical: the regression labels, the static counts, all closed-loop update counts and initialization failures, the 240,240 independent labels, and the flight counts. Table II is byte-identical, and so are the exact-arithmetic audits.
- The sampled disturbances differ in the last bit. The execution mode and the certificate age are identical at every closed-loop update, and about 0.5% of the updates select a different grid input. Mean interventions then differ by at most 2.1e-5 and the paired differences and interval bounds by at most 2.6e-5, so several entries of Table I differ in the fifth decimal.
- Flight residual values differ only at rounding level (below 1e-13).
- `reproduce.py` stops in `experiment/audit_replay.py`, which requires byte-identical closed-loop files. Use the separate commands above instead.

Other operating systems, compilers and package versions have not been tested.

## The conference benchmark

`sim/` is the pendulum implementation of the conference paper. `spec.md` specifies the model, the three filter variants and the three experiments. `psf.py`, `constants.json` and `availability.py` are also inputs of the extension and are covered by its registration.

`sim/requirements.txt` lists the versions used for the conference results (Python 3.9, with CVXPY for `constants.py`). The scripts take no arguments and write next to themselves: `constants.py` writes `constants.json`, `run_mc.py` writes `results.json`, `availability.py` writes `availability.json`, and `make_figures.py` writes `../src/fig_psf_results.pdf` into a directory `src/` that must exist. Run them in a copy of `sim/` so that the archive stays unchanged:

```sh
mkdir -p /tmp/cdc26-conference/src && cp -R paper/sim /tmp/cdc26-conference/ && cd /tmp/cdc26-conference/sim
python3 availability.py && python3 run_mc.py && python3 make_figures.py
```

With the package versions of `paper/requirements.txt`, `availability.py` reproduced `availability.json` byte for byte, and `run_mc.py` reproduced `results.json` except for the last bit of one entry. `constants.py` solves a semidefinite program for the metric. With CVXPY 1.7.3 its output agreed with `constants.json` to nine significant digits. The extension uses the archived `constants.json`.

## Relation to the reproducibility package

The paper's availability statement describes a reproducibility package (version R2.1, December 1, 2026) that is available on request. This directory is its experiment-code part. Every file under `sim/` and `extension/` is byte-identical to the package, except `extension/round2/REPRODUCE.md`, which is adapted to this repository. `MANIFEST.json` gives the package path of each file. `tables/` holds Tables I and II as typeset in the arXiv version, with their generator. `reproduce.py`, `verify.py`, `requirements.txt` and this README are new.

The READMEs inside `extension/` were written for the package layout. Read their paths as follows:

| In the package | Here |
| --- | --- |
| `sim/` | `paper/sim/` |
| `CDC2026_Extension_Handoff_2026-12-01/` | `paper/extension/` |
| `cdc26-tube-demo/` | the repository root |
| `verify.py` and the checksum files of the complete package | `paper/verify.py` and `paper/MANIFEST.json` |

Not included here: the manuscript sources and PDFs, including the `.tex` files that some READMEs mention (the arXiv version is the published text), the working notes of the project, and the package-wide checksum files with their verifier. For the complete package, write to the address given in the paper.
