# Reproducing the CDC 2026 extended preprint

**Public repository copy of the guide in reproducibility package R2.1 (December 1, 2026).** This tree is the experiment-code part of that package. It is published under `paper/` in <https://github.com/JinnoNian/cdc26-tube-demo>, and the extended preprint is [arXiv:2612.08450](https://arxiv.org/abs/2612.08450). The files are byte-identical to the package; `paper/MANIFEST.json` lists each one with its SHA-256. This guide is the one file adapted to the repository layout. The complete package, which adds the manuscript sources and the earlier project records, remains available by request to Jiaxun Sun at jiaxsun@ethz.ch.

The conference pendulum implementation is in `paper/sim/`. The two rounds of the extension are in `paper/extension/round1/` and `paper/extension/round2/`. The flight sources and the trained policy are the repository's own `scripts/` and `model/`; the package and several READMEs here call that directory `cdc26-tube-demo/`. The registered pendulum experiment needs no remote service access if the dependencies are installed.

Use Python 3.10.19, NumPy 2.2.5, SciPy 1.15.3, Matplotlib 3.10.7, OSQP 1.0.5, Pillow, a C++17 compiler and Poppler. The reference timing used a single native controller thread on macOS, ARM64, Apple clang 21. The figure check compares exact bytes and rasterized pixels on the archived environment. Font libraries, PDF writers and numerical libraries on other platforms can differ. Wall clocks and PDF metadata are not mathematical equality criteria.

## From a fresh output directory

Run from the repository root:

    python3 paper/verify.py
    out=$(mktemp -d)
    python3 paper/reproduce.py --out "$out/replay"

The first command uses only Python's standard library. It checks every file listed in `paper/MANIFEST.json`, the registered source hashes, the identity of the flight sources, and a defined set of headline counts.

The second command sets `CDC2026_DEMO_SOURCE` to the repository root and calls `round2/reproduce.py`. That script runs the historical regression, full new cohort, independent accepted-plan and age checks, fresh exact arithmetic checks, signed flight replay, and regenerates all four main figures and the historical appendix figure in PDF, SVG and PNG. It compares numerical data / figures with the release and emits a JSON report. All repeated work goes into the specified new directory.

`paper/tables/build_tables.py` regenerates Tables I and II of the arXiv version from `experiment/data`.

## Evidence-specific entries

Paths are relative to `paper/extension/round2/`.

| Unit | Entry | Archival output |
|---|---|---|
| New design and regression | experiment/README.md; experiment/preregistration.json | historical_regression.json and data/run.json record the freeze and run sequence |
| 2,000 static inputs and 100 paired episode seeds | experiment/formal.py run --out NEW | data/static_masks.npz, signals.npz, steps_N*.npz, static_summary.csv, episodes.csv, contrasts.csv, inclusions.csv, closed_summary.csv, stress.csv |
| Controller audit | experiment/audit_replay.py; review/independent_masks.py | experiment/validation/; review/results/; all finite masks, initial failures, recovered actions, physical dynamics, measured callback costs |
| Mechanism and causal scope | experiment/vertex_diagnostics.py | experiment/vertex_analysis/first_S1_gate.csv and first_action_divergence.csv |
| Finite family and limits | theory_geometry/verify_family.py | geometry_audit.json and explicit reachable eight-vertex counterexample |
| Age, optional terminal and outage | theory_filter/audit.py; theory_filter/replay_outage.py | audit.json; outage_replay.json |
| Switched-history distinction | literature/check_switch_history.py | literature/switch_history_witness.json |
| Pendulum figures | figures/CAPTIONS.md; figures/check_figures.py | figures/figure_qa.json, plotted data and PNG/PDF/SVG |
| Historical appendix figure | figures/plot_historical.py --out NEW | figures/historical_ablation.{pdf,svg,png} from the original R1 pendulum cohort |
| Flight and fourth figure | flight/README.md; flight/TRANSFER_GATE.md | flight/results, flight/figures; the R1 verified policy check and flight logs are in ../round1/demo/ |
| Earlier round | ../round1/pendulum/README.md; ../round1/window/README.md; ../round1/demo/README.md; ../round1/theory/ | Metric-bank design and its two fixed-terminal cohorts, exact-arithmetic checks, retrained policy and verified flight records |

`paper/README.md` maps the figures, tables and reported checks of the paper to these entries. It also lists the parts of the package that are not in this repository; some READMEs here mention those files.
