# Captions for the R2 manuscript

**Figure 1. Terminal tightening and stage geometry on the original pendulum.** A and B use the same 2,000 preregistered states (seed 861021) and the same 1,001 candidate first inputs for each of the six configurations. A counts starts with at least one certified grid action. B reports the absolute mean width, assigning each certified grid point weight 20/1,001 and averaging across all 2,000 states. Circles, squares and triangles denote S0, S1 and S2, respectively. Open markers show fixed-terminal T0, and solid markers show finite-step T1. The two tests are connected within stage and horizon. C compares the mean absolute difference between the applied input and the clipped proposal over each 150-step episode. Parentheses give the number of whole paired episodes where both methods initialized and completed, out of the same 100 attempts. Intervals are marginal 95% percentile intervals from 20,000 paired episode resamples. Each contrast has its own horizontal scale. A negative difference favors the first configuration. At horizon 10, S2T1 reduced mean intervention by 0.003029 relative to S1T1, although intervention increased in 16 of 100 paired episodes.

**Figure 2. A finite polygon for the slope relaxation and its quadratic safety test.** A shows the error hull in physical angle and rate coordinates. The point at age zero is the origin. The line segment at age one, parallelogram at age two and six vertices from age three follow the same set recursion. The dotted external curve is the limiting polygon. The labeled support direction corresponds to one of the four corner normals of the global gradient bound. B plots the fraction of nominal radius removed by each stage test along a ray of the normalized state $Q^{1/2}z$, where the unperturbed ellipse has unit radius. At $k=10$, the constructed center $z=(0,1.97)$ gives global-gradient score 1.011203 and maximum translated vertex score 0.986670, against threshold 1. The calculation establishes a stage certificate at this center. Certification of a complete plan also requires its other stages, input, operating-domain and terminal conditions.

**Figure 3. Stored-plan execution during a prescribed solver interruption.** A shows the first 35 of 150 updates for the predetermined stress run (S2T1, $N=10$, seed 862000). The angle and rate are divided by 0.5 rad and 2 rad/s. The shaded interval omits fresh searches from updates 10 through 23 inclusive. The plan accepted at update 9 supplies nine tail actions (10–18), followed by five terminal-feedback actions (19–23). A fresh certificate at update 24 resets the age. Age counts elapsed updates since the last accepted plan, including time under terminal feedback. The strip directly labels fresh, tail and terminal intervals. B counts initializations and executed fresh, tail and terminal steps from the separate uninterrupted $N=10$ evaluation, with the same 100 registered seeds and 150 updates per completed run per configuration. All 600 configuration–episode attempts initialized. No certificate loss was observed in this cohort.

## Regeneration and source checks

The corresponding vector files are `fig1_factorial.pdf`, `fig2_geometry.pdf` and `fig3_backup.pdf`. The SVGs retain live text. PNG previews use 200 dpi. All three export at 7.05 inches wide and use STIXGeneral text and STIX mathematics, with 7.6–9.5 pt labels at that width. The plots use black and neutral grays. Marker shape, fill and line style distinguish the plotted series in print. Panel C of Fig. 1 uses separate scales to resolve the three effect sizes. The values and counts in Fig. 3B use decimal integer counts so rare tail use remains visible. In Fig. 3A the time window covers the transition into terminal feedback and first recovery. The full trace also contains tail controls at later times, giving 134 fresh, 11 tail and 5 terminal steps in 150 updates.

Run from `round2/figures/` using a Python environment with NumPy, Matplotlib and Pillow. Poppler executables `pdfinfo` and `pdftoppm` are used by the QA script.

```sh
python prepare_geometry.py --out data
python plot_geometry.py --data data --out .
python plot_main.py --data ../experiment/data --out .
python check_figures.py --report figure_qa.json
```

| Figure | Data rendered | Independent readback |
| --- | --- | --- |
| 1 | `../experiment/data/static_summary.csv`, `contrasts.csv` | `static_masks.npz` and `steps_N{2,4,6,10}.npz` recover the counts, full-cohort widths and all 12 paired contrasts and intervals |
| 2 | `data/geometry_vertices.csv`, `stage_test_rays.csv`, `geometry.json` | Exact rational R1 recurrence in `../../round1/theory/hexagon.py`, finite vertices checked against `../experiment/data/geometry.csv`; maximum quadratic checked on all 721 plotted rays |
| 3 | `../experiment/data/stress.csv`, `closed_summary.csv` | Initial condition, process disturbance and proposal noise checked against `signals.npz`; six uninterrupted usage rows checked against `steps_N10.npz` |

The numerical protocol is frozen in `../experiment/preregistration.json`. For independent reproduction, the QA command above creates an empty temporary directory, regenerates all geometry data, rebuilds all nine visual files and compares bytes. It separately rasterizes both versions of each PDF at 144 dpi and counts differing pixels. Source and result hashes, dimensional checks and numerical differences are in `figure_qa.json`.
