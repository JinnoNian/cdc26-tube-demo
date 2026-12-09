# Matched first-action certification on the original CDC pendulum

**Verdict.** Cross propagation changes 3,145 of the 2,002,000 state–action decisions relative to independent propagation at ten steps, adding three states with a certified action. At 2, 4 and 6 steps their masks are identical. The 50-episode comparison resolves an improvement over the published metric in mean action correction. The interval comparing cross propagation with independent propagation includes zero. A polygonal reachable tube certifies a larger action set with the same online implementation and has lower mean closed-loop correction. The experiment supports a secondary ablation and a stronger reproducibility benchmark.

## Model and common plan

The source imports come from the project’s original `sim/psf.py`, `sim/availability.py` and `sim/constants.json`. Their hashes are in `sources.sha256`. Discrete time step 0.1, gravity coefficient 5, physical disturbance $(0,w), |w|\le 0.01$, angle and velocity limits 0.5 and 2, input limit 10. The safety function is $1-(\theta/0.5)^2-(\omega/2)^2$. Fresh plans start at the measurement with zero error. Every grid action induces one common nonlinear nominal rollout. The tracking and terminal gains are both $(-15,-11)$. The nominal approach gain is $(-30,-14)$. The switch to the terminal gain uses the original nominal terminal radius in the original metric, 0.07410903919766595. Tail clipping uses the original time-indexed input margin for every variant. Each variant independently tests the *actual proposed nominal inputs* against its own margins. Both clipping and the gain switch would otherwise change the plan mapping and confound the mechanism.

A common terminal module guards $\|e_N\|_{M_0}\le\bar w_{M_0}/(1-0.902)$ irrespective of the stage method. The measured terminal state is then inside the original robust invariant ball of radius 0.12232104813712485. This module uses validity of the common tracking dynamics and prior stage/domain certificates. Replaying a stored plan keeps its recorded nominal state and time index.

For the error dynamics the sine secant on the convex angle interval belongs to $[\cos(0.5),1]$. The matrix is $J(c)=\left[\begin{smallmatrix}1&0.1\\0.5c-1.5&-0.1\end{smallmatrix}\right]$. Induced matrix norm convexity gives the maximum at one of the two endpoints. Both common physical endpoints, the frozen metrics, the source/target ordered gains and their numerical slack are in `data/design.json`. The disturbance conversion is $0.01\sqrt{M_{22}}$. For the barrier use the worst dual support of the four corner gradients $(\pm4,\pm1)$ in the certified box; certify domain membership before using the gradient bound. All variants use this same gradient argument.

The strong comparator evolves $P_{k+1}=\mathrm{co}(J_-P_k\cup J_+P_k)\oplus W$. This is the exact convex-hull recursion of the freely switching secant inclusion in exact arithmetic and is an outer tube for the nonlinear pendulum. Directional supports supply its two box margins, input margin and gradient bound. Six vertices suffice from step 3 through 20. The independent exact-rational calculations in `../theory` check the floating implementation and all 18 metric-pair endpoint LMIs. The historical grid comparisons retain the source tolerance $10^{-9}$. The abstract stage inequalities and their outward certification have separate evidence from floating acceptance decisions.

## Baselines and tuning

- **Original** uses the frozen paper rate 0.902, metric and stage margins. The separate ablation `original_exact_rate` recomputes the endpoint rate for the same metric. Its N=10 count remains 1,919; its legacy mean width increases from 16.317932 to 16.318681.
- **Margin-tuned single** minimizes a predeclared sum of normalized angle/rate/input/barrier margins over steps 1–20. Normalize by 0.5, 2, 10, and 1. The search evaluates 1,289 candidate entries from a bounded two-parameter SPD shape grid plus the original and Euclidean shapes. Matrix entries, all scores and the winning ID 793 are saved. This objective emphasizes small aggregate margins. Under fixed clipping its larger tracking-input margin can reject many saturated tails.
- **Action-tuned single** uses the same 1,289 entries. Choose the metric maximizing total certified actions for 192 independent design states (seed 71239), a 101-point subset of the physical action grid and horizons 4, 10, 20. Lowest index breaks ties. ID 674 is selected before evaluation on the 2,000 paper states. It is included because the margin surrogate severely undersells single-metric control performance. This finite search establishes no global single-metric optimum.
- **Independent / cross** use the exact same three metrics. Start from the original and margin-tuned metric; add the candidate minimizing the cross-propagated aggregate margin using the same dictionary. There are 1,289 single evaluations and 1,289 additional bank evaluations. Both bank variants use the same directional envelope and diagonal gains. Only the cross variant uses the off-diagonal gains.
- **Polygon** and the matched Euclidean rate ablation share the same plan and terminal rule. The matched Euclidean row is distinct from the historical method B2, which uses a different terminal rule. A separate end-to-end tube MPC free to redesign later nominal inputs would answer a different comparison question.

## Evaluation

All test methods enumerate the same 1,001 actions at spacing 0.02 at each of the 2,000 original seed-7 states. The historical convention is $20n/1001$; `width_trapezoid` instead uses half weights at the endpoints and full interior weights. Columns below use the trapezoidal convention. A mask with no accepted actions means that this grid and specified plan family produced no certificate.

| Method | N=4 states / width | N=10 states / width | N=20 states / width | N=10 executed mean correction, 50 × 150 |
|---|---:|---:|---:|---:|
| Original | 1252 / 7.60238 | 1919 / 16.31956 | 1919 / 16.39674 | 0.361425 |
| Action-tuned single | 1252 / 7.60685 | 1929 / 16.45133 | 1929 / 16.61212 | 0.349941 |
| Independent | 1252 / 7.60840 | 1933 / 16.48919 | 1933 / 16.68940 | 0.347499 |
| Cross | 1252 / 7.60840 | 1936 / 16.52062 | 1936 / 16.76922 | 0.345924 |
| Polygon | 1252 / 7.61062 | 1940 / 16.56072 | 1940 / 16.85227 | 0.339289 |

The margin-tuned single obtains only 1,682 certificates and mean width 8.07948 at N=10. The bank comparisons retain it and the separately action-tuned single. The end-to-end runs use the historical stochastic proposal $\mathrm{clip}((-8,-5)x+6\xi)$, independent standard normal innovations and bounded velocity disturbances; this policy has no training claim. Initial conditions, innovations and disturbances are paired by episode. Realized trajectories may diverge under different applied controls. All 50 episodes per method complete. Polygon uses five stored-tail steps among its 7,500 decisions; the remaining methods always find a fresh plan in these episodes. No observed input or safety violation occurred. Robustness arguments rely on the model assumptions, domain and certificates.

| Paired contrast in 150-step mean correction at N=10 | Difference | 95% paired bootstrap interval |
|---|---:|---:|
| Cross − original | −0.01550 | [−0.02369, −0.00718] |
| Cross − action-tuned single | −0.00402 | [−0.00835, 0.00054] |
| Cross − independent | −0.00157 | [−0.00487, 0.00139] |
| Cross − polygon | +0.00664 | [0.00361, 0.01057] |

Intervals use 20,000 paired episode bootstrap draws, percentile endpoints, seed 61328 and no multiple-testing adjustment. In a separate 12 × 60 exploratory sample with 100% interruption after initial acceptance, all methods complete 108 stored-tail and 600 terminal steps. All 108 stored-tail errors were nonzero. `backup_audit.csv` replays actual inputs and dynamics, checks the original anchor, mode-specific error and terminal membership. At N=4, two of 12 initial states have no certificate for each primary method; these are visible in `data/closed_summary.csv`.

Nested refinements to 0.01 and 0.005 preserve every original-grid decision at N=2,10,20. At N=10 the finest grid finds 1,941 polygon states, versus 1,940 on the original grid. The other principal counts at N=10 remain unchanged. Cross-minus-independent mean width is 0.03135 on the finest grid. The empirical grid-refinement changes give sensitivity to these three grids; a rigorous continuous-measure error bound would require additional within-cell analysis.

**Cost.** In 384 interleaved warm online calls per method at N=10 (128 identical states, three passes each), the median time ranges from 0.362 to 0.366 ms and the 95th percentile from 0.388 to 0.397 ms. Timings include common grid enumeration, closest-action selection and construction of the accepted backup when available. They exclude file I/O and offline design. At N=20 the median offline table construction costs 0.075 ms for cross and 0.735 ms for the generic hull code with each frozen design. Both use precomputed tables during control. `timing/timing_raw.csv` records every sample, including empty-grid queries. CPU timings vary across runs and hardware; no online speedup claim follows from these data.

## Reproduction and evidence

Start in this directory inside the project or the delivered evidence tree, with original `sim/` in a parent. The scripts require Python, NumPy, SciPy and Matplotlib. Use an empty target to preserve prior results.

```sh
export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1
export MPLCONFIGDIR=/tmp/cdc26-mpl
python compare.py --out rerun/data
python control_single.py --data rerun/data --out rerun/control
python grid_audit.py --data rerun/data --control rerun/control --out rerun/grid_audit.csv
python validate_backup.py --data rerun/data --out rerun/backup_audit.csv
python timing.py --data rerun/data --control rerun/control --out rerun/timing
python plot_results.py --data rerun/data --control rerun/control --out rerun/figures
```

| Evidence | Contents |
|---|---|
| `data/design.json`, `control_data/fit.json` | Metric bank and tested scores, control-fit objective and counts, numerical environment |
| `data/margins.csv` | Four required margins, seven stage methods and all steps from 0 to 20 |
| `data/paired_masks.npz`, `control_data/single_masks.npz` | Every first-input acceptance bit, order and original test states. Use `np.unpackbits(...,axis=-1,count=1001)` |
| `data/first_actions.csv.gz`, `control_data/first_actions.csv.gz` | Counts, widths and common-proposal projections per test state and horizon |
| `data/closed_loop.csv.gz`, `control_data/closed_loop.csv.gz` | Measured/next states, disturbances, proposal noise, proposed/executed actions, mode and timing per step |
| `control_data/paired_episode.csv`, `control_data/intervention_ci.csv` | 50-seed aggregates and paired bootstrap intervals |
| `grid_audit.csv`, `backup_audit.csv`, `timing/` | Discretization, forced fallback replay and computation |
| `figures/pendulum_control.pdf`, `figures/pendulum_margins.pdf` | Vector figures drawn by `plot_results.py` from saved CSVs |
