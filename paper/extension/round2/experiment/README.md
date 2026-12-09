# R2 matched-plan pendulum experiment

The fresh static ensemble contains 2,000 states from seed 861021. The closed-loop ensemble contains 100 seeds (862000 through 862099), each scheduled for 150 steps. Each cell uses exactly the same 1,001 first inputs, original nominal rollout, $K=(-15,-11)$, vertical disturbance interval, clipping and terminal switch. A closed-loop proposal is the original noisy pendulum proposal. The separate 3D ARS experiments have their own policy and evidence.

Before generating these observations, the R2 kernel matched 48,048,000 old binary labels on the original R1 grid with zero differences. The quadratic symmetric-pair expression and a full vertex enumeration differed by at most $2.22\times10^{-16}$ over 400 historical queries at each age 0 through 10. The comparison covered one, two, four and six vertices at ages 0, 1, 2 and 3. The historical exercise, including implementation checks on R1's previously used data, is archived in `historical_regression.json`. The independent R2 design freeze, seed laws, endpoints, bootstrap indices, stopping rules and source hashes are in `preregistration.json`. Its SHA-256 is `d1a79c88102d1416ace1a50bdfff700a304ebba460da404b63a56ec4ac412936`.

## Reproduction

Use the supplied tree with the project-root `sim/` sources and handoff `round1/` frozen inputs in place, Python 3.10 with NumPy and SciPy, and a C++17 compiler. The recorded run used Python 3.10.19, NumPy 2.2.5, SciPy 1.15.3 and Apple clang 21 on ARM64. Starting in this directory, use a new destination each time.

```sh
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
work=$(mktemp -d)
python regression.py --out "$work/regression.json"
python formal.py run --out "$work/replay"
python audit_replay.py --data data --replay "$work/replay" --out "$work/validation"
```

The archived registration already exists. The runner checks its listed local source and design hashes. The regression tests each of four horizons on the R1 mask batch. It also checks 288 nearest-action solutions, complete reconstructed plans and the direct cost at degenerate early stages. The formal runner accepts only fresh output directories. The supplementary audit reconstructs every accepted plan with the original NumPy model, checks its entire horizon, audits the saved controls and ages, and compares all deterministic outputs of the two formal runs bit for bit. Online durations and timestamps vary with the host. Running the archive requires no network connection or retraining.

## Methods and accounting

- **S0** uses the original contraction metric, Lipschitz safety margin and original domain/input support. **S1** uses the physical polygon, its domain/input supports and the global gradient support safety bound. **S2** uses the same polygon and domain/input checks plus the directly evaluated translated ellipse at all symmetric vertex pairs. The bound applies to the chosen uncertain-slope convexification on the certified domain. T0 uses $r-\epsilon_\infty$; T1 uses $r-\epsilon_N$ on the same original metric ball. Both keep the fixed original $r-\epsilon_\infty$ threshold for choosing the nominal tail gain.
- The A, I and X controls use the R1 action-tuned single metric, independent envelope and cross-propagation, respectively. Their formal comparisons use T1 throughout. Zero-radius tables use exact zero. The original numerical feasibility tolerance is $10^{-9}$ in the inequality units; nonzero-age physical support rows for S1 and S2 retain the R1 $10^{-11}$ inflation. S2 uses the exact formula evaluated in binary64. The R1 directional scalar support is also numerically inflated. These tiny tolerances are implementation conventions.
- The static width estimator is $20m/1001$ for $m$ certified labels, averaged over **all** states. It counts discrete labels, including both endpoints; the extra trapezoid column weights the two endpoints by one half and multiplies by 0.02. Neither statistic assumes connected feasibility in continuous input space.
- Static evaluation checks each grid label. Online evaluation tries the grid in increasing distance from the clipped desired action and returns the first feasible complete plan, breaking ties in favor of the lower index. Each candidate uses identical nominal controls and a single scalar first-input index. Time for computing and storing the accepted nominal trajectory is included. The online implementation makes no convexity or connected-mask assumption.
- Each `fresh` action has age zero. A successful solve replaces the saved plan and its birth time. A failed fresh solve before the saved horizon applies $v_\ell+K(x-z_\ell)$ from that very plan. Once the horizon is exhausted the physical terminal action is $Kx$ after an actual terminal check. In terminal mode the age column continues to show time since the last accepted fresh plan. The natural batch tests a fresh solve at every step, so every fresh failure after initiation is an actual solver outcome. The separate diagnostic also identifies intentionally skipped solves.
- Matched differences are new minus old in episode mean absolute deviation from the clipped desired input. The inference population is the intersection of the two initialized, completed populations. Every initialized episode completed all 150 steps. Initialization failures remain in `episodes.csv` with zero applied steps and undefined mean intervention. Bootstrap intervals are marginal 95% percentile intervals using 20,000 resamples of the **whole matched episodes**. They carry no familywise multiplicity guarantee.

## Results on the registered batch

Static increments in certified action labels (out of 2,002,000 labels per configuration and horizon) and paired closed-loop differences are below. The three comparisons follow the registered order. Percentile intervals appear in brackets. The final column gives common initialized/complete counts in that same order.

| N | Label gains T1−T0 at S0 / S1−S0 at T1 / S2−S1 at T1 | T1−T0 at S0 | S1−S0 at T1 | S2−S1 at T1 | Matched counts |
|---:|---:|---:|---:|---:|---:|
| 2 | 223,776 / 0 / 0 | −0.47393 [−0.50518, −0.44413] | 0 [0, 0] | 0 [0, 0] | 62 / 74 / 74 |
| 4 | 244,574 / 1,052 / 48 | −0.31475 [−0.33067, −0.29948] | 0 [0, 0] | 0 [0, 0] | 76 / 90 / 90 |
| 6 | 219,309 / 1,839 / 94 | −0.20176 [−0.21253, −0.19108] | −0.0000513 [−0.0001128, −0.0000057] | 0 [0, 0] | 97 / 100 / 100 |
| 10 | 7,193 / 46,560 / 3,736 | +0.000071 [−0.000333, +0.000523] | −0.01531 [−0.01994, −0.01060] | −0.003029 [−0.004995, −0.001222] | 100 / 100 / 100 |

At $N=10$, S0T1, S1T1 and S2T1 certified at least one action at 1,900, 1,932 and 1,935 of 2,000 states, respectively. S2's smaller stage restriction improved the matched mean at this horizon. Sixteen of 100 episodes had larger intervention, including seed 862014 (0.821565 versus 0.811142). At $N=4,6$, the new stage test increased the static number of admissible actions without changing the observed closed-loop interventions. Every registered hierarchy check held on the static grid. At $N=10$ the secondary same-T1 contrast X−I was −0.002961 [−0.005380, −0.000619]. The R1 batches used their own frozen terminal configuration and remain separately archived.

For all six primary cells, initial failures out of 100 at $N=2,4,6,10$ were (38, 24, 3, 0) with T0 and (26, 10, 0, 0) with T1. At each horizon the three stage restrictions had the same number of initial failures on this closed-loop sample. The nine cells over four horizons produced 3,600 configuration–horizon–episode records, including 411 initial failures. There were 478,350 executed steps, including 475,430 fresh controls and 2,920 inherited actions. No natural episode used the terminal controller. Recorded safety/input/domain violation counts and certificate losses were zero in all cells; deterministic claims require the separate model and domain proof.

The independent interrupted diagnostic used the fixed first formal seed, method S2T1, $N=10$. Its 150 actions comprised 134 fresh, 11 tail and 5 terminal. During the registered skip at steps 10–23, steps 10–18 used saved controls at ages 1–9, steps 19–23 used $Kx$ at ages 10–14, and step 24 accepted a fresh plan. Fresh solves also failed naturally twice outside that window. This stress path has its own raw file and denominator.

## Runtime and raw evidence

For $N=10$, the median time for exhaustive 1,001-input evaluation and witness extraction was 0.1703, 0.1704 and 0.1865 ms for S0T1, S1T1 and S2T1. The medians for complete controller calls in the natural trajectories were 0.004292, 0.004334 and 0.004292 ms, with 95th percentiles 0.007583, 0.007252 and 0.007500 ms on 15,000 calls each. The latter measurement spans noisy proposal construction through action release or failed initialization. It excludes propagation of the simulated physical plant and file I/O. These implementation/host timings have no worst-case meaning. The independent two-pass fresh-query benchmark checks every ordered result against an exhaustive scan on the same 128 states and commands.

The median archived table-build times at horizon 10 were 0.0347 ms for S0, 1.0135 ms for S1 and 0.9749 ms for S2 (30 builds per stage). Polygon builds include rational vertices and conversion to physical row and barrier coefficients. Both polygon implementations share that work. In the supplementary profile, exact rational vertices alone took a median 0.8780 ms, floating coefficient assembly from precomputed vertices took 0.1518 ms, and reading both control-design JSONs took 0.4950 ms. These are separate timings and their medians need not add to a single-call time. R1 metric design/search and ARS training costs belong to their original evidence batches.

| Path | Content |
|---|---|
| `data/static_masks.npz` | States, grid, horizons, method ids and little-endian packed mask. Use `np.unpackbits(packed,axis=-1,count=1001,bitorder="little")`. |
| `data/static_summary.csv`, `inclusions.csv`, `static_witnesses.csv` | Absolute counts and widths, signed set comparisons and concrete state/input witnesses. `inclusion_exceptions.json` is empty for this run. |
| `data/signals.npz` | Seed ids, initial states, 150 shared physical disturbances and 150 shared policy-noise samples. |
| `data/steps_N*.npz` | Method × seed × time. `f` and `a` store the named float and integer fields, with `float_names`, `int_names` and `mode_names` in each archive. `control_time_ns` is a separate measured clock array. Logged plan birth, first-input index, state at birth and original nominal rollout reconstruct the complete candidate. |
| `data/episodes.csv`, `closed_summary.csv`, `contrasts.csv` | Every run including failed starts, aggregate denominators and matched estimates with intervals. `trajectory_order_counterexamples.csv` includes all declared pairings with deterioration beyond $10^{-12}$. |
| `data/geometry.csv`, `stress.csv` | Physical $(\Delta\theta,\Delta\omega)$ vertices for every age to 10 and the separately scheduled interruption trace. |
| `data/timing_raw.csv`, `timing.csv`, `run.json` | Raw and grouped build/fresh query timings, host and UTC timestamps. |
| `validation/audit.json`, `execution_audit.csv` | Full independent replay comparison, original-model reconstruction of all accepted plans, inherited-age membership and actual terminal checks. |
| `validation/controller_timing.csv`, `offline_timing_parts.csv` | Durations for all actual calls and all executed controls, plus separate offline profile. |

The archive records the intervention outcome and the certificate accepted by this one-dimensional fixed-rollout candidate generator. Optimization over general robust MPC policies or input sequences may admit further trajectories and has separate computational costs.

### Supplementary mechanism diagnostics

`python vertex_diagnostics.py --data data --out "$work/vertex"` replays the accepted S2-only labels with the original smooth plant and explicit physical vertices. At $N=10$ and T1, 561 of 2,000 states gain labels, including the three new fresh-feasible states. All 3,736 newly accepted witnesses pass the direct barrier at every age; their first old gradient rejection occurs at ages 1, 2, 3 or 4 (133, 715, 1,661 and 1,227 witnesses). At $N=4,6$, 39 and 59 states gain actions, respectively. In the reversal for seed 862014 the first applied actions diverge at step 25 from the same state (0.385141, 0.251581) and desired action 3.90837. S1 applies 0.24 and S2 applies 0.32. S2 saves 0.08 intervention on that step and incurs 0.010423 more per step on average over the full episode. The supplementary files in `vertex_analysis/` identify every first divergence and first rejected age. These post-run descriptions do not change the registered comparisons.
