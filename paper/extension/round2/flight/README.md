# Flight mismatch and transfer gate

The new analysis replays the R1 **verified** archive. The official R2 result directory is `results/`. A single frozen seed-1977 ARS acceleration policy is used. The eight original rigid-body flight seeds 8100–8107 each contribute 80 control updates and 1,600 rigid-body integration substeps, with matched starts, routes, gusts and applied-command clipping across engineering reserve settings. The guarded planning reserves are approximately 0.532 m in position, 0.492 m/s in speed and 0.180 m/s² in acceleration. The 24 six-state model seeds 4200–4223 form a **separate** baseline cohort. All figures and residual accounting here use the contraction filter at horizon 12. Independent per-flight counts for all five historical methods are retained in `per_flight.csv`.

## Reproduction

From this directory in the full project layout, use the R1 Python environment (NumPy, SciPy, OSQP, Matplotlib). The interpreter and numerical versions used here are in `results/provenance.json`. The analysis does not solve a QP. It imports the existing planner to evaluate the common terminal radius. Set `CDC2026_DEMO_SOURCE` to the archived `cdc26-tube-demo` directory if the project is extracted elsewhere. `--logs` accepts an alternate path to the R1 `round1/demo/verified` directory. The output directory supplied to the analyzer must be new.

```sh
audit_tmp=$(mktemp -d)
export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
python analyze.py --out "$audit_tmp/results"
python plot.py --results "$audit_tmp/results" --out "$audit_tmp/figures"
```

The fresh-output computation verifies SHA-256 for both simulator scripts and the stored policy. It compares every R2 per-flight residual count against the R1 verified archive, and checks recomputed translation, rotations, rotor-demand saturation, actual command clamping, the five-term signed identity, a zero-gust inverted-state witness and the matched-model wind identity. Scripts read archived files without changing them. Earlier browser-export solver differences and R1 retraining details remain recorded in the upstream R1 demo README. Historical trajectory counts are deterministic for these logged actions and gusts.

## Evidence and schema

| File | Interpretation |
|---|---|
| `DESIGN.md` | Scope and diagnostics declared before the source decomposition |
| `TRANSFER_GATE.md` | Signed residual identity, preserved augmented-state domain, outer residual bound, terminal failure, analytic hidden-state witness |
| `results/provenance.json` | Source and input log SHA-256, package versions, archival flight seeds and tolerance |
| `results/rigid_{guarded,unguarded}.npz` | Raw diagnostic arrays for eight contraction trajectories per setting |
| `results/outer_predictor.npz` | Matched-model residual norms and image defects for 24 separate predictor flights |
| `results/per_flight.csv` | R1 reproduction of 80 rigid-body episode records across five methods, with counts, peak residual and clearance |
| `results/residual_summary.csv` | Counts and physical defect distribution for the 640 contraction updates per reserve setting |
| `results/source_summary.csv` | Median, quantile 0.95 and maximum of position, velocity and image-defect norms for each signed component |
| `results/checks.json` | Held-gust identity and replay closure, peak residual, full residual vector, seed and zero-based control index |
| `results/terminal_gate.json` | Model coefficients, two-block and metric bounds, terminal thresholds and explicit upside-down witness |
| `plot.py`, `figures/flight_mismatch.{pdf,svg,png}` | Fig. 4 regenerated from the formal arrays and CSVs at 7.05 × 4.12 in. Smallest text is 7.2 pt |
| `flight.tex` | Manuscript insert with a full-width figure. Add `flight/figures/` to the manuscript graphics search path |

The first two axes of each rigid NPZ array except `sources` and `seed` are episode and outer time. `parts[e,k,s,b,a]` is the signed contribution of source `s` to position/velocity block `b` along world axis `a`. Source ordering is stored as strings in the NPZ. `residual[e,k,b,a]` and `command_clip_predictor_difference[e,k,b,a]` follow the same block layout. Distances are in metres, velocities in m/s. `effective_gust_norm` is the numerical least-squares acceleration norm using SI coordinates, `defect_m` is the physical wind-subspace identity defect norm, and `M_norm` is the six-state metric norm. For the 20 substeps in each update, `demands` and `allocated` retain all four per-rotor requested/clamped values; `thrust` is midpoint collective specific thrust; `thrust_normal`, `angular_mid` and `attitude_deg` are the midpoint body thrust axis (world), body rate (rad/s) and angular error against requested force. Original state, request, unclipped/applied action, goals, gust, mode, age and quaternions remain in the R1 NPZ files identified by SHA-256. This keeps the R2 attribution attached to the original executed path.

For the guarded original contraction run the R1 browser export reported 572 metric exceedances and the R1 verified local solve reported 575. Figure 4, manuscript and the signed source accounting consistently use 575 from the verified archive. The original R1 results, including the exact-support and other baselines, remain available in `round1/demo/README.md`.

## Result

At the guarded contraction condition 575/640 steps exceed the predictor metric bound and **640/640** have a nonzero direction defect at the R1 tolerance. Removing reserves yields 581/640 and 640/640. Geofence crossing rates change from 0/8 to 8/8 at the same preselected flight seeds. All 1,920 predictor steps satisfy the modeled wind identity to roundoff. The broad-domain residual enclosure and the single guarded flight-step witness separately rule out the original uniform-ball terminal transfer for their respective domains. The proof and diagnostic retain their stated domain and simulation scope. No training-seed generalization, hardware claim or geofence guarantee for the rigid body is inferred.
