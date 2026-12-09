# Frozen-policy flight reproduction

## Source and scope

The local checkout of `cdc26-tube-demo` had a clean working tree at commit `cf6cf45627721904d146b5c0586111780f132d3f`. The SHA-256 values of the three source scripts, checkpoint, two browser datasets and original README are in [provenance.json](verified/provenance.json). All round-one outputs live here. The retraining and flights used Python 3.10.19, NumPy 2.2.5, SciPy 1.15.3 and OSQP 1.0.5. Thirteen original tests passed. The historic model/solver environment was not version-locked in this checkout.

This folder reproduces the companion demo of the original single-metric algorithm. The original conference experiment uses an inverted pendulum. The six-state flight QP chooses all future acceleration inputs independently on each axis and minimizes the distance between the first action and the RL proposal. The pendulum code fixes the continuation once a first action is proposed. No multi-metric flights were run.

## Learning evidence

The source implements model-free antithetic episodic policy search (ARS). It starts all nine gains at zero, samples parameter perturbations, ranks directions by their episodic tracking returns and updates the parameters from return differences. The frozen actor is a linear feature policy with saturated outputs. It receives position error, velocity error, and reference acceleration on each world axis. The nonlinear aircraft also has a separate, hand-specified attitude controller and thrust allocator. The RL policy supplies the outer acceleration proposal.

The original checkout stores final weights and aggregate held-out results. This audit re-ran the optimizer from zero, intercepted each evaluation without changing its outputs, and saved 73 validation records (including iteration zero), 2,304 signed perturbation evaluations and the 128 paired held-out episode returns. With training/validation/test seeds 1977/1597/7131, the best validation return occurred on update 59 of 72. The recomputed checkpoint is byte-identical to the original. SHA-256 is `d5763acf736e294b9448119b07caa4c8f25172d9f826a04419ebe7e33bee65ca`.

| Policy | Mean held-out return | 3D position RMSE (m) |
|---|---:|---:|
| Zero initialization | −908.219294 | 4.249872 |
| Frozen trained policy | −48.013765 | 0.886548 |

Held-out RMSE takes the square root after averaging squared 3D errors over episodes and times. These episodes use the training task generator. The route and seeds in the filter benchmark are separate. One training seed was reproduced.

## Model and filter

The outer six-state predictor uses three identical sampled linear axes, 0.2 s steps, bounded virtual acceleration of 3 m/s² per component and a physical 3D gust ball of radius 0.18 m/s² entering through the input matrix. The fixed contraction gain on each axis is [−3, −2]. The exact-support MPC comparator sums the directional supports of the same gust image through closed-loop linear dynamics. Both share the same sufficient invariant terminal metric-ball test around a freely selected rest anchor. The Euclidean filter shares the ancillary gain. The open-loop Lipschitz baseline uses zero in-horizon tracking gain and the common terminal hover controller. An initialized admissible terminal hover is available before a fresh QP succeeds.

The rigid body integrates translation, attitude, angular velocity and four rotor thrusts every 10 ms. Its attitude and motor lag create errors outside the predictor's disturbance set. Every filter receives the same engineering reserves under the guarded condition (0.532 m per position face, 0.492 m/s per velocity component, 0.180 m/s² per virtual input component, rounded). Guarded and unguarded comparisons start from identical offsets (+0.7 m in z), clamped outer commands, checkpoint and disturbance time series on the same benchmarks. Aircraft bodies are assessed by the center-geofence criterion. Low-level trajectory interpolation between sampled states has no safety theorem here.

## Recomputed results

There are 24 paired outer-model seeds 4200–4223 and eight paired rigid-body seeds 8100–8107. Each flight has 80 updates (16 s). The main runs cover two horizons, all five methods, and both rigid-body reserve settings, for 400 simulation executions in total. These 400 runs comprise 30 method/horizon/condition blocks with paired seeds within each setting. Two reference waypoints are intentionally beyond the geofence.

| Method, N=12 | Outer fresh / 1,920 | Outer tracking RMSE (m) | Guarded rigid fresh / 640 | Guarded rigid RMSE (m) | Rigid crossings, guard on | Rigid crossings, guard off |
|---|---:|---:|---:|---:|---:|---:|
| Unfiltered RL | — | 0.1132 | — | 0.4338 | 8/8 | 8/8 |
| Contraction | 1,920 | 0.3530 | 502 | 0.8816 | 0/8 | 8/8 |
| Open-loop Lipschitz | 0 | 5.5313 | 0 | 5.4422 | 0/8 | 0/8 |
| Same-feedback Euclidean | 0 | 5.5313 | 0 | 5.4422 | 0/8 | 0/8 |
| Exact support | 1,920 | 0.3424 | 501 | 0.8898 | 0/8 | 8/8 |

The two Lipschitz baselines at N=12 remain at their initialized terminal hover. For the outer model the exact-support comparator has lower mean action intervention than contraction (0.6437 versus 0.6678 m/s²) along each method's own trajectory. In the separate matched 144-query horizon sweep, N=9 fresh counts are contraction 117, open-loop 118, Euclidean 110 and exact 118. At N=12 the corresponding counts are 118, 0, 0 and 119; unchanged requested commands are 95, 0, 0 and 98. The entire nine-horizon sweep matches the frozen counts. Fresh plans, fallback executions and center crossings are separate events.

For guarded N=12 contraction the nonlinear simulator's closest center clearance was +0.04919 m. Unguarded contraction reached −0.45215 m. The guarded contraction one-step residual exceeded the contraction M-ball on 575/640 updates and lay outside the exact physical wind-image set on 640/640. The M-ball violation rule has an absolute numerical tolerance of 1e−7. The guard changes constraint limits, not the proved disturbance set. Zero observed center crossings on eight guarded flights gives no plant-level robust guarantee.

## Reproduction discrepancies and checks

All outer aggregate fields agree with the frozen browser export within 5.1e−8. Re-solving the nonlinear runs gives small discrepancies in six of ten method/horizon combinations in each reserve setting. For guarded N=12 contraction the frozen values were 502 fresh, 0.88459846 m RMSE and 572 updates outside its M-ball; the rerun yields 502, 0.88157801 m and 575. For unguarded N=9 exact support the archive counted 569 fresh versus 561 in this run. Per-field frozen/rerun deltas (including quantities for which RMSE agreement conceals a different control sequence) are in the three compare files. These numbers retain the simulator and solver settings of the local checkout. No stored historical result was changed.

Replaying the original exported commands and gusts without re-solving reproduces all 20 displayed rigid trajectories to a maximum absolute component discrepancy of 5.67e−8. The QP objective has curvature only in the first action. At N=12, from [0,0,2.4,0,0,0] with zero proposed acceleration, the all-zero plan and one with subsequent x-accelerations +0.1 then −0.096 have the same applied first action and objective, satisfy the terminal rest condition and the unchanged tightened constraints (largest inequality/equality excess 5e−19). This proves non-uniqueness of some globally optimal tails. It provides a mechanism for solver-dependent fallback differences. The audit does not uniquely attribute every discrepancy to a solver implementation/version or adaptive-rho setting.

Independent checks verified each realized policy proposal against the frozen actor, paired seeds, identical initial conditions and gust arrays across methods, true disturbances in the outer model and componentwise action limits. The substep clearance in the CSV is the smallest measured center clearance over 10 ms integration states. The time series for normalized model error uses 0.2 s prediction samples.

## Files and replay

| File | Contents |
|---|---|
| [flight_transfer.pdf](flight_transfer.pdf) | Vector figure. A is validation 3D RMSE over training. B shows paired minima at 10 ms by method and reserve. Each segment joins the same seed, and a negative value means the center crossed a wall. C shows contraction residuals for all eight guarded N=12 flights, normalized by the outer model bound. |
| [frozen_policy_flight.gif](frozen_policy_flight.gif) | First held-out rigid seed 8100, predefined by benchmark order. The three synchronized views show the actual logged center/attitude and route at physical arm length, played at 2× speed. Per-frame clearance is sampled at 0.2 s. The default in the historic web viewer magnifies displayed tube radii by 4×; its 1× option uses model radii. The figure and this animation apply no radius magnification. |
| [policy_check.json](verified/policy_check.json), [heldout_policy.csv](verified/heldout_policy.csv), [frozen checkpoint](verified/waypoint_policy_retrained.json) | Retraining comparison and per-episode policy-only results. Training records are `training_candidates.csv` and `training_validation.csv`. |
| [outer episodes](verified/outer_episodes.csv), [guarded rigid episodes](verified/rigid_guarded_episodes.csv), [unguarded rigid episodes](verified/rigid_unguarded_episodes.csv) | All per-flight metrics including interventions and fallback status counts. Thirty NPZ files alongside them store all control-step states, requests/actions, gusts, goal trajectories, backup ages, anchors, modes and seeds; rigid logs also store quaternions (xyzw) and unclipped commands. |
| [outer comparison](verified/outer_compare.json), [guarded comparison](verified/rigid_guarded_compare.json), [unguarded comparison](verified/rigid_unguarded_compare.json) | Recomputed summaries, differences from archived aggregates and representative-trajectory comparison. |
| [query_sweep.json](verified/query_sweep.json), [independent_checks.json](verified/independent_checks.json), [upstream tests](verified/original_tests.log) | Static state/action sweep, independent replays, equal-objective tail witness and tests. |

From the CDC2026 project root, use a Python environment with the packages in `verified/provenance.json` plus Pillow. A local copy of the recorded source revision is required; set `CDC2026_DEMO_SOURCE` if the checkout is not at `./cdc26-tube-demo`. Write reruns to a new directory. Elapsed times and solver-dependent rigid closed-loop paths may differ.

```sh
demo=CDC2026_Extension_Handoff_2026-12-01/round1/demo
run_dir="$(mktemp -d)"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
for part in provenance train outer rigid_guarded rigid_unguarded; do
    python "$demo/audit_demo.py" "$part" --out "$run_dir"
done
python "$demo/check_flight.py" --out "$run_dir"
python "$demo/plot_flights.py" --data "$run_dir" --out "$run_dir"
python -m unittest discover -s "${CDC2026_DEMO_SOURCE:-cdc26-tube-demo}/tests" -v
```

The current evidence supports a reproducible empirical transfer demonstration of the original filter and an explicit mismatch counterexample to carrying the linear-model wind assumption into the rigid plant. A formal nonlinear flight certificate, additional trained-policy seeds and multi-metric flight comparisons remain open.
