# A predictive safety filter for a 3D RL quadrotor

**[Fly through the experiment in your browser →](https://jinnonian.github.io/cdc26-tube-demo/)**

**Paper:** [arXiv:2612.08450](https://arxiv.org/abs/2612.08450)

**Experiment code:** [`paper/`](paper/) has the code and data behind the paper's results.

[Download the flash-talk QR code](media/github-qr.png). It opens this repository, so future demo updates use the same code.

A learned waypoint policy asks a quadrotor to fly near the boundaries of its airspace. At each control update, a predictive safety filter checks whether it can accept that acceleration and still retain a feasible backup plan under bounded gusts. Switch filters to see how the same trained policy behaves with the same initial state, reference and wind.

[![Recorded three-dimensional flight trajectories and quadrotor](media/flight-preview.gif)](https://jinnonian.github.io/cdc26-tube-demo/)

The browser opens on a simulated four-rotor aircraft with attitude and motor dynamics. The ground grid extends past the geofence so you can see where a trajectory crosses the wall. The blue tube starts at **4× display radius**. Choose **1× radius** to compare its physical width with the geofence, or **Inspect tube** to read the model radius in metres. Switch to either Lipschitz filter at the same instant to compare the flight paths. The preview above shows the corresponding six-state prediction-model experiment. [High-resolution still](media/flight-preview.png).

This is the companion to **Contraction-Tightened Tube-Free Robust Predictive Safety Filter**, Jiaxun Sun and Hengyu Xue, IEEE CDC 2026 ([arXiv:2612.08450](https://arxiv.org/abs/2612.08450)). The CDC paper reports inverted-pendulum experiments, and their code is in [`paper/`](paper/). All drone results below come from this separate simulation. [Explore the original contraction-tube figure](https://jinnonian.github.io/cdc26-tube-demo/tube.html).

## What the pilot learned

The outer-loop policy observes three position errors, three velocity errors and the reference acceleration. It outputs bounded acceleration commands in world-frame x, y and z. Augmented Random Search fits nine coefficients using episodic tracking returns from a six-state flight model. The reward penalizes tracking error, velocity error and effort. It supplies no geofence penalty. Every comparison loads the same frozen checkpoint and evaluates it at each vehicle's own measured state.

On 128 held-out **policy-training evaluation** episodes, the 3D position RMSE dropped from 4.250 m for the initial zero policy to 0.887 m for the learned policy. The filter benchmark uses separate scenarios. [Policy and training loop](scripts/train_flight_policy.py) · [Weights and evaluation seeds](model/waypoint_policy.json).

## How the filters differ

| Method | What bounds the deviation from a backup plan? |
| --- | --- |
| Unfiltered RL | Executes the learned acceleration directly. |
| Contraction PSF | The ancillary feedback yields a contraction in a weighted norm. Each state and input inequality receives a scalar tightening. |
| Same-feedback Lipschitz PSF | Uses the same ancillary gain and the Euclidean induced norm to propagate a scalar radius. |
| Open-loop Lipschitz PSF | Uses feedforward backup actions and an open-loop Lipschitz bound in the weighted norm. |
| Exact-support tube MPC | Uses the known linear error dynamics and the disturbance set to calculate the directional support in each constraint normal. This is a strong reference for the linear plant. |

For the contraction filter, if $e_{k+1}=(A+BK)e_k+w_k$, $\|A+BK\|_M=\rho<1$ and $\|w_k\|_M\leq\bar w_M$, re-planning from the measurement gives

$$
\epsilon_0=0,\qquad \epsilon_{i+1}=\rho\epsilon_i+\bar w_M,\qquad \epsilon_i\leq\frac{\bar w_M}{1-\rho}.
$$

For a state face $a^\top x\leq b$, the nominal constraint becomes $a^\top\hat x\leq b-\epsilon_i\sqrt{a^\top M^{-1}a}$. An input face uses the same support formula with $K^\top a$. A robust certificate requires an admissible backup all the way to a terminal set. A fresh certificate, a stored backup step, and a physical wall violation are different events.

## Three-dimensional flight results

Each paired trial uses the same trained policy, waypoint schedule, initial condition and gust sequence for every method. Two of the six requested waypoints lie beyond the geofence. This makes the trade-off visible. A low tracking error can go hand in hand with a wall crossing. Each 16 s flight has 80 control updates. The error below is the root mean squared Euclidean distance to the moving 3D reference.

### Four-rotor rigid body

The simulator integrates translation, orientation, angular velocity and four rotor thrusts at 10 ms intervals. The outer-loop filter receives position and velocity every 0.2 s. All four filters get the same engineering margins for the inner-loop lag (0.532 m per geofence face, 0.492 m/s per velocity component and 0.180 m/s² per input component). We also run the aircraft on identical launches and wind with these margins removed. The two physical settings share the same actuator command limits.

At a prediction horizon of 12 steps (2.4 s), eight held-out flights yielded:

| Method | Flights crossing geofence | Fresh model plans / 640 updates | Tracking RMSE |
| --- | ---: | ---: | ---: |
| Unfiltered RL | 8 / 8 | — | 0.434 m |
| **Contraction PSF** | **0 / 8** | **502** | **0.885 m** |
| Same-feedback Lipschitz PSF | 0 / 8 | 0 | 5.442 m |
| Open-loop Lipschitz PSF | 0 / 8 | 0 | 5.442 m |
| Exact-support tube MPC | 0 / 8 | 501 | 0.890 m |

Both Lipschitz filters invoked their initialized hover backup throughout. The contraction filter tracked the route, using its stored plan on the remaining 138 updates. Its smallest observed clearance to the physical geofence was 4.9 cm. Geofence and per-axis speed checks use all 10 ms integration samples; the reported geofence applies to the vehicle center.

These are **empirical rigid-body results**. With the shared margins the measured one-step deviation from the six-state predictor still exceeded its wind-only bound on 572 of the contraction filter's 640 updates. Removing the margins led this filter to cross the geofence in all eight matched flights, with a worst penetration of 0.452 m. The nonlinear replay shows the forecast from the translational model. The theorem covers the six-state model under its stated disturbance bound. [Simulator and matched comparisons](scripts/rigidbody_validation.py).

### Six-state prediction model

In 24 independent paired flights at the same 12-step horizon, the contraction filter found **1,920 / 1,920 fresh certificates**, accepted 72.5% of the RL commands unchanged, and respected every constraint (tracking RMSE **0.353 m**). Both Lipschitz filters maintained a certified terminal hover (0 fresh certificates, **5.531 m**). Exact-support tube MPC also obtained 1,920 fresh certificates (**0.342 m**). Its intermediate constraints use exact directional supports; all four MPC methods share a sufficient terminal test. Unfiltered RL crossed the geofence in 24 / 24 flights.

Shortening the horizon to **9 steps** let all four filters obtain fresh certificates on every update. Tracking RMSE was 0.365 m for contraction, 0.359 m for open-loop Lipschitz, 0.388 m for same-feedback Lipschitz, and 0.357 m for exact-support MPC. The advantage over scalar Lipschitz tightening depends on the prediction horizon.

The interactive horizon sweep separately checks **144 fixed states** shared by all methods. At 12 steps, contraction admits a feasible plan at 118 states, both Lipschitz methods at 0, and exact support at 119. This count describes a common set of control problems; each closed-loop trajectory above visits its own states. [Experiment, tightening rules and QP](scripts/flight_experiment.py).

## Run locally

Open `docs/index.html` for offline playback of the recorded flights, or serve that directory locally.

```sh
python3 -m http.server 8000 --directory docs
```

Open [localhost:8000](http://localhost:8000/). To regenerate the experiment and run the numerical checks:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/train_flight_policy.py
python scripts/flight_experiment.py
python scripts/rigidbody_validation.py
python scripts/render_flight_preview.py --gif
python -m unittest discover -s tests -v
```

The browser replays the numerical outputs exported by Python. To reproduce the original tube illustration, run `python scripts/generate_demo.py` and `python scripts/render_preview.py`.

## Experiment code for the paper

[`paper/`](paper/) holds the code and the archived results behind the numbers, tables and figures of the paper and its extended version on arXiv: the inverted-pendulum experiments, the residual diagnostics of the flight study in the extended version, and the exact-arithmetic checks of the propositions.

```sh
python3 paper/verify.py
python3 -m pip install -r paper/requirements.txt
python3 paper/reproduce.py --out /tmp/cdc26-replay
```

The first command checks the archived files and the paper's headline numbers with the Python standard library alone. The last one recomputes the experiments and figures in a new directory and compares them with the archive byte for byte. On the recorded platform (macOS on ARM64) it takes under a minute. It also needs a C++17 compiler and Poppler. [`paper/README.md`](paper/README.md) maps each figure and table to its script and data, and says what to expect on other platforms.

The checks in `paper/` compare `scripts/flight_experiment.py`, `scripts/rigidbody_validation.py`, `scripts/train_flight_policy.py` and `model/waypoint_policy.json` with the hashes recorded with the archived flights. If these files change, for example after retraining the policy on another platform, those checks fail until the files match again.

## References

- Mania, Guy and Recht, 2018. The learned actor uses a compact implementation of episodic Augmented Random Search. [NeurIPS paper](https://proceedings.neurips.cc/paper_files/paper/2018/hash/7634ea65a4e6d9041cfd3f7de18e334a-Abstract.html).
- For related open-source quadrotor learning environments, see [Safe-Control-Gym](https://github.com/learnsyslab/safe-control-gym) and [gym-pybullet-drones](https://github.com/learnsyslab/gym-pybullet-drones). This repository ships its own simulation and trained policy.
