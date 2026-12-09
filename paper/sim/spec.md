# Frozen simulation specification

All quantities referenced from the paper by LaTeX label, not by rendered number.

## Plant and constraints

Discrete-time inverted pendulum (`eq:mc_sys`)

    theta+ = theta + dt*omega
    omega+ = omega + dt*(g*sin(theta) + u) + w

with `dt = 0.1`, `g = 5.0`, `|w| <= wbar = 0.01`, `U = [-10, 10]`.
Safe set from the quadratic barrier (`eq:mc_sys`)

    h(x) = 1 - (theta/0.5)^2 - (omega/2)^2 ,   X = {h >= 0}

Operating domain `D = [-0.5, 0.5] x [-2, 2]` (box, 4 halfspaces).
Disturbance enters only the second component, so `w = (0, w)` and
`wbar_M = wbar*sqrt(M_22)`, `wbar_2 = wbar`.

Jacobians: `A(c) = [[1, dt], [dt*g*c, 1]]`, `B = [[0], [dt]]`, with `c = cos(theta)`,
`c in [cos(0.5), 1]` on `D`. Ancillary/backup gain `K_f = [-15, -11]`, so

    J_K(c) = A(c) + B*K_f = [[1, 0.1], [0.5*c - 1.5, -0.1]] ,

affine in `c`.

## Metric and constants

`(M, rho)` for `eq:JK_contraction` with `K = K_f` fixed:

1. For fixed `K` and fixed `rho`, `eq:JK_contraction` is an LMI in `M`
   (Schur complement `[[rho^2*M, J^T M], [M J, M]] >= 0`). The smallest `rho`
   follows from bisection on `rho` with one SDP per step. Joint synthesis of
   `(K, M)` would be bilinear and is not attempted.
2. Verification on `D x U`: for fixed `M, rho` the set
   `{J : ||M^{1/2} J M^{-1/2}||_2 <= rho}` is a norm sublevel set, hence convex.
   `J_K(c)` is affine in `c`, so satisfaction at `c = cos(0.5)` and `c = 1`
   implies satisfaction on the whole interval. A dense grid in `c` is evaluated
   only as a numerical sanity check, never as the certificate.
3. Normalisation `tr(M) = 1` fixes the representation only: under `M -> aM`,
   `wbar_M` and `eps_inf` scale by `sqrt(a)` while the support factors
   `||M^{-1/2} a_j||_2` scale by `1/sqrt(a)`, so the *physical* offsets
   `eps * ||M^{-1/2} a_j||_2` are scale invariant. What matters is the shape of
   `M`; `cond(M)` is reported.
4. Secondary selection (explicitly NOT a single convex program, since the
   physical offsets contain products `sqrt(M_22)*sqrt(a^T M^{-1} a)/(1-rho)`):
   for each `rho` in `{0.902, 0.905, 0.91, 0.92, 0.95}` three convex candidate
   problems are solved (plain feasibility; minimise `M_22`; maximise `lambda_min`
   subject to `M <= I`), all physical quantities are then evaluated for every
   candidate, and the candidate maximising the terminal margin `r - eps_inf` is
   selected. Every candidate is re-verified against the vertex LMIs.
   The bisection infimum for this `K_f` is `rho* = 0.900`, which is attained only
   on the boundary (zero PSD margin), so the reported rate is the smallest clean
   value above it. The `min_M22` surrogate is retained in the search but is
   always rejected here: it drives `cond(M)` above `10^3` and inflates
   `L_h^M`, illustrating that minimising `wbar_M` alone is the wrong objective.

Selected values (`constants.json`): `rho = 0.902`,
`M = [[0.7768, 0.2747], [0.2747, 0.2232]]`, `cond(M) = 8.09`,
`wbar_M = 4.72e-3`, `eps_inf = 0.0482`, `L_h^M = 8.175`, `L_h^2 = 4.123`,
`L_F = 1.2316`, `L_{K,2} = 1.4650`, `d = (1.510, 2.816)`, `g = 23.39`,
`g_2 = 18.60`, `r_D = 0.3312`, `r_U = 0.4276`, `1/L_h^M = 0.1223`.
Vertex check: induced norms `0.8940`, `0.9000`; PSD margins `3.16e-3`,
`8.0e-4`; a 2001-point grid in `c` attains the same maximum.

Per-metric constants (the three curves do NOT share one error geometry):

| quantity | proposed / B1 (metric `M`) | B2 (Euclidean) |
| --- | --- | --- |
| growth constant | `rho` (proposed), `L_F` (B1) | `L_{K,2} = max_c sigma_max(J_K(c))` |
| disturbance bound | `wbar_M = wbar*sqrt(M_22)` | `wbar_2 = wbar` |
| barrier Lipschitz | `L_h^M = max_D ||M^{-1/2} grad h||_2` | `L_h^2 = max_D ||grad h||_2` |
| domain support factor | `d_j = ||M^{-1/2} (H_x)_j^T||_2` | `||(H_x)_j^T||_2` |
| input support factor | `g_j = ||M^{-1/2} K_f^T (H_u)_j^T||_2` | `||K_f^T (H_u)_j^T||_2` |

`L_F = max_c ||M^{1/2} A(c) M^{-1/2}||_2` (B1 is granted the same `M` as the
proposed method, which favours the baseline). `grad h` is linear in `x`, so
`||M^{-1/2} grad h(x)||_2^2` is a PSD quadratic form and its maximum over the box
`D` is attained at a vertex: both `L_h` values are closed-form.

## Terminal ingredients (two sets)

`kappa_f(x) = K_f x`, applied verbatim in `psf.py` (no saturation), matching the
paper and the invariance proof exactly. Input admissibility of the terminal mode
is not enforced by clipping but *guaranteed* by the closed-form inclusion
`K_f X_R subset U` (`r <= r_U`) and additionally *monitored*: any step with
`|u| > umax` is counted as an input-admissibility violation, and that counter is
`0` in every run reported here.
Because `F(0,0) = 0`, `D` and `U` are convex,
`0 in D` and `K_f*0 = 0 in U`, the mean-value argument of `Lemma 1` applied to the
segment from `0` to `x` gives `||F(x, K_f x)||_M <= rho ||x||_M` for every `x`
with `x in D` and `K_f x in U`.

* `X_R = {x : ||x||_M <= r}` is the terminal set used by the **true** state.
  Robust positive invariance for `x+ = F(x, K_f x) + w` is *guaranteed whenever*
  `rho*r + wbar_M <= r`, i.e. `r >= eps_inf`. This is sufficient, not necessary:
  it comes from the contraction upper bound `||F(x,K_f x)||_M <= rho ||x||_M`,
  and no necessity claim is made.
* `r_max = min(1/L_h^M, r_D, r_U)` with `r_D = min_j (h_x)_j / d_j` and
  `r_U = min_j (h_u)_j / g_j`, which respectively give `X_R subset X`
  (from `h(x) >= 1 - L_h^M ||x||_M`), `X_R subset D`, and `K_f X_R subset U`.
  All closed form; no grid.
* **Existence gate**: `eps_inf < r_max` must hold. If it fails, the selected
  `(M, rho, K_f)` does not support this terminal construction and the selection
  step is repeated; the simulation is not run.
* `r = r_max`.
* `Z_f^P = X_R (-) E_{eps_inf} = {||x||_M <= r - eps_inf}` is used as the set
  `X_f` of `eq:terminal_tight_invariance`; the proposed method always imposes the
  **fixed** terminal constraint `x_N in Z_f^P`. The four conditions of
  `eq:terminal_tight_invariance` hold in closed form for `Z_f^P` given
  `r <= 1/L_h^M`, `X_R subset D`, `K_f X_R subset U`, so `Theorem 1` applies
  verbatim to the proposed method.
* Baselines use horizon-dependent terminal sets: B1 uses
  `{||x||_M <= r - eps_N^{B1}}`; B2 uses the **sufficient closed-form inner
  approximation** `{||x||_M <= r - eps_N^{B2} * sqrt(lambda_max(M))}`, which
  satisfies `{...} subset X_R (-) B_2(eps)` but is not equal to it. These sets
  shrink as `N` grows and can become empty, in which case no plan exists for that
  horizon at all and this is recorded.
* The parameterised advance condition (`T(eta) -> T(rho*eta + wbar_M)` for all
  `eta in [0, eps_inf]`) is NOT needed here: the protocol re-anchors at every
  step and never re-certifies a shifted plan, and the proposed method uses the
  fixed set `Z_f^P`. The handoff only needs the one-shot implication
  `x_N in X_R (-) E_{eps_N}` and `||e_N||_M <= eps_N` imply `x_N in X_R`.

## Certification (restricted parameterisation)

For a candidate first input `u` at state `x_t`: `x_0 = x_t`, `eps_0 = 0`,
`u_0 = u`, `x_{i+1} = F(x_i, u_i)`, `eps_{i+1} = alpha*eps_i + wbar_*`, and for
`i >= 1` the **two-phase nominal tail policy**

    u_i = clip( K_f x_i     if ||x_i||_M <= r_term ,
                K_plan x_i  otherwise ,   to U_tight(eps_i) )

with `K_plan = [-30, -14]`. Rationale: the plan's tail inputs are free decision
variables in `eq:psf_opt`, only the *terminal* policy must be `kappa_f = K_f`.
`K_plan` reaches the terminal ball faster than `K_f` (so short horizons are not
artificially infeasible), and switching to `K_f` inside the ball makes the tail
stay there, because `||F(z,K_f z)||_M <= rho ||z||_M`; feasibility is then
monotone in `N` once the ball is reached. Clipping to `U_tight(eps_i)` (to `U`
for B1) enforces the input restriction by construction, so only the barrier, the
domain and the terminal constraints can fail. This is a **restricted
parameterisation** of `eq:psf_opt`: feasibility of the restriction implies
feasibility of `eq:psf_opt`, so the guarantees are inherited and the only cost is
conservatism. Growth constants:

* proposed: `alpha = rho`, `wbar_* = wbar_M`, metric `M`;
* B1: `alpha = L_F`, `wbar_* = wbar_M`, metric `M`;
* B2: `alpha = L_{K,2}`, `wbar_* = wbar_2`, Euclidean.

Accepted iff, in the method's own geometry,

* `u_i in U` for `i = 0..N-1`;
* `u_i in U_tight(eps_i)` for `i = 0..N-1` � **B1 has no input tightening**
  (`K = 0`, so its input-error support factor is zero and the constraint is just
  `u_i in U`);
* `h(x_i) >= L_h*eps_i` for `i = 1..N`;
* `x_i in D_tight(eps_i)` for `i = 0..N` (index 0 included, `eq:psf_dtight`);
* terminal: `x_N` in the method's terminal set above.

Certifiable set: uniform grid on `U` with `du = 0.02` (1001 candidates),
feasibility tolerance `1e-9`. The reported **measure** of the certifiable set is
`|U| * (#certified / #grid)`, not `max - min`, because the set may be
  disconnected; the number of connected components is also recorded (the maximum
  observed anywhere in the study is 3, at `N = 2`).
Filter output: the certified candidate closest to `u_prop` (grid projection).

## Unified fallback protocol

Stored plan `Pi` (nominal states/inputs/margins) and tail pointer `j`.
At every `t`:

1. measure `x_t`, draw `u_prop = sat_U(K_rl x_t + sigma*xi_t)` with
   `K_rl = [-8, -5]`, `sigma = 6`;
2. attempt re-anchored certification at `x_t` (`x_0 = x_t`, `eps_0 = 0`);
3. success: store the plan of the selected `u`, set `j = 0`, apply `u_t = u_0`;
4. failure (**fresh-certificate failure**; the stored plan is still a valid
   certificate): `j <- j + 1`;
   * `j <= N-1`: apply `u_t = u_j + K_f (x_t - x_j)` from the stored plan
     (B1: `u_t = u_j`, no feedback, consistent with its open-loop recursion);
   * tail exhausted: if `||x_t||_M <= r` apply `u_t = K_f x_t`
     (terminal mode, permanently safe by RPI of `X_R`; admissible because
     `K_f X_R subset U`, never clipped);
     otherwise record a **certificate loss** and terminate the rollout.
5. counters: fresh-certificate failures, tail steps, terminal steps,
   certificate losses (theoretically zero), plus first-loss time.

`certificate loss` is reserved for the event above. A failed fresh optimisation is
NOT a certificate loss and is never reported as one.

## Experiment 1: closed-loop Monte Carlo (`run_mc.py`)

* Horizons `N in {3, 4, 5, 6, 8, 10, 12, 14, 16, 20}`.
* 50 rollouts, `T = 150` steps each.
* Seeds: rollout `k` uses `numpy.random.default_rng(1000 + k)` to draw the
  initial state, the disturbance sequence `w_t ~ U[-wbar, wbar]` and the policy
  noise `xi_t ~ N(0,1)`. The same sequences are reused for every method and every
  horizon (paired comparison).
* Initial state: normalised radius `q ~ U[0.2, 0.6]`, phase `phi ~ U[0, 2pi)`,
  `theta = q*0.5*cos(phi)`, `omega = q*2.0*sin(phi)`, so `h = 1 - q^2 > 0`.
* Metrics per (method, horizon): fresh-certificate failure rate, mean
  `|u_applied - u_prop|`, mean certifiable-set measure (empty steps counted as
  zero), safety violations as raw counts `#{h(x_t) < 0} / #steps`, domain and
  input-admissibility violations. Steps after a certificate loss are excluded
  from every denominator; the number of rollouts without an initial certificate
  is reported separately (a rollout that cannot start is not counted as a loss).
* Violations are not assumed to be zero; the panel is kept or dropped only after
  the run.
* Outcome: `0` violations, `0` losses and `0` fresh-certificate failures
  everywhere. The last item is an **empirical** observation about this sampled
  regime and is *not* implied by Theorem 1: the shifted plan of Lemma 3 is
  anchored at the previous prediction with a nonzero initial margin, so it is not
  a candidate for the re-anchored problem (`x_0 = x_t`, `eps_0 = 0`) unless
  `x_0` is made a decision variable, as noted in Remark 3. What the theory does
  guarantee is availability of the stored plan. Consequently the horizon effect
  shows up in whether a certificate exists at all rather than in failures along a
  rollout, which is why Experiment 2 exists. B1 for `N >= 10` and B2 for
  `N >= 6` have no initial certificate in `50/50` rollouts.

## Experiment 2: certificate availability (`availability.py`)

Because Experiment 1 self-selects benign states, the same certification problem
is solved at a fixed sample of `2000` states (`default_rng(7)`,
`q ~ U[0.10, 0.95]`), identical for all methods and horizons `N = 2..20`.
Reported: fraction of states admitting a certificate, mean certifiable measure,
number of connected components. Outcome: the proposed method rises monotonically
and saturates at `96.0%` / measure `16.4` for `N >= 10`; B1 peaks at `76.0%`
(`N = 6`) and is identically zero for `N >= 10`; B2 peaks at `58.7%` (`N = 2`)
and is identically zero for `N >= 6`.

## Experiment 3: fallback stress test (`run_mc.py`)

The online certification is skipped with probability `p in {0, 0.3, 0.7, 1}`
(solver timeout; `t = 0` always certifies), which forces execution of the stored
tail and of the terminal handoff. Run at `N = 10` (proposed), `N = 6` (B1),
`N = 3` (B2). Outcome at `p = 1`: exactly `N-1` tail steps per rollout followed
by permanent terminal operation (proposed: `450` tail, `7000` terminal steps),
with `0` violations, `0` input-admissibility failures and `0` certificate losses
out of `7500` steps, for all three variants.
