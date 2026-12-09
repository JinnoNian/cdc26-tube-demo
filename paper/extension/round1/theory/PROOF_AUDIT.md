# Fixed-gain multi-metric safety certificates

## Scope and original formulation

The results below concern the discrete-time disturbed model, exact-state information, fixed matrices and real-arithmetic constraint tests. They give a sufficient certificate and a conditional stored-plan closed-loop theorem. The theorem applies to a restricted nominal search if every accepted sequence satisfies its constraints and the implementation stores an executable sequence. Success of a fresh search, continuous-time safety, RL policy quality and finite-precision verification of each simulated trajectory require separate evidence.

The camera-ready source in `main.tex` defines the fresh optimization in `eq:psf_opt` over **all** nominal inputs. Its objective sums a first-input discrepancy and tail-reference discrepancies. Definition 1 permits a general certified initial error for a stored plan. Definition 2 keeps the nominal tail and shifts its radius. Assumption 6 is nominal terminal invariance with the original saturated scalar tightening. Theorem 1 concerns availability of the stored plan. Remark 3 explicitly identifies the extra decision freedom needed to use the old plan as a candidate of the next online program. The numerical section instead enumerates 1,001 first actions, rolls each tail with a clipped state-feedback law and chooses the nearest certified grid point.

## Proposition 1. Simultaneous propagation and tightened constraints

Let the true and nominal systems be
\[
 x^+=F(x,v+K(x-z))+w,\qquad z^+=F(z,v),\qquad w\in W.
\]
Fix one physical set \(W\), the same \(K\) and positive-definite matrices \(M_r\). Write \(|e|_r=(e^TM_r e)^{1/2}\), \(w_r\ge\sup_{w\in W}|w|_r\). Assume convex domain \(D\), convex input set \(U\), differentiability on a neighborhood of the interpolation segments, and finite nonnegative gains satisfying, throughout \(D\times U\),
\[
 (D_xF+D_uFK)^T M_r(D_xF+D_uFK)\preceq \Gamma_{rs}^2 M_s
 \quad\text{for every }r,s .
\]
More generally the incremental inequalities themselves suffice. Exact state information permits zero fresh radii only when the fresh nominal center equals the measured state. At any center it suffices to initialize \(p_r\ge|x-z|_r\). Define
\[
 E(p)=\cap_s\{e:|e|_s\le p_s\},\qquad
 T_r(p)=w_r+\min_s\Gamma_{rs}p_s .
\]
If \(z+E(p)\subset D\), \(v+KE(p)\subset U\) and \(x-z\in E(p)\), then \(x^+-z^+\in E(T(p))\). Indeed, along the joint segment \((z+te,v+tKe)\) the induced operator from norm \(s\) to norm \(r\) is bounded by \(\Gamma_{rs}\). Integrate the differential along the segment, take the triangle inequality in the output norm, and add \(w_r\). The resulting inequalities for every \(s\) constrain the same error. Taking the smallest right-hand side preserves validity.

For a half-space normal \(a\), the computable offset is
\[
 d_a(p)=\min_r p_r\sqrt{a^TM_r^{-1}a}.
\]
Use \(d_a\) for domain/state half-spaces and \(d_{K^Tc}\) for input normal \(c\). This bounds the support of \(E(p)\) by inclusion into each ellipsoid. For \(h(x)\ge0\) use \(h(z)\ge\min_r L_{h,r}p_r\), with every Lipschitz constant valid throughout the relevant region. Domain tightening at stages \(0\ldots N\) secures membership of both ends before applying the Lipschitz estimate. Enforce safety at stages \(1\ldots N\), inputs at \(0\ldots N-1\), and initial actual safety. Induct on the stage using the one-step result.

The map \(T\) is componentwise nondecreasing. Taking \(s=r\) at each stage proves componentwise domination of the independent diagonal recursions starting at the same radii. Rescaling \(M_r\mapsto c_r^2 M_r\) maps \((p_r,w_r,\Gamma_{rs})\) to \((c_r p_r,c_r w_r,c_r\Gamma_{rs}/c_s)\) and preserves physical offsets. The recursion can also be unrolled as a minimum over paths of products of gains and sums of propagated disturbances. Its optimality is restricted to chaining one-source pairwise inequalities.

## Theorem 2. One contracting metric preserves the original backup and terminal

Suppose the bank includes the original metric \(M_0\), its gains contain \(\Gamma_{00}\le\rho<1\), and \(w_0\) is bounded by the original anchor disturbance bound \(\bar w_0\). Write \(b=\bar w_0/(1-\rho)\). An initial feasible stored plan contains the nominal states and inputs, the vector radii with \(p_{i+1}=T(p_i)\) and the stage conditions above, \(e_0\in E(p_0)\), \((p_0)_0\le b\), and \(z_N\in Z_f\). Require the original scalar anchor's domain, input and safety offsets among the bank's choices. For every \(z\in Z_f\), assume it respects the original domain and safety restrictions at radius \(b\), \(\kappa_f(z)\) respects the original input restriction at \(b\), and \(F(z,\kappa_f(z))\in Z_f\).

After applying \(v_0+K(x-z_0)\), shift \(z_1,\ldots,z_N\), shift \(v_1,\ldots,v_{N-1}\), and append \(\kappa_f(z_N)\) with its nominal successor. Copy \(p_1,\ldots,p_N\), and append \(T(p_N)\). The shifted plan satisfies the same conditions.

*Proof.* The new true initial error belongs to \(E(p_1)\) by Proposition 1. Copied stages retain their constraints and their exact recurrence values because the operator and reference are unchanged. The anchor obeys \(T_0(p)\le\rho p_0+\bar w_0\), hence its radius at each inherited or appended stage is at most \(b\). At both appended stage endpoints every required offset is at most its original anchor offset at \(b\). The input \(\kappa_f(z_N)\) is admissible with tightening, and the successor lies in \(Z_f\) with valid safety and domain tightening. This proves the shift. Starting from a feasible plan and a safe actual state, replace it only by another verified plan or execute its shift. Induction gives admissible inputs and safe sampled states for every disturbance sequence and an available length-\(N\) stored plan at each time.

The anchor also bounds every other updated radius by \(\Gamma_{r0}b+w_r\); the other diagonal gains may exceed one. With \(P_0=b\), \(P_r=\Gamma_{r0}b+w_r\) for \(r\ne0\), \(T(P)\le P\). For exact zero initial radii, monotonicity and this upper bound give convergence of \(T^k(0)\) to the least nonnegative fixed point (continuity of a finite minimum). Neither the fixed point nor its offline computation is needed for the shift proof.

For the original implementation's finite-tail replay, direct terminal control of the measured state additionally requires a robust positively invariant safe set \(X_R\), admissible terminal control on it and \(Z_f+E(p_N)\subset X_R\). Here the original \(M_0\)-ball with radius \(r\) and \(Z_f\) with radius \(r-b\) fulfill this via the anchor and triangle inequality. In this pendulum \(\kappa_f(x)=Kx\), so executing the appended nominal feedback plus tracking equals applying terminal feedback to the true state. An arbitrary nominal terminal policy has no such implication.

For a standalone retuned single-metric or set-valued comparator without the anchor among its reported stage offsets, one may maintain an auxiliary original scalar bound solely for terminal membership. It needs the same joint domain/input conditions along each executed step. For a finite replay plus direct terminal handoff this certifies entry into \(X_R\); certifying the fixed-length appended trajectory with that method's own stage restrictions additionally requires its terminal-stage restrictions or permitting the anchor to certify appended stages. Fresh short-horizon action comparisons using the same fixed \(Z_f\) remain well-defined under the common terminal guard.

### Where comparisons hold

The original full feasible sequence set is contained in the new one when its model, initial state, nominal decision space, domain conditions, original metric, original terminal and sufficient tests are kept. In a restricted grid search the same implication requires testing the **same generated nominal sequence**. The historical tail in `sim/psf.py` clips its policy using the current method's radius; changing the radius inside that generator may change a sequence before it gets tested. Freeze the tail clipping and terminal switch for the matched ablation, or include the original sequences as candidates and disclose the extra search. Under inclusion, the nearest feasible grid input at a common measured state/proposal can only have weakly smaller intervention. The original full weighted objective only ensures weak improvement in the *total* globally optimal cost. There is no induced trajectory ordering once closed-loop states diverge.

## Original pendulum. Region and exact arithmetic

The Euler model and \(K=(-15,-11)\) give
\[
 J(c)=\begin{bmatrix}1&0.1\\c/2-1.5&-0.1\end{bmatrix},
 \quad c=\cos(\theta),\quad |\theta|\le 1/2 .
\]
The induced cross norm of an affine matrix is convex in \(c\). Equivalently, for every fixed \(d\), \(d^TJ(c)^TM_rJ(c)d\) is convex. Thus the two endpoint checks suffice for every source/target pair on the entire interval. The bounds remain valid along the segment between true and nominal states by the domain and input restrictions above. The physical disturbance is a vertical segment, so \(w_r=0.01\sqrt{(M_r)_{22}}\). The safety function's gradient is linear, and its squared dual norm is convex on the box, hence attaining a maximum at a corner.

The standard-library checker treats the entries of the archived original metric in `sim/constants.json` as exact rationals. Even on the enlarged interval \([7/8,1]\), using \(\cos\theta\ge1-\theta^2/2\), it verifies positive leading principal minors and determinants of \(\rho^2M_0-J^TM_0J\) at each endpoint. Both the published \(0.902\) and an independent \(0.901\) pass. At \(0.901\) the smaller endpoint determinant is 0.0001419320. Historical runs use the published rate.

Taking \(w_0\le0.004725\), the contracted true terminal successor has radius at most \(0.901r+0.004725\), below the archived \(r=0.12232104813712485\) by at least 0.00738478. The checker bounds coordinates and feedback by their squared dual norms and bounds the quadratic barrier directly. It verifies all tightened nominal terminal conditions at the conservative anchor cap 0.04822 and \(Z_f\)'s archived radius 0.07410903919766595. An incoming error at most 0.04822 has next actual anchor error at most 0.04817122, giving a strict direct-handoff inclusion even for the archived decimal radii. These margins establish terminal geometry for the mathematical pendulum model. The original simulation uses floating-point operations, an additive feasibility tolerance and a clipped numerical fallback on an out-of-bound action. Its run counts remain numerical evidence.

## Two counterexamples with exact witnesses

1. **Backup shift versus fresh reset.** Let \(x^+=x/2+u+w\), \(|u|\le0.1\), \(|w|\le1\), \(K=0\), \(D=X=[-3,3]\), \(N=1\) and \(Z_f=[-1/4,1/4]\), with zero terminal control. The scalar cap is 2; original terminal tightening and nominal invariance hold. At \(x=0\) choose \(u=0\). Disturbance \(w=1\) gives actual state 1. A fresh one-step optimization has nominal terminal state at least \(1/2-1/10=2/5>1/4\). The shifted center remains zero with initial error bound 1 and next error bound 3/2, satisfying every stored-plan condition. Zeroing the error at this old center would violate initial consistency.

2. **A pairwise minimum can lose information already present in the bank.** Consider source balls with \(M_1=\mathrm{diag}(1,1/4)\), \(M_2=\mathrm{diag}(1/4,1)\), unit radii, and an additional Euclidean ball of radius 3. For \(A=\left[\begin{smallmatrix}1&1\\0&0\end{smallmatrix}\right]\), zero noise and Euclidean target, the pairwise propagation bound is \(\sqrt5\). Adding the two inequalities shows \((x_1+x_2)^2\le(8/5)(x^TM_1x+x^TM_2x)\le16/5\), tight at \(x_1=x_2=2/\sqrt5\). The attainable radius is exactly \(4/\sqrt5\), **20% smaller**. The same witness separates the support of an intersection from the minimum of individual supports. Conic combinations of the quadratic constraints therefore merit attention as a stronger comparator if larger examples justify them.

## Reproduce

From the project root run

```sh
python3 CDC2026_Extension_Handoff_2026-12-01/round1/theory/exact_checks.py
```

The exact rational results and human-readable decimal approximations are archived in `exact_checks.json`. The analytical merit established here is compatibility of the inexpensive propagation with the original safety mechanism and a precise limitation. Originality and an advantage over strong set propagation remain independent empirical and literature questions.

## Independent rational audit of the final three-metric bank and polygon comparator

The final selected bank and nine gains in `../pendulum/data/design.json` were checked independently of the generalized eigensolver and hull implementation. The certificate treats these decimal matrices and gains as exact. For \(\cos(1/2)\), truncating the alternating Taylor series at degree 14 gives the rational lower bound \(1253476731003223/1428329123020800\). Over the resulting slightly enlarged slope interval, all 18 endpoint matrix tests have strictly positive leading minors and determinants. The smallest determinant is \(2.95238\times10^{-12}\). Exact rational comparisons and outward-rounded square roots give domain, input and global barrier-gradient coefficients. Radii and offsets are rounded upward to multiples of \(10^{-14}\) at each computed stage.

For the strong comparator the exact incremental error satisfies \(e^+=J(c)e+(0,w)\) with an admissible scalar secant (and the derivative at zero displacement). Therefore from fresh zero, a sufficient polygon satisfies
\[
 C_{k+1}=\operatorname{conv}\{J(c_L)C_k\cup J(1)C_k\}\oplus (\{0\}\times[-0.01,0.01]).
\]
For intermediate slopes the image of each point lies on the line segment between its endpoint images, proving containment. Independent endpoint switching and convexification may enlarge this set relative to the physical nonlinear error. Linear support over each polygon gives the three half-space offsets. For the safety constraint, the dual pairing between the domain-corner gradients \((\pm4,\pm1)\) and the polygon bounds the change in \(h\) along the domain segment. Central symmetry permits evaluating only two gradient directions. The polygon uses this directional gradient bound while the banks use the minimum of per-metric global Lipschitz coefficients. For the selected bank, every metric has a positive off-diagonal entry, hence every inverse has a negative off-diagonal entry. All three attain their maximal gradient dual norm at the same orientation \(a=(4,-1)\). Allowing each of the two gradient directions to pick its best bank element before taking their maximum therefore returns the same bank barrier offset. Exchanging the order of these two operations cannot explain the observed polygon improvement for this bank.

An independent implementation uses integer lifts of the two rational endpoint maps and an exact orientation test when taking every convex hull. The vertex counts are 1, 2, 4 for stages 0, 1, 2 and exactly 6 at all stages 3 through 20. At all 21 stages and all four applied offsets, the exact enlarged-model polygon support is no greater than the independently evaluated outward-rounded cross bound. The original float polygon offsets include an inflation of \(10^{-11}\) and cover these rational values. The largest increase in any cross offset from rounding the independent upper table outward is \(3.54\times10^{-13}\).

Run from the project root:

```sh
python3 CDC2026_Extension_Handoff_2026-12-01/round1/theory/check_pendulum_bank.py
```

This re-creates `certified_margins.csv` and emits the report archived as `bank_checks.json`. Divide the CSV's integer values by \(10^{14}\). This certifies propagation and tightening for the frozen bank; floating nominal trajectories, feasibility tolerances and the continuous grid between sampled actions are outside this computation.
