# Rigid-body transfer on the archived flight simulator

This proof concerns the real-arithmetic discrete midpoint implementation in `cdc26-tube-demo/scripts/rigidbody_validation.py`. The planner observes only position and velocity. Hidden variables are orientation, body angular velocity and four rotor specific thrusts. Measured center clearance uses the simulated 10 ms endpoint positions. The theorem here establishes a residual bound on a broad preserved domain and tests whether the existing scalar terminal construction can use it. It does not establish plant or hardware geofence safety.

## Exact substep accounting

Write the sampled translation in two spatial blocks. In the predictor one axis has $A=\left(\begin{smallmatrix}1&0.2\\0&0.96\end{smallmatrix}\right)$ and $B=(0.02,0.2)^T$. The spatial product with $I_3$ is implicit. The observed residual is $r=x^+-Ax-Bu$. Use the applied command after component clipping to $[-3,3]$ m/s². This clamp and the physical gust are identical rules in the two reserve conditions. The outer command and gust are held for $m=20$ substeps of $h=0.01$ s. With drag rate $\gamma=0.20$ s⁻¹ define

$$
\beta=h(1-\gamma h/2),\quad \alpha=1-\gamma\beta,\quad
D=\begin{pmatrix}1&\beta\\0&\alpha\end{pmatrix},\quad
G=\begin{pmatrix}h^2/2\\\beta\end{pmatrix},\quad L_j=D^{m-1-j}G .
$$

On a substep with midpoint specific force $f_j$ (including gravity and gust, before drag),
$v_{\rm mid}=v+(h/2)(f_j-\gamma v)$.
Substitution in the implemented position and velocity updates gives $x_{j+1}=Dx_j+G f_j$ exactly. Thus $x^+=D^mx+\sum_{j=0}^{m-1}L_jf_j$.

Let $F=u+g e_z$, $n_j$ be the initial body thrust axis and $\bar n_j$ the midpoint axis on the realized substep. Let $d_j=n_j^TF$ be the requested collective thrust, $c_j$ the sum of the four allocated demands after clipping, and $t_j$ the sum of actual midpoint rotor thrusts. Define the three force terms
$$
o_j=\bar n_jd_j-F,\qquad a_j=\bar n_j(c_j-d_j),\qquad m_j=\bar n_j(t_j-c_j).
$$
Their vector sum is $\bar n_jt_j-F$. If $w$ is the held acceleration gust, the complete signed identity is
$$
r=\sum_j L_j o_j +\sum_j L_j a_j +\sum_j L_j m_j
+(D^m-A)x+(\sum_j L_j-B)(u+w)+Bw .
$$
Terms in this expression use the same executed hidden-state history. For instance allocation can also affect later attitudes. This accounting attributes the immediate collective thrust discrepancy conditional on that history. It does not estimate independent causal responses to removing saturation, changing the attitude controller or changing motor time constants. The two coefficient differences are reported jointly as “drag / step”. The last term is the original predictor wind. The sum of the five vectors is checked sample by sample. The contribution norms and their separate percentiles are descriptive and can give different rankings from signed sums.

Using an unclamped $u_{\rm raw}$ in the prediction changes the residual by $B(u-u_{\rm raw})$. Since $B_1/B_2=0.1$ s, neither this increment nor any $Bw$ changes $r_p-(0.1~\mathrm{s})r_v$. Membership in the original wind set requires this defect to vanish and the implied acceleration to have Euclidean norm at most 0.18 m/s². The R1 numerical checker uses an SI-coordinate least-squares projection, its orthogonal remainder norm with absolute tolerance $10^{-7}$, and the same tolerance on the projected acceleration magnitude. The dimensional defect above is shown in metres; its zero set is independent of the choice of weighting for a least-squares projection.

## Six-state residual bound and its invariant domain

Assume per-component applied input bounded by $3$ m/s², gust norm bounded by $0.18$ m/s², initial rotors in $[0,6]^4$, initial $R\in SO(3)$, finite angular velocity and unrestricted position. Updated rotor values are convex combinations of the old values and clipped rotor demands because the lag factor lies strictly between zero and one. The midpoint collective belongs to $[0,24]$. Orientation remains in $SO(3)$ by multiplication with a rotation. The simulator's angular update maps any finite real angular velocity and bounded moments to a finite real angular velocity at each finite iteration. Thus
$$
\|f_j\|_2\le F_{\max}=24+9.81+0.18=33.99 .
$$
The Euclidean speed ball $\|v\|_2\le V=F_{\max}/\gamma=169.95$ m/s is invariant, since $\|v^+\|_2\le\alpha V+\beta F_{\max}=V$. No condition on position or angular velocity magnitude is needed for this uniform translational bound. In particular, the domain whose invariance was just proved is much broader than the admissible geofence/flight-speed set.

The position column of $D^m-A$ is zero. Every entry of $L_j$ is nonnegative. Write $b\in\{p,v\}$ and $U=3\sqrt3$. By the triangle inequality, on the entire preserved domain,
$$
\|r_b\|_2\le R_b=|(D^m-A)_{b,2}|V+\left(\sum_j L_j\right)_b F_{\max}+B_bU .
$$
This produces $(R_p,R_v)=(1.4456184962~\mathrm m,7.8372304846~\mathrm{m/s})$ rounded upward. The per-axis metric gives
$$
\|r\|_{M\otimes I_3}\le\sqrt{R^T|M|R}\le6.411.
$$
Here $|M|$ denotes entrywise absolute values. It follows directly by applying Cauchy–Schwarz to the cross term $2M_{12}r_p^Tr_v$.

The original scalar terminal rule uses a common hover metric ball and the wind-induced per-step radius $w_M$. It requires $w_M/(1-\rho)\le r_T$. This construction yields $w_M/(1-\rho)=30.3724$ using the unrounded bound and the fresh $N=12$ radius $w_M(1-\rho^{12})/(1-\rho)=28.6068$. Guarded and unguarded admissible terminal radii are respectively 0.903116 and 0.960763, set by the simulator's planning constraints. Even the first fresh contraction radius exceeds either available terminal radius. The horizon-12 gate therefore fails before initialization at hover and along any slow nominal route. The guarded ceiling on a uniform one-step radius is 0.190627 and the unguarded ceiling 0.202795 (rounded). A uniform radius covering the *observed* guarded step at seed 8106, update 40 must be at least 0.7060499, above the guarded ceiling. This observed residual supplies a lower obstruction at that state, not a safety bound.

## Analytic hidden-state witness

Consider position $p=(0,0,2)$, zero velocity, zero angular velocity, inverted orientation $R=\mathrm{diag}(1,-1,-1)$, rotor thrusts $g/4$ each and zero command/gust. This is a witness on the stated broad domain. The initialized training/evaluation flights start upright; the argument makes no claim of reachability of the inverted state from those starts. The attitude error matrix is diagonal, hence its skew vector vanishes. Desired moments vanish and the projected requested collective is $-g$. All four equal negative demands clip to zero. All rotor thrusts stay equal, producing zero net moment. Consequently the orientation and angular velocity remain fixed. With $\lambda=\exp(-h/0.025)$ the vertical force on substep $j$, indexed from zero, is exactly
$$
 f_{j,z}=-g\left(1+\frac{1+\lambda}{2}\lambda^j\right).
$$
The predictor holds its state; the exact vertical one-step position/velocity residual from the geometric sum $\sum_jL_j f_{j,z}$ is $(-0.23626153,-2.16317564)$, with all horizontal components zero. Both entries are negative and $M_{12}>0$. Even the gravity-only lower bound $|r_{v,z}|\ge g(1-\alpha^{20})/\gamma>1.9$ gives $\|r\|_M\ge\sqrt{M_{22}}\,|r_{v,z}|>1.2$, well above either terminal ceiling. Direct evaluation gives 1.61494927 and agrees with a distinct call to the archived simulator within $1.4\times10^{-15}$ per state component.

**Decision.** The uniform six-state ball on the broad preserved domain fails the original terminal rule. The observed guarded peak also precludes certifying the full archived flight with any uniform ball under this same scalar sufficient test. The sampled predictor retains its own matched-model result. A different maintained near-hover domain, coupled attitude/thrust state certificate or terminal construction would require separate analysis. The arithmetic above supplies neither a deterministic hardware guarantee nor an obstruction to all such future designs.
