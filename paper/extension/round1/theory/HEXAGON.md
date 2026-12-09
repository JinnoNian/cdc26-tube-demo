# An all-horizon six-vertex bound for the original pendulum

This model-specific result explains the inexpensive polygon baseline in the matched experiments. It gives the **exact convex hull of the reachable errors of the independent-slope relaxation** at any prediction stage with zero initial error. Applied to the actual nonlinear pendulum, it gives an outer bound, since successive slopes depend on states and nominal inputs. The result holds for the original sampled Euler model, gain and vertical disturbances. It establishes neither general six-vertex complexity nor priority over earlier reachability literature.

## Coordinates and result

Write \(e=(e_\theta,e_\omega)\) and set \(p=e_\theta,\ q=e_\theta+e_\omega\). For the original \(K=(-15,-11)\), a secant of the sine on the certified domain gives

\[
 p^+=a p+b q,\qquad q^+=-d p+w,\qquad
 a=0.9,\quad b=0.1,\quad 0\le d\le\delta,\quad |w|\le\sigma=0.01.
\]

Here \(\delta=(1-\cos(1/2))/2\), or one may use an outward upper bound through \(1/16\). Allow every slope in this interval independently at every step. Let \(C_k\) be the convex hull of errors reachable after \(k\) steps from zero. Define \(X_0=X_1=0\), \(X_k=aX_{k-1}+b\sigma\) for \(k\ge2\); put \(D_1=0\) and, for \(k\ge2\),

\[
 D_k=\delta X_{k-1},\qquad B_k=aX_{k-1}-b(\sigma+D_{k-1}).
\]

**Proposition.** \(C_0=\{0\}\), \(C_1=\{0\}\times[-\sigma,\sigma]\), and for every \(k\ge2\)

\[
 C_k=\operatorname{conv}\!\left\{
 \ \pm(-X_k,-\sigma),\quad
 \pm(B_k,-\sigma-D_k),\quad
 \pm(X_k,-\sigma-D_k)\ \right\}.
\]

At \(k=2\) the hull is a rectangle. From \(k=3\) onward all six vertices are exposed. For a physical constraint normal \((s,t)\), evaluate \(\max |(s-t)p+tq|\) over the three listed representatives. Since \(X_k=b\sigma(1-a^{k-1})/(1-a)\) for \(k\ge1\), each support costs a fixed number of scalar operations once \(X_k\) is available. The formula covers only fresh zero-error starts. Arbitrary stored initial sets require their own propagation or replay of an already certified tail.

## Proof

For a set \(C\), its convexified pre-disturbance image is the hull of the maps \((p,q)\mapsto(ap+bq,0)\) and \((p,q)\mapsto(ap+bq,-\delta p)\) applied to \(C\). All intermediate slopes lie between these endpoint images for each point. Affine images commute with convex hull for each fixed endpoint; the disturbance is then a Minkowski sum with the vertical segment. This argument also proves that convexifying at each stage preserves the convex hull of all independently switched relaxed trajectories.

Direct substitution gives the first two stages. For induction take \(k\ge2\), abbreviate \(X=X_k,D=D_k,B=B_k\), and use primes for step \(k+1\). Then \(X'=aX+b\sigma\), \(D'=\delta X\), \(B'=aX-b(\sigma+D)\). The sequence \(X_k\) is increasing, so \(D\le\delta X\). Also

\[
 X+B=2aX_{k-1}-bD_{k-1}\ge(2a-b\delta)X_{k-1},\qquad bD\le a(X+B).
\]

The last inequality follows from \(b\delta\le a(2a-b\delta)\), valid for the indicated numbers. Linear maximization at the listed vertices now gives \(\max_{C_k}(ap+bq)=X'\). The potentially competing vertex with maximal height and larger horizontal coordinate is \((-B,\sigma+D)\), whose value is at most \(X'\) by the last inequality. Central symmetry gives the lower bound \(-X'\).

We claim that the convex pre-disturbance image is the hull of
\[
 \pm(-X',0),\quad \pm(B',-D'),\quad \pm(X',-D').
\]
Each vertex is attained. The old vertex \((X,\sigma)\) maps to \((X',0)\) and \((X',-D')\) at the two endpoint slopes. The old vertex \((X,-\sigma-D)\) maps to \((B',-D')\). Their negatives follow by symmetry.

For containment use an arbitrary old point with \(p\ge0\), and write \(s=ap+bq,\ t=-dp\). We have \(-X'\le s\le X'\) and \(-D'\le t\le0\). The slanted lower face of the claimed hull is
\[
 t\ge -D'\frac{s+X'}{B'+X'} .
\]
Its denominator \(2aX-bD\) is positive. It suffices that \(s\ge(2a-bD/X)p-X'\). Indeed, \(q\ge-\sigma-D\) and
\[
 [ap-b(\sigma+D)]-[(2a-bD/X)p-X']=(a-bD/X)(X-p)\ge0 .
\]
Here \(a\ge b\delta\), \(0\le p\le X\). The vertical and horizontal bounds plus the slanted face put \((s,t)\) in the lower half of the hull. Points with \(p\le0\) are covered by central symmetry. This proves pre-disturbance equality. Minkowski addition of the vertical interval moves the lower boundary down by \(\sigma\) and the upper boundary up by \(\sigma\), giving exactly the claimed next six representatives. For \(k\ge3\), \(D_k>0\) and \(-X_k<B_k<X_k\), so the polygon has six distinct vertices, completing induction.

## Numerical consequences and independent check

Using the rational Taylor enclosure in `bank_checks.json` gives the following values. The barrier change uses the two gradient orientations on the full certified box.

| Stage | Angle offset | Velocity offset | Input offset | Barrier offset |
|---|---:|---:|---:|---:|
| 10 | 0.00612580 | 0.01647440 | 0.13450318 | 0.04097758 |
| 20 | 0.00864915 | 0.01916936 | 0.14459659 | 0.05376596 |
| Limit | 0.01000000 | 0.02061209 | 0.15000000 | 0.06061209 |

`hexagon.py` checks the closed-form vertices against independent integer affine images and hulls at stages 0 through 100 for **two** rational slope windows. Exact comparisons succeed at every stage. The induction above gives the all-horizon conclusion. As each member of the bank satisfies its edge inequalities for every slope in this relaxation, the convex hull of relaxed trajectories lies in each propagated ellipsoid by induction and convexity. Therefore its support is weakly smaller than the bank offset in every fixed direction for every horizon, even beyond the finite action experiment. The polygon can still be conservative for the original state-dependent sine dynamics. The limiting polygon is invariant for the relaxed convexified propagation by continuity, but the extension experiments keep the original terminal set and control.

```sh
python3 CDC2026_Extension_Handoff_2026-12-01/round1/theory/hexagon.py
```

The saved results are in `hexagon.json`.
