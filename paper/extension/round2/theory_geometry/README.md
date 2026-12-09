# Scope and reproduction of the geometry results

The independent-slope relaxation starts at zero, has a fixed tracking gain, permits independent values of slope and vertical wind at each future time, and is convexified. The original pendulum inherits its error bound on the certified domain.

## Proven results

[geometry.tex](geometry.tex) gives the full proofs and a counterexample.

- **Formula and boundary.** For positive `a,b,σ` and nonnegative `δ`, the three-pair formula in R1 is valid simultaneously for every finite horizon exactly when `c=bδ ≤ 2a²/(1+min(a,1))`. In the stable range `0<a<1`, the original candidate inequalities `c≤a` and `c≤a(2a−c)` together give exactly this threshold. At equality the finite-horizon polygon has six vertices from step three if δ is positive. Outside the threshold the particular formula fails at a finite horizon. The proof makes no assertion that every possible six-vertex representation fails at every exterior parameter.
- **Stable counterexample.** Take `(a,b,δ,σ)=(1/2,1,3/8,1)`. At step 6, the exact switched convex hull has eight exposed vertices and horizontal support 2. The formula predicts 31/16. The counterexample record in [geometry_audit.json](geometry_audit.json) gives all vertices, the six choices of slope and wind, and every visited state. Uniform exponential stability follows from entrywise domination by a stable nonnegative matrix.
- **Limit.** For `0<a<1` in the validity region, the limiting polygon is the smallest member of the entire class of nonempty closed convex robust positively invariant sets for this relaxation. The proof forces every candidate to contain the origin using the admissible zero slope and zero wind. Invariance of the limiting pendulum polygon itself appeared in R1.
- **Exact error to the limit.** The Euclidean Hausdorff distance is attained at the positive-angle / minimum-transformed-velocity corner. Both the transformed and physical coordinates have closed-form distances. The paper also supplies a directional support bound attained for normals with opposite-sign components in transformed coordinates.
- **Degeneracies.** With nonzero vertical disturbance, the first three sets are respectively a point, a vertical segment and a rectangle when `a,b>0`. Zero slope preserves the rectangles, zero wind preserves the zero start, and zero `b` preserves the vertical segment. For zero `a`, `b>0`, the two widths have a separate rectangular recurrence, bounded precisely for `bδ<1` if `σ>0`. For positive `a≥1,b,σ`, the finite formula can hold, but no compact invariant set can contain all reachable errors.

The physical Euler coefficients are specific to auxiliary gain (-15,-11), sample interval 0.1, gravity parameter 5, and the stated vertical disturbance model. A gain perturbation can destroy the zero coefficient in the transformed second equation. Coordinate distances below use the numerical angle in radians and velocity in radians per second, with a Euclidean norm on their coordinate values. They do not define a dimensionally invariant physical length.

| Horizon | Euclidean gap in (p,q) | Euclidean gap in (angle error, velocity error) |
|---:|---:|---:|
| 2 | 0.00902079 | 0.01316785 |
| 4 | 0.00730684 | 0.01066596 |
| 6 | 0.00591854 | 0.00863943 |
| 10 | 0.00388315 | 0.00566833 |

Here the limiting transformed horizontal halfwidth is 0.01 and the vertical excess is 0.00061208719 (independent secants on the original angle domain). These distances describe convergence of the error hull. T0/T1 in the control experiment separately erode the same terminal anchor by its scalar bound.

## Reproduce the checks

From this directory, the following commands run the Python standard-library checker and compare its complete output with the frozen JSON.

```sh
python3 verify_family.py > /tmp/cdc26-r2-geometry-check.json
cmp geometry_audit.json /tmp/cdc26-r2-geometry-check.json
```

[verify_family.py](verify_family.py) independently builds each rational hull from the endpoint matrices and disturbances. The sweep checks 1,636 complete finite hulls for 112 cases, including the threshold and zero-slope cases. It evaluates the invariant candidate under the operator for nine parameter choices, then checks 126 finite/limit pairs using point-to-segment distances, inclusion, and six directional supports. A separate zero-a, nonzero-slope sweep checks 16 rectangle stages. The stable 8-vertex counterexample is compared point by point against its predicted polygon with full rational coordinates. These finite comparisons test the algebra independently of the all-horizons proof.
