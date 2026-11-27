# Inside the contraction tube

**[Open the interactive 3D demo →](https://jinnonian.github.io/cdc26-tube-demo/)**

How far can a disturbed trajectory stray from its planned path and still clear every gate? Drag to orbit the corridor, turn on **Requested**, and scrub to **step 26**. At this station the certified error ellipse just touches a wall. The filter reduces the requested lateral excursion from **2.360** to **0.498**, the largest feasible amplitude in this family of plans.

[![A teal tube follows a curved gold trajectory through octagonal gates. Purple sample trajectories lie inside each certified section.](media/tube-preview.png)](https://jinnonian.github.io/cdc26-tube-demo/)

[Watch the animated preview](media/tube-flight.gif) · [Inspect the Python model](scripts/generate_demo.py) · [Download the numerical data](docs/data/experiment.json)

This companion demo illustrates *Contraction-Tightened Tube-Free Robust Predictive Safety Filter* by **Jiaxun Sun and Hengyu Xue**, IEEE CDC 2026. The paper evaluates an inverted pendulum. This repository applies its scalar error recursion and constraint tightening to a new spatial tracking example.

## What each ring certifies

The first coordinate marks prescribed progress along the route. The two transverse coordinates $r_k$ follow the discrete-time model $r_{k+1}=A r_k+u_k+w_k$ relative to the route center. With nominal position $\hat r_k$ and input $\hat u_k$, the applied input is $u_k=\hat u_k+K(r_k-\hat r_k)$.

The example starts on the nominal path. At every step the disturbance can point in any direction within $\lVert w_k\rVert_M\leq 0.083$, with $\lVert v\rVert_M=\sqrt{v^\top Mv}$. The supplied gain and metric give $\lVert A+K\rVert_M=0.90$. Together these yield

$$
\lVert r_k-\hat r_k\rVert_M\leq \epsilon_k,\qquad
\epsilon_0=0,\qquad
\epsilon_{k+1}=0.90\,\epsilon_k+0.083,\qquad
\epsilon_\infty=0.830.
$$

Each teal ring bounds the resulting error at one of the 49 stations. The connecting surface interpolates the display. The guarantee applies at the discrete stations and covers every allowed disturbance sequence. The purple paths illustrate 12 such sequences.

For each corridor face, the filter subtracts the ellipse's support in the wall-normal direction from the available clearance. It applies the corresponding input tightening for $K(r_k-\hat r_k)$, intersects the resulting scalar inequalities, and projects the requested amplitude onto that interval. At the final station the route holds still, and the feedback $u=K r$ preserves a terminal metric ball. The renderer draws the ellipses afterwards. The filter itself only propagates their scalar radius.

Select **Same feedback** to see what happens when only the error estimate changes. The Euclidean one-step gain is 1.116 for this same closed-loop matrix. At step 48 its iterated bound reaches 197.34, while the contraction ellipse has a physical semi-major radius of 1.19. These two numbers use the same spatial units.

## Run and reproduce

Open `docs/index.html` directly in a browser. The figure and its data are bundled and work offline. To serve it locally, run the following from the repository root and open [localhost:8000](http://localhost:8000/).

```sh
python3 -m http.server 8000 --directory docs
```

To rebuild the data and artwork, use Python 3.9 or newer.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/generate_demo.py
python -m unittest discover -s tests
python scripts/render_preview.py
```

The generator fixes the random seed at 2026 and checks contraction, tightened wall and input constraints, and terminal margins before exporting. The tests reconstruct the section geometry and simulated disturbances from the exported data and confirm that the web viewer loads those same numerical values.
