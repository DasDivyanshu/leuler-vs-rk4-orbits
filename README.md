# Orbital simulator: Euler vs RK4

> **Note on authorship:** this repository was written with AI assistance (Claude). It is meant as a worked example and a learning resource. If you use it for anything that asks for your own work, say so, and make sure you can derive and explain every part yourself.

## Question

Does RK4 conserve orbital energy better than Euler at equal step size, and how does the error scale with step size?

## Equations

Units are chosen so that GM = 1. With r = sqrt(x^2 + y^2):

- Motion: d²x/dt² = -x/r³ and d²y/dt² = -y/r³. The acceleration points at the origin and falls off as 1/r².
- Energy: E = ½(vx² + vy²) - 1/r. Kinetic plus potential energy per unit mass; it should stay constant.
- Angular momentum: L = x·vy - y·vx. Constant because gravity is a central force.

Expected results used as checks: a circular orbit at radius r has speed sqrt(1/r), and an orbit with semi-major axis a has period 2π·a^(3/2).

## Method

- **Euler:** new state = state + dt · derivative(state). Simple, first order.
- **RK4:** takes four slope samples per step (start, two midpoints, end) and combines them with weights 1, 2, 2, 1 over 6. Fourth order.

Comparing them shows how much a better method buys you at the same step size.

## How to run

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
python run_orbit.py
python convergence.py
python test_orbit.py
```

## Expected output

`python run_orbit.py`:

```text
Orbit simulation, units with GM = 1
Step size dt = 0.001

Circular orbit: start (1, 0), velocity (0, 1), one period
  Euler  energy error = 6.13e-03   angular momentum error = 6.19e-03
  RK4    energy error = 4.44e-15   angular momentum error = 4.33e-15

Elliptical orbit: start (1, 0), velocity (0, 0.8)
  analytic period = 3.9616
  Euler  measured period = 4.0519 (2.28% off)   energy error at end = 2.57e-02
  RK4    measured period = 3.9616 (0.00% off)   energy error at end = 6.64e-13

Saved results/orbit.png and results/energy_drift.png
```

`python convergence.py`:

```text
Convergence study: elliptical orbit, total time = 7.9232

Euler:
  dt = 0.004   energy error = 1.302e-01
  dt = 0.002   energy error = 7.235e-02
  dt = 0.001   energy error = 3.834e-02
  dt = 0.0005  energy error = 1.977e-02
  dt = 0.00025  energy error = 1.004e-02
  fitted slope = 0.93

RK4:
  dt = 0.1     energy error = 4.631e-04
  dt = 0.05    energy error = 1.461e-05
  dt = 0.02    energy error = 1.500e-07
  dt = 0.01    energy error = 4.690e-09
  dt = 0.005   energy error = 1.466e-10
  fitted slope = 5.00

Saved results/convergence.png
```

## Results

![Orbit](results/orbit.png)

Over 10 circular orbits at dt = 0.01, Euler spirals outward while RK4 stays on the circle.

![Energy drift](results/energy_drift.png)

Euler's energy drifts steadily upward; RK4's stays near zero on the same axis.

![Convergence](results/convergence.png)

Euler's fitted slope is about 0.93, close to the expected 1 (first order). RK4's is about 5.0, higher than the expected 4. This measures only the final *energy* error on one orbit; the energy error appears to shrink faster than the error in the position itself, but I have not verified this explanation. At dt = 0.001, the elliptical period is off by 2.28% for Euler and 0.00% for RK4.

## Limitations

- 2D only, a single body orbiting a fixed central mass, no perturbing forces, no relativistic effects.
- Fixed step size; an adaptive step would handle the close approach of eccentric orbits better.
- Euler and RK4 use different step-size ranges in the convergence study: very small steps push RK4's error down to rounding level (~1e-15), and large steps put Euler far outside the regime where its slope is meaningful.
- The RK4 slope of 5 versus the expected 4 is unexplained beyond the guess above.
- Only energy error is fitted; error in position or period is not.

## What I learned

(Write this yourself after running and modifying the code. A few honest sentences about what surprised you or broke is far more useful than anything generated.)
