"""Entry point: python run_orbit.py

Runs a circular and an elliptical orbit with Euler and RK4, prints a summary
and saves plots to results/.
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from orbit import energy, angular_momentum
from integrators import euler_step, rk4_step

DT = 0.001                    # step size for the summary numbers
PLOT_DT = 0.01                # coarser step for the plots, so Euler's drift is visible
PLOT_ORBITS = 10              # number of circular periods shown in the plots
CIRCULAR = np.array([1.0, 0.0, 0.0, 1.0])
ELLIPTICAL = np.array([1.0, 0.0, 0.0, 0.8])
METHODS = {"Euler": euler_step, "RK4": rk4_step}


def run(step, state0, dt, t_end):
    """Integrate and return arrays of time and states."""
    n = int(round(t_end / dt))
    states = np.empty((n + 1, 4))
    states[0] = state0
    for i in range(n):
        states[i + 1] = step(states[i], dt)
    return np.arange(n + 1) * dt, states


def measure_period(t, states):
    """Time of the first upward crossing of y = 0 after the start (linear interpolation)."""
    y = states[:, 1]
    for i in range(1, len(y) - 1):
        if y[i] < 0 <= y[i + 1]:
            frac = -y[i] / (y[i + 1] - y[i])
            return t[i] + frac * (t[i + 1] - t[i])
    return float("nan")


def main():
    os.makedirs("results", exist_ok=True)
    period_circ = 2 * np.pi

    print("Orbit simulation, units with GM = 1")
    print(f"Step size dt = {DT}\n")

    # Circular orbit, one period
    print("Circular orbit: start (1, 0), velocity (0, 1), one period")
    e0, l0 = energy(CIRCULAR), angular_momentum(CIRCULAR)
    for name, step in METHODS.items():
        t, s = run(step, CIRCULAR, DT, period_circ)
        print(f"  {name:5s}  energy error = {abs(energy(s[-1]) - e0):.2e}   "
              f"angular momentum error = {abs(angular_momentum(s[-1]) - l0):.2e}")

    # Elliptical orbit, measure the period
    v = ELLIPTICAL[3]
    a = 1.0 / (2.0 - v * v)
    period_analytic = 2 * np.pi * a ** 1.5
    print(f"\nElliptical orbit: start (1, 0), velocity (0, {v})")
    print(f"  analytic period = {period_analytic:.4f}")
    e0, l0 = energy(ELLIPTICAL), angular_momentum(ELLIPTICAL)
    for name, step in METHODS.items():
        t, s = run(step, ELLIPTICAL, DT, 1.5 * period_analytic)
        measured = measure_period(t, s)
        err = 100 * abs(measured - period_analytic) / period_analytic
        print(f"  {name:5s}  measured period = {measured:.4f} ({err:.2f}% off)   "
              f"energy error at end = {abs(energy(s[-1]) - e0):.2e}")

    # Plots (coarser step so the difference is easy to see)
    t_end = PLOT_ORBITS * period_circ
    e0 = energy(CIRCULAR)
    runs = {name: run(step, CIRCULAR, PLOT_DT, t_end) for name, step in METHODS.items()}

    fig, ax = plt.subplots(figsize=(6, 6))
    for name, (t, s) in runs.items():
        ax.plot(s[:, 0], s[:, 1], label=name, lw=0.8)
    ax.plot(0, 0, "ko", label="central mass")
    ax.set_aspect("equal")
    ax.set_xlabel("x (orbit units)")
    ax.set_ylabel("y (orbit units)")
    ax.set_title(f"Circular orbit, {PLOT_ORBITS} periods, dt = {PLOT_DT}")
    ax.legend()
    fig.savefig("results/orbit.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    for name, (t, s) in runs.items():
        drift = np.array([energy(row) for row in s]) - e0
        ax.plot(t, drift, label=name)
    ax.set_yscale("symlog", linthresh=1e-8)
    ax.set_xlabel("time (units where circular period at r = 1 is 2 pi)")
    ax.set_ylabel("E(t) - E(0)  (GM = 1 units)")
    ax.set_title(f"Energy drift, circular orbit, dt = {PLOT_DT}")
    ax.legend()
    fig.savefig("results/energy_drift.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    print("\nSaved results/orbit.png and results/energy_drift.png")


if __name__ == "__main__":
    main()
