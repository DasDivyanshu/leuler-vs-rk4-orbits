"""Entry point: python run_orbit.py

Runs circular and elliptical orbit experiments with Euler and RK4, then
saves vector figures to results/.
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from orbit import energy, angular_momentum
from integrators import euler_step, rk4_step

DT = 0.001
PLOT_DT = 0.01
PLOT_ORBITS = 10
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
    """Find the first upward y=0 crossing after the initial point."""
    y = states[:, 1]
    for i in range(1, len(y) - 1):
        if y[i] < 0 <= y[i + 1]:
            fraction = -y[i] / (y[i + 1] - y[i])
            return t[i] + fraction * (t[i + 1] - t[i])
    return float("nan")


def main():
    os.makedirs("results", exist_ok=True)
    circular_period = 2 * np.pi

    print("Orbit simulation, units with GM = 1")
    print(f"Step size dt = {DT}\n")
    print("Circular orbit: start (1, 0), velocity (0, 1), one period")
    initial_energy = energy(CIRCULAR)
    initial_momentum = angular_momentum(CIRCULAR)
    for name, step in METHODS.items():
        _, states = run(step, CIRCULAR, DT, circular_period)
        print(
            f"  {name:5s}  energy error = {abs(energy(states[-1]) - initial_energy):.2e}   "
            f"angular momentum error = "
            f"{abs(angular_momentum(states[-1]) - initial_momentum):.2e}"
        )

    velocity = ELLIPTICAL[3]
    semi_major_axis = 1.0 / (2.0 - velocity * velocity)
    analytic_period = 2 * np.pi * semi_major_axis ** 1.5
    print(f"\nElliptical orbit: start (1, 0), velocity (0, {velocity})")
    print(f"  analytic period = {analytic_period:.4f}")
    initial_energy = energy(ELLIPTICAL)
    for name, step in METHODS.items():
        times, states = run(step, ELLIPTICAL, DT, 1.5 * analytic_period)
        measured = measure_period(times, states)
        percentage_error = 100 * abs(measured - analytic_period) / analytic_period
        print(
            f"  {name:5s}  measured period = {measured:.4f} "
            f"({percentage_error:.2f}% off)   "
            f"energy error at end = {abs(energy(states[-1]) - initial_energy):.2e}"
        )

    plot_end = PLOT_ORBITS * circular_period
    initial_energy = energy(CIRCULAR)
    runs = {
        name: run(step, CIRCULAR, PLOT_DT, plot_end)
        for name, step in METHODS.items()
    }

    figure, axis = plt.subplots(figsize=(6, 6))
    for name, (_, states) in runs.items():
        axis.plot(states[:, 0], states[:, 1], label=name, lw=0.8)
    axis.plot(0, 0, "ko", label="central mass")
    axis.set_aspect("equal")
    axis.set_xlabel("x (orbit units)")
    axis.set_ylabel("y (orbit units)")
    axis.set_title(f"Circular orbit, {PLOT_ORBITS} periods, dt = {PLOT_DT}")
    axis.legend()
    figure.tight_layout()
    figure.savefig("results/orbit.svg", format="svg", bbox_inches="tight")
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(7, 4))
    for name, (times, states) in runs.items():
        drift = np.array([energy(state) for state in states]) - initial_energy
        axis.plot(times, drift, label=name)
    axis.set_yscale("symlog", linthresh=1e-8)
    axis.set_xlabel("time (units where circular period at r = 1 is 2 pi)")
    axis.set_ylabel("E(t) - E(0)  (GM = 1 units)")
    axis.set_title(f"Energy drift, circular orbit, dt = {PLOT_DT}")
    axis.legend()
    figure.tight_layout()
    figure.savefig("results/energy_drift.svg", format="svg", bbox_inches="tight")
    plt.close(figure)

    print("\nSaved results/orbit.svg and results/energy_drift.svg")


if __name__ == "__main__":
    main()
