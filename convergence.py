"""Error vs. step size: python convergence.py

Runs the same elliptical orbit for the same total time at several step sizes and
fits a straight line to log(error) vs log(dt) for each method.
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from orbit import energy
from integrators import euler_step, rk4_step

STATE0 = np.array([1.0, 0.0, 0.0, 0.8])     # elliptical orbit
T_END = 2.0 * 3.9616                         # about two periods of that orbit
# Each method gets step sizes in its own useful range: Euler needs small steps
# to leave the regime where its error is huge, and RK4's error at very small
# steps drops to rounding level (~1e-15), which would flatten the fit.
METHODS = {
    "Euler": (euler_step, [0.004, 0.002, 0.001, 0.0005, 0.00025]),
    "RK4": (rk4_step, [0.1, 0.05, 0.02, 0.01, 0.005]),
}


def final_energy_error(step, dt):
    state = STATE0.copy()
    n = int(round(T_END / dt))
    for _ in range(n):
        state = step(state, dt)
    return abs(energy(state) - energy(STATE0))


def main():
    os.makedirs("results", exist_ok=True)
    print(f"Convergence study: elliptical orbit, total time = {T_END:.4f}\n")
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for name, (step, dts) in METHODS.items():
        errors = [final_energy_error(step, dt) for dt in dts]
        slope, _ = np.polyfit(np.log(dts), np.log(errors), 1)
        print(f"{name}:")
        for dt, err in zip(dts, errors):
            print(f"  dt = {dt:<6}  energy error = {err:.3e}")
        print(f"  fitted slope = {slope:.2f}\n")
        ax.loglog(dts, errors, "o-", label=f"{name} (slope {slope:.2f})")
    ax.set_xlabel("step size dt (time units, GM = 1)")
    ax.set_ylabel("final energy error |E - E0|")
    ax.set_title("Energy error vs step size")
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)
    fig.savefig("results/convergence.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("Saved results/convergence.png")


if __name__ == "__main__":
    main()
