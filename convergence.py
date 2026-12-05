"""Measure global integration error as the time step is reduced.

Run with: python convergence.py
The final state from each method is compared with a fine-step RK4 reference.
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from integrators import euler_step, rk4_step

INITIAL_STATE = np.array([1.0, 0.0, 0.0, 0.8])
TOTAL_TIME = 1.0
STEP_SIZES = [0.1, 0.05, 0.02, 0.01, 0.005]
REFERENCE_STEP = 1e-5
METHODS = {"Euler": euler_step, "RK4": rk4_step}


def integrate(step, initial_state, dt, total_time):
    """Integrate to total_time, requiring an integer number of fixed steps."""
    number_of_steps = round(total_time / dt)
    if not np.isclose(number_of_steps * dt, total_time):
        raise ValueError("total_time must be an integer multiple of dt")
    state = initial_state.copy()
    for _ in range(number_of_steps):
        state = step(state, dt)
    return state


def main():
    os.makedirs("results", exist_ok=True)
    reference = integrate(rk4_step, INITIAL_STATE, REFERENCE_STEP, TOTAL_TIME)
    print(f"Convergence study: elliptical-orbit state after t = {TOTAL_TIME:g}")
    print(f"Reference: RK4 with dt = {REFERENCE_STEP:g}\n")

    figure, axis = plt.subplots(figsize=(6.5, 4.5))
    for name, step in METHODS.items():
        errors = []
        for dt in STEP_SIZES:
            final_state = integrate(step, INITIAL_STATE, dt, TOTAL_TIME)
            error = np.linalg.norm(final_state - reference)
            errors.append(error)
            print(f"{name:5s}  dt = {dt:<6g}  final-state error = {error:.6e}")
        slope, _ = np.polyfit(np.log(STEP_SIZES), np.log(errors), 1)
        print(f"{name:5s}  fitted convergence order = {slope:.3f}\n")
        axis.loglog(STEP_SIZES, errors, "o-", label=f"{name} (slope {slope:.2f})")

    axis.set_xlabel("step size dt (time units, GM = 1)")
    axis.set_ylabel("final-state error (Euclidean norm)")
    axis.set_title("Global error vs. step size")
    axis.grid(True, which="both", alpha=0.3)
    axis.legend()
    figure.tight_layout()
    figure.savefig("results/convergence.svg", format="svg", bbox_inches="tight")
    plt.close(figure)
    print("Saved results/convergence.svg")


if __name__ == "__main__":
    main()
