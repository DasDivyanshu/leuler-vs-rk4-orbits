"""Fixed-step numerical integrators for the orbital equations."""
import numpy as np

from orbit import derivatives


def _validate_step_size(dt):
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("dt must be a finite positive number")


def euler_step(state, dt):
    """Advance one step with explicit Euler (first-order global accuracy)."""
    _validate_step_size(dt)
    state = np.asarray(state, dtype=float)
    return state + dt * derivatives(state)


def rk4_step(state, dt):
    """Advance one step with classical fourth-order Runge-Kutta (RK4)."""
    _validate_step_size(dt)
    state = np.asarray(state, dtype=float)
    k1 = derivatives(state)
    k2 = derivatives(state + 0.5 * dt * k1)
    k3 = derivatives(state + 0.5 * dt * k2)
    k4 = derivatives(state + dt * k3)
    return state + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
