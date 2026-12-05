"""Physics of a 2D Kepler orbit in dimensionless units with GM = 1.

The state is (x, y, vx, vy), where position and velocity are per unit mass.
"""
import numpy as np


def _as_state(state):
    """Convert a state to a finite four-component floating-point array."""
    values = np.asarray(state, dtype=float)
    if values.shape != (4,):
        raise ValueError("state must contain exactly (x, y, vx, vy)")
    if not np.all(np.isfinite(values)):
        raise ValueError("state components must be finite")
    return values


def _radius(state):
    """Return distance from the central mass, rejecting the singular origin."""
    x, y = state[:2]
    radius = np.hypot(x, y)
    if radius == 0.0:
        raise ValueError("gravitational acceleration and potential are singular at r = 0")
    return radius


def derivatives(state):
    """Return d/dt of (x, y, vx, vy) for a = -r_vector / |r|^3."""
    x, y, vx, vy = _as_state(state)
    radius = _radius((x, y))
    radius_cubed = radius ** 3
    return np.array([vx, vy, -x / radius_cubed, -y / radius_cubed])


def energy(state):
    """Specific mechanical energy E = 1/2 v^2 - 1/r."""
    x, y, vx, vy = _as_state(state)
    radius = _radius((x, y))
    return 0.5 * (vx * vx + vy * vy) - 1.0 / radius


def angular_momentum(state):
    """Specific angular momentum L = x*vy - y*vx."""
    x, y, vx, vy = _as_state(state)
    return x * vy - y * vx
