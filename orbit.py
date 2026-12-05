"""Physics of a 2D orbit in units where GM = 1.

State is a 4-tuple (x, y, vx, vy).
"""
import numpy as np


def derivatives(state):
    """Return d/dt of (x, y, vx, vy) = (vx, vy, ax, ay), with a = -r_vec / r^3."""
    x, y, vx, vy = state
    r3 = (x * x + y * y) ** 1.5
    return np.array([vx, vy, -x / r3, -y / r3])


def energy(state):
    """Specific energy E = 1/2 v^2 - 1/r."""
    x, y, vx, vy = state
    return 0.5 * (vx * vx + vy * vy) - 1.0 / np.sqrt(x * x + y * y)


def angular_momentum(state):
    """Specific angular momentum L = x*vy - y*vx."""
    x, y, vx, vy = state
    return x * vy - y * vx
