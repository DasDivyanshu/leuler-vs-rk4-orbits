"""Plain-assert checks: python test_orbit.py"""
import numpy as np
from orbit import derivatives, energy, angular_momentum
from integrators import euler_step, rk4_step

CIRCULAR = np.array([1.0, 0.0, 0.0, 1.0])
DT = 0.001
ONE_PERIOD = int(round(2 * np.pi / DT))


def test_acceleration_at_known_points():
    # Worked out by hand: a = -r_vec / r^3
    assert np.allclose(derivatives(np.array([1.0, 0.0, 0.0, 0.0]))[2:], [-1.0, 0.0])
    assert np.allclose(derivatives(np.array([0.0, 2.0, 0.0, 0.0]))[2:], [0.0, -0.25])


def test_circular_radius_rk4():
    s = CIRCULAR.copy()
    for _ in range(ONE_PERIOD):
        s = rk4_step(s, DT)
        assert abs(np.hypot(s[0], s[1]) - 1.0) < 1e-6


def test_energy_conservation_rk4():
    s, e0 = CIRCULAR.copy(), energy(CIRCULAR)
    for _ in range(5 * ONE_PERIOD):
        s = rk4_step(s, DT)
    assert abs(energy(s) - e0) < 1e-9


def test_angular_momentum_conservation_rk4():
    s, l0 = CIRCULAR.copy(), angular_momentum(CIRCULAR)
    for _ in range(5 * ONE_PERIOD):
        s = rk4_step(s, DT)
    assert abs(angular_momentum(s) - l0) < 1e-9


def test_euler_and_rk4_agree_on_small_step():
    assert np.allclose(euler_step(CIRCULAR, 1e-4), rk4_step(CIRCULAR, 1e-4), atol=1e-7)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"PASS {name}")
