"""Physics and integrator checks. Run with: python test_orbit.py"""
import numpy as np

from orbit import derivatives, energy, angular_momentum
from integrators import euler_step, rk4_step

CIRCULAR = np.array([1.0, 0.0, 0.0, 1.0])
DT = 0.001
ONE_PERIOD = int(round(2 * np.pi / DT))


def test_acceleration_at_known_points():
    """Check inverse-square acceleration at two positions."""
    at_one = derivatives(np.array([1.0, 0.0, 0.0, 0.0]))[2:]
    at_two = derivatives(np.array([0.0, 2.0, 0.0, 0.0]))[2:]
    assert np.allclose(at_one, [-1.0, 0.0])
    assert np.allclose(at_two, [0.0, -0.25])


def test_singular_origin_is_rejected():
    for function in (derivatives, energy):
        try:
            function(np.zeros(4))
        except ValueError:
            pass
        else:
            raise AssertionError(f"{function.__name__} should reject r = 0")


def test_integrators_reject_nonpositive_step_sizes():
    for step in (euler_step, rk4_step):
        for dt in (0.0, -0.1):
            try:
                step(CIRCULAR, dt)
            except ValueError:
                pass
            else:
                raise AssertionError(f"{step.__name__} should reject dt = {dt}")


def test_circular_radius_rk4():
    state = CIRCULAR.copy()
    for _ in range(ONE_PERIOD):
        state = rk4_step(state, DT)
        assert abs(np.hypot(state[0], state[1]) - 1.0) < 1e-6


def test_energy_conservation_rk4():
    state = CIRCULAR.copy()
    initial_energy = energy(state)
    for _ in range(5 * ONE_PERIOD):
        state = rk4_step(state, DT)
    assert abs(energy(state) - initial_energy) < 1e-9


def test_angular_momentum_conservation_rk4():
    state = CIRCULAR.copy()
    initial_momentum = angular_momentum(state)
    for _ in range(5 * ONE_PERIOD):
        state = rk4_step(state, DT)
    assert abs(angular_momentum(state) - initial_momentum) < 1e-9


def test_euler_has_larger_energy_drift_than_rk4():
    euler_state = CIRCULAR.copy()
    rk4_state = CIRCULAR.copy()
    initial_energy = energy(CIRCULAR)
    for _ in range(ONE_PERIOD):
        euler_state = euler_step(euler_state, DT)
        rk4_state = rk4_step(rk4_state, DT)
    euler_error = abs(energy(euler_state) - initial_energy)
    rk4_error = abs(energy(rk4_state) - initial_energy)
    assert euler_error > 1e-4
    assert rk4_error < euler_error


def test_euler_and_rk4_agree_for_a_very_small_step():
    assert np.allclose(
        euler_step(CIRCULAR, 1e-8),
        rk4_step(CIRCULAR, 1e-8),
        rtol=0.0,
        atol=1e-15,
    )


if __name__ == "__main__":
    checks = [value for name, value in globals().copy().items()
              if name.startswith("test_") and callable(value)]
    for check in checks:
        check()
        print(f"PASS {check.__name__}")
    print(f"\n{len(checks)} tests passed.")
