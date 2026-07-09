"""Feedback & the inverted pendulum (HW25-HW26)."""

import numpy as np

from ss import feedback as FB


def test_closed_loop_tf_first_order():
    """G=K/(s+1), unity feedback -> T=K/(s+1+K)."""
    K = 9.0
    num, den = FB.closed_loop_tf([K], [1.0, 1.0])
    assert np.allclose(np.asarray(den, float) / den[0], [1.0, 1.0 + K])
    # DC gain T(0) = K/(1+K)
    assert abs(num[-1] / den[-1] - K / (1 + K)) < 1e-12


def test_closed_loop_pole_placement():
    """Feedback moves the first-order pole from -1 to -(1+K)."""
    K = 4.0
    poles = FB.closed_loop_poles([K], [1.0, 1.0])
    assert np.allclose(sorted(poles.real), [-(1 + K)])


def test_pendulum_open_loop_has_rhp_pole():
    """The inverted pendulum is open-loop unstable: a pole at +sqrt(g/L)."""
    m, L, g = 0.5, 0.8, 9.81
    poles = FB.pendulum_open_loop_poles(m, L, g)
    assert np.any(poles.real > 0)
    assert np.allclose(sorted(poles.real), sorted([-np.sqrt(g / L), np.sqrt(g / L)]))


def test_pd_controller_stabilises_poles():
    """PD gains with Kp>mgL and Kd>0 put both closed-loop poles in the LHP."""
    m, L, g = 0.5, 0.8, 9.81
    Kp, Kd = 12.0, 4.0
    assert Kp > m * g * L                      # necessary condition
    poles = FB.pendulum_closed_loop_poles(m, L, Kp, Kd, g)
    assert np.all(poles.real < 0)


def test_pd_controller_unstable_when_gain_too_low():
    """If Kp < mgL the pendulum stays unstable even with feedback."""
    m, L, g = 0.5, 0.8, 9.81
    Kp, Kd = 1.0, 4.0                          # Kp too small (mgL ~ 3.92)
    poles = FB.pendulum_closed_loop_poles(m, L, Kp, Kd, g)
    assert np.any(poles.real > 0)


def test_pendulum_simulation_returns_to_upright():
    """Time-domain: a 0.25 rad tilt is driven back to ~0 by the PD loop."""
    m, L, g = 0.5, 0.8, 9.81
    Kp, Kd = 12.0, 4.0
    t, theta, _ = FB.simulate_pendulum_pd(m, L, Kp, Kd, theta0=0.25,
                                          tspan=(0, 8), g=g)
    assert abs(theta[-1]) < 1e-3               # settled near upright
    assert np.max(np.abs(theta)) <= 0.25 + 1e-6  # no wild excursion
