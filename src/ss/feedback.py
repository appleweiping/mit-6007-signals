"""Feedback systems and the inverted pendulum (Lectures 25-26; HW25-HW26).

A forward path G(s) with unity(-ish) feedback H(s) has closed-loop transfer
function

    T(s) = G(s) / (1 + G(s) H(s)).

Feedback can stabilise an unstable plant.  The course's capstone example is the
inverted pendulum: a mass m on a massless rod of length L, angle theta measured
from the *upward* vertical.  Linearised about the top,

    m L^2 theta'' = m g L theta + tau,

so the open-loop plant tau -> theta is 1/(m L^2 s^2 - m g L), with poles at
s = +- sqrt(g/L): one is in the right-half plane, hence the pendulum falls.

A PD controller tau = -(Kp theta + Kd theta') gives the closed-loop dynamics

    m L^2 theta'' + Kd theta' + (Kp - m g L) theta = 0,

which is stable (both poles in the LHP) exactly when Kp > m g L and Kd > 0.
"""

from __future__ import annotations

import numpy as np
from numpy.polynomial import polynomial as P
from scipy import signal
from scipy.integrate import solve_ivp


def closed_loop_tf(num_g, den_g, num_h=(1.0,), den_h=(1.0,)):
    """Closed-loop T(s)=G/(1+GH) as (num, den) polynomials (high power first).

    Computed with exact polynomial arithmetic: numerator = G_num*H_den,
    denominator = G_den*H_den + G_num*H_num.
    """
    # numpy.polynomial works with ascending powers, so reverse in/out.
    ng = np.asarray(num_g, float)[::-1]
    dg = np.asarray(den_g, float)[::-1]
    nh = np.asarray(num_h, float)[::-1]
    dh = np.asarray(den_h, float)[::-1]
    num = P.polymul(ng, dh)
    den = P.polyadd(P.polymul(dg, dh), P.polymul(ng, nh))
    return num[::-1], den[::-1]


def closed_loop_poles(num_g, den_g, num_h=(1.0,), den_h=(1.0,)):
    """Poles of the closed-loop system T(s)=G/(1+GH)."""
    _, den = closed_loop_tf(num_g, den_g, num_h, den_h)
    return np.roots(den)


def pendulum_plant(m: float, L: float, g: float = 9.81):
    """Open-loop transfer function (num, den) from torque to angle."""
    num = [1.0]
    den = [m * L ** 2, 0.0, -m * g * L]
    return num, den


def pendulum_open_loop_poles(m: float, L: float, g: float = 9.81):
    """Open-loop poles s = +- sqrt(g/L) of the inverted pendulum."""
    _, den = pendulum_plant(m, L, g)
    return np.roots(den)


def simulate_pendulum_pd(m: float, L: float, Kp: float, Kd: float,
                         theta0: float, tspan=(0.0, 5.0), g: float = 9.81,
                         n: int = 1001):
    """Simulate the PD-controlled inverted pendulum from an initial tilt.

    State is [theta, theta_dot]; dynamics
        theta'' = (g/L) theta + tau/(m L^2),   tau = -(Kp theta + Kd theta').
    Returns ``(t, theta, theta_dot)``.
    """
    def deriv(_t, state):
        th, thd = state
        tau = -(Kp * th + Kd * thd)
        thdd = (g / L) * th + tau / (m * L ** 2)
        return [thd, thdd]

    t_eval = np.linspace(tspan[0], tspan[1], n)
    sol = solve_ivp(deriv, tspan, [theta0, 0.0], t_eval=t_eval, rtol=1e-9, atol=1e-12)
    return sol.t, sol.y[0], sol.y[1]


def pendulum_closed_loop_poles(m: float, L: float, Kp: float, Kd: float,
                               g: float = 9.81):
    """Closed-loop poles of the PD-controlled inverted pendulum.

    Characteristic polynomial: m L^2 s^2 + Kd s + (Kp - m g L).
    """
    den = [m * L ** 2, Kd, Kp - m * g * L]
    return np.roots(den)
