r"""Analytical energies of the adiabatic protocol of arXiv:2606.20551 (Sec. V and Appendix B)."""

import numpy as np

from reproduce_2606_20551 import ETA

from gaussianx.models import gaussian_cooling as gc


def one_frequency(kappa):
    """Appendix A.4: the optimal energy of cooling with one frequency, reached at theta = pi/2."""
    return 9 / 4 * ETA ** (-4 / 3) * kappa ** (2 / 3)


def optimum(theta, kappa, realistic=False):
    """Optimal energy for large N. The realistic protocol starts from the state cooled at pi/2."""
    if theta > np.pi / 4:
        e = 3 * (np.cos(theta) ** 2 / 8) ** (1 / 3) * kappa ** (2 / 3)
    else:
        x = np.sin(2 * theta) ** 2
        B = np.sqrt(1 - np.sin(2 * theta)) / (np.pi * np.sqrt(landau_zener(theta)) * np.sqrt(1 - x / 8 - x**2 / 17))
        e = 3 / 2 ** (1 / 3) * B ** (2 / 3) * kappa ** (1 / 3)
    return e + realistic * one_frequency(kappa)


def landau_zener(theta):
    """The constant G in the excitation probability exp(-pi G T delta^2) of a mode at the distance delta from pi."""
    return np.cos(theta) ** 2 / (1 + np.cos(theta) - np.sin(theta)) ** 3


def excitation(theta, q, T):
    """Probability that the ramp of duration T excites the mode q."""
    if theta < np.pi / 4:
        return np.exp(-np.pi * landau_zener(theta) * T * (np.pi - q) ** 2)
    s = np.linspace(0, 1, 401)
    f = 1 + s[:, None] * (np.sin(theta) + np.cos(theta) * np.cos(q) - 1)
    r = s[:, None] * np.cos(theta) * np.sin(q)
    epsilon = np.hypot(f, r)
    phase = np.exp(1j * T * 2 * np.trapezoid(epsilon, s, axis=0))
    # <1|d/ds|0> is half the rate of change of the angle of (f, r), here at the two ends.
    first, last = (np.cos(theta) * np.sin(q) / (2 * epsilon[i] ** 2) for i in (0, -1))
    return np.abs(phase * last / (2 * epsilon[-1]) - first / (2 * epsilon[0])) ** 2 / T**2


def noisy(e, kappa_t):
    """Relative energy with depolarizing noise, from the noiseless `e` and the product of kappa and the duration."""
    return 1 - np.exp(-2 * kappa_t) * (1 - e)


def ramp_energy(theta, N, T, kappa):
    """Relative energy after a ramp of duration T with noise, from `excitation`."""
    q, count = gc.half_momenta(N)
    e = np.array([gc.chain_energy(theta, q, count, 2 * excitation(theta, q, x)) for x in T])
    return noisy(e, kappa * T)


def best_energy(T, e, kappa):
    """Smallest energy over the durations T with noise."""
    return noisy(e, np.multiply.outer(kappa, T)).min(-1)
