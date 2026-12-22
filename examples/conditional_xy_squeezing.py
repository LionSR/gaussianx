"""Spin squeezing in an open dipolar XY array via magnetization-conditioned Bargmann branches.

Demonstrates ``gaussianx.lattice.power_law_coupling`` together with
``gaussianx.models.conditional_xy.trajectory_grid`` on open 3x3 and 4x4 squares
(finishes in a few seconds on CPU).
"""

import jax
import numpy as np

from gaussianx import lattice
from gaussianx.models import conditional_xy


def main() -> None:
    with jax.enable_x64():
        dt_us = 0.005
        n_steps = 121
        times = dt_us * np.arange(n_steps)
        strength = 2.0 * np.pi * 0.25  # rad / us

        for side in (3, 4):
            lat = lattice.Lattice.rectangular((side, side), pbc=False)
            coupling = lattice.power_law_coupling(lat, exponent=3.0, strength=strength)
            obs = conditional_xy.trajectory_grid(coupling, dt_us, n_steps)
            pol, vy, yz, xi2, pops, missing = jax.device_get(obs)

            db = 10.0 * np.log10(xi2)
            best = int(np.argmin(db))
            assert np.allclose(pops.sum(-1), 1.0, atol=1e-10)
            print(
                f"{side}x{side} ({lat.n_sites:2d} spins): "
                f"min xi_R^2 = {db[best]:.3f} dB at t = {times[best]:.3f} us "
                f"(M = {pol[best]:.4f}, tail = {missing[best]:.2e})"
            )


if __name__ == "__main__":
    main()
