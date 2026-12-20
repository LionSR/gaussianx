"""Berry-phase quantities on a Brillouin-zone grid."""

import jax.numpy as jnp
import numpy as np
from numpy.testing import assert_allclose

from gaussianx.geometry.phase import plaquette_chern_number


def test_plaquette_chern_number_of_a_two_band_model():
    # The lower band of h(k) = sin kx σx + sin ky σy + (m + cos kx + cos ky) σz has |C| = 1
    # for 0 < |m| < 2, with opposite signs for the two signs of m, and C = 0 for |m| > 2.
    k = 2 * jnp.pi * jnp.arange(12) / 12
    kx, ky = jnp.meshgrid(k, k, indexing="ij")

    def lower_band(mass):
        dz = mass + jnp.cos(kx) + jnp.cos(ky)
        dm = jnp.sin(kx) - 1j * jnp.sin(ky)
        h = jnp.stack([jnp.stack([dz, dm], -1), jnp.stack([dm.conj(), -dz], -1)], -2)
        return jnp.linalg.eigh(h)[1][..., :1]

    values = [plaquette_chern_number(lower_band(m)) for m in (1.0, -1.0, 3.0)]
    assert_allclose(np.abs(values), [1, 1, 0], atol=1.0e-12)
    assert_allclose(values[0], -values[1], atol=1.0e-12)

    frame = lower_band(1.0)
    gauge = jnp.exp(1j * jnp.asarray(np.random.default_rng(5).uniform(0, 6, size=(12, 12, 1, 1))))
    assert_allclose(plaquette_chern_number(frame * gauge), values[0], atol=1.0e-12)
    assert_allclose(plaquette_chern_number(frame, jnp.full((12, 12), 0.3)), 0.3 * values[0], atol=1.0e-12)
