"""Decay of a level into a bath (`gaussianx.observable.resolvent`), for a bath with closed forms."""

from dataclasses import dataclass
from typing import ClassVar

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gaussianx.observable import resolvent


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class HalfChain:
    """The end site of a semi-infinite chain with hopping one."""

    bands: ClassVar[tuple[int, ...]] = (1,)

    @property
    def edges(self):
        return jnp.array([-2.0, 2.0])

    def green(self, z, interval):
        return (z - resolvent.branch_root(z, self.edges, interval)) / 2


@pytest.mark.parametrize(
    ("coupling", "poles", "residue"),
    [
        (0.6, [np.nan, -0.45j, np.nan], 1.28125),
        (1.0, [np.nan, np.nan, np.nan], 0.0),  # the level is one more site of the chain
        (2.0, [-4 / np.sqrt(3), np.nan, 4 / np.sqrt(3)], 1 / 3),
    ],
)
def test_level_at_the_end_of_a_semi_infinite_chain(coupling, poles, residue):
    r"""Poles at zero detuning with $a = g^2$: $-ia/\sqrt{1 - a}$ for $a < 1$ and $\pm a/\sqrt{a - 1}$ for $a > 2$.

    Both have the residue $(a - 2)/(2a - 2)$.
    """
    with jax.enable_x64():
        dec = resolvent.decompose(HalfChain(), 0.0, coupling)
        np.testing.assert_allclose(dec.poles, poles, atol=1e-13)
        np.testing.assert_allclose(dec.residues, np.where(np.isnan(poles), 0.0, residue), atol=1e-13)

        # The amplitude equals that of a finite chain until the reflection from its far end returns.
        n = 80
        hopping = -np.ones(n)
        hopping[0] = coupling
        energies, states = np.linalg.eigh(np.diag(hopping, 1) + np.diag(hopping, -1))
        t = np.linspace(1.0, 40.0, 14)
        finite = np.exp(-1j * np.outer(t, energies)) @ states[0] ** 2
        np.testing.assert_allclose(dec.amplitude(t), finite, atol=1e-12)


def test_poles_alone_agree_with_the_decomposition():
    """`bound_states` and `unstable_pole` at a finite detuning, for either sign of the coupling."""
    with jax.enable_x64():
        for detuning, coupling in ((-2.2, 0.5), (1.3, -0.4), (0.0, 0.0)):
            dec = resolvent.decompose(HalfChain(), detuning, coupling)
            np.testing.assert_allclose(dec.amplitude(0.0), 1.0, atol=1e-13)
            energies, weights = resolvent.bound_states(HalfChain(), detuning, coupling)
            pole, residue = resolvent.unstable_pole(HalfChain(), detuning, coupling, 1)
            np.testing.assert_array_equal(dec.poles, [energies[0], pole, energies[1]])
            np.testing.assert_array_equal(dec.residues, [weights[0], residue, weights[1]])
