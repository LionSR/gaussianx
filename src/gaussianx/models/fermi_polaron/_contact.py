"""Fermi polarons with a contact interaction on a grid of momenta, in any dimension."""

from copy import replace
from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
from jax import Array
import numpy as np

from ...gaussian import fermions
from ...vqs.gaussian import FermionGaussian
from ...vqs.gaussian_sum import SlaterKet
from ._common import MeanField, abs2


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class ContactPolaron:
    r"""Impurity with a contact interaction in a periodic box of fermions, in the frame of the impurity.

    $$
    H = \sum_{\mathbf{k}} \frac{k^2}{2m} c_{\mathbf{k}}^\dagger c_{\mathbf{k}}
    + \frac{g}{L^D} \sum_{\mathbf{k}\mathbf{k}'} c_{\mathbf{k}}^\dagger c_{\mathbf{k}'}
    + \frac{1}{2M} \Big(\mathbf{K} - \sum_{\mathbf{k}} \mathbf{k}\, c_{\mathbf{k}}^\dagger c_{\mathbf{k}}\Big)^2
    $$

    The columns of `k`, of shape `(D, n_modes)`, are the momenta of the modes, `K` of shape `(D,)` is the
    total momentum, `N` the number of fermions, and `inv_M` is zero for a static impurity.
    """

    k: Array
    K: Array
    L: Array | float
    k_F: Array | float
    m: Array | float
    inv_M: Array | float
    g: Array | float
    N: int = field(metadata={"static": True})

    sector = "fermion"
    multiplicity = SlaterKet(1)

    @property
    def n_modes(self) -> int:
        return self.k.shape[1]

    @property
    def E_F(self) -> Array | float:
        return self.k_F**2 / (2.0 * self.m)

    @property
    def t_F(self) -> Array | float:
        return 1.0 / self.E_F

    @property
    def kinetic(self) -> Array:
        r"""Energies $k^2 / 2m + k^2 / 2M$ of a fermion and an impurity of opposite momenta."""
        return 0.5 * (1.0 / self.m + self.inv_M) * jnp.sum(self.k**2, axis=0)

    @property
    def fermi_sea_indices(self) -> np.ndarray:
        """Modes of the `N` smallest momenta."""
        return np.sort(np.argsort(np.sum(np.asarray(self.k) ** 2, axis=0), kind="stable")[: self.N])

    def fermi_sea(self) -> SlaterKet:
        """The filled Fermi sea."""
        occupied = np.arange(self.n_modes)[:, None] == self.fermi_sea_indices
        return SlaterKet(jnp.asarray(occupied, dtype=self.k.dtype))

    @property
    def E_FS(self) -> float:
        r"""Energy of the Fermi sea with an impurity that does not interact, at $\mathbf{K} = 0$."""
        return float(replace(self, g=0.0, K=jnp.zeros_like(self.K)).energy(self.fermi_sea()))

    def momentum(self, state: SlaterKet | FermionGaussian) -> Array:
        r"""Momentum $\langle \mathbf{P}_f \rangle$ of the fermions, of shape `(D,)`."""
        if isinstance(state, SlaterKet):
            return self.k @ jnp.sum(abs2(state.orbitals), axis=-1)
        return self.k @ jnp.diagonal(state.density_matrix).real

    def energy(self, state: SlaterKet | FermionGaussian) -> Array:
        r"""Energy $\langle H \rangle$, with the pairing of a `FermionGaussian` included."""
        k2 = jnp.sum(self.k**2, axis=0)
        if isinstance(state, SlaterKet):
            X = state.orbitals
            n = jnp.sum(abs2(X), axis=-1)
            contact = jnp.sum(abs2(jnp.sum(X, axis=0)))
            variance = k2 @ n - jnp.sum(abs2(X.conj().T @ (self.k[:, :, None] * X)))
        else:
            n, correlations = fermions.density_correlations(state.Gamma_f)
            contact = jnp.sum(state.density_matrix).real
            variance = jnp.sum((self.k @ correlations) * self.k)
        recoil = jnp.sum((self.K - self.k @ n) ** 2) + variance
        volume = self.L ** self.k.shape[0]
        return k2 @ n / (2.0 * self.m) + self.g / volume * contact + 0.5 * self.inv_M * recoil

    def mean_field(self, state: SlaterKet) -> SlaterKet:
        """The `MeanField` in place of the orbitals of `state`."""
        drift = self.inv_M * (self.momentum(state) - self.K)
        W = jnp.concatenate(
            [jnp.ones((self.n_modes, 1)), *(k[:, None] * state.orbitals for k in self.k)], axis=1
        )
        w = jnp.full(W.shape[1], -self.inv_M).at[0].set(self.g / self.L ** self.k.shape[0])
        return SlaterKet(MeanField(self.kinetic + drift @ self.k, W, w))

    def starts(self) -> tuple[SlaterKet, ...]:
        """States from which `ground_state` minimizes the energy."""
        return (self.fermi_sea(),)

    def sectors(self, state: SlaterKet):
        """Arguments of `_sector_frequencies`: one channel, coupled to itself by the recoil."""
        h = np.asarray(self.mean_field(state).orbitals.dense())
        inv_M = float(self.inv_M)
        return [([np.asarray(state.orbitals)], [h], np.asarray(self.k), np.array([[inv_M]]), inv_M)]
