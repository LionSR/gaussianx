"""2D Lee–Low–Pines Fermi polaron on a Cartesian periodic box at finite total momentum K_0."""

from copy import replace
from dataclasses import dataclass
import math

import jax
import jax.numpy as jnp
from jax import Array
import numpy as np

from ...vqs.gaussian_sum import SlaterKet
from ._contact import ContactPolaron


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class FermiPolaron2DCartesian(ContactPolaron):
    r"""2D Lee–Low–Pines Fermi polaron on a square box at any total momentum $\mathbf{K}_0$ (`arXiv:2209.10998`, Eqs. 4–14).

    It is a `ContactPolaron` with $D = 2$. The coupling follows from the binding energy `E_B`
    $= (2 m_r a_{\mathrm{2D}}^2)^{-1}$ of the impurity with one fermion,
    $1/g = -L^{-2} \sum_{\mathbf{k}} (E_B + k^2 / 2 m_r)^{-1}$.
    """

    E_B: Array | float

    @classmethod
    def box(
        cls,
        inv_kFa: float,
        *,
        m_imp: float = 5.0,
        m_b: float = 1.0,
        k_F: float = 1.0,
        dp_over_kF: float = 1.0 / 6.0,
        k_lam_over_kF: float = 4.5,
        K0: tuple[float, float] = (0.0, 0.0),
    ) -> "FermiPolaron2DCartesian":
        r"""Build the disk $|\mathbf{k}| < k_\Lambda$ of momenta with the spacing $\delta_p = 2\pi/L$."""
        dp, k_lam = dp_over_kF * k_F, k_lam_over_kF * k_F
        n_max = math.floor(k_lam / dp + 1e-12)
        axis = dp * np.arange(-n_max, n_max + 1.0)
        k = np.stack(np.meshgrid(axis, axis, indexing="ij")).reshape(2, -1)
        k2 = np.sum(k**2, axis=0)
        disk = k2 < k_lam**2 - 1e-12
        H = cls(
            k=jnp.asarray(k[:, disk]),
            K=jnp.zeros(2),
            L=float(2.0 * math.pi / dp),
            k_F=float(k_F),
            m=float(m_b),
            inv_M=float(1.0 / m_imp),
            g=0.0,
            N=int(np.sum(k2 <= k_F**2 + 1e-12)),
            E_B=0.0,
        )
        return H.with_params(inv_kFa=inv_kFa, K0=K0)

    def with_params(
        self, *, inv_kFa: float | None = None, K0: tuple[float, float] | None = None
    ) -> "FermiPolaron2DCartesian":
        """Return a copy with another scattering strength or total momentum."""
        H = self if K0 is None else replace(self, K=jnp.asarray(K0, dtype=self.k.dtype))
        if inv_kFa is None:
            return H
        E_B = float(0.5 * (1.0 / self.m + self.inv_M) * (inv_kFa * self.k_F) ** 2)
        g = -(self.L**2) / float(np.sum(1.0 / (E_B + np.asarray(self.kinetic))))
        return replace(H, g=g, E_B=E_B)

    def starts(self) -> tuple[SlaterKet, ...]:
        r"""The Fermi sea and, for $K_0 > 0.35 k_F$, the molecule.

        The molecule takes the fermion closest to $-k_F \mathbf{K}_0 / K_0$ out of the Fermi sea and binds it to
        the impurity in the empty modes.
        """
        sea, K = self.fermi_sea(), np.asarray(self.K)
        size = np.linalg.norm(K)
        if size <= 0.35 * self.k_F:
            return (sea,)
        k, occupied = np.asarray(self.k), self.fermi_sea_indices
        hole = np.argmin(np.sum((k[:, occupied] + self.k_F * K[:, None] / size) ** 2, axis=0))
        pair = 1.0 / (self.E_B + np.asarray(self.kinetic))
        pair[occupied] = 0.0
        X = np.array(sea.orbitals)
        X[:, hole] = pair / np.linalg.norm(pair)
        return sea, SlaterKet(jnp.asarray(X))
