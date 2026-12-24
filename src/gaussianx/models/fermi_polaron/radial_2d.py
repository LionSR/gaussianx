"""2D Lee–Low–Pines Fermi polaron in angular-momentum radial channels (arXiv:2209.10998)."""

from collections.abc import Callable
from copy import replace
from dataclasses import dataclass, field
import math

import jax
import jax.numpy as jnp
from jax import Array
import numpy as np

from ...gaussian.fermion_overlap import slater_overlap
from ._common import MeanField, abs2


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class RadialSlater:
    r"""Slater determinant with equal orbitals in the angular-momentum channels $n$ and $-n$.

    `X0` of shape `(n_p, N_0)` holds the orbitals of $n = 0$ and `Xr` of shape `(n_lam, n_p, N_F)` those of
    $n = 1, \dots, n_\Lambda$, which all occur twice.
    """

    X0: Array
    Xr: Array

    def overlap(self, other: "RadialSlater") -> Array:
        r"""Overlap $\langle \mathrm{self} | \mathrm{other} \rangle$ with all channels $|n| \le n_\Lambda$."""
        return slater_overlap(self.X0, other.X0) * jnp.prod(slater_overlap(self.Xr, other.Xr) ** 2)


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class FermiPolaron2DRadial:
    r"""2D Lee–Low–Pines Fermi polaron at $\mathbf{K}_0 = 0$ in angular-momentum channels (`arXiv:2209.10998`, Eqs. 18–24).

    The modes of every channel are the midpoints `p` of a radial grid of spacing `dp`, of which the lowest
    `N_F` form the Fermi sea. The channels $|n| \le n_\Lambda$ = `n_lam` vary and those beyond keep the
    Fermi sea. The energy

    $$
    E_0 = \sum_{|n| \le n_\Lambda} \mathrm{tr}\, \frac{p^2}{2 m_r} P_n
    + \frac{g \delta_p}{2\pi} \sum_{pp'} \sqrt{p p'}\, (P_0)_{pp'}
    - \frac{1}{2 m_{\mathrm{imp}}} \sum_{n = -n_\Lambda - 1}^{n_\Lambda} \mathrm{tr}\, p P_n p P_{n+1}
    $$

    has a negative exchange term, so that its derivative is the mean field of Eq. (21). The coupling follows
    from the binding energy `E_B` $= (2 m_r a_{\mathrm{2D}}^2)^{-1}$ of the impurity with one fermion,
    $1/g = -(\delta_p / 2\pi) \sum_p p\, (E_B + p^2 / 2 m_r)^{-1}$.
    """

    p: Array
    dp: Array | float
    k_F: Array | float
    m: Array | float
    inv_M: Array | float
    g: Array | float
    E_B: Array | float
    n_lam: int = field(metadata={"static": True})
    N_F: int = field(metadata={"static": True})

    multiplicity = RadialSlater(1, 2)

    @classmethod
    def from_scattering(
        cls,
        inv_kFa: float,
        *,
        m_imp: float = 1.0,
        m_b: float = 1.0,
        k_F: float = 1.0,
        dp_over_kF: float = 1.0 / 20.0,
        k_lam_over_kF: float = 20.0,
        n_lam: int = 8,
    ) -> "FermiPolaron2DRadial":
        r"""Build the grid $p < k_\Lambda$ with the spacing $\delta_p$ for the interaction strength $(k_F a_{\mathrm{2D}})^{-1}$."""
        dp = dp_over_kF * k_F
        p = (np.arange(round(k_lam_over_kF / dp_over_kF)) + 0.5) * dp
        H = cls(
            p=jnp.asarray(p),
            dp=float(dp),
            k_F=float(k_F),
            m=float(m_b),
            inv_M=float(1.0 / m_imp),
            g=0.0,
            E_B=0.0,
            n_lam=int(n_lam),
            N_F=int(np.sum(p < k_F)),
        )
        return H.with_scattering(inv_kFa)

    def with_scattering(self, inv_kFa: float) -> "FermiPolaron2DRadial":
        r"""Return a copy with another interaction strength $(k_F a_{\mathrm{2D}})^{-1}$."""
        E_B = float(0.5 * (1.0 / self.m + self.inv_M) * (inv_kFa * self.k_F) ** 2)
        pairs = np.sum(np.asarray(self.p) / (E_B + np.asarray(self.kinetic)))
        return replace(self, g=-2.0 * math.pi / (self.dp * float(pairs)), E_B=E_B)

    @property
    def n_p(self) -> int:
        return self.p.shape[0]

    @property
    def E_F(self) -> Array | float:
        return self.k_F**2 / (2.0 * self.m)

    @property
    def kinetic(self) -> Array:
        r"""Energies $p^2 / 2 m_r$ of a fermion and an impurity of opposite momenta."""
        return 0.5 * (1.0 / self.m + self.inv_M) * self.p**2

    def fermi_sea(self, extra: int = 0) -> RadialSlater:
        """The filled Fermi sea, with `extra` more fermions in the channel $n = 0$."""
        X = jnp.eye(self.n_p, self.N_F + extra, dtype=self.p.dtype)
        return RadialSlater(X, jnp.broadcast_to(X[:, : self.N_F], (self.n_lam, self.n_p, self.N_F)))

    @property
    def E_FS(self) -> float:
        """Energy of the Fermi sea with an impurity that does not interact."""
        return float(replace(self, g=0.0).energy(self.fermi_sea()))

    def energy(self, state: RadialSlater) -> Array:
        r"""Energy $E_0$ of the channels $|n| \le n_\Lambda$ and of their recoil against the Fermi sea beyond."""
        X0, Xr, p = state.X0, state.Xr, self.p[:, None]
        n = jnp.sum(abs2(X0), axis=-1) + 2.0 * jnp.sum(abs2(Xr), axis=(0, 2))
        contact = jnp.sum(abs2(jnp.sqrt(self.p) @ X0))
        exchange = (
            jnp.sum(abs2(X0.conj().T @ (p * Xr[0])))
            + jnp.sum(abs2(Xr[:-1].conj().mT @ (p * Xr[1:])))
            + jnp.sum(abs2((p * Xr[-1])[: self.N_F]))
        )
        return self.kinetic @ n + self.g * self.dp / (2.0 * math.pi) * contact - self.inv_M * exchange

    def mean_field(self, state: RadialSlater) -> RadialSlater:
        """The `MeanField` of every channel, in place of its orbitals."""
        X0, Xr, p = state.X0, state.Xr, self.p[:, None]
        W0 = jnp.concatenate([jnp.sqrt(p), p * Xr[0]], axis=1)
        w0 = jnp.full(W0.shape[1], -self.inv_M).at[0].set(self.g * self.dp / (2.0 * math.pi))
        # A channel n > 0 recoils against n - 1 and n + 1. Columns of zeros in place of the additional
        # orbitals of n = 0 make the channels n - 1 equally large.
        extra = X0.shape[1] - self.N_F
        below = jnp.concatenate([X0[None], jnp.pad(Xr[:-1], ((0, 0), (0, 0), (0, extra)))])
        above = jnp.concatenate([Xr[1:], self.fermi_sea().Xr[:1]])
        Wr = p * jnp.concatenate([below, above], axis=2)
        wr = jnp.full(Wr.shape[2], -0.5 * self.inv_M)
        return RadialSlater(MeanField(self.kinetic, W0, w0), MeanField(self.kinetic, Wr, wr))

    def starts(self) -> tuple[RadialSlater, ...]:
        """States from which `ground_state` minimizes the energy."""
        return (self.fermi_sea(),)

    def sectors(self, state: RadialSlater):
        r"""Arguments of `_sector_frequencies` for the fluctuations that are even and odd under $n \to -n$.

        Channel zero belongs to the even sector alone, and is coupled there to both channels $\pm 1$.
        """
        field = self.mean_field(state)
        frames = [np.asarray(X) for X in (state.X0, *state.Xr)]
        fields = [np.asarray(h) for h in (field.X0.dense(), *field.Xr.dense())]
        bonds = np.full(self.n_lam, 0.5 * float(self.inv_M))
        bonds[0] *= math.sqrt(2.0)
        exchange = np.diag(bonds, 1) + np.diag(bonds, -1)
        kernels = np.asarray(self.p)[None, :]
        return [
            (frames[first:], fields[first:], kernels, exchange[first:, first:], 0.0) for first in (0, 1)
        ]


def molecular_wavefunction_radial(
    H: FermiPolaron2DRadial, *, kind: str = "B", inv_kFa_X: float = 4.0
) -> RadialSlater:
    r"""Fermi sea and one more fermion bound to the impurity in the empty modes (`arXiv:2209.10998`, Eqs. 32–34).

    The bound orbital is $\sqrt{p} / (p^2 + a_X^{-2})$ for `kind="B"`, a molecule of the size $a_X$ given by
    `inv_kFa_X` $= (k_F a_X)^{-1}$, and Yosida's $\sqrt{p} / (p^2 + a_{\mathrm{2D}}^{-2} - k_F^2)$ for `kind="M"`.
    """
    p = np.asarray(H.p)[H.N_F :]
    if kind == "B":
        denominator = p**2 + (inv_kFa_X * H.k_F) ** 2
    elif kind == "M":
        denominator = p**2 + 2.0 * float(H.E_B) / (1.0 / H.m + H.inv_M) - H.k_F**2
    else:
        raise ValueError(f"Unknown molecular wavefunction kind {kind!r}; use 'B' or 'M'.")
    pair = np.concatenate([np.zeros(H.N_F), np.sqrt(p) / denominator])
    sea = H.fermi_sea()
    X0 = np.column_stack([np.asarray(sea.X0), pair / np.linalg.norm(pair)])
    return replace(sea, X0=jnp.asarray(X0))


def _density(waves: Array, state: RadialSlater) -> Array:
    return jnp.sum(abs2(waves[0] @ state.X0), axis=1) + 2.0 * jnp.sum(
        abs2(waves[1:] @ state.Xr), axis=(0, 2)
    )


def density_profile_radial(H: FermiPolaron2DRadial, r: Array) -> Callable[[RadialSlater], Array]:
    r"""Function of a state that gives the density of the fermions at the distances `r` from the impurity.

    $\rho(r) = \sum_{|n| \le n_\Lambda} \sum_a \big|\sum_p \sqrt{p\,\delta_p / 2\pi}\, J_n(p r) X^n_{pa}\big|^2$.
    It can be the `observer` of `evolve_ramsey`.
    """
    from scipy.special import jv

    p = np.asarray(H.p)
    waves = jv(np.arange(H.n_lam + 1)[:, None, None], np.outer(r, p))
    return jax.tree_util.Partial(_density, jnp.asarray(waves * np.sqrt(p * H.dp / (2.0 * math.pi))))
