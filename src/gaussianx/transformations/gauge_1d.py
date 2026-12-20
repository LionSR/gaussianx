r"""$(1+1)\mathrm{D}$ $\mathrm{U}(1)$ and $\mathrm{SU}(2)$ lattice gauge theory Gauss-law elimination (`1805.05190`, `1811.04899`)."""

from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
from jax import Array

from .base import Unitary


def staggered_background_charge(N: int, dtype=jnp.float64) -> Array:
    r"""Return staggered background charge $s_i = \frac{1}{2}\left(1 - (-1)^{i+1}\right)$ for 0-based $i = 0, \dots, N-1$.

    Matches the 1-based Kogut–Susskind convention $Q_i = n_i - s_i$ (odd 1-based sites have
    $s = 1$, even 1-based sites have $s = 0$).
    """
    idx = jnp.arange(1, N + 1)
    return (0.5 * (1.0 - ((-1.0) ** idx))).astype(dtype)


def obc_electric_kernel(N: int, dtype=jnp.float64) -> Array:
    r"""Exact OBC Gauss-law electric kernel $(K_{\mathrm{OBC}})_{ij} = N - 1 - \max(i, j)$ (PSD on all sectors)."""
    idx = jnp.arange(N, dtype=dtype)
    return (N - 1) - jnp.maximum(idx[:, None], idx[None, :])


def neutral_symmetric_kernel(N: int, dtype=jnp.float64) -> Array:
    r"""Reflection-symmetric PSD kernel $(K_{\mathrm{sym}})_{ij} = \frac{N - 1}{2} - \frac{|i - j|}{2}$.

    Equivalent to $K_{\mathrm{OBC}}$ only on the exact neutral charge sector
    $\sum_i Q_i = 0$ (with $E_0 = 0$). Strictly positive semidefinite across all Fock
    sectors (unlike the bare Coulomb kernel $(V_{\mathrm{coul}})_{ij} = -|i - j|/2$).
    """
    idx = jnp.arange(N, dtype=dtype)
    return 0.5 * (N - 1) - 0.5 * jnp.abs(idx[:, None] - idx[None, :])


def bare_coulomb_kernel(N: int, dtype=jnp.float64) -> Array:
    r"""Indefinite bare 1D Coulomb kernel $(V_{\mathrm{coul}})_{ij} = -|i - j|/2$ (`1805.05190`, Eq. 240)."""
    idx = jnp.arange(N, dtype=dtype)
    return -0.5 * jnp.abs(idx[:, None] - idx[None, :])


def electric_kernel(kind: str, N: int, dtype=jnp.float64) -> Array:
    r"""Return the $N \times N$ electric kernel named `kind`.

    `"obc"` is `obc_electric_kernel`, `"neutral_sym"` is `neutral_symmetric_kernel`
    and `"bare_coulomb"` is `bare_coulomb_kernel`; any other name raises `ValueError`.
    """
    if kind == "obc":
        return obc_electric_kernel(N, dtype=dtype)
    if kind == "neutral_sym":
        return neutral_symmetric_kernel(N, dtype=dtype)
    if kind == "bare_coulomb":
        return bare_coulomb_kernel(N, dtype=dtype)
    raise ValueError(f"Unknown electric kernel {kind!r}.")


def electric_flux_obc(charges: Array, E0: float | Array = 0.0) -> Array:
    r"""Exact OBC link electric fluxes $E_\ell = E_0 + \sum_{j \le \ell} Q_j$ for $\ell = 0, \dots, N-2$."""
    return jnp.asarray(E0) + jnp.cumsum(charges[:-1], axis=0)


def obc_boundary_flux_terms(N: int, E0: float | Array, g: float | Array, dtype=jnp.float64) -> tuple[Array, Array]:
    r"""Return `(linear_coeffs, constant_shift)` from boundary electric flux $E_0$ in $\frac{1}{2} g^2 \sum_\ell E_\ell^2$.

    With $E_\ell = E_0 + \sum_{j \le \ell} Q_j$ ($\ell = 0, \dots, N-2$):

    $$
    \frac{1}{2} g^2 \sum_{\ell=0}^{N-2} E_\ell^2
    = \frac{1}{2} g^2 Q^T K_{\mathrm{OBC}} Q + \sum_{j=0}^{N-1} c_j Q_j + c_0,
    $$

    where $c_j = g^2 E_0 (N - 1 - j)$ (`linear_coeffs`) and
    $c_0 = \frac{1}{2} g^2 (N - 1) E_0^2$ (`constant_shift`).
    """
    j = jnp.arange(N, dtype=dtype)
    g2 = jnp.asarray(g, dtype=dtype) ** 2
    E0_v = jnp.asarray(E0, dtype=dtype)
    linear = g2 * E0_v * ((N - 1) - j)
    const = 0.5 * g2 * (N - 1) * (E0_v * E0_v)
    return linear, const


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class GaussLawElimination1D(Unitary):
    r"""Exact $(1+1)\mathrm{D}$ $\mathrm{U}(1)$ OBC Gauss-law gauge elimination with boundary flux $E_0$.

    Maps the gauge-invariant Kogut–Susskind subspace $G_j = E_j - E_{j-1} - Q_j = 0$
    (with $E_{-1} = E_0$) onto a pure fermionic problem (`reference_sector="fermion"`).
    """

    E0: Array = field(default_factory=lambda: jnp.asarray(0.0))
    q_ext: Array | None = None
    kernel_kind: str = field(default="obc", metadata={"static": True})
    reference_sector: str = field(default="fermion", metadata={"static": True})
    complex_frame = False

    def electric_kernel(self, N: int, dtype=jnp.float64) -> Array:
        return electric_kernel(self.kernel_kind, N, dtype=dtype)


def su2_static_self_energy(K: Array, g: float | Array, n1: int, n2: int) -> Array:
    r"""Exact static $\mathrm{SU}(2)$ charge self-energy $\frac{3 g^2}{8} (K_{n_1 n_1} + K_{n_2 n_2})$.

    Arises from $\frac{1}{2} g^2 K_{n_\alpha n_\alpha} \sum_{a=1}^3 (q_\alpha^a)^2 = \frac{3}{8} g^2 K_{n_\alpha n_\alpha}$
    for fundamental $\mathrm{SU}(2)$ static charges $q_\alpha^a = \frac{1}{2} \sigma_\alpha^a$.
    """
    g2 = jnp.asarray(g) ** 2
    return (3.0 / 8.0) * g2 * (K[n1, n1] + K[n2, n2])
