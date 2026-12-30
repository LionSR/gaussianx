r"""$\mathrm{U}(1)$ and $\mathrm{SU}(2)$ gauge theories on an open chain without their gauge field (`1805.05190`)."""

from dataclasses import dataclass, field
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ..gaussian import fermion_twist, fermions, pfaffian
from ..transformations.gauge_1d import electric_kernel, staggered_background_charge, staggered_chain
from ..vqs import FermionGaussian, FermionMoments
from .terms import OperatorSum, fermion_density_density_word, fermion_quadratic_word


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class Schwinger1D:
    r"""Schwinger model of staggered fermions on an open chain, with the electric field given by Gauss's law.

    $$
    H = \varepsilon \sum_{j=0}^{N-2} (c_j^\dagger c_{j+1} + \mathrm{h.c.})
      + m \sum_{j=0}^{N-1} (-1)^{j+1} n_j
      + \tfrac{1}{2} g^2 \sum_{\ell=0}^{N-2} E_\ell^2, \qquad
    E_\ell = E_0 + \sum_{j \le \ell} Q_j.
    $$

    The charges $Q_j = n_j - s_j + q_j$ hold the background $s_j$ of `staggered_background_charge` and the
    static charges $q_j$ of `q_ext`. The field `E0` that enters at the left end acts like a charge on the first
    site. `kernel` is that of `electric_kernel`, where `"neutral_sym"` needs a total charge of zero.
    """

    N: int = field(metadata={"static": True})
    eps: Array
    mass: Array
    g: Array
    E0: Array = field(default_factory=lambda: jnp.asarray(0.0))
    q_ext: Array | None = None
    kernel: str = field(default="obc", metadata={"static": True})
    sector = "fermion"

    def _charge_offsets(self, dtype) -> Array:
        """What the charges hold besides the fermions, with the incoming field on the first site."""
        offsets = (-staggered_background_charge(self.N, dtype=dtype)).at[0].add(self.E0)
        return offsets if self.q_ext is None else offsets + jnp.asarray(self.q_ext, dtype=dtype)

    def energy(self, state) -> Array:
        r"""Energy of a Gaussian state, pure or mixed, with or without pairing."""
        Gamma_f = state.Gamma_f
        n, fluctuations = fermions.density_correlations(Gamma_f)
        charge = n + self._charge_offsets(n.dtype)
        chain = staggered_chain(self.N, self.eps, self.mass, n.dtype)
        K = electric_kernel(self.kernel, self.N, dtype=n.dtype)
        electric = 0.5 * self.g**2 * jnp.sum(K * (jnp.outer(charge, charge) + fluctuations))
        return jnp.sum(chain * Gamma_f[self.N :, self.N :]).real + electric

    def electric_flux(self, state) -> Array:
        r"""Electric fields $\langle E_\ell \rangle$ on the links $\ell = 0 \dots N - 2$."""
        n, _ = fermions.density_correlations(state.Gamma_f)
        return jnp.cumsum(n + self._charge_offsets(n.dtype))[:-1]

    def to_operator_sum(self, *, dtype=jnp.float64) -> OperatorSum:
        r"""The hopping and mass, and the interaction of the charges, as an `OperatorSum`."""
        dtype = jnp.result_type(self.eps, self.mass, self.g, self.E0, dtype)
        chain = staggered_chain(self.N, self.eps, self.mass, dtype)
        K = electric_kernel(self.kernel, self.N, dtype=dtype)
        words = (
            fermion_quadratic_word(chain),
            fermion_density_density_word(self.g**2 * K, offset=self._charge_offsets(dtype)),
        )
        return OperatorSum(words, sector="fermion")


# Unitaries u of the two colors, after which P_x and P_y are the parities of the second one.
_X_FRAME = np.array([[1.0, 1.0], [1.0, -1.0]]) / np.sqrt(2.0)
_Y_FRAME = np.array([[1.0, -1.0j], [1.0, 1.0j]]) / np.sqrt(2.0)


def _normal_parity(rho: Array) -> tuple[Array, Array]:
    r"""$\langle P \rangle$ and $\langle P\, \psi_{an}^\dagger \psi_{bn} \rangle$ for a state without pairing.

    `rho` holds $\langle \psi_{an}^\dagger \psi_{bm} \rangle$ in the order `(a, n, b, m)`, and the second result has the
    order `(a, b, n)`. $P$ is the parity of the second color. These are the entries of
    `fermion_twist.normal_parity_2pt` with both modes on one site. With the blocks $\rho_{ab}$ of the colors and
    $A = 1 - 2 \rho_{11}$, the identity $2 \rho_{11}\, \mathrm{adj}(A) = \mathrm{adj}(A) - \det(A)$ saves all but one
    of the matrix products.
    """
    (r00, r01), (r10, r11) = rho.swapaxes(1, 2)
    parity, adjugate = pfaffian.det_and_adjugate(jnp.eye(len(r11), dtype=rho.dtype) - 2.0 * r11)

    def onsite(x, y):
        return jnp.sum(x * y.T, axis=1)

    left = r01 @ adjugate
    first = parity * jnp.diagonal(r00) + 2.0 * onsite(left, r10), jnp.diagonal(left)
    second = -onsite(adjugate, r10), -onsite(adjugate, r11)
    return parity, jnp.array([first, second])


class StaticCorrelations(NamedTuple):
    r"""Correlations of two static color charges with the fermions and with each other, for $a = x, y, z$."""

    first: Array
    r"""$\langle q_1^a Q_n^a \rangle$, shape `(3, N)`."""
    second: Array
    r"""$\langle q_2^a Q_n^a \rangle$, shape `(3, N)`."""
    mutual: Array
    r"""$\langle q_1^a q_2^a \rangle$, shape `(3,)`."""


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class SU2Gauge1D:
    r"""$\mathrm{SU}(2)$ gauge theory of staggered fermions on an open chain, with the field given by Gauss's law.

    $$
    H = \varepsilon \sum_{n=0}^{N-2} (\phi_n^\dagger \phi_{n+1} + \mathrm{h.c.})
      + m \sum_{n=0}^{N-1} (-1)^{n+1} \phi_n^\dagger \phi_n
      + \tfrac{1}{2} g^2 \sum_{nm} (K_{nm} + \lambda)\, \boldsymbol{\mathcal{Q}}_n \cdot \boldsymbol{\mathcal{Q}}_m.
    $$

    The $2N$ modes are ordered by the color first and then by the site. The charge $\boldsymbol{\mathcal{Q}}_n$ is
    that of the fermions, $\mathbf{Q}_n = \frac{1}{2} \phi_n^\dagger \boldsymbol{\sigma} \phi_n$, and of two static
    charges $\mathbf{q}_1$, $\mathbf{q}_2$ of spin $\frac{1}{2}$ if their sites `n1`, `n2` are given. `kernel` is
    that of `electric_kernel`. The kernels differ only in terms with the total charge, and `penalty` is the
    coefficient $\lambda$ of its square. Color singlets do not depend on this choice, but a Gaussian state is in
    general not an exact singlet.

    With static charges, a state describes the fermions after the `TwoSpinParityDecoupling`, which needs an even
    number $\mathcal{N}$ of them (checked for a `SlaterKet`) and replaces the charges by the signs `s1`, `s2`. All
    color singlets lie in the sector $(s_1, s_2) = (-i^{\mathcal{N}}, -1)$. The energy of a `SlaterKet` takes three
    determinants, and that of a `FermionGaussian`, which may have pairing, three Pfaffians. $H$ is real in this
    frame, so that real states stay real in imaginary time.
    """

    N: int = field(metadata={"static": True})
    eps: Array
    mass: Array
    g: Array
    n1: int | Array | None = None
    n2: int | Array | None = None
    s1: Array = -1.0
    s2: Array = -1.0
    penalty: Array = 0.0
    kernel: str = field(default="obc", metadata={"static": True})
    sector = "fermion"

    def __post_init__(self):
        if (self.n1 is None) != (self.n2 is None):
            raise ValueError("Specify both n1 and n2 for two static charges, or neither.")
        sites = [n for n in (self.n1, self.n2) if isinstance(n, (int, np.integer))]
        if len(set(sites)) < len(sites) or not all(0 <= n < self.N for n in sites):
            raise ValueError(f"Two static charges need two different sites of the {self.N}, not {self.n1}, {self.n2}.")

    def _parity(self, moments: FermionMoments, u: np.ndarray) -> tuple[Array, Array, Array]:
        r"""Parity $P$ of the second color of $\psi = u \phi$, and the moments of every site without and with it.

        They are $\langle \psi_{an}^\dagger \psi_{bn} \rangle$ and $\langle P\, \psi_{an}^\dagger \psi_{bn} \rangle$.
        """
        N = self.N
        rho = jnp.einsum("ac,cnem,be->anbm", u.conj(), moments.rho.reshape(2, N, 2, N), u)
        if moments.orbitals is not None:
            parity, twisted = _normal_parity(rho)
        else:
            rotated = FermionGaussian(moments.Gamma_f).rotate(jnp.kron(u, jnp.eye(N)))
            c, c_dagger = fermion_twist.nambu_majorana_rows(2 * N)
            parity, table = fermion_twist.fermion_parity_2pt(
                rotated.Gamma_f, jnp.arange(N, 2 * N), c_dagger, c, is_majorana=False
            )
            twisted = jnp.einsum("anbn->abn", table.reshape(2, N, 2, N))
        return parity, jnp.einsum("anbn->abn", rho), twisted

    def _half_turn(self, moments: FermionMoments) -> Array:
        r"""$\langle i^{\mathcal{N}} P_y \rangle$, the overlap of the state with itself after a half turn of the colors.

        The turn takes $\phi_{0n}$ to $\phi_{1n}$ and $\phi_{1n}$ to $-\phi_{0n}$.
        """
        if moments.orbitals is not None:
            overlap = moments.orbitals[: self.N].conj().T @ moments.orbitals[self.N :]
            return pfaffian.det_smooth(overlap - overlap.conj().T)
        rotated = FermionGaussian(moments.Gamma_f).rotate(jnp.kron(_Y_FRAME, jnp.eye(self.N)))
        angles = fermion_twist.spin_pi_rotation(self.N)
        return fermion_twist.fermion_twisted_expect(rotated.Gamma_f, angles, is_majorana=False)

    def static_correlations(self, state) -> StaticCorrelations:
        r"""Correlations $\langle q_1^a Q_n^a \rangle$, $\langle q_2^a Q_n^a \rangle$ and $\langle q_1^a q_2^a \rangle$.

        Let $P_a$ be the parity of the number of fermions with the color spin $-\frac{1}{2}$ along $a$. The decoupling
        replaces $2 \mathbf{q}_1 \cdot \mathbf{Q}_n$ by $s_1 Q_n^x - i s_2 P_z Q_n^y + s_1 s_2 P_z Q_n^z$,
        $2 \mathbf{q}_2 \cdot \mathbf{Q}_n$ by $-s_2 P_x Q_n^x - i P_x Q_n^y + s_2 Q_n^z$, and
        $4 \mathbf{q}_1 \cdot \mathbf{q}_2$ by $-s_1 s_2 P_x + s_2 i^{\mathcal{N}} P_y + s_1 P_z$. A rotation of the
        colors that exchanges $x$ and $z$ and reverses $y$ gives the second the form of the first, with the signs
        $(s_2, -1)$ in place of $(s_1, s_2)$.
        """
        moments = FermionMoments.of(state)
        if moments.orbitals is not None and moments.orbitals.shape[-1] % 2:
            raise ValueError("The decoupling of two static charges needs an even number of fermions.")

        def coupled(u, sign, twist):
            parity, plain, twisted = self._parity(moments, u)
            x = sign * (plain[0, 1] + plain[1, 0])
            y = twist * (twisted[1, 0] - twisted[0, 1])
            z = sign * twist * (twisted[0, 0] - twisted[1, 1])
            return parity, 0.25 * jnp.stack([x, y, z]).real

        p_z, first = coupled(np.eye(2), self.s1, self.s2)
        p_x, second = coupled(_X_FRAME, self.s2, -1.0)
        mutual = -self.s1 * self.s2 * p_x, self.s2 * self._half_turn(moments), self.s1 * p_z
        return StaticCorrelations(first, second[::-1], 0.25 * jnp.stack(mutual).real)

    def charge_correlations(self, state) -> Array:
        r"""$\langle \boldsymbol{\mathcal{Q}}_n \cdot \boldsymbol{\mathcal{Q}}_m \rangle$ for all pairs of sites."""
        moments = FermionMoments.of(state)
        correlations = fermions.spin_correlations(moments.Gamma_f)
        if self.n1 is None:
            return correlations
        first, second, mutual = (x.sum(axis=0) for x in self.static_correlations(moments))
        at = (jnp.stack([self.n1, self.n2])[:, None] == jnp.arange(self.N)).astype(correlations.dtype)
        # The static charges add <q_i.Q_m>, its transpose and <q_i.q_j>, where q_i.q_i = 3/4. `half` holds the first
        # term and one half of the last, which is symmetric.
        static = jnp.array([[0.75, mutual], [mutual, 0.75]]) @ at
        half = at.T @ (jnp.stack([first, second]) + 0.5 * static)
        return correlations + half + half.T

    def energy(self, state) -> Array:
        r"""Energy of a Gaussian state, pure or, without static charges, also mixed."""
        moments = FermionMoments.of(state)
        N = self.N
        correlations = self.charge_correlations(moments)
        chain = staggered_chain(N, self.eps, self.mass, correlations.dtype)
        K = electric_kernel(self.kernel, N, dtype=correlations.dtype) + self.penalty
        density = moments.rho[:N, :N] + moments.rho[N:, N:]
        return jnp.sum(chain * density).real + 0.5 * self.g**2 * jnp.sum(K * correlations)

    def color_flux_sq(self, state) -> Array:
        r"""Squared electric field $-\langle \mathbf{E}_\ell \cdot \mathbf{E}'_\ell \rangle$ on the links.

        The total charges $\mathbf{E}_\ell = \sum_{n \le \ell} \boldsymbol{\mathcal{Q}}_n$ and
        $\mathbf{E}'_\ell = \sum_{n > \ell} \boldsymbol{\mathcal{Q}}_n$ on both sides of the link
        $\ell = 0 \dots N - 2$ are opposite in a color singlet, where this is $\langle \mathbf{E}_\ell^2 \rangle$.
        """
        left = self.charge_correlations(state).cumsum(axis=0)
        return (jnp.diagonal(left.cumsum(axis=1)) - left.sum(axis=1))[:-1]
