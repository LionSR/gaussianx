r"""Globally and locally $\mathrm{U}(1)$-gauge-invariant Gaussian fermionic PEPS (`arXiv:1507.08837`).

Implements the two-stage construction of E. Zohar, M. Burrello, T. B. Wahl, and
J. I. Cirac, *Fermionic Projected Entangled Pair States and Local U(1) Gauge Theories*,
Ann. Phys. **363**, 385 (2015), ``arXiv:1507.08837``:

1. **Global $\mathrm{U}(1)$ symmetry (Part I, Secs. 2–3):** A three-parameter family
   $(t, y, z)$ of staggered-fermion Gaussian fPEPS with one physical orbital
   $\psi_{\mathbf{x}}$ and four virtual Dirac modes per site ($\chi = 4$ Majoranas per
   bond), represented directly as a Layer-1 :class:`gaussianx.vqs.GaussianFPEPS` via
   :func:`u1_matter_gfpeps`. Provides exact momentum-space covariances, $C_4$ symmetry
   diagnostics, magic-point ($y = 1, z = \sqrt{2}$) real-space correlations, analytical
   BCS amplitudes $\alpha(\mathbf{k}), \beta(\mathbf{k})$, and gapless phase boundaries
   (A)–(E).
2. **Local $\mathrm{U}(1)$ gauge symmetry (Part II, Sec. 4):** The $\ell = 1$ truncated
   gauging $r_\pm^\dagger \to \Sigma_\pm^s r_\pm^\dagger$, $u_\pm^\dagger \to \Sigma_\pm^t u_\pm^\dagger$
   copies each virtual flux $E = n_+ - n_- \in \{-1, 0, +1\}$ onto a three-state link boson.
   Tracing the bosons ties the ket and bra fluxes of every link together, which reduces
   the double-layer bond dimension from $16$ to $6$ and makes the two-row transfer operator
   $\mathcal{T}_2 = \mathcal{T}_{\mathrm{even}}^{\mathsf{T}} \mathcal{T}_{\mathrm{even}}$ real, symmetric
   and positive semidefinite for real $y$ and $z$. :class:`GaugedCylinder` evaluates its gap, Wilson and 't Hooft loops,
   meson strings and the horseshoe order parameter on infinite cylinders.
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import cached_property, lru_cache
import math

import jax
import jax.numpy as jnp
from jax import Array
from jax.tree_util import Partial
import numpy as np

from .. import fock
from ..geometry.krylov import eigsh
from ..vqs.gaussian_peps import GaussianFPEPS


# ---------------------------------------------------------------------------
# Part I — Globally U(1)-invariant Gaussian fPEPS (reusing vqs.GaussianFPEPS)
# ---------------------------------------------------------------------------


def _u1_majorana_modes() -> np.ndarray:
    r"""Majorana modes $(\psi, L, R, U, D)$ of `GaussianFPEPS` in terms of the Dirac operators of `1507.08837` App. A.

    The columns are $(\alpha^\dagger, \alpha)$ with the modes in the order
    $(\psi, l_+, r_-, u_-, d_+, l_-, r_+, u_+, d_-)$. The two Majorana modes of $r_\pm$ and $u_\pm$ are exchanged, with
    a sign for $u_\pm$, so that the bonds of the paper become those of `GaussianFPEPS`, whose legs $U$ and $D$ hold
    $d_\pm$ and $u_\pm$.
    """
    keep, swap = np.eye(2), np.array([[0.0, 1.0], [1.0, 0.0]])
    legs = [(0, keep), (1, keep), (5, keep), (2, swap), (6, swap), (4, keep), (8, keep), (3, -swap), (7, -swap)]
    W = np.zeros((18, 18), dtype=complex)
    for row, (mode, rotation) in enumerate(legs):
        W[2 * row : 2 * row + 2, [mode, 9 + mode]] = rotation @ np.array([[1, 1], [-1j, 1j]])
    return W


def u1_t_matrix(t: Array | float, y: Array | complex, z: Array | complex) -> Array:
    r"""Construct the $5 \times 4$ symmetry-reduced parametrization matrix $T(t, y, z)$ (`1507.08837` Eq. 29).

    Rows correspond to negative modes $(\psi, l_+, r_-, u_-, d_+)$ on even vertices
    and columns to positive modes $(l_-, r_+, u_+, d_-)$, with $\eta_p = e^{i\pi/4}$.
    """
    t, y, z = (jnp.asarray(value, dtype=complex) for value in (t, y, z))
    eta = jnp.exp(0.25j * math.pi)
    v = z / math.sqrt(2.0)
    zero = jnp.zeros_like(t)
    return jnp.array(
        [
            [t, eta**2 * t, eta * t, eta**3 * t],
            [zero, y, v, v],
            [-y, zero, -v, v],
            [-v, v, zero, y],
            [-v, -v, -y, zero],
        ]
    )


def u1_matter_gfpeps(
    t: Array | float, y: Array | complex, z: Array | complex, *, reg: float = 1e-12
) -> GaussianFPEPS:
    r"""Build the globally $\mathrm{U}(1)$-invariant staggered-fermion GfPEPS (`n_phys=1, chi=4`).

    The covariance matrix of the fiducial state $\exp(\sum_{ij} T_{ij} a_i^\dagger b_j^\dagger) |\Omega\rangle$ has the
    blocks of `1507.08837` App. A,

    $$
    \mathcal{R}_{aa} = \frac{i}{2}(I_5 - T T^\dagger)(I_5 + T T^\dagger)^{-1},
    \quad
    \mathcal{R}_{bb} = \frac{i}{2}(I_4 - T^{\mathsf{T}} T^*)(I_4 + T^{\mathsf{T}} T^*)^{-1},
    \quad
    \mathcal{Q}_{ab} = -i (I_5 + T T^\dagger)^{-1} T,
    $$

    where $a$ and $b$ are the negative and the positive modes of :func:`u1_t_matrix`. The Majorana modes of
    `GaussianFPEPS` are linear in these Dirac operators, which gives the covariance matrix $M$ of the state.
    """
    T = u1_t_matrix(t, y, z)
    # The pairing matrix of all nine modes gives both diagonal blocks and Q_ab at once.
    pairing = jnp.zeros((9, 9), dtype=T.dtype).at[:5, 5:].set(T).at[5:, :5].set(-T.T)
    inverse = jnp.linalg.inv(jnp.eye(9) + pairing @ pairing.conj().T)
    R, Q = 1.0j * inverse - 0.5j * jnp.eye(9), -1.0j * inverse @ pairing
    modes = _u1_majorana_modes()
    M = (modes @ jnp.block([[R.conj(), Q.conj()], [Q, R]]) @ modes.conj().T).real
    return GaussianFPEPS(0.5 * (M - M.T), n_phys=1, chi=4, reg=reg)


def u1_bcs_amplitudes(
    t: Array | float,
    y: Array | complex,
    z: Array | complex,
    kx: Array | float,
    ky: Array | float,
) -> tuple[Array, Array]:
    r"""Closed-form unnormalized BCS amplitudes $(\alpha(\mathbf{k}), \beta(\mathbf{k}))$ (`1507.08837` Statement 6).

    Valid for arbitrary real or complex $(y, z)$ and $t \ge 0$. Satisfies
    $\alpha(\Lambda\mathbf{k}) = \alpha(\mathbf{k})$ and $\beta(\Lambda\mathbf{k}) = -i\beta(\mathbf{k})$
    under $\Lambda(k_1, k_2) = (-k_2, k_1)$.
    """
    y, z = jnp.asarray(y, dtype=complex), jnp.asarray(z, dtype=complex)
    y2, y4, z2, z4 = y**2, y**4, z**2, z**4

    A0 = (1 + y4) ** 2 - 4 * y**6 * z2 + 3 * (1 + 2 * y4) * z4 - 4 * y2 * z**6 + z**8
    A1 = -2 * z2 * (1 + y4 + z4 - 2 * y2 * (1 + z2))
    A2 = 4 * y4 * z2 - 2 * y2 * (z4 + 1) + z4 - 2 * y**6
    A3 = 0.5 * (z2 - 2 * y2) ** 2
    alpha = (
        A0
        + A1 * (jnp.cos(kx + ky) + jnp.cos(kx - ky))
        + A2 * (jnp.cos(2 * kx) + jnp.cos(2 * ky))
        + A3 * (jnp.cos(2 * kx + 2 * ky) + jnp.cos(2 * kx - 2 * ky))
    )

    B1 = (
        (1 + z2) * (1 + z4 - 2 * y * z**3)
        + y2 * (1 + 2 * z2 - z4)
        + 2 * z * y**3 * (2 * z2 - 1)
        - y4 * (z2 - 1)
        + y**5 * (y - 2 * z)
    )
    # The coefficients even + odd and even - odd differ in the sign of the explicit i. A complex conjugate
    # in place of the second one would be wrong for complex y and z.
    even = y * (z - y) * (1 + y2 - z2)
    odd = 0.5j * z * (-2 * y + 2 * y**3 + z - 3 * y2 * z + z**3)
    beta = 2 * t**2 * (
        B1 * (jnp.sin(kx) - 1j * jnp.sin(ky))
        + (even + odd) * (jnp.sin(kx + 2 * ky) - 1j * jnp.sin(ky - 2 * kx))
        - (even - odd) * (jnp.sin(2 * ky - kx) + 1j * jnp.sin(ky + 2 * kx))
    )
    return alpha, beta


def u1_parent_dispersion(
    t: Array | float,
    y: Array | complex,
    z: Array | complex,
    kx: Array | float,
    ky: Array | float,
) -> tuple[Array, Array, Array, Array]:
    r"""Return $(E, R_0, P_0, I_0)(\mathbf{k})$ of the local BdG parent Hamiltonian (`1507.08837` Sec. 3.2)."""
    alpha, beta = u1_bcs_amplitudes(t, y, z, kx, ky)
    a2, b2 = alpha.real**2 + alpha.imag**2, beta.real**2 + beta.imag**2
    pair = 2.0 * alpha.conj() * beta
    return a2 + b2, a2 - b2, pair.real, -pair.imag


def u1_bloch_components(state: GaussianFPEPS, kx: Array | float, ky: Array | float) -> tuple[Array, Array, Array]:
    r"""Extract $(R(\mathbf{k}), P(\mathbf{k}), I(\mathbf{k}))$ from `state.bloch_covariance(kx, ky)`.

    Follows Eq. (33) of `1507.08837`:
    $G_{\mathrm{out}}(\mathbf{k}) = \bigl(\begin{smallmatrix} i P & R + i I \\ -R + i I & -i P \end{smallmatrix}\bigr)$.
    """
    G_k = state.bloch_covariance(kx, ky)
    return G_k[..., 0, 1].real, G_k[..., 0, 0].imag, G_k[..., 0, 1].imag


def u1_realspace_correlators(state: GaussianFPEPS, *lengths: int, bc="PBC") -> tuple[Array, Array]:
    r"""Matter correlators $\langle \psi_{\mathbf{x}}^\dagger \psi_{\mathbf{0}} \rangle$ and
    $\langle \psi_{\mathbf{x}}^\dagger \psi_{\mathbf{0}}^\dagger \rangle$ on a torus.

    With the Fourier transforms $\hat{R}, \hat{P}, \hat{I}$ of :func:`u1_bloch_components` they are
    $\frac{1}{2}(\delta_{\mathbf{x},\mathbf{0}} - \hat{R}(\mathbf{x}))$ and
    $-\frac{1}{2}(\hat{P}(\mathbf{x}) - i\hat{I}(\mathbf{x}))$ (`1507.08837` Eqs. 40 and 41).
    """
    Gamma = state.realspace_correlations(*lengths, bc=bc)
    # With psi^dag = (c_1 + i c_2)/2 and Gamma_ab(x) = i <c_{x,a} c_{0,b}> for x != 0.
    g11, g12, g21, g22 = Gamma[..., 0, 0], Gamma[..., 0, 1], Gamma[..., 1, 0], Gamma[..., 1, 1]
    normal = (-0.25 * (g12 - g21)).at[0, 0].add(0.5)
    return normal, 0.25 * ((g12 + g21) - 1.0j * (g11 - g22))


# ---------------------------------------------------------------------------
# Part II — Locally U(1)-gauge-invariant fPEPS on an infinite cylinder
# ---------------------------------------------------------------------------

# Virtual states of a leg, index 2 n_+ + n_-: flux E = n_+ - n_-, whose parity is the fermion parity.
_FLUX = np.array([0, -1, +1, 0])
_SIGN_RIGHT = np.array([1.0, -1.0, -1.0, -1.0])
_SIGN_UP = np.array([1.0, 1.0, 1.0, -1.0])

# Double-layer (ket, bra) states of a bond by flux shift dE = E_bra - E_ket.
_PAIRS = {
    0: np.array([(0, 0), (0, 3), (3, 0), (3, 3), (1, 1), (2, 2)]),
    +1: np.array([(1, 0), (1, 3), (0, 2), (3, 2)]),
    -1: np.array([(2, 0), (2, 3), (0, 1), (3, 1)]),
    +2: np.array([(1, 2)]),
    -2: np.array([(2, 1)]),
}
# A vertex without operators maps Hermitian matrices of the bond states to Hermitian ones, so its tensor is real in a
# basis of Hermitian matrices: two combinations of (0, 3) and (3, 0) replace these pairs.
_BASIS = {shift: np.eye(len(pairs), dtype=complex) for shift, pairs in _PAIRS.items()}
_BASIS[0][1:3, 1:3] = np.array([[1, 1j], [1, -1j]]) / math.sqrt(2.0)

_CREATE = np.array([[0.0, 0.0], [1.0, 0.0]])


@lru_cache(maxsize=1)
def _pair_creators() -> tuple[np.ndarray, np.ndarray]:
    r"""Dense $512 \times 512$ pair creators $a_i^\dagger b_j^\dagger$ (even vertex) and $b_i^\dagger a_j^\dagger$ (odd vertex).

    The site Fock space uses the mode order $(l_+, l_-, \psi, d_+, d_-, u_+, u_-, r_+, r_-)$, so
    a basis state is the creation string
    $\mathcal{L}^\dagger (\psi^\dagger)^p \mathcal{D}^\dagger \mathcal{U}^\dagger \mathcal{R}^\dagger |\Omega\rangle$.
    """
    with jax.enable_x64():
        _, cdags_j = fock.FermionFock(9).fermion_ops(bit_order="msb")
    cdags = [np.asarray(cd.real, dtype=np.float64) for cd in cdags_j]
    l_p, l_m, psi, d_p, d_m, u_p, u_m, r_p, r_m = cdags
    negative, positive = (l_p, r_m, u_m, d_p), (l_m, r_p, u_p, d_m)
    ops_even = np.stack([[a @ b for b in positive] for a in (psi, *negative)])
    ops_odd = np.stack([[b @ a for a in negative] for b in (psi, *positive)])
    return ops_even, ops_odd


def gauged_site_tensors(t: Array | float, y: Array | complex, z: Array | complex) -> tuple[Array, Array]:
    r"""Even- and odd-sublattice fiducial tensors `(A_even, A_odd)` of the gauged state (`1507.08837` Eqs. 21, 127, 131).

    Each tensor has shape `(2, 4, 4, 4, 4)` indexed by `(p, l, r, u, d)` and holds the
    amplitude of
    $\mathcal{L}_l^\dagger (\psi^\dagger)^p \mathcal{D}_d^\dagger \mathcal{U}_u^\dagger \mathcal{R}_r^\dagger |\Omega\rangle$
    in $\exp(\sum_{ij} T_{ij} a_i^\dagger b_j^\dagger) |\Omega\rangle$ (even vertex) or
    $\exp(\sum_{ij} T_{ij} b_i^\dagger a_j^\dagger) |\Omega\rangle$ (odd vertex). A virtual
    index $2 n_+ + n_-$ carries flux $E = n_+ - n_- = (0, -1, +1, 0)$. The substitution
    $r_\pm^\dagger \to \Sigma_\pm^s r_\pm^\dagger$, $u_\pm^\dagger \to \Sigma_\pm^t u_\pm^\dagger$
    puts the link bosons in $|E(r)\rangle$ and $|E(u)\rangle$, so they need no index of
    their own. The tensors are real when $t = 0$ and $y, z$ are real.
    """
    T = u1_t_matrix(t, y, z)
    ops_even, ops_odd = _pair_creators()
    vac = jnp.zeros((512,), dtype=T.dtype).at[0].set(1.0)

    def exp_vacuum(ops: np.ndarray) -> Array:
        X = jnp.einsum("ij,ijkl->kl", T, jnp.asarray(ops, dtype=T.real.dtype))
        # Nine modes hold at most four pairs, so the exponential series ends at fourth order.
        state = term = vac
        for n in range(1, 5):
            term = X @ term / n
            state = state + term
        return jnp.transpose(state.reshape(4, 2, 4, 4, 4), (1, 0, 4, 3, 2))

    A_e, A_o = exp_vacuum(ops_even), exp_vacuum(ops_odd)
    if all(np.all(np.imag(v) == 0) for v in (y, z)) and np.all(np.asarray(t) == 0):
        return A_e.real, A_o.real
    return A_e, A_o


def _row_tensors(sites, down, up, right, matter, matter_sign) -> tuple[Array, ...]:
    r"""Double-layer tensors with the axes `(left, right, down, up)`, for the arguments of :meth:`GaugedCylinder.row`.

    A bond state has fermion parity $E \bmod 2$, so reordering the fermions gives one sign for each leg and one for
    the row.
    """
    down, up, right, matter_sign = (np.asarray(values, dtype=int) for values in (down, up, right, matter_sign))
    left = np.roll(right, 1)
    operators = [np.asarray(matter.get(x, np.eye(2))) for x in range(len(sites))]

    # Fermion parity of the operators on the matter and on the lower and the upper link of each vertex
    p = np.array([int(op[0, 1] != 0.0 or op[1, 0] != 0.0) for op in operators])
    d, u = np.abs(down) % 2, np.abs(up) % 2

    def before(parity):
        return np.cumsum(parity) - parity

    def after(parity):
        return np.sum(parity) - np.cumsum(parity)

    sign_p = (-1.0) ** (before(d + u) + np.sum(d) + matter_sign)
    sign_d = (-1.0) ** (before(u) + after(p) + np.sum(p))
    sign_u = (-1.0) ** (after(p + d) + np.sum(u) - u)
    row_sign = (-1.0) ** (p @ before(d + u) + d @ before(u) + np.sum(d) * np.sum(p) + u @ after(u) + left[0])

    tensors = []
    for x, site in enumerate(sites):
        A, shifts = np.asarray(site), [int(shift[x]) for shift in (left, right, up, down)]
        pairs_l, pairs_r, pairs_u, pairs_d = (_PAIRS[shift] for shift in shifts)
        ket, bra = (
            A[np.ix_((0, 1), pairs_l[:, layer], pairs_r[:, layer], pairs_u[:, layer], pairs_d[:, layer])]
            for layer in (0, 1)
        )
        W = np.einsum("ij,jlrud,ilrud->lrdu", operators[x] * [1.0, sign_p[x]], ket, bra.conj())
        W = W * np.prod(_SIGN_RIGHT[pairs_r], axis=1)[:, None, None]
        W = W * np.where(_FLUX[pairs_d[:, 0]] == 0, 1.0, sign_d[x])[:, None]
        W = W * np.where(_FLUX[pairs_u[:, 0]] == 0, 1.0, sign_u[x]) * np.prod(_SIGN_UP[pairs_u], axis=1)
        if np.iscomplexobj(A):
            basis_l, basis_r, basis_u, basis_d = (_BASIS[shift] for shift in shifts)
            W = np.einsum(
                "lrdu,lL,rR,dD,uU->LRDU", W, basis_l.conj(), basis_r, basis_d.conj(), basis_u, optimize=True
            )
            if x not in matter and not any(shifts):
                W = W.real
        tensors.append(jnp.asarray(row_sign * W if x == 0 else W))
    return tuple(tensors)


@jax.jit
def apply_row(row: tuple[Array, ...], v: Array) -> Array:
    """Matrix-free product of a row, as :meth:`GaugedCylinder.row` returns it, with a vector `v` on its lower bonds."""
    dtype = jnp.result_type(v, *row)
    first, *inner, last = (W.astype(dtype) for W in row)
    v_flat = v.astype(dtype).reshape(first.shape[2], -1)
    out_shape = tuple(W.shape[3] for W in row)

    def body(b0, acc):
        # `b0` is the periodic horizontal bond between the last and the first vertex.
        cur = jnp.tensordot(first[b0], v_flat, axes=([1], [0]))
        cur = jnp.transpose(cur, (0, 2, 1))
        for W in inner:
            cur = jnp.tensordot(W, cur.reshape(W.shape[0], W.shape[2], -1), axes=([0, 2], [0, 1]))
            cur = jnp.transpose(cur, (0, 2, 1))
        out = jnp.tensordot(
            last[:, b0], cur.reshape(last.shape[0], last.shape[2], -1), axes=([0, 1], [0, 1])
        )
        return acc + jnp.transpose(out, (1, 0)).reshape(out_shape)

    return jax.lax.fori_loop(0, first.shape[0], body, jnp.zeros(out_shape, dtype=dtype))


@jax.jit
def _apply_two_rows(even: tuple[Array, ...], odd: tuple[Array, ...], v: Array) -> Array:
    r"""Apply $\mathcal{T}_2 = \mathcal{T}_{\mathrm{odd}} \mathcal{T}_{\mathrm{even}}$."""
    return apply_row(odd, apply_row(even, v))


@jax.jit
def _apply_within(two_rows: Partial, mask: Array, v: Array) -> Array:
    return mask * two_rows(mask * v)


@jax.jit
def _apply_without(two_rows: Partial, value: Array, vector: Array, v: Array) -> Array:
    r"""Apply $\mathcal{T}_2 / \lambda$ without the contribution of the eigenvector `vector` for $\lambda$ = `value`."""
    return two_rows(v) / value - jnp.vdot(vector, v) * vector


def _within_reach(two_rows: Partial, start: Array) -> Partial:
    r"""$\mathcal{T}_2$ on the components that its powers reach from `start`, and zero on all others.

    ARPACK continues with a random vector when the powers of $\mathcal{T}_2$ on `start` span a
    small space. Without this restriction it then returns the leading vector of another flux sector.
    """
    reached, mask = 0, start != 0
    while (count := int(jnp.sum(mask))) > reached:
        reached, mask = count, mask | (two_rows(mask.astype(start.dtype)) != 0)
    return Partial(_apply_within, two_rows, mask)


class GaugedCylinder:
    r"""The gauged state $|\psi_b(t, y, z)\rangle$ on an infinite cylinder, contracted row by row (`1507.08837` Sec. 4).

    A row of vertices maps the $6^{L_1}$ amplitudes on the vertical bonds below it to those above it. Rows alternate
    between those that start with an even and with an odd vertex, and
    $\mathcal{T}_{\mathrm{odd}} = \mathcal{T}_{\mathrm{even}}^{\mathsf{T}}$ for real $y$ and $z$, so the operator
    $\mathcal{T}_2 = \mathcal{T}_{\mathrm{odd}} \mathcal{T}_{\mathrm{even}}$ of two rows is real, symmetric and
    positive semidefinite. Its products are compiled, but the eigenvalue solver runs on the host, so JAX cannot trace
    the methods of this class.

    Parameters
    ----------
    t, y, z : float
        Parameters of $T(t, y, z)$ (:func:`u1_t_matrix`), with real $y$ and $z$.
    L1 : int
        Circumference. It must be even for $t \neq 0$, where even and odd vertices differ.
    """

    def __init__(self, t: Array | float, y: Array | float, z: Array | float, L1: int):
        if np.imag(y) != 0 or np.imag(z) != 0:
            raise ValueError(f"The two-row operator is symmetric only for real y and z, got y={y} and z={z}.")
        if L1 < 2 or (L1 % 2 and np.asarray(t) != 0):
            raise ValueError(f"The circumference must be at least 2, and even for t != 0, got L1={L1} and t={t}.")
        self.L1 = int(L1)
        # The largest amplitude of a vertex becomes one. Otherwise the products of a row overflow for large y or z.
        tensors = gauged_site_tensors(t, y, z)
        largest = max(jnp.max(jnp.abs(A)) for A in tensors)
        self.sites = tuple(A / largest for A in tensors)
        self.transfer = self.row(0), self.row(1)
        self._two_rows = Partial(_apply_two_rows, *self.transfer)

    def row(
        self,
        parity: int,
        *,
        down: Sequence[int] | None = None,
        up: Sequence[int] | None = None,
        right: Sequence[int] | None = None,
        matter: dict[int, np.ndarray] | None = None,
        matter_sign: Sequence[int] | None = None,
    ) -> tuple[Array, ...]:
        r"""Double-layer tensors of one row of $\langle \psi_b | O | \psi_b \rangle$ for :func:`apply_row`.

        $O$ is a product of operators on the matter and on the links. Tracing a link boson forces the ket and bra
        fluxes on that link to agree, or to differ by the shift
        $\Delta E = E^{\mathrm{bra}} - E^{\mathrm{ket}}$ that an operator $\Sigma_\pm$ ($\Delta E = \pm 1$) or
        $\Sigma_\pm^2$ ($\Delta E = \pm 2$) produces. The double-layer bond therefore has dimension 6, 4 or 1
        instead of 16.

        Parameters
        ----------
        parity : int
            0 for a row that starts with an even vertex, 1 for one that starts with an odd vertex.
        down, up, right : sequence of int, optional
            Flux shifts on the lower, the upper and the right link of each vertex (zero by default).
        matter : dict, optional
            Operators on the matter, as a $2 \times 2$ matrix for the position of each vertex that has one.
        matter_sign : sequence of int, optional
            A 1 multiplies the occupied state of this vertex by $-1$: the parity string of a matter operator located
            elsewhere in the creation order.
        """
        zeros = [0] * self.L1
        down, up, right, matter_sign = (
            zeros if values is None else values for values in (down, up, right, matter_sign)
        )
        sites = [self.sites[(x + parity) % 2] for x in range(self.L1)]
        return _row_tensors(sites, down, up, right, matter or {}, matter_sign)

    @cached_property
    def boundary(self) -> tuple[Array, Array, Array]:
        r"""Leading boundary vectors `(below_even, below_odd, scale)`.

        The first one is the leading eigenvector of $\mathcal{T}_2$ that repeated products reach from the zero-flux
        boundary $X_i = \prod_{x_1} |\Omega_d\rangle\langle\Omega_d|$ of `1507.08837` Eq. (136), to a residual of
        $10^{-13} \Vert \mathcal{T}_2 \Vert$. It enters an even row. The second one, proportional to its image under
        $\mathcal{T}_{\mathrm{even}}$, enters an odd row, and `scale` is the norm of this image. The same vectors are
        the left eigenvectors, and `scale**2` is the leading eigenvalue of $\mathcal{T}_2$.
        """
        vacuum = (0,) * self.L1
        start = jnp.zeros((6,) * self.L1, self.transfer[0][0].dtype).at[vacuum].set(1.0)
        _, v = eigsh(_within_reach(self._two_rows, start), start, which="LA", tol=1e-13).checked().value
        v = jnp.where(v[vacuum] < 0, -v, v)
        image = apply_row(self.transfer[0], v)
        scale = jnp.linalg.norm(image)
        return v, image / scale, scale

    def gap(self, *, tol: float = 1e-10, ncv: int = 20, seed: int = 42) -> Array:
        r"""Gap $\Delta = 1 - \lambda_2 / \lambda_1$ of the transfer operator (`1507.08837` Fig. 8).

        $\lambda_1 \ge \lambda_2$ are the two largest eigenvalues of $\mathcal{T}_2$. The search for the second
        eigenvector starts from another random vector and leaves out the first one, so the gap also vanishes when the
        largest eigenvalue is degenerate.

        Parameters
        ----------
        tol : float, optional
            Largest residual of the eigenvectors, relative to $\lambda_1$.
        ncv : int, optional
            Number of stored vectors, see :func:`gaussianx.geometry.krylov.eigsh`.
        seed : int, optional
            Seed of the two random start vectors.
        """
        first, second = jnp.asarray(np.random.default_rng(seed).normal(size=(2, *(6,) * self.L1)))
        options = {"which": "LA", "ncv": ncv, "tol": tol}
        largest, vector = eigsh(self._two_rows, first, **options).checked().value
        rest = Partial(_apply_without, self._two_rows, largest, vector)
        return 1.0 - eigsh(rest, second, **options).checked().value[0]

    def _above(self, n_rows: int) -> Array:
        """Left boundary vector above `n_rows` rows counted from an even row."""
        return self.boundary[n_rows % 2]

    def _sweep(self, bottom, middle, top, heights: Sequence[int]) -> Array:
        r"""Expectation values of operators that span the rows $0, \dots, h$, for each height $h$.

        Row 0 carries `bottom`, rows $1, \dots, h - 1$ carry `middle[parity]` and row $h$ carries `top[parity]`, each
        divided by the leading eigenvalue of a row.
        """
        below, _, scale = self.boundary
        out = {}
        cur = apply_row(bottom, below) / scale
        for h in range(1, max(heights) + 1):
            if h in heights:
                out[h] = jnp.vdot(self._above(h + 1), apply_row(top[h % 2], cur)) / scale
            if h < max(heights):
                cur = apply_row(middle[h % 2], cur) / scale
        return jnp.stack([out[h] for h in heights])

    def loop_correlator(self, l2_max: int) -> tuple[Array, Array]:
        r"""Non-contractible Wilson loop and its connected correlator (`1507.08837` Eq. 146).

        With the loop $W^{\mathrm{NC}}(x_2) = \prod_{x_1} \Sigma_+^s(x_1, x_2)$ around the cylinder, returns
        $\langle W^{\mathrm{NC}} \rangle$ and
        $C(l_2) = \langle W^{\mathrm{NC}}(x_2) W^{\mathrm{NC}}(x_2 + l_2) \rangle - \langle W^{\mathrm{NC}} \rangle^2$
        for $l_2 = 0, \dots, l_{2,\max}$. The first loop leaves a vector whose component along the leading eigenvector
        is $\langle W^{\mathrm{NC}} \rangle$. This component contributes $\langle W^{\mathrm{NC}} \rangle^2$ to the
        correlation of both loops, and it is removed below every further row. For $l_2 > 0$, $C(l_2)$ is therefore no
        difference of two nearly equal numbers and stays accurate where it is much smaller than
        $\langle W^{\mathrm{NC}} \rangle^2$.
        """
        below, above, scale = self.boundary
        loop = [self.row(parity, right=[+1] * self.L1) for parity in (0, 1)]
        inserted = apply_row(loop[0], below) / scale
        w = jnp.vdot(above, inserted)
        # Same row: (Sigma_+)^2 shifts the flux by two.
        squared = self.row(0, right=[+2] * self.L1)
        corrs = [jnp.vdot(above, apply_row(squared, below)) / scale - w * w]
        cur = inserted
        for l2 in range(1, l2_max + 1):
            leading = self._above(l2)
            cur = cur - jnp.vdot(leading, cur) * leading
            corrs.append(jnp.vdot(self._above(l2 + 1), apply_row(loop[l2 % 2], cur)) / scale)
            cur = apply_row(self.transfer[l2 % 2], cur) / scale
        return w, jnp.stack(corrs)

    def wilson_loops(self, l1: int, heights: Sequence[int]) -> Array:
        r"""Rectangular Wilson loops $\langle W(l_1, l_2) \rangle$ for all $l_2$ in `heights` (`1507.08837` Eq. 145).

        The loop is oriented as in Fig. 9 of the paper: $\Sigma_-^s$ on the $l_1$ bottom links, $\Sigma_+^t$ on the
        $l_2$ left links, $\Sigma_+^s$ on the top links and $\Sigma_-^t$ on the right links.
        """
        if not 1 <= l1 < self.L1:
            raise ValueError(f"Expected 1 <= l1 < L1, got l1={l1}, L1={self.L1}.")
        if not len(heights) or min(heights) < 1:
            raise ValueError("The heights must be a non-empty sequence of positive integers.")
        sides = [+1 if x == 0 else -1 if x == l1 else 0 for x in range(self.L1)]
        edge = np.array([int(x < l1) for x in range(self.L1)])
        return self._sweep(
            self.row(0, up=sides, right=-edge),
            [self.row(parity, down=sides, up=sides) for parity in (0, 1)],
            [self.row(parity, down=sides, right=edge) for parity in (0, 1)],
            heights,
        )

    def thooft_loop(self, l1: int, l2: int, *, q: float = 1.0) -> Array:
        r"""'t Hooft loop $\langle \prod_{\mathbf{x} \in D} e^{i q Q_{\mathbf{x}}} \rangle$ (`1507.08837` Eq. 142).

        $D$ is a block of $l_1 \times l_2$ vertices and $Q_{\mathbf{x}}$ the charge of a vertex. By the Gauss law the
        product equals $\prod_{b \in \partial D} e^{i q s_b \Sigma(b)}$, which contains only the electric fluxes
        through the boundary of $D$. The loop is $1$ in the pure gauge state ($t = 0$), which has no charges.
        """
        if l1 > self.L1:
            raise ValueError(f"Expected l1 <= L1, got l1={l1}, L1={self.L1}.")
        cur, _, scale = self.boundary
        charge = [{x: np.diag([1.0, np.exp(1.0j * q * (-1) ** (x + parity))]) for x in range(l1)} for parity in (0, 1)]
        rows = [self.row(parity, matter=charge[parity]) for parity in (0, 1)]
        for r in range(l2):
            cur = apply_row(rows[r % 2], cur) / scale
        return jnp.vdot(self._above(l2), cur)

    def _strings(self, x_psi: int, x_string: int, lengths: Sequence[int]) -> Array:
        r"""$\langle \psi^\dagger_{(x_\psi, l)} \, \Sigma\text{-string} \, \psi^\dagger_{(x_\psi, 0)} \rangle$, $l$ odd.

        The string runs from the even vertex $(x_\psi, 0)$ left to column `x_string`, up $l$
        links and back right to the odd vertex $(x_\psi, l)$.
        """
        if not len(lengths) or any(l < 1 or l % 2 == 0 for l in lengths):
            raise ValueError(f"The lengths of a meson must be positive odd integers, got {list(lengths)}.")
        x = np.arange(self.L1)
        path, up = ((x_string <= x) & (x < x_psi)).astype(int), (x == x_string).astype(int)
        ends = {x_psi: _CREATE}
        # The two matter operators anticommute past the occupied physical modes between them.
        bottom = self.row(0, up=up, right=-path, matter=ends, matter_sign=x > x_psi)
        middle = [self.row(parity, down=up, up=up, matter_sign=np.ones(self.L1)) for parity in (0, 1)]
        top = self.row(1, down=up, right=path, matter=ends, matter_sign=x < x_psi)
        return self._sweep(bottom, middle, {1: top}, lengths)

    def meson_strings(self, lengths: Sequence[int]) -> Array:
        r"""Vertical meson string $\langle M^\dagger(l) \rangle$ for odd lengths $l$ (`1507.08837` Eq. 152, Fig. 14).

        $M^\dagger(l) = \psi^\dagger_{(0, l)} \bigl(\prod_{r=0}^{l-1} \Sigma_+^t(0, r)\bigr) \psi^\dagger_{(0, 0)}$
        creates a particle on the even vertex $(0, 0)$ and an antiparticle on the odd vertex
        $(0, l)$, joined by an electric flux line.
        """
        return self._strings(0, 0, lengths)

    def horseshoe(self, lengths: Sequence[int], *, width: int = 4) -> tuple[Array, Array, Array]:
        r"""Horseshoe (Fredenhagen–Marcu) order parameter $\rho(l)$ (`1507.08837` Eq. 153, Fig. 17).

        $$
        \rho(l) = \frac{|\langle M^\dagger_{\mathcal{P} = \mathcal{C}/2}(w/2, l) \rangle|}
        {\sqrt{|\langle W(w, l) \rangle|}}
        $$

        for a $w \times l$ rectangle $\mathcal{C}$ with even width $w$ and odd height $l$. The
        meson string covers half of $\mathcal{C}$ and its two matter operators sit at the middle
        of the horizontal edges. Returns $\langle M^\dagger \rangle$, $\langle W \rangle$ and $\rho$.
        """
        if width < 2 or width % 2 or width >= self.L1:
            raise ValueError(f"Expected an even width with 2 <= width < L1, got width={width}, L1={self.L1}.")
        # Matter operators on an even column, so that (x_psi, 0) is an even vertex.
        half = width // 2
        x_psi = half + half % 2
        mesons, loops = self._strings(x_psi, x_psi - half, lengths), self.wilson_loops(width, lengths)
        return mesons, loops, jnp.abs(mesons) / jnp.sqrt(jnp.abs(loops))


def creutz_ratio(W_grid: Array) -> Array:
    r"""Creutz ratio $\chi(l_1, l_2) = -\ln\frac{W(l_1, l_2) W(l_1-1, l_2-1)}{W(l_1-1, l_2) W(l_1, l_2-1)}$ (`1507.08837` Eq. 151).

    `W_grid` has shape `(n_l1, n_l2)` and holds $\langle W(l_1, l_2) \rangle$ on consecutive
    integer sizes; entry `(i, j)` of the result belongs to `(l1[i+1], l2[j+1])`. For
    $\langle W \rangle \propto e^{-\kappa_A l_1 l_2 - \kappa_P 2(l_1 + l_2)}$ the ratio
    equals the area coefficient $\kappa_A$.
    """
    W = jnp.abs(jnp.asarray(W_grid))
    return -jnp.log(W[1:, 1:] * W[:-1, :-1] / (W[:-1, 1:] * W[1:, :-1]))


__all__ = [
    "GaugedCylinder",
    "apply_row",
    "creutz_ratio",
    "gauged_site_tensors",
    "u1_bcs_amplitudes",
    "u1_bloch_components",
    "u1_matter_gfpeps",
    "u1_parent_dispersion",
    "u1_realspace_correlators",
    "u1_t_matrix",
]
