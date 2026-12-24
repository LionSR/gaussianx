r"""Quantum emitters in a photonic Su–Schrieffer–Heeger (SSH) waveguide.

The model of M. Bello, G. Platero, J. I. Cirac, and A. González-Tudela, *Unconventional quantum optics in
topological waveguide QED*, Science Advances **5**, eaaw0297 (2019). Equation numbers follow `arXiv:1811.04390v2`.

- **Infinite bath:** `SSHBath` holds the Green's functions of the waveguide for `gaussianx.observable.resolvent`,
  which gives the bound states, unstable poles, branch cuts and exact decay of one emitter or of a symmetric or
  antisymmetric pair. The closed forms of the paper are the mid-gap dipolar coupling, the critical detunings and the
  decay at a band edge.
- **Finite chains:** the single-excitation Hamiltonian of emitters and waveguide with disorder, the localization
  length of its bound states, and the poles of the Green's function dressed by the edge states of an open chain.
- **Effective dipolar spin chain:** the bipartite chiral XY Hamiltonian as a `gaussianx.operator.SpinHamiltonian` and
  its exact diagonalization in the sectors `gaussianx.fock.SpinFock(n, n_up)`.
- **Single-photon scattering:** transmission and reflection amplitudes for one and two emitters, super- and
  subradiant detunings, and the frequency of electromagnetically induced transparency (EIT).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import partial
import math
from typing import ClassVar

import jax
import jax.numpy as jnp
from jax import Array
from jax.tree_util import Partial
import numpy as np

from .. import fock, lattice
from ..lattice import Lattice
from ..observable import resolvent
from ..operator import SpinHamiltonian, local_spin_word
from ..operator.quadratic import one_body_matrix
from ..solvers import bracketed, scan_roots


# ---------------------------------------------------------------------------
# Infinite waveguide
# ---------------------------------------------------------------------------


def ssh_bloch_coupling(k: Array | float, J: Array | float = 1.0, delta: Array | float = 0.2) -> Array:
    r"""Off-diagonal Bloch coupling $f(k) = -J[(1 + \delta) + (1 - \delta) e^{-ik}]$."""
    return -J * ((1 + delta) + (1 - delta) * jnp.exp(-1j * jnp.asarray(k)))


def ssh_dispersion(k: Array | float, J: Array | float = 1.0, delta: Array | float = 0.2) -> Array:
    r"""Upper band $\omega(k) = |f(k)| = J\sqrt{2(1 + \delta^2) + 2(1 - \delta^2)\cos k}$; the lower is $-\omega(k)$."""
    return jnp.abs(ssh_bloch_coupling(k, J=J, delta=delta))


def ssh_bloch_phase(k: Array | float, J: Array | float = 1.0, delta: Array | float = 0.2) -> Array:
    r"""Bloch phase $\phi(k) = \arg f(k) \in (-\pi, \pi]$ such that $f(k) = \omega(k) e^{i\phi(k)}$."""
    return jnp.angle(ssh_bloch_coupling(k, J=J, delta=delta))


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class SSHBath:
    r"""The infinite SSH waveguide as a bath of `gaussianx.observable.resolvent`.

    The level is one emitter on either sublattice, or with `parity` $\pm1$ the state
    $(|eg\rangle \pm |ge\rangle)/\sqrt2$ of two emitters on $A_0$ and $B_x$ with $x$ = `separation`. Their Green's
    functions are $G_{AA}(z, 0)$ and $G_{AA}(z, 0) \pm G_{AB}(z, x)$. The branch points are the edges
    $\pm2|\delta|J$ and $\pm2J$ of the two bands. `resolvent.decompose` finds all poles for $-2 \le x \le 1$.
    """

    bands: ClassVar[tuple[int, ...]] = (1, 3)

    J: Array | float = 1.0
    delta: Array | float = 0.2
    separation: Array | int = 0
    parity: Array | int | None = None

    @property
    def edges(self) -> Array:
        inner = 2 * self.J * jnp.abs(jnp.asarray(self.delta))
        outer = 2 * self.J * jnp.ones_like(inner)
        return jnp.stack([-outer, -inner, inner, outer])

    def greens(self, z: Array, x: Array | int, interval: int) -> tuple[Array, Array]:
        r"""$G_{AA}(z, x)$ and $G_{AB}(z, x)$ from $A_0$ to cell $x$, continued through `interval`.

        With $s = \sqrt{(z^2 - 4J^2)(z^2 - 4\delta^2J^2)}$ and the ratio
        $y = [z^2 - 2J^2(1 + \delta^2) - s] / [2J^2(1 - \delta^2)]$ of neighbouring cells,

        $$
        G_{AA}(z, x) = \frac{z\, y^{|x|}}{s}, \qquad
        G_{AB}(z, x) = -\frac{J}{s} \bigl[(1 + \delta)\, y^{|x|} + (1 - \delta)\, y^{|x + 1|}\bigr] .
        $$

        By symmetry $G_{BB} = G_{AA}$ and $G_{BA}(z, x) = G_{AB}(z, -x)$.
        """
        J, delta = self.J, self.delta
        root = resolvent.branch_root(z, self.edges, interval)
        # z^2 lies in the band of a chain with hopping -J^2 (1 - delta^2) around 2 J^2 (1 + delta^2).
        ratio = lattice.chain_decay_ratio(z * z - 2 * J**2 * (1 + delta**2), root, -(J**2) * (1 - delta**2))
        cross = (1 + delta) * ratio ** jnp.abs(x) + (1 - delta) * ratio ** jnp.abs(x + 1)
        return z * ratio ** jnp.abs(x) / root, -J * cross / root

    def green(self, z: Array, interval: int) -> Array:
        onsite, _ = self.greens(z, 0, interval)
        if self.parity is None:
            return onsite
        return onsite + self.parity * self.greens(z, self.separation, interval)[1]


def markov_dipolar_midgap(
    x12: Array | int, J: Array | float = 1.0, delta: Array | float = 0.2, g: Array | float = 0.4
) -> Array:
    r"""Closed-form directional mid-gap coupling $J_{12}^{AB} = g^2 G_{AB}(0, x_{12})$ at $\Delta = 0$ (Eq. 15).

    With $r = (1 - |\delta|) / (1 + |\delta|)$ the coupling is
    $\frac{g^2}{J(1 + |\delta|)} (-r)^{x_{12}}$ for $\delta > 0$, $x_{12} \ge 0$,
    $\frac{g^2}{J(1 + |\delta|)} (-r)^{-x_{12} - 1}$ for $\delta < 0$, $x_{12} \le -1$,
    and zero otherwise.
    """
    x = jnp.asarray(x12)
    outer = 1 + jnp.abs(delta)
    hops = jnp.where(delta > 0, x, -x - 1)
    return jnp.where(hops >= 0, g**2 / (J * outer) * ((outer - 2) / outer) ** jnp.maximum(hops, 0), 0.0)


def exact_dipolar_coupling_midgap(
    x12: Array | int, J: Array | float = 1.0, delta: Array | float = 0.2, g: Array | float = 0.4
) -> Array:
    r"""Non-Markovian mid-gap coupling $|J_{12}^{AB}|$ at $\Delta = 0$.

    It is half the splitting $\frac{1}{2}|E_{\mathrm{BS},+} - E_{\mathrm{BS},-}|$ of the symmetric and antisymmetric
    middle bound states, and `NaN` when either state does not exist, which for $\delta\,x_{12} > 0$
    happens once the gap $4|\delta|J$ is small compared with $g^2/J$.
    """
    symmetric, antisymmetric = (
        resolvent.bound_states(SSHBath(J, delta, x12, parity), 0.0, g)[0][1] for parity in (1, -1)
    )
    return 0.5 * jnp.abs(symmetric - antisymmetric)


def two_qe_critical_detunings(
    x12: int, J: float = 1.0, delta: float = 0.5, g: float = 0.8
) -> tuple[float, float]:
    r"""Detunings $(\Delta_c^{\mathrm{out}}, \Delta_c^{\mathrm{mid}})$ where a symmetric bound state meets a band.

    The divergences of $G_{AA}$ and $G_{AB}$ cancel at one edge of each gap, so that the state on $A_0$, $B_{x_{12}}$
    exists only on one side of the critical detuning (SM Eqs. S18–S19).
    """
    denominator = 2 * J * (1 - delta**2)
    outer = 2 * J - g**2 * (2 * x12 + 1 - delta) / denominator
    middle = (-1) ** abs(x12) * (2 * delta * J + g**2 * ((2 * x12 + 1) * delta - 1) / denominator)
    return outer, middle


def asymptotic_band_edge_decay(
    t: Array | float, x0: float = -2.0, delta: float = 0.5, g: float = 0.2, J: float = 1.0
) -> Array:
    r"""Leading long-time branch-cut envelope $|K_0(t)|^2$ for an emitter at a band edge $\Delta = x_0$.

    Expanding the detour integrand of SM Sec. S2 around the edge gives

    $$
    |K_0(t)|^2 = \frac{|2 J^2(1 + \delta^2) - x_0^2|}{\pi |x_0|\, g^4}\, t^{-3}.
    $$

    The printed prefactor $1/\sqrt{\pi g^2}$ of the SM follows from the preceding
    line of the same equation only as $1/(\sqrt{\pi}\, g^2)$, which is used here.
    """
    return abs(2 * J**2 * (1 + delta**2) - x0**2) / (math.pi * abs(x0) * g**4) * jnp.asarray(t) ** -3.0


# ---------------------------------------------------------------------------
# Finite-chain single-excitation Hamiltonian, dynamics, disorder & edge states
# ---------------------------------------------------------------------------


@partial(jax.jit, static_argnames=("n_cells", "periodic"))
def build_ssh_bath_hamiltonian(
    n_cells: int,
    J: float = 1.0,
    delta: float = 0.2,
    *,
    periodic: bool = False,
    eps_a: Array | np.ndarray | float = 0.0,
    eps_b: Array | np.ndarray | float = 0.0,
    eps_1: Array | np.ndarray | complex = 0.0,
    eps_2: Array | np.ndarray | complex = 0.0,
) -> Array:
    r"""Build the $2N \times 2N$ single-excitation SSH bath Hamiltonian in $(A_0, B_0, \dots, A_{N-1}, B_{N-1})$ order.

    The disorder terms are $\epsilon_{a,j} a_j^\dagger a_j + \epsilon_{b,j} b_j^\dagger b_j$ (diagonal) and
    $\epsilon_{1,j} b_j^\dagger a_j + \epsilon_{2,j} a_{j+1}^\dagger b_j + \mathrm{H.c.}$ (off-diagonal).
    Site energies are real. Bond amplitudes may be complex.
    Each is a scalar or an array of shape `(..., N)`. Leading axes broadcast
    into a batch of shape `(..., 2N, 2N)`. In a one-cell ring the intra-
    and intercell bonds connect the same pair and both contribute.
    """
    bath = Lattice.from_unit_cell(
        [[1.0]],
        (n_cells,),
        basis=[[0.0], [0.5]],
        pbc=periodic,
        bonds=[(0, 1, (0,)), (1, 0, (1,))],
    )
    eps = jnp.broadcast_arrays(
        *(jnp.atleast_1d(e) for e in (eps_a, eps_b, eps_1, eps_2))
    )
    batch = eps[0].shape[:-1]
    a, b, intra, inter = (jnp.broadcast_to(e, batch + (n_cells,)) for e in eps)
    onsite = jnp.stack((a, b), axis=-1).reshape(-1, bath.n_sites)
    t = jnp.stack((J * (1 + delta) - intra, J * (1 - delta) - inter), axis=-1)

    def matrix(hopping, potential):
        return one_body_matrix(bath, hopping, mu=-potential)

    matrices = jax.vmap(matrix)(t.reshape(-1, n_cells, 2), onsite)
    return matrices.reshape(batch + (bath.n_sites, bath.n_sites))


def build_ssh_single_excitation_hamiltonian(
    n_cells: int,
    J: float,
    delta: float,
    emitters: Sequence[tuple[int, int, float, complex]],
    *,
    periodic: bool = False,
    eps_a: Array | np.ndarray | float = 0.0,
    eps_b: Array | np.ndarray | float = 0.0,
    eps_1: Array | np.ndarray | complex = 0.0,
    eps_2: Array | np.ndarray | complex = 0.0,
) -> Array:
    r"""Build the $(N_e + 2N) \times (N_e + 2N)$ single-excitation QE + SSH bath Hamiltonian.

    Parameters
    ----------
    n_cells : int
        Number of SSH unit cells $N$.
    J, delta : float
        Bath hopping and dimerization parameters.
    emitters : sequence of (cell, sublattice, Delta, g)
        Each entry specifies an emitter coupled to unit cell `cell` ($0 \le j < N$),
        sublattice `0` ($A$) or `1` ($B$), with real detuning `Delta`.
        The amplitude from emitter to bath is `g` and the reverse is $g^*$.
    periodic : bool, optional
        If `True`, uses periodic boundary conditions on the SSH bath; otherwise open.
    eps_a, eps_b, eps_1, eps_2 : array_like, optional
        Bath disorder as in `build_ssh_bath_hamiltonian`, batched over leading axes.

    Returns
    -------
    Array
        Hermitian matrix (or batch) in basis $[e_0, \dots, e_{N_e-1}, A_0, B_0, \dots, A_{N-1}, B_{N-1}]$.
    """
    N = int(n_cells)
    links = []
    for cell, sub, detuning, coupling in emitters:
        if not (0 <= int(cell) < N) or int(sub) not in (0, 1):
            raise ValueError(
                f"Invalid emitter site (cell={cell}, sub={sub}) for n_cells={N}."
            )
        links.append((2 * int(cell) + int(sub), detuning, coupling))
    H_bath = build_ssh_bath_hamiltonian(
        N,
        J=J,
        delta=delta,
        periodic=periodic,
        eps_a=eps_a,
        eps_b=eps_b,
        eps_1=eps_1,
        eps_2=eps_2,
    )
    return _add_emitters(H_bath, tuple(links)) if links else H_bath


@jax.jit
def _add_emitters(bath, links):
    sites, detuning, coupling = (jnp.asarray(x) for x in zip(*links, strict=True))
    if jnp.iscomplexobj(detuning):
        raise ValueError("Emitter detunings must be real.")
    bath = bath.astype(jnp.result_type(bath, detuning, coupling))
    n = len(links)
    i, j = jnp.arange(n), n + sites
    H = jnp.pad(bath, [(0, 0)] * (bath.ndim - 2) + [(n, 0)] * 2)
    H = H.at[..., i, i].set(detuning)
    H = H.at[..., i, j].set(coupling.conj())
    return H.at[..., j, i].set(coupling)


def disorder_bound_state_inv_length(
    H: Array,
    qe_cell: int,
    *,
    one_sided: bool = False,
    fit_radius: int = 10,
) -> tuple[np.ndarray, np.ndarray]:
    r"""Energy and inverse localization length of the single-QE bound state of (a batch of) disordered chains.

    The bound state is the eigenstate with the largest emitter weight $|C_e|^2$ of
    a one-emitter Hamiltonian from `build_ssh_single_excitation_hamiltonian`. With
    $p_j = |C_{j,a}|^2 + |C_{j,b}|^2$ the unit-cell probability, $1/\lambda_{\mathrm{BS}}$
    is minus the least-squares slope of $\frac{1}{2}\ln p_j$ against the distance
    $|j - j_{\mathrm{QE}}| \le$ `fit_radius`, over both sides of the emitter or, for
    `one_sided=True` (chiral mid-gap state), over the side carrying more weight.

    Returns `(E_bs, 1 / lambda_bs)` with the batch shape of `H`.
    """
    dtype = np.complex128 if np.iscomplexobj(H) else np.float64
    evals, evecs = np.linalg.eigh(np.asarray(H, dtype=dtype))
    idx = np.argmax(np.abs(evecs[..., 0, :]), axis=-1)[..., None]
    e_bs = np.take_along_axis(evals, idx, axis=-1)[..., 0]
    vec = np.take_along_axis(evecs, idx[..., None, :], axis=-1)[..., 0]
    p_cell = np.abs(vec[..., 1::2]) ** 2 + np.abs(vec[..., 2::2]) ** 2
    c0 = int(qe_cell)
    r_max = min(int(fit_radius), c0, p_cell.shape[-1] - 1 - c0)
    dist = np.arange(r_max + 1)
    right, left = p_cell[..., c0 + dist], p_cell[..., c0 - dist]
    if one_sided:
        heavier_right = right[..., 1:].sum(-1) >= left[..., 1:].sum(-1)
        probs = np.where(heavier_right[..., None], right, left)
    else:
        dist, probs = np.concatenate([dist[:0:-1], dist]), np.concatenate([left[..., :0:-1], right], axis=-1)
    log_amp = 0.5 * np.log(np.maximum(probs, 1e-300)).reshape(-1, dist.size)
    slope = np.polyfit(dist, log_amp.T, 1)[0].reshape(e_bs.shape)
    return e_bs, -slope


def _obc_edge_state_coupling(
    n_cells: int, J: float, delta: float, g: float, site_idx: int
) -> tuple[float, float]:
    r"""Return bare OBC SSH edge-state splitting $\epsilon$ and coupling $\tilde{g} = g|\langle\mathrm{ES}_+|c_{\mathrm{site}}^\dagger|\mathrm{vac}\rangle|$."""
    H_bath = np.asarray(build_ssh_bath_hamiltonian(n_cells, J=J, delta=delta, periodic=False))
    evals, evecs = np.linalg.eigh(H_bath)
    es_idx = np.argsort(np.abs(evals))[:2]
    eps = float(abs(evals[es_idx[0]]))
    g_tilde = float(g * abs(evecs[int(site_idx), es_idx[0]]))
    return eps, g_tilde


def extended_edge_green_poles_1qe(
    n_cells: int,
    J: float,
    delta: float,
    g: float,
    qe_cell: int,
    qe_sub: int = 1,
) -> tuple[float, float, float]:
    r"""Solve SM Eq. (S22) for the edge-dressed oscillation frequency $\tilde{\omega}_0$ of a single QE in an OBC topological bath.

    Returns `(epsilon, g_tilde, omega_0_tilde)` where $\epsilon$ is the bare OBC edge-state
    splitting, $\tilde{g} = g |\langle \mathrm{ES}_+ | c_{x_1}^\dagger | \mathrm{vac}\rangle|$,
    and $\tilde{\omega}_0 > 0$ solves $(z - \Sigma_e(z))(z^2 - \epsilon^2) - 2\tilde{g}^2 z = 0$.
    """
    eps, g_tilde = _obc_edge_state_coupling(
        n_cells, J, delta, g, 2 * int(qe_cell) + int(qe_sub)
    )

    bath = SSHBath(J, delta)

    def eq_s22(z):
        self_energy = g**2 * bath.green(z + 0j, 2).real
        return (z - self_energy) * (z**2 - eps**2) - 2.0 * (g_tilde**2) * z

    hi = min(abs(float(delta)) * abs(float(J)), max(10.0 * math.hypot(eps, math.sqrt(2.0) * g_tilde), 1e-4))
    lo = max(eps * 0.5, 1e-14)
    w0, _, _ = bracketed(eq_s22, lo, hi, xtol=1e-15, max_steps=200)
    return eps, g_tilde, float(w0)


def extended_edge_green_poles_2qe(
    n_cells: int,
    J: float,
    delta: float,
    g: float,
    x1: int,
    x2: int,
) -> tuple[float, float, float, float]:
    r"""Solve SM Eq. (S26) for the mid-gap poles $(z_-, z_+)$ of $G_+(z)$ for two $AB$-coupled QEs in an OBC topological bath.

    Returns `(epsilon, g_tilde, z_minus, z_plus)` with $z_- < 0 < z_+$.
    """
    eps, g_tilde = _obc_edge_state_coupling(n_cells, J, delta, g, 2 * int(x1))
    bath = SSHBath(J, delta, int(x2) - int(x1), parity=1)
    edge = 2.0 * abs(float(delta)) * abs(float(J)) - 1e-8

    def eq_s26(z):
        self_energy = g**2 * bath.green(z + 0j, 2).real
        return (z - self_energy) * (z + eps) - 2.0 * (g_tilde**2)

    z_neg, _, _ = bracketed(eq_s26, -edge, -1e-10, xtol=1e-14, max_steps=200)
    z_pos, _, _ = bracketed(eq_s26, 1e-10, edge, xtol=1e-14, max_steps=200)
    return eps, g_tilde, float(z_neg), float(z_pos)


# ---------------------------------------------------------------------------
# Effective topological dipolar spin-chain Hamiltonian & exact U(1) solver
# ---------------------------------------------------------------------------


def _chiral_bonds(n_cells: int, delta_sign: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sites `(a, b)` and hop count `d` of every coupled pair `A_m`, `B_n` in `(A_0, B_0, ...)` order."""
    m, n = np.meshgrid(np.arange(int(n_cells)), np.arange(int(n_cells)), indexing="ij")
    d = n - m if delta_sign >= 0 else m - n - 1
    keep = d >= 0
    return 2 * m[keep], 2 * n[keep] + 1, d[keep]


def _chiral_bond_weights(d: np.ndarray, xi: float, J0: float) -> np.ndarray:
    """Couplings `J0 (-1)^d exp(-d / xi)`, with only `d = 0` surviving at `xi = 0`."""
    decay = np.exp(-d / float(xi)) if float(xi) > 0.0 else (d == 0).astype(np.float64)
    return float(J0) * (-1.0) ** d * decay


def chiral_spin_couplings(
    n_cells: int,
    xi: float,
    *,
    J0: float = 1.0,
    delta_sign: int = 1,
) -> Array:
    r"""Build the symmetric $N_e \times N_e$ chiral dipolar XY coupling matrix $J_{ij}$ at $\Delta = 0$ (Eq. 16).

    Sites are ordered $(A_0, B_0, A_1, B_1, \dots, A_{N-1}, B_{N-1})$ with $N_e = 2N$.
    For `delta_sign > 0`, $A_m$ couples to $B_n$ for all $n \ge m$ with
    $J_{m,A; n,B} = J_0 (-1)^{n - m} e^{-(n - m)/\xi}$.
    For `delta_sign < 0`, $A_m$ couples to $B_n$ for all $n < m$ (leaving edge
    spins $A_0$ and $B_{N-1}$ uncoupled) with $J_{m,A; n,B} = J_0 (-1)^{m - n - 1} e^{-(m - n - 1)/\xi}$.
    """
    a, b, d = _chiral_bonds(n_cells, delta_sign)
    mat = np.zeros((2 * int(n_cells),) * 2, dtype=np.float64)
    mat[a, b] = mat[b, a] = _chiral_bond_weights(d, xi, J0)
    return jnp.asarray(mat)


def build_topological_spin_hamiltonian(
    n_cells: int,
    xi: float,
    mu: float = 0.0,
    *,
    J0: float = 1.0,
    delta_sign: int = 1,
) -> SpinHamiltonian:
    r"""Build Eq. (16) as a `gaussianx.operator.SpinHamiltonian` in Pauli convention (`pauli=True`).

    Since $\sigma_i^+ \sigma_j^- + \sigma_i^- \sigma_j^+ = \frac{1}{2}(\sigma_i^x \sigma_j^x + \sigma_i^y \sigma_j^y)$
    and `SpinHamiltonian` uses $H = -\frac{1}{2}\sum_{i\ne j} J_{ij}^{ab}\sigma_i^a\sigma_j^b - \sum_i h_i^a \sigma_i^a$,
    setting $J_{ij}^{xx} = J_{ij}^{yy} = -\frac{1}{2} J_{ij}$ and $h_i^z = \frac{\mu}{2}$ reproduces Eq. (16) exactly.
    """
    J_mat = chiral_spin_couplings(n_cells, xi, J0=J0, delta_sign=delta_sign)
    n_e = 2 * int(n_cells)
    # (1/4) sum_{i != j} J_ij (sx_i sx_j + sy_i sy_j) = -(1/2) sum_{i != j} J_xy[i, j] (...) with J_xy = -J / 2
    J_xy = -0.5 * J_mat
    J_zz = jnp.zeros_like(J_xy)
    h = jnp.zeros((n_e, 3), dtype=jnp.float64).at[:, 2].set(0.5 * float(mu))
    return SpinHamiltonian.xxz_exchange(J_xy, J_zz, h=h, pauli=True)


@partial(jax.jit, static_argnames=("n_cells", "n_up", "delta_sign"))
def _apply_chiral_exchange(weights: Array, psi: Array, *, n_cells: int, n_up: int, delta_sign: int) -> Array:
    """Chiral XY exchange on `SpinFock(2 * n_cells, n_up)`, compiled once for all `weights`."""
    a, b, _ = _chiral_bonds(n_cells, delta_sign)
    # A traced operator is projected onto the sector, where sigma_x sigma_x equals sigma_+ sigma_- + h.c.
    flip = jnp.broadcast_to(jnp.array([[0.0, 1.0], [1.0, 0.0]]), (a.size, 2, 2, 2))
    H = fock.compile_operator(
        local_spin_word(np.stack([a, b], axis=1), flip, weights), fock.SpinFock(2 * n_cells, n_up), mode="matvec"
    )
    return H.matvec(psi)


def solve_spin_chain_u1_sector(
    n_cells: int,
    n_up: int,
    xi: float,
    *,
    mu: float = 0.0,
    J0: float = 1.0,
    delta_sign: int = 1,
    dense_threshold: int = 512,
    max_steps: int = 2000,
    tol: float = 1e-10,
    seed: int = 42,
    v0: Array | None = None,
    return_residual: bool = False,
) -> tuple[float, Array] | tuple[float, Array, float]:
    r"""Exact ground state `(E0, psi0)` of Eq. (16) in the fixed-$N_\uparrow$ sector.

    Dispatches to dense `jnp.linalg.eigh` for sector dimension $D \le$ `dense_threshold`
    and to the matrix-free `gaussianx.geometry.krylov.eigsh` (about `max_steps` products at most,
    started from `v0` or a seeded random vector) for larger sectors, e.g.
    $N_e = 20$, $N_\uparrow = 10$ with $D = 184{,}756$. With `return_residual=True`
    the eigen-residual $\|H\psi_0 - E_0\psi_0\|_2$ is appended. Raises `RuntimeError` if the
    products do not suffice for a residual of `tol * max(1, |E0|)`. `psi0` and `v0` are in the
    basis of `gaussianx.fock.SpinFock(2 * n_cells, n_up)`.
    """
    n_cells, n_up = int(n_cells), int(n_up)
    delta_sign = 1 if delta_sign >= 0 else -1
    n_e = 2 * n_cells
    dim = math.comb(n_e, n_up)
    if v0 is None:
        v0 = jax.random.normal(jax.random.PRNGKey(seed), (dim,), dtype=jnp.float64)
    weights = jnp.asarray(_chiral_bond_weights(_chiral_bonds(n_cells, delta_sign)[2], xi, J0))
    apply = Partial(partial(_apply_chiral_exchange, n_cells=n_cells, n_up=n_up, delta_sign=delta_sign), weights)
    H = fock.FockOperator(fock.SpinFock(n_e, n_up), apply, dtype=weights.dtype)
    e0, psi = fock.ground_state(H, v0=v0, max_steps=max_steps, tol=tol, dense_threshold=dense_threshold)
    energy = float(e0) - 0.5 * float(mu) * (2 * n_up - n_e)
    if return_residual:
        return energy, psi, float(jnp.linalg.norm(apply(psi) - e0 * psi))
    return energy, psi


@partial(jax.jit, static_argnames=("n_e", "n_up", "s0", "r_max"))
def _sector_correlations(psi: Array, *, n_e: int, n_up: int, s0: int, r_max: int) -> tuple[Array, Array]:
    space = fock.SpinFock(n_e, n_up)
    sz = jnp.asarray(1.0 - 2.0 * space.digits[:, s0 : s0 + r_max + 1])
    prob = psi.real**2 + psi.imag**2
    mean = prob @ sz
    # <sigma_x> = 0 in every fixed-Sz sector, and <sx_i sx_j> = <s+_i s-_j + s-_i s+_j>.
    raise_, lower = jnp.array([[0.0, 1.0], [0.0, 0.0]]), jnp.array([[0.0, 0.0], [1.0, 0.0]])
    exchange = jnp.array([[raise_, lower], [lower, raise_]])
    cx = [jnp.ones(())]
    for r in range(1, r_max + 1):
        pair = local_spin_word(np.array([[s0, s0 + r]] * 2), exchange, jnp.ones(2))
        cx.append(fock.expect(fock.compile_operator(pair, space, mode="matvec"), psi).real)
    return (prob * sz[:, 0]) @ sz - mean[0] * mean, jnp.stack(cx)


def spin_chain_correlations_u1(
    psi: Array,
    n_cells: int,
    n_up: int,
    *,
    ref_site: int = 8,
    max_r: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r"""Connected spin–spin correlations $C_z(r)$ and $C_x(r) = C_y(r)$ from a fixed-$N_\uparrow$ eigenstate.

    Computes $C_\nu(r) = \langle \sigma_\nu^{s_0} \sigma_\nu^{s_0 + r} \rangle - \langle \sigma_\nu^{s_0}\rangle\langle \sigma_\nu^{s_0 + r}\rangle$
    with 0-based `ref_site` $s_0$ (`ref_site = 8` corresponds to site 9 in 1-based Fig. 4B of `1811.04390`).

    Returns `(r_vals, C_z, C_x)`.
    """
    n_e = 2 * int(n_cells)
    s0 = int(ref_site)
    r_lim = (n_e - 1 - s0) if max_r is None else min(int(max_r), n_e - 1 - s0)
    cz, cx = _sector_correlations(psi, n_e=n_e, n_up=int(n_up), s0=s0, r_max=r_lim)
    return np.arange(r_lim + 1), np.asarray(cz), np.asarray(cx)


@dataclass(frozen=True, slots=True)
class SpinChainPhaseDiagram:
    r"""Exact ground-state phase diagram of the chiral topological dipolar spin chain."""

    n_cells: int
    n_emitters: int
    xi_grid: np.ndarray
    mu_grid: np.ndarray
    sector_energies: np.ndarray  # (n_xi, n_sectors) for n_up = n_cells..2*n_cells
    sector_residuals: np.ndarray  # eigen-residual |H psi - E psi| of each sector solve
    n_up_values: np.ndarray
    magnetization: np.ndarray  # (n_mu, n_xi) average <sum sigma_z> / N_e


def spin_chain_phase_diagram(
    n_cells: int,
    xi_grid: Sequence[float] | np.ndarray,
    mu_grid: Sequence[float] | np.ndarray,
    *,
    J0: float = 1.0,
    delta_sign: int = 1,
    max_steps: int = 2000,
    tol: float = 1e-9,
) -> SpinChainPhaseDiagram:
    r"""Compute the exact $(\xi, \mu)$ ground-state magnetization phase diagram for Eq. (16).

    Uses $[H, \sum_i \sigma_i^z] = 0$: solves $E_0(N_\uparrow; \xi)$ once per
    $(\xi, N_\uparrow)$ for $N_\uparrow \in \{N, \dots, 2N\}$, warm-starting each
    $\xi$ from the previous eigenvector, and obtains the whole $\mu \ge 0$ axis from
    $\arg\min_{N_\uparrow} [E_0(N_\uparrow; \xi) - \mu(N_\uparrow - N)]$.
    """
    N = int(n_cells)
    xis = np.asarray(xi_grid, dtype=np.float64)
    mus = np.asarray(mu_grid, dtype=np.float64)
    n_ups = np.arange(N, 2 * N + 1)
    sec_e = np.zeros((len(xis), len(n_ups)), dtype=np.float64)
    residuals = np.zeros_like(sec_e)
    for j_k, k in enumerate(n_ups):
        psi = None
        for i_xi, xi_val in enumerate(xis):
            sec_e[i_xi, j_k], psi, residuals[i_xi, j_k] = solve_spin_chain_u1_sector(
                N, k, xi_val, J0=J0, delta_sign=delta_sign, max_steps=max_steps, tol=tol,
                seed=42 + int(k), v0=psi, return_residual=True,
            )

    # E(mu, xi, k) = E_0(xi, k) - mu (k - N); magnetization per spin (2k - N_e) / N_e
    best = np.argmin(sec_e[None] - mus[:, None, None] * (n_ups - N), axis=-1)
    return SpinChainPhaseDiagram(
        n_cells=N,
        n_emitters=2 * N,
        xi_grid=xis,
        mu_grid=mus,
        sector_energies=sec_e,
        sector_residuals=residuals,
        n_up_values=n_ups,
        magnetization=(n_ups / N - 1.0)[best],
    )


# ---------------------------------------------------------------------------
# Single-photon scattering (1 QE and 2 QEs) & super/subradiance
# ---------------------------------------------------------------------------


def scattering_1qe(
    k: Array | float,
    Delta: Array | float,
    J: Array | float = 1.0,
    delta: Array | float = 0.5,
    g: Array | float = 0.4,
    *,
    alpha: Array | float = 1.0,
    band: int = 1,
) -> tuple[Array, Array]:
    r"""Exact single-photon transmission and reflection amplitudes `(t, r)` for one QE (Eq. 20 of `1811.04390v2`).

    The QE couples to cavities $A_0$ and $B_0$ of the same unit cell with strengths
    $g\alpha$ and $g(1 - \alpha)$. Satisfies exact unitarity $|t(k)|^2 + |r(k)|^2 = 1$
    across both bands (`band = +1` upper, `band = -1` lower). The incident Bloch
    wave $e^{ikj}$ moves to the right for `band * sin(k) < 0`, where `(t, r)` are the
    causal amplitudes; $t(-k) = t(k)^*$, so the probabilities do not depend on the sign.
    """
    if band not in (1, -1):
        raise ValueError(f"band must be +1 or -1, got {band}.")
    k_arr = jnp.asarray(k, dtype=jnp.float64)
    J_f = jnp.asarray(J, dtype=jnp.float64)
    d_f = jnp.asarray(delta, dtype=jnp.float64)
    g2 = jnp.asarray(g, dtype=jnp.float64) ** 2
    a_f = jnp.asarray(alpha, dtype=jnp.float64)
    D_f = jnp.asarray(Delta, dtype=jnp.float64)

    fk = ssh_bloch_coupling(k_arr, J=J_f, delta=d_f)
    wk = jnp.abs(fk)
    phi = jnp.angle(fk)
    E = float(band) * wk

    t_num = (
        2j
        * J_f
        * (1.0 - d_f)
        * jnp.sin(k_arr)
        * (J_f * (1.0 + d_f) * (E - D_f) - g2 * a_f * (1.0 - a_f))
    )
    den = (
        2j * (J_f**2) * (1.0 - d_f**2) * (E - D_f) * jnp.sin(k_arr)
        + g2 * wk * (2.0 * a_f * (1.0 - a_f) * (jnp.exp(-1j * phi) - float(band)) + float(band))
    )
    r_num = -g2 * wk * float(band) * ((a_f + (1.0 - a_f) * float(band) * jnp.exp(-1j * phi)) ** 2)
    return t_num / den, r_num / den


def scattering_2qe(
    k: Array | float,
    Delta: Array | float,
    J: Array | float = 1.0,
    delta: Array | float = 0.5,
    g: Array | float = 0.1,
    x12: int = 2,
    *,
    band: int = 1,
) -> tuple[Array, Array]:
    r"""Exact single-photon transmission and reflection amplitudes `(t, r)` for two $AB$ QEs (Eq. 21 of `1811.04390v2`).

    QE 1 couples to $A_0$ and QE 2 couples to $B_{x_{12}}$ ($x_{12} \ge 0$). Computed via
    exact Fabry–Pérot composition of the single-sublattice scatterers, reproducing Eq. (21)
    and exact unitarity $|t(k)|^2 + |r(k)|^2 = 1$ to machine precision.
    """
    if band not in (1, -1):
        raise ValueError(f"band must be +1 or -1, got {band}.")
    k_arr = jnp.asarray(k, dtype=jnp.float64)
    J_f = jnp.asarray(J, dtype=jnp.float64)
    d_f = jnp.asarray(delta, dtype=jnp.float64)
    g2 = jnp.asarray(g, dtype=jnp.float64) ** 2
    D_f = jnp.asarray(Delta, dtype=jnp.float64)

    fk = ssh_bloch_coupling(k_arr, J=J_f, delta=d_f)
    wk = jnp.abs(fk)
    phi = jnp.angle(fk)
    E = float(band) * wk

    A_r = 2.0 * (J_f**2) * (1.0 - d_f**2) * (E - D_f) * jnp.sin(k_arr)
    D_term = g2 * wk + float(band) * 1j * A_r
    t1 = (float(band) * 1j * A_r) / D_term
    r1 = -(g2 * wk) / D_term
    r2 = r1 * jnp.exp(2j * (k_arr * int(x12) - phi))
    fp_den = 1.0 - r1 * r2
    t_tot = (t1 * t1) / fp_den
    r_tot = r1 + (t1 * t1 * r2) / fp_den
    return t_tot, r_tot


def find_subradiant_detunings(
    x12: int,
    J: float = 1.0,
    delta: float = 0.5,
    *,
    band: int = 1,
    n_scan: int = 2048,
) -> np.ndarray:
    r"""Find all interior-band super/subradiant detunings $\Delta_s$ solving $\sin[k(\Delta_s) x_{12} - \phi(\Delta_s)] = 0$."""
    if band not in (1, -1):
        raise ValueError(f"band must be +1 or -1, got {band}.")

    def condition(k):
        return jnp.sin(k * int(x12) - ssh_bloch_phase(k, J=J, delta=delta))

    # k x12 - phi(k) has total variation at most (|x12| + 1) pi and at most one turning point.
    ks = scan_roots(condition, jnp.linspace(1e-7, math.pi - 1e-7, int(n_scan)), max_roots=abs(int(x12)) + 3, xtol=1e-13)
    energies = float(band) * np.asarray(ssh_dispersion(ks, J=J, delta=delta))
    return np.sort(energies[np.isfinite(energies)])


def two_qe_eit_frequency(
    Delta: float, x12: int, J: float = 1.0, delta: float = -0.5, g: float = 0.1
) -> Array:
    r"""Frequency $(\omega_S \Gamma_A - \omega_A \Gamma_S)/(\Gamma_A - \Gamma_S)$ of perfect transmission by V-type EIT.

    $\omega_{S/A}$ and $\Gamma_{S/A}$ are the Markovian energies and decay rates of the symmetric and antisymmetric
    state of two emitters on $A_0$ and $B_{x_{12}}$.
    """
    symmetric, antisymmetric = (
        Delta + g**2 * resolvent.retarded(SSHBath(J, delta, x12, parity), Delta) for parity in (1, -1)
    )
    # Gamma = -2 Im(omega) for both, and the factor cancels.
    crossed = symmetric.real * antisymmetric.imag - antisymmetric.real * symmetric.imag
    return crossed / (antisymmetric.imag - symmetric.imag)


__all__ = [
    "SSHBath",
    "SpinChainPhaseDiagram",
    "asymptotic_band_edge_decay",
    "build_ssh_bath_hamiltonian",
    "build_ssh_single_excitation_hamiltonian",
    "build_topological_spin_hamiltonian",
    "chiral_spin_couplings",
    "disorder_bound_state_inv_length",
    "exact_dipolar_coupling_midgap",
    "extended_edge_green_poles_1qe",
    "extended_edge_green_poles_2qe",
    "find_subradiant_detunings",
    "markov_dipolar_midgap",
    "scattering_1qe",
    "scattering_2qe",
    "solve_spin_chain_u1_sector",
    "spin_chain_correlations_u1",
    "spin_chain_phase_diagram",
    "ssh_bloch_coupling",
    "ssh_bloch_phase",
    "ssh_dispersion",
    "two_qe_critical_detunings",
    "two_qe_eit_frequency",
]
