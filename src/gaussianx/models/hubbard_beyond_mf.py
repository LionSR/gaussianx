r"""Thermal Fermi-Hubbard correlations from sampled Gaussian states (`arXiv:2611.19313`, Secs. IV and V).

The canonical thermal state at fixed particle number $N_e$ is written as a mixture over product states
$|\Psi\rangle$,

$$\langle A \rangle_\beta = \sum_\Psi p_\Psi A_\Psi, \qquad p_\Psi \propto \langle \Psi | e^{-\beta H} | \Psi \rangle,$$

and $e^{-\beta H/2}|\Psi\rangle$ is approximated in two ways:

- `igasampling_hubbard` (Sec. IV) follows the imaginary-time TDVP flow within generalized Hartree-Fock
  Slater determinants, so $p_\Psi \approx \exp(-2\int_0^{\beta/2} E\,\mathrm{d}\tau)$ and $A_\Psi$ is a Wick
  contraction of the evolved one-body density matrix.
- `subspace_sampling_hubbard` (Sec. V) projects $H$ on a small space $V_\Psi$ of Slater determinants and
  uses $e^{-\beta \tilde H/2}|\Psi\rangle$ with $\tilde H = \Pi H \Pi$. Here $V_\Psi$ contains $\Psi$, points
  on its imaginary-time trajectory, and the evolved product states obtained from $\Psi$ by exchanging two
  neighboring sites.

A site of a product state is empty, doubly occupied, or holds one fermion whose spin points along a unit
vector $\mathbf{n}$ (resolution of the identity $2\int \mathrm{d}\Omega/4\pi\,|\mathbf{n}\rangle\langle\mathbf{n}|$),
which keeps the sampled ensemble SU(2) symmetric. Spin orbitals use the blocked gaussianx ordering
$(\downarrow_0,\dots,\downarrow_{L-1},\uparrow_0,\dots,\uparrow_{L-1})$ and the one-body density matrix is
$P_{ab} = \langle c_b^\dagger c_a \rangle$. Energies and double occupancies returned by the samplers are per site.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property, lru_cache
from typing import Any

import jax
from jax import Array
import jax.numpy as jnp
import numpy as np

from .. import dynamics
from ..gaussian.transition import (
    slater_1body,
    slater_2body_density,
    slater_spin_exchange,
    slater_transition,
)
from ..lattice import PeriodicLattice

__all__ = [
    "HubbardThermalSpec",
    "hubbard_energy_and_mf",
    "hubbard_spin_correlations",
    "igasampling_hubbard",
    "minimal_image_distance_sq",
    "product_state_1rdm",
    "subspace_sample",
    "subspace_sampling_hubbard",
    "tdvp_imag_time_hubbard",
]


def minimal_image_distance_sq(lattice: PeriodicLattice) -> np.ndarray:
    r"""Squared minimal-image distance $|\mathbf{r}_i - \mathbf{r}_j|^2$ between all sites, integer `(N, N)`.

    The periodic translations are read off the momentum grid as the integer vectors $\mathbf{R}$ with
    $e^{i \mathbf{q}\cdot\mathbf{R}} = 1$ for every allowed $\mathbf{q}$, so tilted clusters are covered.
    """
    coords = np.asarray(lattice.coords, dtype=np.int64)
    n, dim = coords.shape
    span = int(np.ptp(coords, axis=0).max()) + 1
    grids = np.meshgrid(*([np.arange(-2 * span, 2 * span + 1)] * dim), indexing="ij")
    R = np.stack([g.ravel() for g in grids], axis=1)
    phases = np.exp(1j * (R @ np.asarray(lattice.q_grid, dtype=np.float64).T))
    R = R[np.all(np.abs(phases - 1.0) < 1e-8, axis=1)]
    diff = coords[:, None, None, :] - coords[None, :, None, :] + R[None, None, :, :]
    return np.min(np.sum(diff**2, axis=-1), axis=-1)


@dataclass(frozen=True)
class HubbardThermalSpec:
    r"""Hubbard model $H = -t\sum_{\langle ij\rangle\sigma}(c_{i\sigma}^\dagger c_{j\sigma} + \mathrm{h.c.}) + U\sum_i n_{i\uparrow}n_{i\downarrow}$ with $N_e$ fermions on a periodic lattice."""

    lattice: PeriodicLattice
    U: float
    n_particles: int
    t: float = 1.0

    @classmethod
    def square(cls, Lx: int, Ly: int, *, U: float, n_particles: int, t: float = 1.0) -> "HubbardThermalSpec":
        return cls(PeriodicLattice.square(Lx, Ly), U=U, n_particles=n_particles, t=t)

    @property
    def n_sites(self) -> int:
        return self.lattice.n_sites

    @cached_property
    def hopping(self) -> np.ndarray:
        """Spinless one-body matrix `(L, L)` with $-t$ on every bond."""
        with jax.ensure_compile_time_eval():
            return -self.t * np.asarray(self.lattice.adjacency_matrix(dtype=jnp.float64))

    @cached_property
    def edges(self) -> np.ndarray:
        return self.lattice.edges()

    @cached_property
    def distance_sq(self) -> np.ndarray:
        return minimal_image_distance_sq(self.lattice)

    @cached_property
    def shells(self) -> tuple[int, ...]:
        """Distinct nonzero squared distances, ascending."""
        return tuple(int(x) for x in np.unique(self.distance_sq) if x > 0)

    @cached_property
    def shell_weights(self) -> np.ndarray:
        """`(n_shells, L, L)` masks normalized so that contracting with a pair matrix averages over the shell."""
        d2 = self.distance_sq
        masks = np.stack([(d2 == r2).astype(np.float64) for r2 in self.shells])
        return masks / masks.sum(axis=(1, 2), keepdims=True)


# ---------------------------------------------------------------------------
# 1. Wick contractions of a generalized Hartree-Fock Slater determinant
# ---------------------------------------------------------------------------


def product_state_1rdm(occ: Array, spin: Array) -> Array:
    r"""One-body density matrix `(2L, 2L)` of a product state.

    `occ[i]` in $\{0, 1, 2\}$ is the occupation of site $i$ and `spin[i]` the unit vector along which a
    single fermion on that site points (ignored for empty and doubly occupied sites).
    """
    single = (occ == 1).astype(spin.dtype)
    double = (occ == 2).astype(spin.dtype)
    n_dn = double + 0.5 * single * (1.0 - spin[:, 2])
    n_up = double + 0.5 * single * (1.0 + spin[:, 2])
    up_dn = 0.5 * single * (spin[:, 0] - 1j * spin[:, 1])  # <c_dn^dag c_up>
    dd, uu, ud = jnp.diag(n_dn), jnp.diag(n_up), jnp.diag(up_dn)
    return jnp.block([[dd + 0j, ud.conj()], [ud, uu + 0j]])


def _onsite(P: Array) -> tuple[Array, Array, Array]:
    L = P.shape[-1] // 2
    diag = jnp.diagonal(P, axis1=-2, axis2=-1)
    return diag[..., :L].real, diag[..., L:].real, jnp.diagonal(P[..., L:, :L], axis1=-2, axis2=-1)


def hubbard_energy_and_mf(P: Array, hopping: Array, U: float | Array) -> tuple[Array, Array]:
    r"""Total energy and Fock matrix $h_{ab} = \partial E/\partial P_{ba}$ of a Slater determinant with 1-RDM `P`.

    $E = \mathrm{Tr}(T P) + U\sum_i (n_{i\downarrow} n_{i\uparrow} - |\langle c_{i\downarrow}^\dagger c_{i\uparrow}\rangle|^2)$.
    """
    n_dn, n_up, up_dn = _onsite(P)
    zero = jnp.zeros_like(hopping)
    T2 = jnp.block([[hopping, zero], [zero, hopping]])
    E = jnp.sum(T2 * P.T).real + U * jnp.sum(n_dn * n_up - jnp.abs(up_dn) ** 2)
    flip = -U * jnp.diag(up_dn)
    h = T2 + jnp.block([[U * jnp.diag(n_up) + 0j, flip.conj()], [flip, U * jnp.diag(n_dn) + 0j]])
    return E, h


def hubbard_spin_correlations(P: Array) -> Array:
    r"""Spin correlations $\langle \mathbf{S}_i \cdot \mathbf{S}_j \rangle$ for $i \neq j$ in a Slater determinant, real `(L, L)`.

    The diagonal holds the same Wick expression and is not $\langle \mathbf{S}_i^2 \rangle$.
    """
    L = P.shape[-1] // 2
    dd, uu = P[:L, :L], P[L:, L:]
    ud, du = P[L:, :L], P[:L, L:]
    n_dn, n_up, up_dn = _onsite(P)
    sx, sy, sz = up_dn.real, -up_dn.imag, 0.5 * (n_up - n_dn)
    frob = jnp.abs(dd) ** 2 + jnp.abs(uu) ** 2 + jnp.abs(ud) ** 2 + jnp.abs(du) ** 2
    trtr = ((dd + uu) * (dd + uu).T).real
    connected = -0.5 * trtr + 0.25 * frob
    return connected + jnp.outer(sx, sx) + jnp.outer(sy, sy) + jnp.outer(sz, sz)


def _observables_1rdm(P: Array, hopping: Array, U: Array, shell_weights: Array) -> tuple[Array, Array, Array]:
    """Energy per site, double occupancy per site, and shell-averaged spin correlations."""
    L = hopping.shape[0]
    E, _ = hubbard_energy_and_mf(P, hopping, U)
    n_dn, n_up, up_dn = _onsite(P)
    D = jnp.mean(n_dn * n_up - jnp.abs(up_dn) ** 2)
    ss = jnp.einsum("rij,ij->r", shell_weights, hubbard_spin_correlations(P))
    return E / L, D, ss


# ---------------------------------------------------------------------------
# 2. Imaginary-time TDVP
# ---------------------------------------------------------------------------


def tdvp_imag_time_hubbard(
    P0: Array,
    hopping: Array,
    U: float | Array,
    *,
    tau_final: float | Array,
    n_steps: int,
    n_save: int = 1,
) -> tuple[Array, Array]:
    r"""Imaginary-time TDVP $\dot P = -\{h, P\} + 2 P h P$ of a Slater 1-RDM under the Hubbard Hamiltonian.

    Takes `n_save * n_steps` RK4 steps with McWeeny purification and returns the 1-RDMs at the `n_save`
    equally spaced times $\tau_{\mathrm{final}} k / n_{\mathrm{save}}$, shape `(n_save, 2L, 2L)`, with
    $\ln\|\Psi_G(\tau)\|^2 = -2\int_0^\tau E\,\mathrm{d}\tau'$ at those times, shape `(n_save,)`.
    """
    dt = tau_final / (n_save * n_steps)

    def deriv(state):
        P, _ = state
        E, h = hubbard_energy_and_mf(P, hopping, U)
        hP = h @ P
        dP = -(hP + hP.conj().T) + 2.0 * (P @ hP)
        return 0.5 * (dP + dP.conj().T), -2.0 * E

    def purify(P):
        P = 0.5 * (P + P.conj().T)
        P2 = P @ P
        return 3.0 * P2 - 2.0 * (P2 @ P)

    def step(state):
        P, log_w = dynamics.rk4_step(deriv, state, dt)
        return purify(P), log_w

    def segment(state, _):
        P, log_w = jax.lax.fori_loop(0, n_steps, lambda _, s: step(s), state)
        state = (purify(purify(P)), log_w)
        return state, state

    start = (P0.astype(jnp.complex128), jnp.zeros((), dtype=jnp.float64))
    _, (P_traj, log_w_traj) = jax.lax.scan(segment, start, None, length=n_save)
    return P_traj, log_w_traj


# ---------------------------------------------------------------------------
# 3. Metropolis sampling of product states
# ---------------------------------------------------------------------------


def _random_unit_vectors(key: Array, shape: tuple[int, ...]) -> Array:
    v = jax.random.normal(key, (*shape, 3), dtype=jnp.float64)
    return v / jnp.linalg.norm(v, axis=-1, keepdims=True)


def _propose(key: Array, occ: Array, spin: Array, edges: Array) -> tuple[Array, Array]:
    r"""Symmetric move with respect to the measure $\prod_{\text{singly occupied}} \mathrm{d}\Omega/4\pi$.

    With probability 0.3 the spin of a random site is redrawn (no change unless it is singly occupied).
    Otherwise a random bond is chosen and its two sites are given a uniformly drawn pair of occupations
    with the same total, together with fresh spin directions.
    """
    k_kind, k_site, k_edge, k_occ, k_spin = jax.random.split(key, 5)
    L = occ.shape[0]
    fresh = _random_unit_vectors(k_spin, (2,))

    site = jax.random.randint(k_site, (), 0, L)
    spin_a = spin.at[site].set(jnp.where(occ[site] == 1, fresh[0], spin[site]))

    i, j = edges[jax.random.randint(k_edge, (), 0, edges.shape[0])]
    total = occ[i] + occ[j]
    lo = jnp.maximum(total - 2, 0)
    hi = jnp.minimum(total, 2)
    a = jax.random.randint(k_occ, (), lo, hi + 1, dtype=occ.dtype)
    occ_b = occ.at[i].set(a).at[j].set(total - a)
    spin_b = spin.at[i].set(fresh[0]).at[j].set(fresh[1])

    spin_move = jax.random.uniform(k_kind) < 0.3
    return jnp.where(spin_move, occ, occ_b), jnp.where(spin_move, spin_a, spin_b)


def _initial_configs(spec: HubbardThermalSpec, n_chains: int, seed: int) -> tuple[Array, Array]:
    """Random occupations with as few doubly occupied sites as the filling allows, and random spins."""
    rng = np.random.default_rng(seed)
    L, N = spec.n_sites, spec.n_particles
    if not 0 <= N <= 2 * L:
        raise ValueError(f"n_particles={N} does not fit on {L} sites.")
    occ = np.zeros((n_chains, L), dtype=np.int32)
    for c in range(n_chains):
        order = rng.permutation(L)
        occ[c, order[: min(N, L)]] = 1
        occ[c, order[: max(N - L, 0)]] = 2
    v = rng.normal(size=(n_chains, L, 3))
    return jnp.asarray(occ), jnp.asarray(v / np.linalg.norm(v, axis=-1, keepdims=True))


def _metropolis(evaluate, n_chains: int, n_steps: int):
    """Compile `run(occ0, spin0, key, edges, *args)`; `evaluate(occ, spin, *args)` returns `(log_w, obs)` for all chains."""

    @jax.jit
    def run(occ0: Array, spin0: Array, master_key: Array, edges: Array, *args):
        log2 = jnp.log(2.0)

        def target(occ, spin):
            log_w, obs = evaluate(occ, spin, *args)
            return log_w + log2 * jnp.sum(occ == 1, axis=-1), obs

        def step(carry, key):
            occ, spin, log_p, obs = carry
            k_prop, k_acc = jax.random.split(key)
            occ_new, spin_new = jax.vmap(_propose, in_axes=(0, 0, 0, None))(
                jax.random.split(k_prop, n_chains), occ, spin, edges
            )
            log_p_new, obs_new = target(occ_new, spin_new)
            u = jnp.log(jax.random.uniform(k_acc, (n_chains,), minval=1e-300, maxval=1.0))
            accept = u < log_p_new - log_p

            def pick(new, old):
                return jnp.where(accept.reshape((-1,) + (1,) * (new.ndim - 1)), new, old)

            carry = (pick(occ_new, occ), pick(spin_new, spin), pick(log_p_new, log_p), jax.tree.map(pick, obs_new, obs))
            return carry, (carry[3], accept)

        log_p0, obs0 = target(occ0, spin0)
        (occ, spin, _, _), (series, accept) = jax.lax.scan(
            step, (occ0, spin0, log_p0, obs0), jax.random.split(master_key, n_steps)
        )
        return occ, spin, series, accept

    return run


@lru_cache(maxsize=16)
def _build_igasampling(n_chains: int, n_steps: int, n_it: int):
    def evaluate(occ, spin, hopping, U, tau, shell_weights):
        def one(occ_c, spin_c):
            P, log_w = tdvp_imag_time_hubbard(
                product_state_1rdm(occ_c, spin_c), hopping, U, tau_final=tau, n_steps=n_it
            )
            return log_w[-1], _observables_1rdm(P[-1], hopping, U, shell_weights)

        return jax.vmap(one)(occ, spin)

    return _metropolis(evaluate, n_chains, n_steps)


def _summarize(spec: HubbardThermalSpec, series, accept, n_burnin: int, extra: dict[str, Any]) -> dict[str, Any]:
    """Pool chains: means over all kept samples, errors from the scatter of the per-chain means."""
    E, D, ss = (np.asarray(x)[n_burnin:] for x in series)
    out: dict[str, Any] = {"shells": spec.shells, "accept_rate": float(np.mean(np.asarray(accept)))}
    n_chains = E.shape[1]
    for name, x in (("energy", E), ("double_occupancy", D), ("spin_corr", ss)):
        per_chain = x.mean(axis=0)
        out[name] = per_chain.mean(axis=0)
        out[f"{name}_err"] = per_chain.std(axis=0, ddof=1) / np.sqrt(n_chains) if n_chains > 1 else 0.0 * out[name]
        out[f"{name}_samples"] = x
    return {**out, **extra}


def igasampling_hubbard(
    spec: HubbardThermalSpec,
    beta: float,
    *,
    n_chains: int = 16,
    n_burnin: int = 200,
    n_samples: int = 600,
    n_it_steps: int | None = None,
    seed: int = 0,
) -> dict[str, Any]:
    r"""Sample product states with weight $2^{n_1}\exp(-2\int_0^{\beta/2}E\,\mathrm{d}\tau)$ and average Gaussian observables.

    Here $n_1$ counts singly occupied sites. `n_burnin` and `n_samples` count Metropolis steps, each one
    proposal per chain. `n_it_steps` defaults to steps of $\Delta\tau \le 0.1/t$. Returns the energy and
    double occupancy per site and `spin_corr[k]`, the average of $\langle\mathbf{S}_i\cdot\mathbf{S}_j\rangle$
    over pairs at squared distance `shells[k]`, each with the standard error across chains and the raw
    series `*_samples` of shape `(n_samples, n_chains, ...)`.
    """
    tau = 0.5 * beta
    n_it = int(np.ceil(tau * spec.t / 0.1)) if n_it_steps is None else int(n_it_steps)
    n_steps = n_burnin + n_samples
    occ0, spin0 = _initial_configs(spec, n_chains, seed)
    run = _build_igasampling(n_chains, n_steps, max(n_it, 1))
    _, _, series, accept = run(
        occ0,
        spin0,
        jax.random.key(seed),
        jnp.asarray(spec.edges, dtype=jnp.int32),
        jnp.asarray(spec.hopping),
        jnp.asarray(spec.U, dtype=jnp.float64),
        jnp.asarray(tau, dtype=jnp.float64),
        jnp.asarray(spec.shell_weights),
    )
    return _summarize(spec, series, accept, n_burnin, {"beta": beta})


# ---------------------------------------------------------------------------
# 4. Subspace correction
# ---------------------------------------------------------------------------


def _orbitals(P: Array, n_occ: int) -> Array:
    """Orthonormal frame spanning the range of the rank-`n_occ` projector `P`, by QR of `P` applied to a fixed probe."""
    rng = np.random.default_rng(0)
    probe = rng.normal(size=(P.shape[-1], n_occ)) + 1j * rng.normal(size=(P.shape[-1], n_occ))
    return jnp.linalg.qr(P @ jnp.asarray(probe))[0]


def _exchange_configs(occ: Array, spin: Array, edges: Array) -> tuple[Array, Array]:
    """Configurations with the two sites of each bond exchanged, shapes `(n_edges, L)` and `(n_edges, L, 3)`."""

    def swap(edge):
        i, j = edge
        return (
            occ.at[i].set(occ[j]).at[j].set(occ[i]),
            spin.at[i].set(spin[j]).at[j].set(spin[i]),
        )

    return jax.vmap(swap)(edges)


def _subspace_basis(occ, spin, edges, hopping, U, tau, n_occ: int, n_it: int, n_traj: int) -> Array:
    r"""Orbitals `(K, 2L, N_e)` of $\Psi$, its trajectory, and the evolved neighbor exchanges, $K = 1 + n_{traj} + n_{edges}$."""
    P0 = product_state_1rdm(occ, spin)
    per_segment = max(-(-n_it // n_traj), 1)
    P_traj, _ = tdvp_imag_time_hubbard(P0, hopping, U, tau_final=tau, n_steps=per_segment, n_save=n_traj)
    occ_x, spin_x = _exchange_configs(occ, spin, edges)
    P_x = jax.vmap(
        lambda o, s: tdvp_imag_time_hubbard(product_state_1rdm(o, s), hopping, U, tau_final=tau, n_steps=n_it)[0][-1]
    )(occ_x, spin_x)
    return _orbitals(jnp.concatenate([P0[None], P_traj, P_x]), n_occ)


def _subspace_matrices(basis: Array, hopping: Array, U: Array, shell_weights: Array):
    """Overlap, Hamiltonian, double-occupancy and shell spin-correlation matrices on `basis` `(..., K, 2L, N_e)`."""
    L = hopping.shape[0]
    tr = slater_transition(basis[..., :, None, :, :], basis[..., None, :, :, :])
    zero = jnp.zeros_like(hopping)
    T2 = jnp.block([[hopping, zero], [zero, hopping]])
    eye = jnp.eye(L, dtype=hopping.dtype)
    pair = jnp.block([[zero, eye], [eye, zero]])  # (1/2) sum V_ab n_a n_b = sum_i n_dn,i n_up,i
    doubles = slater_2body_density(tr, pair)
    H = slater_1body(tr, T2) + U * doubles
    ss = jnp.stack([slater_spin_exchange(tr, 2.0 * w) for w in shell_weights], axis=0)
    return tr.overlap, H, doubles / L, ss


def _subspace_thermal(S, H, D, ss, beta, eta):
    r"""Weight $\langle\Psi|e^{-\beta\tilde H}|\Psi\rangle$ and observables in $e^{-\beta\tilde H/2}|\Psi\rangle$, with $\Psi$ the first basis state."""
    K = S.shape[-1]
    S = 0.5 * (S + S.conj().T)
    w, V = jnp.linalg.eigh(S)
    keep = w > eta * w[-1]
    X = V * jnp.where(keep, 1.0 / jnp.sqrt(jnp.where(keep, w, 1.0)), 0.0)
    Ht = X.conj().T @ H @ X
    Ht = 0.5 * (Ht + Ht.conj().T)
    e, W = jnp.linalg.eigh(Ht + jnp.diag(jnp.where(keep, 0.0, 1e12)))
    psi0 = X.conj().T @ S[:, 0]
    c = X @ (W @ (jnp.exp(-0.5 * beta * (e - e[0])) * (W.conj().T @ psi0)))
    norm = jnp.einsum("a,ab,b->", c.conj(), S, c).real
    log_w = jnp.log(norm) - beta * e[0]

    def expect(M):
        return jnp.einsum("a,...ab,b->...", c.conj(), M, c).real / norm

    return log_w, (expect(H), expect(D), expect(ss), jnp.sum(keep) + 0 * K)


def subspace_sample(
    spec: HubbardThermalSpec,
    occ: Array,
    spin: Array,
    beta: float,
    *,
    n_it_steps: int | None = None,
    n_traj: int = 4,
    eta: float = 1e-8,
) -> dict[str, Array]:
    r"""Subspace-corrected weight and observables of one product state (Sec. V of `arXiv:2611.19313`).

    Returns `log_weight` $= \ln\langle\Psi|e^{-\beta\tilde H}|\Psi\rangle$, the energy and double occupancy
    per site and the shell-averaged spin correlations in $e^{-\beta\tilde H/2}|\Psi\rangle$, and the number
    `dim` of linearly independent basis states kept at relative overlap threshold `eta`.
    """
    tau = 0.5 * beta
    n_it = max(int(np.ceil(tau * spec.t / 0.1)) if n_it_steps is None else int(n_it_steps), 1)
    edges = jnp.asarray(spec.edges, dtype=jnp.int32)
    basis = _subspace_basis(occ, spin, edges, jnp.asarray(spec.hopping), spec.U, tau, spec.n_particles, n_it, n_traj)
    S, H, D, ss = _subspace_matrices(
        basis, jnp.asarray(spec.hopping), jnp.asarray(spec.U), jnp.asarray(spec.shell_weights)
    )
    log_w, (E, D_val, ss_val, dim) = _subspace_thermal(S, H, D, ss, beta, eta)
    return {
        "log_weight": log_w,
        "energy": E / spec.n_sites,
        "double_occupancy": D_val,
        "spin_corr": ss_val,
        "dim": dim,
    }


@lru_cache(maxsize=16)
def _build_subspace_sampling(n_chains: int, n_steps: int, n_occ: int, n_it: int, n_traj: int):
    def evaluate(occ, spin, edges, hopping, U, beta, shell_weights, eta):
        basis = jax.vmap(
            lambda o, s: _subspace_basis(o, s, edges, hopping, U, 0.5 * beta, n_occ, n_it, n_traj)
        )(occ, spin)
        S, H, D, ss = _subspace_matrices(basis, hopping, U, shell_weights)
        ss = jnp.moveaxis(ss, 0, 1)  # (chains, shells, K, K)
        log_w, (E, D_val, ss_val, dim) = jax.vmap(_subspace_thermal, in_axes=(0, 0, 0, 0, None, None))(
            S, H, D, ss, beta, eta
        )
        return log_w, (E / hopping.shape[0], D_val, ss_val, dim)

    run = _metropolis(evaluate, n_chains, n_steps)
    return lambda occ0, spin0, key, edges, *args: run(occ0, spin0, key, edges, edges, *args)


def subspace_sampling_hubbard(
    spec: HubbardThermalSpec,
    beta: float,
    *,
    n_chains: int = 8,
    n_burnin: int = 100,
    n_samples: int = 400,
    n_it_steps: int | None = None,
    n_traj: int = 4,
    eta: float = 1e-8,
    seed: int = 0,
) -> dict[str, Any]:
    r"""Sample product states with weight $2^{n_1}\langle\Psi|e^{-\beta\tilde H}|\Psi\rangle$ in the neighbor-exchange subspace.

    Same proposals and output as `igasampling_hubbard`, with each sample a superposition of
    $1 + n_{\mathrm{traj}} + n_{\mathrm{bonds}}$ Slater determinants, plus the mean kept dimension `dim`.
    The cost per proposal is one imaginary-time evolution per bond and $O(K^2)$ transition elements.
    """
    tau = 0.5 * beta
    n_it = max(int(np.ceil(tau * spec.t / 0.1)) if n_it_steps is None else int(n_it_steps), 1)
    n_steps = n_burnin + n_samples
    occ0, spin0 = _initial_configs(spec, n_chains, seed)
    run = _build_subspace_sampling(n_chains, n_steps, spec.n_particles, n_it, n_traj)
    _, _, series, accept = run(
        occ0,
        spin0,
        jax.random.key(seed),
        jnp.asarray(spec.edges, dtype=jnp.int32),
        jnp.asarray(spec.hopping),
        jnp.asarray(spec.U, dtype=jnp.float64),
        jnp.asarray(beta, dtype=jnp.float64),
        jnp.asarray(spec.shell_weights),
        jnp.asarray(eta, dtype=jnp.float64),
    )
    dim = float(np.mean(np.asarray(series[3])[n_burnin:]))
    return _summarize(spec, series[:3], accept, n_burnin, {"beta": beta, "dim": dim})
