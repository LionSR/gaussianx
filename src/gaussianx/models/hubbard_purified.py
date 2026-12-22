r"""Purified non-Gaussian thermal states of the square-lattice Hubbard model.

Give every site two ancilla modes and start at $\beta=0$ from maximally entangled
pairs, whose trace over the ancillas is the identity. Imaginary time $\beta/2$ then
yields a purification of the Gibbs state. The variational family is

$$
|\Psi\rangle=\prod_r R_r\,
\exp\!\Big[-i\!\!\sum_{r<r'}n_r^{T}M_{rr'}n_{r'}-i\sum_r\big(\tfrac12 n_r^{T}M_rn_r+\ell_r^{T}n_r\big)\Big]|\Gamma\rangle ,
$$

where $|\Gamma\rangle$ is a pure Gaussian state, $n_r$ holds the four occupations of a site,
and $R_r$ is an on-site Bogoliubov rotation. Couplings $M_{rr'}$ act on hopping bonds. The
state has two sublattices and the point symmetry of the lattice. No Fock space or sampling
is used: every expectation is a Pfaffian on a patch whose size does not depend on $L$.

The modes of a site are physical down, physical up, ancilla down, ancilla up. A patch
lists its sites in order, then doubles into Majorana operators $A=(a_1,a_2)^T$.

The energy is exact for the state. The evolution projects imaginary time onto the
tangent space and is approximate in three ways: the family is restricted, no generator
acts on the ancillas alone, and correlations between rotations farther apart than
`reach` are dropped from the metric. Spin correlations below $T\sim U/4$ are much too small.

The evolution also depends on its start. At $\beta=0$ the metric is singular and the
symmetric state is a saddle, which the noise of `infinite_temperature` lets it leave. For
$U=6.5t$ at half filling on a 16 by 16 lattice, noise from $10^{-3}$ to $3\cdot10^{-2}$ and
regularization $10^{-5}$ or $10^{-4}$, with three keys each, give double occupancies from 0.153 to
0.250 at $T=3.25t$ and from 0.069 to 0.103 at $T=0.26t$, and an entropy per site from 0.17 to
0.76 at $T=0.26t$. Repeat a calculation with
several keys, noise sizes and regularizations before comparing it with other results.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache, partial, reduce
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ..dynamics import record_path
from ..fock import FermionFock
from ..gaussian.fermion_twist import twisted_pair_products
from ..gaussian.pfaffian import pf_small
from ..geometry.tangent import tikhonov_solve

PAIRS = np.triu_indices(4, 1)
ROTATIONS = np.triu_indices(8, 1)
MODES = np.triu_indices(16, 1)
SWAP = np.kron([[0.0, 1.0], [1.0, 0.0]], np.eye(8))
N_COUPLINGS = 36
# Coordinates after the Gaussian ones: couplings, then rotations of two sublattices.
N_LOCAL = N_COUPLINGS + 2 * len(ROTATIONS[0])


# Operators on one site


class Strings(NamedTuple):
    r"""Products of Majorana pairs on one site that change the occupations by the same vector.

    `rows` has shape `(S, 2K, 8)`, `charge` `(S, 4)`, `keep` `(M, K)` and `operators`
    `(S, M, 16, 16)`. The adjoint of string `(s, m)` is `sign` times `(adjoint[s], m)`.
    """

    charge: np.ndarray
    rows: np.ndarray
    keep: np.ndarray
    operators: np.ndarray
    adjoint: np.ndarray
    sign: float


@lru_cache(maxsize=1)
def _majoranas() -> np.ndarray:
    with jax.ensure_compile_time_eval():
        return np.asarray(sum(FermionFock(4).majorana_ops(bit_order="lsb"), []), dtype=np.complex128)


@lru_cache(maxsize=2)
def _strings(quadratic: bool = False) -> tuple[Strings, ...]:
    """All 128 even operators of a site, or only the 28 products of two Majoranas."""
    A = _majoranas()

    def ladder(mode, charge):
        row = np.zeros(8, dtype=complex)
        row[[mode, 4 + mode]] = 0.5, -0.5j * charge
        return row

    def parity(mode):
        rows = np.zeros((2, 8), dtype=complex)
        rows[0, mode], rows[1, 4 + mode] = -1j, 1.0
        return list(rows)

    def bits(n):
        return np.array([[k >> i & 1 for i in range(n)] for k in range(2**n)])

    def group(items, keep):
        charge = np.array([c for c, _ in items])
        rows = np.array([r for _, r in items])
        ops = []
        for r in rows:
            pairs = [np.tensordot(r[k], A, 1) @ np.tensordot(r[k + 1], A, 1) for k in range(0, len(r), 2)]
            ops.append([reduce(np.matmul, [p for p, w in zip(pairs, m) if w], np.eye(16))
                        for m in keep])
        ops = np.array(ops)
        adjoint = np.array([int(np.flatnonzero((charge == -c).all(1))[0]) for c in charge])
        overlap = np.einsum("ij,ij->", ops[0, 0], ops[adjoint[0], 0].T)
        return Strings(charge, rows, np.asarray(keep), ops, adjoint, float(np.sign(overlap.real)))

    neutral = [(np.zeros(4), sum((parity(m) for m in range(4)), []))]
    pairs = []
    for p, q in zip(*PAIRS):
        rest = [m for m in range(4) if m not in (p, q)]
        for sp in (-1, 1):
            for sq in (-1, 1):
                charge = np.zeros(4)
                charge[[p, q]] = sp, sq
                rows = [ladder(p, sp), ladder(q, sq)]
                pairs.append((charge, rows if quadratic else rows + parity(rest[0]) + parity(rest[1])))
    if quadratic:
        return group(neutral, np.eye(4, dtype=int)), group(pairs, [[1]])
    fours = [(c := 2.0 * b - 1, [ladder(m, c[m]) for m in range(4)]) for b in bits(4)]
    return (
        group(neutral, bits(4)),
        group(pairs, np.insert(bits(2), 0, 1, axis=1)),
        group(fours, [[1, 1]]),
    )


@lru_cache(maxsize=2)
def _dual(quadratic: bool = False) -> np.ndarray:
    basis = np.concatenate([g.operators.reshape(-1, 16, 16) for g in _strings(quadratic)])
    return basis.conj() / np.einsum("bij,bij->b", basis.conj(), basis).real[:, None, None]


def _coefficients(operator: Array, quadratic: bool = False) -> Array:
    """Expand an even operator, shape `(..., 16, 16)`, in the strings."""
    return jnp.einsum("bij,...ij->...b", _dual(quadratic), operator)


@lru_cache(maxsize=1)
def _generators():
    r"""The rotations $B_k=\frac i2a_pa_q$, $p<q$, and their expansions."""
    A = _majoranas()
    B = np.stack([0.5j * A[p] @ A[q] for p, q in zip(*ROTATIONS)])
    product = np.einsum("rij,sjk->rsik", B, B)
    linear = np.einsum("bij,...ij->...b", _dual(True), B)
    square = np.einsum("bij,...ij->...b", _dual(False), 0.5 * (product + product.swapaxes(0, 1)))
    return B, linear, square


def site_operators() -> dict[str, np.ndarray]:
    """Density, doublon, hole, and the three components of $2S$ on the physical modes."""
    A = _majoranas()
    down, up = 0.5 * (A[:2] + 1j * A[4:6])
    n_down, n_up = down.conj().T @ down, up.conj().T @ up
    flip = up.conj().T @ down
    doublon = n_down @ n_up
    return {
        "density": n_down + n_up,
        "doublon": doublon,
        "hole": np.eye(16) - n_down - n_up + doublon,
        "spin_x": flip + flip.conj().T,
        "spin_y": -1j * (flip - flip.conj().T),
        "spin_z": n_up - n_down,
    }


# Lattice and state


@dataclass(frozen=True, eq=False)
class Checkerboard:
    """Two-sublattice orbits of momenta and displacements on a periodic square lattice.

    `orbit` maps a momentum to its symmetry class, `partner` marks the momenta shifted by
    $(\\pi,\\pi)$, and `closed` marks the classes that contain their own shifted copies.
    `weight` counts pairs of momenta. `shells` lists `(displacement, multiplicity)`.
    """

    shape: tuple[int, int]
    neighbors: tuple[tuple[int, int], ...]
    orbit: np.ndarray
    partner: np.ndarray
    closed: np.ndarray
    weight: np.ndarray
    shells: tuple[tuple[tuple[int, int], int], ...]

    @property
    def n_sites(self) -> int:
        return self.shape[0] * self.shape[1]

    def patch(self, *centers) -> tuple[tuple[int, int], ...]:
        """The centers and all sites joined to them by hopping, without repetition."""
        star = ((0, 0), *self.neighbors)
        sites = [self.wrap(x + dx, y + dy) for x, y in centers for dx, dy in star]
        return tuple(dict.fromkeys(sites))

    def wrap(self, x, y):
        return x % self.shape[0], y % self.shape[1]


@lru_cache
def checkerboard(L: int) -> Checkerboard:
    """An even periodic `L` by `L` lattice. `L=1` gives the two-site dimer.

    A 2 by 2 lattice has four bonds: hopping across the boundary is not counted twice.
    """
    if L != 1 and (L < 2 or L % 2):
        raise ValueError("Use an even linear size, or L=1 for the dimer.")
    shape = (1, 2) if L == 1 else (L, L)
    if L > 2:
        neighbors = ((1, 0), (-1, 0), (0, 1), (0, -1))
    else:
        neighbors = ((0, 1),) if L == 1 else ((1, 0), (0, 1))

    def images(x, y):
        signs = [(a * x, b * y) for a in (1, -1) for b in (1, -1)]
        points = signs if L == 1 else signs + [(b, a) for a, b in signs]
        return {(a % shape[0], b % shape[1]) for a, b in points}

    def shifted(k):
        return (k[0] + shape[0] // 2) % shape[0], (k[1] + shape[1] // 2) % shape[1]

    orbit = np.full(shape, -1)
    partner = np.zeros(shape, dtype=bool)
    closed, weight = [], []
    for k in np.ndindex(shape):
        if orbit[k] >= 0:
            continue
        members = images(*k)
        both = members | {shifted(q) for q in members}
        closed.append(len(both) == len(members))
        weight.append(len(both) // 2)
        for q in sorted(members):
            if orbit[q] < 0:
                orbit[q] = orbit[shifted(q)] = len(weight) - 1
                partner[shifted(q)] = True

    def distance(d):
        x, y = (min(a, n - a) for a, n in zip(d, shape))
        return x * x + y * y, x, y

    classes = {frozenset(images(*d)) for d in np.ndindex(shape)}
    shells = sorted(((min(c, key=distance), len(c)) for c in classes), key=lambda s: distance(s[0]))
    return Checkerboard(shape, neighbors, orbit, partner, np.array(closed), np.array(weight), tuple(shells))


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class PurifiedHubbard:
    r"""Two-sublattice purification. The axis of length two is the sublattice.

    `covariance`, shape `(C, 16, 16)`, holds one real pure Majorana covariance per momentum class
    in the basis $(A_k,A_{k+Q})$. `onsite`, `(2, 6)`, holds the couplings of $M_r$, `linear`,
    `(2, 4)`, the fields $\ell_r$, and `bond`, `(4, 4)`, the coupling from the first to the second
    sublattice. `rotation`, `(2, 8, 8)`, is the action $R^\dagger AR=uA$, and `lift`,
    `(2, 16, 16)`, the same rotation on the Fock states of a site.
    """

    covariance: Array
    onsite: Array
    linear: Array
    bond: Array
    rotation: Array
    lift: Array
    L: int = field(metadata={"static": True})

    @property
    def lattice(self) -> Checkerboard:
        return checkerboard(self.L)

    @classmethod
    def infinite_temperature(cls, L: int, key: Array, noise: float = 1e-2) -> PurifiedHubbard:
        r"""Entangled pairs with random tangent displacements of size `noise`.

        Every occupation correlation is uniform at $\beta=0$, where the metric is singular.
        The noise selects a direction and slightly breaks spin and sublattice symmetry.
        """
        A = _majoranas()
        create = 0.5 * (A[:4] - 1j * A[4:])
        psi = (np.eye(16) + create[0] @ create[2]) @ (np.eye(16) + create[1] @ create[3])
        psi = psi[:, 0] / 2
        moments = np.einsum("i,pij,qjk,k->pq", psi.conj(), A, A, psi)
        site = np.real(1j * (moments - np.eye(8)))
        n = len(checkerboard(L).weight)
        state = cls(
            jnp.tile(jnp.asarray(np.kron(np.eye(2), site)), (n, 1, 1)),
            jnp.zeros((2, 6)), jnp.zeros((2, 4)), jnp.zeros((4, 4)),
            jnp.tile(jnp.eye(8), (2, 1, 1)), jnp.tile(jnp.eye(16, dtype=complex), (2, 1, 1)), L,
        )
        return state.move(noise * jax.random.normal(key, (n * len(MODES[0]) + N_LOCAL,)))

    def move(self, v: Array) -> PurifiedHubbard:
        """Move along tangent coordinates and restore purity and orthogonality."""
        gaussian, coupling, rotation = _split(self, v)
        X = _symmetric(_skew(gaussian, MODES, 16), self.lattice)
        g = jax.scipy.linalg.expm(X)
        G = g @ self.covariance @ g.mT
        G = _symmetric(0.5 * (G - G.mT), self.lattice)
        u = jax.scipy.linalg.expm(_skew(rotation, ROTATIONS, 8)) @ self.rotation
        K = jnp.einsum("sk,kij->sij", rotation, _generators()[0])
        return PurifiedHubbard(
            1.5 * G + 0.5 * G @ G @ G,
            *_shift_couplings(self, coupling),
            1.5 * u - 0.5 * u @ u.mT @ u,
            jax.scipy.linalg.expm(-1j * K) @ self.lift,
            self.L,
        )

    def tangent(self, v: Array) -> PurifiedHubbard:
        """First-order version of `move`, for derivatives at `v = 0`."""
        gaussian, coupling, rotation = _split(self, v)
        X = _symmetric(_skew(gaussian, MODES, 16), self.lattice)
        K = jnp.einsum("sk,kij->sij", rotation, _generators()[0])
        return PurifiedHubbard(
            self.covariance + X @ self.covariance - self.covariance @ X,
            *_shift_couplings(self, coupling),
            self.rotation + _skew(rotation, ROTATIONS, 8) @ self.rotation,
            self.lift - 1j * K @ self.lift,
            self.L,
        )


def _split(state, v):
    n = state.covariance.shape[0] * len(MODES[0])
    return v[:n].reshape(-1, len(MODES[0])), v[n : n + N_COUPLINGS], v[n + N_COUPLINGS :].reshape(2, -1)


def _shift_couplings(state, v):
    return (
        state.onsite + v[:12].reshape(2, 6),
        state.linear + v[12:20].reshape(2, 4),
        state.bond + v[20:].reshape(4, 4),
    )


def _skew(v, indices, n):
    X = jnp.zeros((*v.shape[:-1], n, n), dtype=v.dtype).at[..., *indices].set(v)
    return X - X.mT


def _symmetric(X, lattice):
    """A class that contains its shifted copy commutes with the exchange of $k$ and $k+Q$."""
    return _exchange_symmetric(X, lattice.closed[:, None, None])


def _exchange_symmetric(X, closed):
    return jnp.where(closed, 0.5 * (X + SWAP @ X @ SWAP), X)


# Expectation values


def _correlations(covariance, lattice):
    r"""Uniform and staggered parts, with $\Gamma(r,r')=\Gamma_0(r'-r)+(-1)^r\Gamma_Q(r'-r)$."""
    G = covariance[lattice.orbit]
    swap = lattice.partner[..., None, None]
    uniform = jnp.where(swap, G[..., 8:, 8:], G[..., :8, :8])
    staggered = jnp.where(swap, G[..., :8, 8:], G[..., 8:, :8])
    return jnp.stack([jnp.fft.ifft2(g, axes=(0, 1)).real for g in (uniform, staggered)])


def _contraction(correlations, sites, sublattice, lattice):
    r"""$\langle A_iA_j\rangle=\delta_{ij}-i\Gamma_{ij}$, shape `(..., S, 8, S, 8)`.

    `sites` has shape `(..., S, 2)` and may repeat. `sublattice` is that of the origin.
    """
    sites = jnp.asarray(sites)
    d = (sites[..., None, :, :] - sites[..., :, None, :]) % jnp.asarray(lattice.shape)
    parity = 1.0 - 2.0 * ((sites.sum(-1) + sublattice) % 2)
    G = correlations[0][d[..., 0], d[..., 1]] + parity[..., None, None, None] * correlations[1][d[..., 0], d[..., 1]]
    same = (d == 0).all(-1)[..., None, None] * jnp.eye(8)
    return jnp.swapaxes(same - 1j * G, -3, -2)


def _embed(rows, site, n_sites):
    """Place site rows, shape `(..., 8)`, on one site of a patch, shape `(..., S, 8)`."""
    out = np.zeros((*rows.shape[:-1], n_sites, 8), dtype=complex)
    out[..., site, :] = rows
    return out


def _form_contractions(contraction, forms):
    """Contractions of linear forms with each site operator and with each other."""
    P = jnp.einsum("ipjq,tajq->tipa", contraction, forms)
    return P, jnp.einsum("taip,tipb->tab", forms, P)


class _Patch(NamedTuple):
    """Contractions and couplings of a few sites, ordered by site."""

    contraction: Array
    coupling: Array
    linear: Array

    @classmethod
    def create(cls, state, correlations, sites, sublattice):
        lattice, S = state.lattice, len(sites)
        bonds = {lattice.wrap(*d) for d in lattice.neighbors}
        parity = [(x + y + sublattice) % 2 for x, y in sites]
        M = jnp.zeros((S, 4, S, 4))
        for i, (x, y) in enumerate(sites):
            block = jnp.zeros((4, 4)).at[PAIRS].set(state.onsite[parity[i]])
            M = M.at[i, :, i, :].set(block + block.T)
            for j, (a, b) in enumerate(sites):
                if lattice.wrap(a - x, b - y) in bonds or lattice.wrap(x - a, y - b) in bonds:
                    M = M.at[i, :, j, :].set(state.bond.T if parity[i] else state.bond)
        contraction = _contraction(correlations, np.array(sites), sublattice, lattice)
        return cls(contraction, M.reshape(4 * S, 4 * S), state.linear[jnp.array(parity)].reshape(-1))

    def twist(self, charge):
        r"""Pull ladder operators through the couplings: angles $\alpha=Mq$ and a phase."""
        q = jnp.asarray(charge).reshape(len(charge), -1)
        alpha = q @ self.coupling
        return alpha, jnp.exp(1j * (q @ self.linear - 0.5 * jnp.sum(q * alpha, axis=-1)))

    def products(self, charge, P, W, **options):
        """Evaluate operators given their contractions with this patch and with each other."""
        S = self.contraction.shape[0]
        alpha, phase = self.twist(charge)
        # Doubling places the first Majorana of every mode before the second.
        G = -self.contraction.imag.reshape(S, 2, 4, S, 2, 4).transpose(1, 0, 2, 4, 3, 5).reshape(8 * S, 8 * S)
        P = jnp.moveaxis(P.reshape(*P.shape[:-3], S, 2, 4, P.shape[-1]), -3, -4)
        P = P.reshape(*P.shape[:-4], 8 * S, P.shape[-1])
        return phase[:, None, None] * twisted_pair_products(G, alpha, P, W, **options)

    def strings(self, charge, rows, keep):
        """Operators supported on the patch, `rows` of shape `(T, 2K, S, 8)`."""
        P, W = _form_contractions(self.contraction, rows)
        return self.products(charge, P[:, None], W[:, None], keep=keep)[:, 0]


def _with_adjoints(evaluate, charge, adjoint, sign):
    r"""Evaluate one string of each adjoint pair and use $\langle F^\dagger\rangle=\langle F\rangle^*$."""
    lead = np.array([next((x for x in q if x), 0.0) for q in charge])
    chosen = np.flatnonzero(lead >= 0)
    values = evaluate(chosen)
    out = jnp.zeros((len(charge), *values.shape[1:]), dtype=values.dtype)
    return out.at[adjoint[chosen]].set(sign * values.conj()).at[chosen].set(values)


def _site_table(state, correlations, sublattice, quadratic=False):
    """Expectations of all strings on one site after removing its rotation."""
    sites = state.lattice.patch((0, 0))
    patch = _Patch.create(state, correlations, sites, sublattice)
    out = []
    for g in _strings(quadratic):
        rows = _embed(g.rows, 0, len(sites))
        charge = np.zeros((len(g.charge), len(sites), 4))
        charge[:, 0] = g.charge
        out.append(_with_adjoints(
            lambda k: patch.strings(charge[k], rows[k], g.keep), g.charge, g.adjoint, g.sign
        ).reshape(-1))
    return jnp.concatenate(out)


def _pair_table(state, correlations, displacement, sublattice, quadratic=False):
    """Expectations of all products of strings at the origin and at `displacement`."""
    lattice = state.lattice
    displacement = lattice.wrap(*displacement)
    sites = lattice.patch((0, 0), displacement)
    j = sites.index(displacement)
    patch = _Patch.create(state, correlations, sites, sublattice)
    table = []
    for a in _strings(quadratic):
        line = []
        for b in _strings(quadratic):
            n, m = len(a.charge), len(b.charge)
            s, t = np.divmod(np.arange(n * m), m)
            charge = np.zeros((n * m, len(sites), 4))
            charge[:, 0], charge[:, j] = a.charge[s], b.charge[t]
            rows = np.concatenate([_embed(a.rows, 0, len(sites))[s], _embed(b.rows, j, len(sites))[t]], axis=1)
            keep = np.concatenate([np.repeat(a.keep, len(b.keep), 0), np.tile(b.keep, (len(a.keep), 1))], axis=1)
            values = _with_adjoints(
                lambda k: patch.strings(charge[k], rows[k], keep),
                np.concatenate([a.charge[s], b.charge[t]], axis=1), a.adjoint[s] * m + b.adjoint[t], a.sign * b.sign,
            ).reshape(n, m, len(a.keep), len(b.keep))
            line.append(values.transpose(0, 2, 1, 3).reshape(n * len(a.keep), m * len(b.keep)))
        table.append(jnp.concatenate(line, axis=1))
    return jnp.concatenate(table)


def _pulled_back(state, operator, quadratic=False):
    """Coefficients of an on-site operator after its rotation, for both sublattices."""
    return _coefficients(state.lift.conj().mT @ operator @ state.lift, quadratic)


@jax.jit
def energy(state: PurifiedHubbard, U: Array, mu: Array, t: Array = 1.0) -> Array:
    r"""Energy per site of $-t\sum(c^\dagger c+\mathrm{h.c.})+U\sum n_\uparrow n_\downarrow-\mu\sum n$."""
    lattice, ops = state.lattice, site_operators()
    correlations = _correlations(state.covariance, lattice)
    coefficients = _pulled_back(state, U * ops["doublon"] - mu * ops["density"])
    onsite = sum(jnp.sum(coefficients[s] * _site_table(state, correlations, s)).real for s in (0, 1)) / 2

    bond = lattice.wrap(*lattice.neighbors[0])
    sites = lattice.patch((0, 0), bond)
    j = sites.index(bond)
    ladder = 0.5 * np.block([[np.eye(4), 1j * np.eye(4)], [np.eye(4), -1j * np.eye(4)]])
    a, b = np.divmod(np.arange(64), 8)
    charge = np.zeros((64, len(sites), 4))
    charge[np.arange(64), 0, a % 4] = 2 * (a // 4) - 1
    charge[np.arange(64), j, b % 4] = 2 * (b // 4) - 1
    rows = np.stack([_embed(ladder, 0, len(sites))[a], _embed(ladder, j, len(sites))[b]], axis=1)
    patch = _Patch.create(state, correlations, sites, 0)
    values = _with_adjoints(
        lambda k: patch.strings(charge[k], rows[k], np.ones((1, 1))),
        charge.reshape(64, -1), (a ^ 4) * 8 + (b ^ 4), -1.0,
    ).reshape(8, 8)
    N = ladder @ state.rotation @ np.linalg.inv(ladder)
    hopping = 2 * jnp.einsum("sa,sb,ab->", N[0, 4:6], N[1, :2], values).real
    return onsite - 0.5 * len(lattice.neighbors) * t * hopping


@partial(jax.jit, static_argnames="displacements")
def correlations(state: PurifiedHubbard, displacements: tuple[tuple[int, int], ...] = ((1, 0),)):
    r"""Densities per site and connected correlations at each displacement.

    Returns `density`, `doublon` and `hole`, and arrays over the displacements: `spin` is
    $\frac43\langle\mathbf S_0\cdot\mathbf S_d\rangle$, while `doublon_hole`, `doublon_doublon`,
    `hole_hole` and `density_density` are connected. `pair_ratio` is
    $\langle d_0h_d\rangle/\langle d\rangle\langle h\rangle$. All average over the two sublattices.
    """
    lattice, ops = state.lattice, site_operators()
    G = _correlations(state.covariance, lattice)
    names = ("density", "doublon", "hole")
    charge = jnp.stack([_pulled_back(state, ops[k]) for k in names])
    spin = jnp.stack([_pulled_back(state, ops["spin_" + k], True) for k in "xyz"])
    mean = jnp.stack([(charge[:, s] @ _site_table(state, G, s)).real for s in (0, 1)], axis=1)

    def at(d):
        raw, product, spins = 0.0, 0.0, 0.0
        for s in (0, 1):
            r = (s + sum(d)) % 2
            raw += (charge[:, s] @ _pair_table(state, G, d, s) @ charge[:, r].T).real / 2
            product += jnp.outer(mean[:, s], mean[:, r]) / 2
            spins += jnp.sum((spin[:, s] @ _pair_table(state, G, d, s, True)) * spin[:, r]).real / 6
        return raw, product, spins

    raw, product, spins = (jnp.stack(x) for x in zip(*map(at, displacements)))
    connected = raw - product
    return {
        **dict(zip(names, mean.mean(axis=1))),
        "spin": spins,
        "doublon_hole": connected[:, 1, 2],
        "doublon_doublon": connected[:, 1, 1],
        "hole_hole": connected[:, 2, 2],
        "density_density": connected[:, 0, 0],
        "pair_ratio": raw[:, 1, 2] / product[:, 1, 2],
    }


# Metric and imaginary time


@lru_cache(maxsize=1)
def _number_terms():
    r"""The 36 coupling generators as `(generator, sublattice, sites, modes)`.

    A linear term repeats its mode, since $n^2=n$. `sites` is zero for the first site and
    one for its neighbor.
    """
    terms = [(6 * s + k, s, (0, 0), m) for s in (0, 1) for k, m in enumerate(zip(*PAIRS))]
    terms += [(12 + 4 * s + m, s, (0, 0), (m, m)) for s in (0, 1) for m in range(4)]
    terms += [(20 + 4 * a + b, 0, (0, 1), (a, b)) for a in range(4) for b in range(4)]
    return tuple(np.array(x) for x in zip(*terms))


def _number_rows(sites, modes):
    r"""Indices and scales of the forms $(ia_1,a_2)$, whose product with one added is $2n$."""
    first = 8 * sites + modes
    index = np.stack([first, first + 4], axis=-1).reshape(len(sites), -1)
    return index, np.tile([1j, 1.0], index.shape[-1] // 2)


def _number_means(contraction, sites, modes):
    """Expectations of products of two occupations in the Gaussian state."""
    index, scale = _number_rows(sites, modes)
    n = index.shape[-1]
    C = contraction.reshape(*contraction.shape[:-4], 8 * contraction.shape[-2], -1)
    S = C[..., index[:, :, None], index[:, None, :]] * np.outer(scale, scale)
    unit = np.kron(np.eye(n // 2), [[0.0, 1.0], [0.0, 0.0]])
    return pf_small(S + unit).real / 2 ** (n // 2)


def _coupling_means(covariance, lattice):
    """Expectations of the coupling generators per site."""
    G = _correlations(covariance, lattice)
    k, s, sites, modes = _number_terms()
    pair = np.array([(0, 0), lattice.neighbors[0]])
    values = jnp.stack([_number_means(_contraction(G, pair, a, lattice), sites, modes) for a in (0, 1)])
    return 0.5 * jnp.where(k < 20, 1.0, len(lattice.neighbors)) * values[s, np.arange(len(s))]


def _adjoint_action(u):
    """Rotation of the 28 generators induced by a rotation of the eight Majoranas."""
    p, q = ROTATIONS
    return (u[..., p[:, None], p] * u[..., q[:, None], q]) - (u[..., p[:, None], q] * u[..., q[:, None], p])


def _rotation_means(covariance, state):
    """Expectations of the generators of the site rotations, shape `(2, 28)`."""
    G = _correlations(covariance, state.lattice)
    bare = jnp.stack([_generators()[1] @ _site_table(state, G, s, True) for s in (0, 1)]).real
    return jnp.einsum("sij,sj->si", _adjoint_action(state.rotation), bare)


def _coupling_metric(G, lattice):
    """Covariances of the occupation polynomials, summed over all pairs of sites."""
    z = len(lattice.neighbors)
    k, s, sites, modes = _number_terms()
    # The first bond is fixed by symmetry. The second runs over all of its directions.
    copy, hop = zip(*[(i, d) for i in range(len(k)) for d in (range(z) if k[i] >= 20 else (0,))])
    copy, hop = np.array(copy), np.array(hop)
    multiplicity = np.where(k < 20, 1.0, z)
    directions = np.array(lattice.neighbors)
    points = np.concatenate([[(0, 0)], directions[:1]])
    first = np.arange(len(k)).repeat(len(copy))
    second = np.tile(np.arange(len(copy)), len(k))
    # Sites of the extended list: origin, its neighbor, the remote site, its neighbors.
    remote = np.where(sites[copy] == 0, 0, 1 + hop[:, None])[second] + 2
    all_sites = np.concatenate([sites[first], remote], axis=1)
    all_modes = np.concatenate([modes[first], modes[copy][second]], axis=1)
    even = s[first] == s[copy][second]
    offsets = np.array(list(np.ndindex(lattice.shape)))
    parity = offsets.sum(1) % 2

    total = jnp.zeros((N_COUPLINGS, N_COUPLINGS))
    for origin in (0, 1):
        for odd in (0, 1):
            chosen = np.flatnonzero((s[first] == origin) & (even != bool(odd)))
            if not len(chosen):
                continue

            def add(acc, r):
                where = jnp.concatenate([jnp.asarray(points), r[None], r + directions])
                C = _contraction(G, where, origin, lattice)
                joint = _number_means(C, all_sites[chosen], all_modes[chosen])
                left = _number_means(C, sites[first][chosen], modes[first][chosen])
                right = _number_means(C, remote[chosen], modes[copy][second][chosen])
                return acc + joint - left * right, None

            values, _ = jax.lax.scan(add, jnp.zeros(len(chosen)), jnp.asarray(offsets[parity == odd]))
            total = total.at[k[first][chosen], k[copy][second][chosen]].add(multiplicity[first[chosen]] * values)
    total *= 0.5 * lattice.n_sites
    return 0.5 * (total + total.T)


def _mixed_metric(state, G, couplings):
    """Covariances between coupling generators and site rotations."""
    lattice = state.lattice
    neutral, pairs = _strings(True)
    linear = _generators()[1]
    k, s, sites, modes = _number_terms()
    index, _ = _number_rows(sites, modes)
    multiplicity = np.where(k < 20, 1.0, len(lattice.neighbors))
    pick = np.flatnonzero([next(x for x in q if x) > 0 for q in pairs.charge])
    patch_sites = lattice.patch((0, 0))
    S = len(patch_sites)
    charge = np.zeros((len(pick), S, 4))
    charge[:, 0] = pairs.charge[pick]
    rows = _embed(pairs.rows[pick], 0, S + 2)
    offsets = np.array(list(np.ndindex(lattice.shape)))
    out = []
    for origin in (0, 1):
        patch = _Patch.create(state, G, patch_sites, origin)
        # The strings of two ladder operators follow the parity strings.
        means = _site_table(state, G, origin, True)[len(neutral.keep) :]
        block = jnp.zeros((N_COUPLINGS, len(pairs.charge)), dtype=complex)
        for target in (0, 1):
            chosen = np.flatnonzero(s == target)
            remote = offsets[(offsets.sum(1) + origin) % 2 == target]

            # Indices 0, 1 are the pair of ladder operators, then two sites of eight rows.
            number = 2 + index[chosen]
            ladder = np.tile([0, 1], (len(chosen), 1))
            select = np.concatenate([np.hstack([ladder, number]), np.hstack([number, ladder])])
            unit = np.repeat([[0.0, 1.0, 1.0], [1.0, 1.0, 0.0]], len(chosen), axis=0)

            forms = np.zeros((len(pick), 18, S + 2, 8), dtype=complex)
            forms[:, :2] = rows
            forms[:, 2:, S:] = np.diag(np.tile([1j] * 4 + [1.0] * 4, 2)).reshape(16, 2, 8)

            def at(r):
                where = jnp.concatenate([jnp.asarray(patch_sites), r[None], (r + jnp.asarray(lattice.neighbors[0]))[None]])
                C = _contraction(G, where, origin, lattice)
                P, W = _form_contractions(C, forms)
                return P[:, :S], W

            P, W = jax.vmap(at, out_axes=1)(jnp.asarray(remote))
            values = patch.products(charge, P, W, select=select, shift=unit) / 4
            before, after = jnp.split(values, 2, axis=-1)
            pair = np.array([(0, 0), lattice.neighbors[0]])
            number_mean = _number_means(_contraction(G, pair, target, lattice), sites[chosen], modes[chosen])
            for part, position in ((before, pick), (pairs.sign * after.conj(), pairs.adjoint[pick])):
                covariance = part.sum(axis=1) - len(remote) * means[position][:, None] * number_mean
                block = block.at[k[chosen][:, None], position].set(multiplicity[chosen][:, None] * covariance.T)
        # A parity string is 1 - 2n, so its covariances follow from those of the linear terms.
        diagonal = -2 * couplings[:, 12 + 4 * origin : 16 + 4 * origin]
        bare = (jnp.concatenate([diagonal, 0.5 * lattice.n_sites * block], axis=1) @ linear.T).real
        out.append(bare @ _adjoint_action(state.rotation[origin]).T)
    return jnp.concatenate(out, axis=1)


def _rotation_metric(state, G, reach):
    """Covariances of site rotations at distance at most `reach` in the Manhattan metric."""
    lattice = state.lattice
    _, linear, square = _generators()
    O = _adjoint_action(state.rotation)
    mean = _rotation_means(state.covariance, state)
    blocks = [[jnp.zeros((28, 28)) for _ in range(2)] for _ in range(2)]
    for d, multiplicity in lattice.shells:
        if sum(min(a, n - a) for a, n in zip(d, lattice.shape)) > reach:
            continue
        for s in (0, 1):
            r = (s + sum(d)) % 2
            if d == (0, 0):
                bare = square @ _site_table(state, G, s)
            else:
                bare = linear @ _pair_table(state, G, d, s, True) @ linear.T
            value = O[s] @ bare.real @ O[r].T - jnp.outer(mean[s], mean[r])
            blocks[s][r] = blocks[s][r] + 0.5 * lattice.n_sites * multiplicity * value
    metric = jnp.block(blocks)
    return 0.5 * (metric + metric.T)


@partial(jax.jit, static_argnames=("reach", "gaussian"))
def metric_and_force(state: PurifiedHubbard, U: Array, mu: Array, t: Array = 1.0, *, reach: int = 1, gaussian: bool = False):
    r"""Energy per site, Fubini–Study metric and force in the coordinates of `PurifiedHubbard.move`.

    The force is $-\frac14\partial E$ for the whole lattice, so that solving with the metric
    gives the velocity in $\beta$ of the projected flow $\dot\Psi=-\frac12(H-E)\Psi$. With
    `gaussian=True` only the coordinates of the Gaussian state are returned.
    """
    lattice, n_sites = state.lattice, state.lattice.n_sites
    n = state.covariance.shape[0]
    n_gaussian = n * len(MODES[0])
    size = n_gaussian + (0 if gaussian else N_LOCAL)
    pad = n_gaussian + N_LOCAL - size
    value, gradient = jax.value_and_grad(lambda v: energy(state.tangent(jnp.pad(v, (0, pad))), U, mu, t))(jnp.zeros(size))
    G, (p, q) = state.covariance, MODES

    # Imaginary time moves a covariance along X + GXG, which gives covariances with a
    # Gaussian generator as derivatives of expectation values.
    X = _skew(jnp.eye(len(p)), MODES, 16)

    def gaussian_block(g, closed, weight):
        X_ = _exchange_symmetric(X, closed)
        velocity = X_ + g @ X_ @ g
        projected = _exchange_symmetric(velocity, closed)
        return 0.25 * weight * projected[:, p, q]

    block = jax.scipy.linalg.block_diag(*jax.vmap(gaussian_block)(G, lattice.closed, lattice.weight))

    if gaussian:
        return value, 0.5 * (block + block.T), -0.25 * n_sites * gradient

    def with_gaussian(means):
        D = jax.jacrev(means)(G)
        D = 0.5 * (D - D.mT)
        return n_sites * _symmetric(D + G @ D @ G, lattice)[..., p, q].reshape(D.shape[0], -1).T

    correlations = _correlations(G, lattice)
    couplings = _coupling_metric(correlations, lattice)
    mixed = _mixed_metric(state, correlations, couplings)
    gc = with_gaussian(lambda g: _coupling_means(g, lattice))
    gr = with_gaussian(lambda g: 0.5 * _rotation_means(g, state).reshape(-1))
    metric = jnp.block([
        [block, gc, gr], [gc.T, couplings, mixed],
        [gr.T, mixed.T, _rotation_metric(state, correlations, reach)],
    ])
    return value, 0.5 * (metric + metric.T), -0.25 * n_sites * gradient


@partial(jax.jit, static_argnames=("reach", "gaussian"))
def velocity(state, U, mu, t=1.0, *, reach=1, regularization=1e-5, gaussian=False):
    """Projected imaginary-time velocity and the relative residual of the linear system.

    The metric per site is inverted by `geometry.tangent.tikhonov_solve`. With `gaussian=True`
    only the Gaussian state evolves.
    """
    _, metric, force = metric_and_force(state, U, mu, t, reach=reach, gaussian=gaussian)
    metric, force = metric / state.lattice.n_sites, force / state.lattice.n_sites
    v = tikhonov_solve(metric, force, regularization)
    residual = jnp.linalg.norm(metric @ v - force) / jnp.maximum(jnp.linalg.norm(force), 1e-12)
    return jnp.pad(v, (0, N_LOCAL if gaussian else 0)), residual


class Cooling(NamedTuple):
    """Samples along $\\beta$. `entropy` is per site, `residual` that of the last linear solve.

    `steps` counts all steps from $\\beta=0$.
    """

    beta: Array
    energy: Array
    grand_potential: Array
    entropy: Array
    residual: Array
    steps: Array
    observables: dict[str, Array]


@partial(jax.jit, static_argnames=("reach", "gaussian", "displacements"))
def cool(
    state: PurifiedHubbard, betas: Array, U: Array, mu: Array, t: Array = 1.0, *,
    max_dbeta: float = 0.04, max_move: float = 0.25, reach: int = 1, regularization: float = 1e-5,
    gaussian: bool = False, displacements: tuple[tuple[int, int], ...] = ((1, 0),),
) -> tuple[PurifiedHubbard, Cooling]:
    r"""Evolve from $\beta=0$ by the midpoint rule and record at the increasing, positive `betas`.

    A step is at most `max_dbeta` and moves the tangent coordinates by at most `max_move` in
    norm. The second bound sets the first steps, because the metric is nearly singular at
    $\beta=0$ and the velocity is large.

    The grand potential integrates $\partial_\beta(\beta\Omega)=E$ from $-\ln4$ per site. The entropy
    $\beta(E-\Omega)$ is therefore an estimate that need not be positive for a poor state.
    """
    betas = jnp.asarray(betas, dtype=state.linear.dtype)
    solve = partial(velocity, reach=reach, regularization=regularization, gaussian=gaussian)

    def step(carry, target):
        y, beta, e, action, _, count = carry
        k, _ = solve(y, U, mu, t)
        h = jnp.minimum(max_dbeta, max_move / jnp.maximum(jnp.linalg.norm(k), 1e-30))
        last = beta + h >= target - 1e-12
        h = jnp.where(last, target - beta, h)
        k, residual = solve(y.move(0.5 * h * k), U, mu, t)
        y = y.move(h * k)
        after = energy(y, U, mu, t)
        return y, jnp.where(last, target, beta + h), after, action + 0.5 * h * (e + after), residual, count + 1

    def advance(carry, target):
        # A nonfinite velocity gives a nonfinite beta, which also ends the loop.
        return jax.lax.while_loop(lambda c: c[1] < target, lambda c: step(c, target), carry)

    def observe(carry):
        y, *scalars = carry
        return *scalars, correlations(y, displacements)

    zero = jnp.zeros_like(betas[0])
    start = (state, zero, energy(state, U, mu, t), zero - np.log(4.0), zero, 0)
    (last, *_), samples = record_path(advance, start, betas, observe)
    beta, e, action, residual, count, observables = jax.tree.map(lambda x: x[1:], samples)
    return last, Cooling(beta, e, action / beta, beta * e - action, residual, count, observables)


__all__ = [
    "Checkerboard",
    "Cooling",
    "PurifiedHubbard",
    "Strings",
    "checkerboard",
    "cool",
    "correlations",
    "energy",
    "metric_and_force",
    "site_operators",
    "velocity",
]
