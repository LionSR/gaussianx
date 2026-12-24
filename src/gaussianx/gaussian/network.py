r"""Exact contraction of networks of local fermionic Gaussian states.

Every site $s$ carries the pairing state $\exp(\frac12\sum Z^s_{ab}a_a^\dagger a_b^\dagger)|0\rangle$
of its physical and virtual modes, and every bond projects two virtual modes $p,q$ on
$(\langle 00|+\langle 11|)/\sqrt2$. The amplitude of the occupations $n$ is

$$
\langle n|\psi\rangle = 2^{-b/2}\,\mathrm{Pf}\Big[\big(\textstyle\bigoplus_s Z^s + B\big)_{\tilde n,\tilde n}\Big],
\qquad B_{pq}=-B_{qp}=1,
$$

where $\tilde n$ keeps the occupied physical modes and all bonded virtual modes. The
Pfaffian is eliminated along a tree of nested regions of the graph, which costs
$O(N^{3/2})$ on a two-dimensional lattice and $O(N)$ on a chain, while a dense
Pfaffian costs $O(N^3)$. The matrices may differ from one configuration to the next.
"""

from collections import defaultdict
from dataclasses import dataclass
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ._closed_regions import plan_fronts, slog_fronts

__all__ = ["GaussianNetwork", "square_lattice_network"]


@jax.custom_jvp
def _attach(M: Array, eliminated: Array, phase: Array, logabs: Array, rest: Array):
    r"""Attach derivatives to the result of an elimination.

    With $E$ the eliminated modes, $G=M_{EE}^{-1}$ and $X=(1,-GM_{E\cdot})^T$, the
    derivatives are $d\log\mathrm{Pf}=\frac12\mathrm{tr}(G\,dM_{EE})$ and
    $dS=X^T dM X$, so that no intermediate matrix of the elimination is stored.
    """
    return phase, logabs, rest


@_attach.defjvp
def _attach_jvp(primals, tangents):
    M, eliminated, phase, logabs, rest = primals
    dM = tangents[0]
    c, n = eliminated.shape[0], M.shape[0]
    pair = eliminated[:, None] & eliminated[None, :]
    G = jnp.linalg.inv(jnp.where(pair, M[:c, :c], jnp.eye(c, dtype=M.dtype)))
    G = jnp.where(pair, G, 0)
    kept = jnp.concatenate((~eliminated, jnp.ones(n - c, bool)))
    X = jnp.eye(n, dtype=M.dtype).at[:c].add(-G @ M[:c])
    X = jnp.where(kept[None, :], X, 0)
    dlog = 0.5 * jnp.sum(G * dM[:c, :c].T)
    dphase = phase * 1j * dlog.imag if jnp.iscomplexobj(M) else jnp.zeros_like(phase)
    return (phase, logabs, rest), (dphase, dlog.real, X.T @ dM @ X)


def _eliminate(M: Array, label: Array, active: Array, c: int, delay: int, threshold: float):
    r"""Eliminate active modes among the first `c`, pairing them with each other.

    A mode is paired with its largest coupling $a$ inside the region, unless that is
    smaller than `threshold` times its largest coupling to any mode; such modes are
    left for the parent region. The eliminated pairs are kept as factors,
    $M+YX^T-XY^T$ with columns $M_{\cdot k}$ in $X$ and $M_{\cdot r}/a$ in $Y$, so
    that a step costs one matrix-vector product and the trailing block is updated by
    a single matrix product at the end.
    """
    n = M.shape[0]
    M = jnp.where(active[:, None] & active[None, :], M, 0)
    # A step eliminates two modes or gives up on one.
    steps = min(c, c // 2 + delay)
    # Built from M, the initial values vary over the same devices as M under `shard_map`,
    # whether the matrices or the occupations are distributed.
    fixed = jax.lax.stop_gradient(M)
    zero = 0 * fixed[0, 0]
    live = active | (zero != 0)
    empty = jnp.broadcast_to(zero, (n, steps))

    def step(carry, i):
        X, Y, live, untried, phase, logabs = carry

        def column(j):
            # The diagonal is zero up to rounding, and must not become a pivot.
            entries = fixed[:, j] + Y @ X[j] - X @ Y[j]
            return jnp.where(live, entries, 0).at[j].set(0)

        k = jnp.argmax(untried)
        x = column(k)
        size = jnp.abs(x)
        r = jnp.argmax(size[:c])
        found = untried[k] & (size[r] > 0) & (size[r] >= threshold * jnp.max(size))
        a = jnp.where(found, -x[r], 1)
        y = column(r)
        low, high = jnp.minimum(label[k], label[r]), jnp.maximum(label[k], label[r])
        between = jnp.sum(live & (label > low) & (label < high))
        odd = (between + (label[k] > label[r])) % 2
        factor = jnp.where(odd == 1, -1, 1) * a / jnp.abs(a)
        X = X.at[:, i].set(jnp.where(found, x, 0))
        Y = Y.at[:, i].set(jnp.where(found, y / a, 0))
        index = jnp.arange(n)
        live = live & ~(found & ((index == k) | (index == r)))
        untried = untried & live[:c] & (index[:c] != k)
        phase = phase * jnp.where(found, factor, 1)
        return (X, Y, live, untried, phase, logabs + jnp.log(jnp.abs(a))), None

    start = (empty, empty, live, live[:c], 1 + zero, zero.real)
    (X, Y, live, _, phase, logabs), _ = jax.lax.scan(step, start, jnp.arange(steps))
    update = Y @ X.T
    rest = jnp.where(live[:, None] & live[None, :], fixed + update - update.T, 0)
    phase, logabs, rest = _attach(M, active[:c] & ~live[:c], phase, logabs, rest)
    # Delayed modes move to the first free delay slots, in any order: labels carry the order.
    slots = jnp.argsort(~live[:c], stable=True)[:delay]
    keep = jnp.concatenate((jnp.arange(c, n), slots))
    fits = jnp.sum(live[:c]) <= delay
    return rest[keep][:, keep], label[keep], live[keep], phase, logabs, fits


@dataclass(frozen=True, eq=False)
class _Front:
    """Regions of equal shape at equal height, contracted in one batched call."""

    children: tuple[int, int] | None
    members: tuple[np.ndarray, np.ndarray]
    order: np.ndarray
    bonds: tuple[np.ndarray, np.ndarray, np.ndarray]
    eliminable: int
    delay: int


class GaussianNetwork:
    r"""Contraction plan of a Gaussian tensor network on any graph.

    Parameters
    ----------
    coordinates
        Site positions, shape `(n_sites, dimension)`. Regions are bisected along
        their longest direction.
    n_physical, n_virtual
        Modes of every site. The matrices $Z^s$ list the physical modes first.
    bonds
        Rows `(s, a, t, b)`: virtual mode `a` of site `s` is $p$ and virtual mode
        `b` of site `t` is $q$ in $B_{pq}=1$. A virtual mode without a bond is
        projected on its vacuum, which gives open boundaries.
    order
        Position of every physical mode in the ordering of the Fock basis, shape
        `(n_sites, n_physical)`. The default is site by site.
    delay
        Largest number of modes that a region may pass on to its parent beyond its
        open bonds. An amplitude that needs more is set to zero, which is a
        deterministic change of the state, so energies remain variational. With
        `delay=1` every region pairs all but at most one of its closed modes, which is
        several times faster on a GPU. An amplitude then vanishes only if some region
        would leave two or more unpaired, up to rounding. Structured matrices can lose most
        amplitudes in this way, for example if they conserve the particle number or do not
        couple the two spins; use a larger delay for them. `threshold` is not used.
    threshold
        Smallest accepted ratio of a pivot to the largest entry of its row.
    """

    def __init__(self, coordinates, n_physical, n_virtual, bonds, *, order=None, delay=6, threshold=0.05):
        coordinates = np.asarray(coordinates, float)
        bonds = np.asarray(bonds, int).reshape(-1, 4)
        n_sites, m = len(coordinates), n_physical + n_virtual
        self.n_sites, self.n_physical, self.n_virtual = n_sites, n_physical, n_virtual
        self.n_bonds, self.threshold = len(bonds), threshold

        ends = np.stack((bonds[:, 0] * n_virtual + bonds[:, 1], bonds[:, 2] * n_virtual + bonds[:, 3]))
        if len(np.unique(ends)) != ends.size:
            raise ValueError("A virtual mode can belong to one bond only.")
        # Slot of every mode in its site matrix, as s * m + local index.
        p, q = (e // n_virtual * m + n_physical + e % n_virtual for e in ends)
        partner = dict(zip(p, q)) | dict(zip(q, p))
        sign = dict.fromkeys(p, 1) | dict.fromkeys(q, -1)
        self.active = np.isin(np.arange(n_sites * m), np.concatenate((p, q))).reshape(n_sites, m)

        # Regions as nested pairs of sites; `sequence` is the order of the leaves.
        sequence, nodes = [], []

        def region(sites):
            if len(sites) == 1:
                sequence.append(sites[0])
                nodes.append((0, sites[0], None))
            else:
                x = coordinates[sites]
                axis = np.argmax(np.ptp(x, axis=0))
                ranked = sites[np.argsort(x[:, axis], kind="stable")]
                a, b = region(ranked[: len(sites) // 2]), region(ranked[len(sites) // 2 :])
                nodes.append((1 + max(nodes[a][0], nodes[b][0]), a, b))
            return len(nodes) - 1

        region(np.arange(n_sites))
        rank = np.empty(n_sites, int)
        rank[sequence] = np.arange(n_sites)
        self._labels = rank[:, None] * m + np.arange(m)
        self._closed = plan_fronts(nodes, n_physical, n_virtual, partner, sign) if delay == 1 else None

        # `slots` holds the open bonds of a region, followed by -1 for every delay slot.
        slots, place = {}, {}
        self.fronts = []
        for height in range(1 + max(node[0] for node in nodes)):
            groups = defaultdict(list)
            for i, (h, a, b) in enumerate(nodes):
                if h != height:
                    continue
                if b is None:
                    here = a * m + np.arange(m)
                    here[n_physical:][~self.active[a, n_physical:]] = -1
                    eliminable = (np.arange(m) < n_physical) | (here < 0)
                    origin = (None, None)
                else:
                    here = np.concatenate((slots[a], slots[b]))
                    eliminable = here < 0
                    origin = (place[a][0], place[b][0])
                where = {x: j for j, x in enumerate(here) if x >= 0}
                inner = [j for x, j in where.items() if x in partner and partner[x] in where]
                eliminable[inner] = True
                permutation = np.argsort(~eliminable, kind="stable")
                position = np.empty(len(here), int)
                position[permutation] = np.arange(len(here))
                c = int(eliminable.sum())
                d = 0 if i == len(nodes) - 1 else min(c, delay)
                slots[i] = np.concatenate((here[permutation[c:]], np.full(d, -1)))
                rows = [j for j in inner if sign[here[j]] == 1]
                pairs = [(position[j], position[where[partner[here[j]]]]) for j in rows]
                pairs = np.asarray(pairs, int).reshape(-1, 2)
                groups[(origin, len(here), c, d, len(pairs))].append((i, a, b, permutation, pairs))
            for (origin, _, c, d, _), members in groups.items():
                index, left, right, orders, pairs = zip(*members)
                for j, i in enumerate(index):
                    place[i] = (len(self.fronts), j)
                leaf = origin[0] is None
                if leaf:
                    chosen = (np.asarray(left), np.asarray(left))
                else:
                    chosen = tuple(np.asarray([place[x][1] for x in side]) for side in (left, right))
                pairs = np.stack(pairs)
                batch = np.broadcast_to(np.arange(len(index))[:, None], pairs.shape[:2])
                self.fronts.append(
                    _Front(
                        None if leaf else origin,
                        chosen,
                        np.stack(orders),
                        (batch, pairs[..., 0], pairs[..., 1]),
                        c,
                        d,
                    )
                )

        # Sign between the order of the tree and that of the Fock basis, followed by
        # the virtual modes site by site.
        order = np.arange(n_sites * n_physical) if order is None else np.asarray(order).reshape(-1)
        if not np.array_equal(np.sort(order), np.arange(n_sites * n_physical)):
            raise ValueError("`order` must number the physical modes from zero.")
        tree = self._labels[:, :n_physical].reshape(-1)
        # Without inversions, as for an open chain in its natural order, no quadratic form is needed.
        ordered = np.all(np.diff(tree[np.argsort(order)]) > 0)
        self._inversions = None if ordered else (order[:, None] < order[None]) & (tree[:, None] > tree[None])
        virtual = self.active[:, n_physical:].sum(1)
        before = np.array([virtual[rank < rank[s]].sum() for s in range(n_sites)])
        self._crossings = np.repeat(before % 2, n_physical)
        odd = virtual % 2 == 1
        apart = (np.arange(n_sites)[:, None] < np.arange(n_sites)) & (rank[:, None] > rank[None])
        self._virtual_sign = int((apart & odd[:, None] & odd[None]).sum() % 2)

    @partial(jax.jit, static_argnums=0)
    def slog_amplitude(self, Z: Array, n: Array) -> tuple[Array, Array]:
        r"""Return the phase and $\log|\langle n|\psi\rangle|$ of configurations.

        `Z` has shape `(..., n_sites, m, m)` with $m$ the number of modes per site, and
        only its antisymmetric part enters; `n` has shape `(..., n_sites, n_physical)`.
        """
        n = jnp.asarray(n).astype(bool)
        batch = jnp.broadcast_shapes(Z.shape[:-3], n.shape[:-2])
        Z = jnp.broadcast_to((Z - Z.swapaxes(-1, -2)) / 2, batch + Z.shape[-3:]).reshape(-1, *Z.shape[-3:])
        n = jnp.broadcast_to(n, batch + n.shape[-2:]).reshape(-1, *n.shape[-2:])
        phase, logabs = jax.vmap(self._one)(Z, n) if self._closed is None else slog_fronts(self._closed, Z, n)
        bits = n.reshape(len(n), -1).astype(jnp.int32)
        odd = bits @ self._crossings + self._virtual_sign
        if self._inversions is not None:
            odd += jnp.sum(bits @ jnp.asarray(self._inversions, jnp.int32) * bits, axis=1)
        phase = jnp.where(odd % 2 == 1, -phase, phase)
        logabs = logabs - 0.5 * self.n_bonds * jnp.log(jnp.asarray(2, Z.real.dtype))
        return phase.reshape(batch), logabs.reshape(batch)

    def _one(self, Z: Array, n: Array) -> tuple[Array, Array]:
        """Eliminate one configuration with delays, up to the sign of the order of the tree."""
        active = jnp.asarray(self.active).at[:, : self.n_physical].set(n)
        labels = jnp.asarray(self._labels)
        phase, logabs = jnp.ones((), Z.dtype), jnp.zeros((), Z.real.dtype)
        valid, done = jnp.asarray(True), []
        for front in self.fronts:
            left, right = front.members
            if front.children is None:
                M, label, live = Z[left], labels[left], active[left]
            else:
                (A, la, va), (B, lb, vb) = (done[i] for i in front.children)
                A, B = A[left], B[right]
                a, b = A.shape[-1], B.shape[-1]
                M = jnp.zeros((len(left), a + b, a + b), Z.dtype).at[:, :a, :a].set(A).at[:, a:, a:].set(B)
                label = jnp.concatenate((la[left], lb[right]), axis=1)
                live = jnp.concatenate((va[left], vb[right]), axis=1)
            batch = np.arange(len(left))[:, None]
            M = M[batch[..., None], front.order[:, :, None], front.order[:, None, :]]
            k, p, q = front.bonds
            M = M.at[k, p, q].add(1).at[k, q, p].add(-1)
            eliminate = partial(
                _eliminate, c=front.eliminable, delay=front.delay, threshold=self.threshold
            )
            M, label, live, f, l, fits = jax.vmap(eliminate)(
                M, label[batch, front.order], live[batch, front.order]
            )
            done.append((M, label, live))
            phase, logabs = phase * jnp.prod(f), logabs + jnp.sum(l)
            valid &= jnp.all(fits)
        return phase, jnp.where(valid, logabs, -jnp.inf)


def square_lattice_network(shape, n_virtual, *, n_physical=2, periodic=(True, True), **options):
    r"""Return the network of a projected entangled-pair state on an $L_x\times L_y$ lattice.

    Every site has `n_virtual` modes on each of the four legs, ordered left, right,
    down, up. Site $(x,y)$ has index $xL_y+y$, as in `netket.graph.Grid`.
    """
    lx, ly = shape
    x, y = np.divmod(np.arange(lx * ly), ly)
    bonds = []
    for axis, (length, r) in enumerate(((lx, x), (ly, y))):
        to = ((x + 1) % lx) * ly + y if axis == 0 else x * ly + (y + 1) % ly
        for s in np.flatnonzero(periodic[axis] | (r + 1 < length)):
            for v in range(n_virtual):
                bonds.append((s, (2 * axis + 1) * n_virtual + v, to[s], 2 * axis * n_virtual + v))
    return GaussianNetwork(np.stack((x, y), 1), n_physical, 4 * n_virtual, bonds, **options)
