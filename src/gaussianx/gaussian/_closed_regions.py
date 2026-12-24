r"""Elimination of a Gaussian network in which every region passes on at most one mode.

A region of the tree eliminates its closed modes, those whose bond partner lies inside
it, together with the occupied physical modes below it. An even number of modes is
paired completely and an odd number leaves one, which moves to the parent. Regions
without closed bonds only collect modes. All shapes are small and fixed in advance, so
that a batch of configurations runs as a sequence of batched matrix operations.
"""

from collections import defaultdict
from dataclasses import dataclass
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

__all__ = ["Front", "plan_fronts", "slog_fronts"]

# Single-precision products on recent GPUs otherwise use a 10-bit mantissa.
_product = partial(jnp.matmul, precision="highest")
# Without it XLA computes the rows of a step again for every entry that depends on them.
_store = jax.lax.optimization_barrier


@dataclass(frozen=True, eq=False)
class Front:
    """Regions of equal shape that are eliminated together.

    The slots of a region are its closed bonds, the optional modes, and the open bonds.
    """

    children: tuple[int, ...]
    slots: np.ndarray
    """Position of every slot among all slots of the children, one past the end for an empty one."""
    entries: np.ndarray
    """The same for the matrix entries, with a different index past the end for every zero."""
    bonds: np.ndarray
    """The matrices $B$ of the closed bonds."""
    swaps: tuple[np.ndarray, np.ndarray, np.ndarray]
    """Regions and pairs of slots whose order changes, where at least one slot is optional."""
    odd: int
    """Parity of the changes of order among bond modes, summed over the regions."""
    closed: int
    """Number of slots to eliminate, zero for regions that only collect modes."""


def plan_fronts(nodes: list, n_physical: int, n_virtual: int, partner: dict, sign: dict) -> list[Front]:
    """Plan a tree of regions `(height, left, right)` with leaves `(0, site, None)` and the root last.

    `partner` and `sign` describe the bonds between modes numbered `site * m + local index`.
    """
    m = n_physical + n_virtual
    n_sites = sum(b is None for _, _, b in nodes)
    optional, unbonded = -1, -2
    content, place, fronts = {}, {}, []
    shapes = {None: (n_sites, m)}  # Number of matrices and slots that a front passes on.
    for height in range(1 + max(h for h, _, _ in nodes)):
        groups = defaultdict(list)
        for i, (h, a, b) in enumerate(nodes):
            if h != height:
                continue
            if b is None:
                modes = range(a * m + n_physical, (a + 1) * m)
                here = [optional] * n_physical + [x if x in partner else unbonded for x in modes]
                origin, members = (None,), (a,)
            else:
                here = content[a] + content[b]
                origin, members = zip(place[a], place[b])
            root = i == len(nodes) - 1
            inside = set(here)
            closed = [j for j, x in enumerate(here) if x >= 0 and partner[x] in inside]
            free = [j for j, x in enumerate(here) if x == optional]
            opened = [j for j, x in enumerate(here) if x >= 0 and partner[x] not in inside]
            c = len(closed) + len(free) if closed or root else 0
            # With an odd number of slots, one of them is always left over.
            empty = [len(here)] if c and not root and c % 2 == 0 else []
            c += len(empty)
            order = np.array(closed + free + empty + opened, int)
            content[i] = [optional] * (1 if c else len(free)) + [here[j] for j in opened]

            position = {here[j]: k for k, j in enumerate(closed)}
            B = np.zeros((len(order), len(order)))
            for x, p in position.items():
                B[p, position[partner[x]]] = sign[x]
            real, loose = order < len(here), np.isin(order, free)
            crossed = np.triu((order[:, None] > order) & real[:, None] & real)
            loose = crossed & (loose[:, None] | loose)
            odd = int((crossed & ~loose).sum())
            groups[origin, len(order), c].append((i, members, order, B, loose, odd))
        for (origin, n, c), group in groups.items():
            index, members, orders, B, loose, odd = zip(*group)
            place.update({i: (len(fronts), k) for k, i in enumerate(index)})
            shapes[len(fronts)] = (len(index), n - c + 1 if c else n)
            children = tuple(dict.fromkeys(origin))
            first = np.cumsum([0] + [shapes[o][0] * shapes[o][1] for o in children])
            start = np.cumsum([0] + [shapes[o][0] * shapes[o][1] ** 2 for o in children])
            width = sum(shapes[o][1] for o in origin)
            slots = np.full((len(index), width + 1), first[-1])
            entries = np.full((len(index), width + 1, width + 1), start[-1])
            for k, member in enumerate(members):
                at = 0
                for o, j in zip(origin, member):
                    size, child = shapes[o][1], children.index(o)
                    block = slice(at, at + size)
                    slots[k, block] = first[child] + j * size + np.arange(size)
                    entries[k, block, block] = start[child] + np.arange(j * size**2, (j + 1) * size**2).reshape(size, size)
                    at += size
            orders, k = np.stack(orders), np.arange(len(index))[:, None]
            fronts.append(
                Front(
                    () if origin == (None,) else children,
                    slots[k, orders],
                    _unique(entries[k[..., None], orders[:, :, None], orders[:, None]], start[-1]),
                    np.stack(B),
                    np.nonzero(np.stack(loose)),
                    sum(odd) % 2,
                    c,
                )
            )
    return fronts


def _unique(table: np.ndarray, size: int) -> np.ndarray:
    """Give the entries that point past the end, to `size`, different indices, so that none is repeated."""
    empty = table == size
    table[empty] = size + np.arange(empty.sum())
    return table


def _gather(flat: Array, table: np.ndarray) -> Array:
    """Return `flat[:, table]`, zero where the table points past the end."""
    # With unique indices the transpose is a scatter without collisions, which runs in parallel.
    return flat.at[:, table].get(mode="fill", fill_value=0, unique_indices=True)


def _outer(y: Array, x: Array) -> Array:
    """Return the skew matrices $yx^T-xy^T$ of every row of a batch."""
    return y[..., :, None] * x[..., None, :] - x[..., :, None] * y[..., None, :]


@partial(jax.custom_jvp, nondiff_argnums=(2, 3))
def _eliminate(M: Array, alive: Array, c: int, root: bool):
    r"""Pair the alive modes among the first `c` slots of a batch of skew matrices.

    Every step takes the first alive mode that has a coupling, pairs it with its largest
    coupling $a$ in the region, and removes both rows and columns, $M\to M+yx^T-xy^T$.
    Only the first `c` rows are updated at once; the open block receives one matrix
    product at the end.

    Returns the phase and $\log|\mathrm{Pf}|$ of the eliminated block, whether all pairs
    were found, and the matrix of the slot left over and the open ones.
    """
    return _pivots(M, alive, c, root)[0]


def _partner(base: Array, p: Array, floor: Array) -> tuple[Array, Array, Array]:
    """Return the rows of the slots `p`, the slot of the largest coupling, and whether it exceeds `floor`."""
    row, k = np.arange(len(base)), base.shape[1]
    x = base[row, p]
    size = jnp.where(jnp.arange(k) == p[:, None], 0, jnp.abs(x[:, :k]))
    r = jnp.argmax(size, axis=1)
    return x, r, size[row, r] > floor


def _pivots(M, alive, c, root):
    batch, n = np.arange(len(M))[:, None], M.shape[1]
    pairs = jnp.sum(alive, axis=1) // 2
    M, alive = _store((M, alive))
    # An exactly singular block leaves pivots of the size of the rounding errors.
    floor = 32 * jnp.finfo(M.dtype).eps * jnp.max(jnp.abs(M[:, :c, :c]), axis=(1, 2))
    base, slot = M[:, :c], jnp.broadcast_to(jnp.arange(c), (len(M), c))
    unit = jnp.ones(len(M), M.dtype)
    phase, logabs, steps, xs, ys = unit, unit.real * 0, [], [], []
    if c == 1:  # only the root can have a single slot, which leaves nothing to pair
        none = jnp.zeros((len(M), 0), int)
        return (phase, logabs, pairs == 0, None), (none, none, none.astype(bool), None)
    for t in range(c // 2):
        k = c - 2 * t
        row = batch[:, 0]
        # At most one mode, the one left over, may lack a coupling, so trying the first two alive modes suffices.
        first = jnp.argmax(alive, axis=1)
        second = jnp.argmax(alive & (jnp.arange(k) != first[:, None]), axis=1)
        (x, r, found), (x2, r2, found2) = (_partner(base, p, floor) for p in (first, second))
        other = ~found & found2
        p, r, found = jnp.where(other, second, first), jnp.where(other, r2, r), found | found2
        x = jnp.where(other[:, None], x2, x)
        a = jnp.where(found, x[row, r], 1)
        p, r, found, a = _store((p, r, found, a))
        low, high = jnp.minimum(p, r), jnp.maximum(p, r)
        between = jnp.sum(alive & (jnp.arange(k) > low[:, None]) & (jnp.arange(k) < high[:, None]), axis=1)
        # The pivot in the order of the slots is M[low, high].
        odd = found & ((between + (p > r)) % 2 == 1)
        size = jnp.abs(a)
        phase, logabs = phase * jnp.where(odd, -a, a) / size, logabs + jnp.log(size)
        steps.append((slot[row, p], slot[row, r], found))
        if root and t == c // 2 - 1:
            break
        # Without a pair, two slots other than p leave: they are empty, or the amplitude vanishes.
        low = jnp.where(found, low, jnp.where(p == 0, 1, 0))
        high = jnp.where(found, high, jnp.where(p <= 1, 2, 1))
        x = jnp.where(found[:, None], x, 0)
        y = jnp.where(found[:, None], base[row, r] / a[:, None], 0)
        kept = jnp.arange(n - 2 * t - 2)
        kept = kept + (kept >= low[:, None])
        kept = kept + (kept >= high[:, None])
        rows = kept[:, : k - 2]
        x, y = _store((x[batch, kept], y[batch, kept]))
        base = base[batch[..., None], rows[..., None], kept[:, None]]
        base = base + y[:, : k - 2, None] * x[:, None] - x[:, : k - 2, None] * y[:, None]
        base, alive, slot = _store((base, alive[batch, rows], slot[batch, rows]))
        xs.append(x[:, k - 2 :])
        ys.append(y[:, k - 2 :])
    p, r, found = (jnp.stack(z, axis=1) for z in zip(*steps))
    fits = jnp.sum(found, axis=1) == pairs
    if root:
        return (phase, logabs, fits, None), (p, r, found, None)
    X, Y = jnp.stack(xs, axis=1), jnp.stack(ys, axis=1)
    update = _product(Y.swapaxes(1, 2), X)
    rest = M[:, c:, c:] + update - update.swapaxes(1, 2)
    side = base[:, 0, 1:]
    top = jnp.concatenate((jnp.zeros((len(M), 1, 1), M.dtype), side[:, None]), axis=2)
    rest = jnp.concatenate((top, jnp.concatenate((-side[..., None], rest), axis=2)), axis=1)
    return (phase, logabs, fits, rest), (p, r, found, slot[:, 0])


def _inverse(A: Array, p: Array, r: Array, found: Array) -> Array:
    """Invert skew matrices in place on the modes of the given pivots, and return zero elsewhere."""
    row = np.arange(len(A))
    n = A.shape[1]
    used = jnp.any(((jnp.arange(n) == p[..., None]) | (jnp.arange(n) == r[..., None])) & found[..., None], axis=1)
    A = jnp.where(used[:, None] & used[..., None], A, 0)

    def sweep(A, pivot):
        p, r, found = pivot
        x, w = A[row, p], A[row, r]
        a = jnp.where(found, x[row, r], 1)[:, None]
        at_p, at_r = jnp.arange(n) == p[:, None], jnp.arange(n) == r[:, None]
        outside = ~(at_p | at_r)
        u, y = jnp.where(outside, x / a, 0), jnp.where(outside, w / a, 0)
        new = jnp.where(outside[..., None] & outside[:, None], A + a[..., None] * _outer(y, u), 0)
        ep, er = at_p.astype(A.dtype), at_r.astype(A.dtype)
        new = new - _outer(ep, y) + _outer(er, u) - _outer(ep, er) / a[..., None]
        return jnp.where(found[:, None, None], new, A), None

    return jax.lax.scan(sweep, A, (p.T, r.T, found.T))[0]


@_eliminate.defjvp
def _eliminate_jvp(c, root, primals, tangents):
    r"""Differentiate the result as a whole, without the steps of the elimination.

    With $E$ the eliminated modes, $G=M_{EE}^{-1}$ and $W=(1,-GM_{E\cdot})^T$, the
    derivatives are $d\log\mathrm{Pf}=\frac12\mathrm{tr}(G\,dM_{EE})$ and $dS=W^TdMW$.
    """
    M, alive = primals
    dM = tangents[0]
    out, (p, r, found, left) = _pivots(M, alive, c, root)
    phase, logabs, fits, rest = out
    G = _inverse(M[:, :c, :c], p, r, found)
    dlog = -0.5 * jnp.sum(G * dM[:, :c, :c], axis=(1, 2))
    dphase = phase * 1j * dlog.imag if jnp.iscomplexobj(M) else jnp.zeros_like(phase)
    zero = np.zeros(fits.shape, jax.dtypes.float0)
    if root:
        return out, (dphase, dlog.real, zero, None)
    lone = (jnp.arange(c) == left[:, None]).astype(M.dtype)
    sources = jnp.concatenate((_product(M[:, :c, :c], lone[..., None]), M[:, :c, c:]), axis=2)
    W = -_product(G, sources)
    W = W.at[:, :, 0].add(lone)
    unit = jnp.zeros((M.shape[1] - c, W.shape[2]), M.dtype).at[:, 1:].set(jnp.eye(M.shape[1] - c, dtype=M.dtype))
    W = jnp.concatenate((W, jnp.broadcast_to(unit, (len(M), *unit.shape))), axis=1)
    return out, (dphase, dlog.real, zero, _product(W.swapaxes(1, 2), _product(dM, W)))


def slog_fronts(fronts: list[Front], Z: Array, n: Array) -> tuple[Array, Array]:
    """Return the phase and logarithm of a batch of Pfaffians, in the order of the tree.

    `Z` has shape `(batch, n_sites, m, m)` and is skew; `n` holds the occupations, shape
    `(batch, n_sites, n_physical)`.
    """
    b, sites, m, _ = Z.shape
    alive = jnp.concatenate((n, jnp.ones((b, sites, m - n.shape[2]), bool)), axis=2)
    done = []
    phase, logabs = jnp.ones(b, Z.dtype), jnp.zeros(b, Z.real.dtype)
    odd, valid = jnp.zeros(b, jnp.int32), jnp.ones(b, bool)
    for number, front in enumerate(fronts):
        parts = [done[o] for o in front.children] or [(Z, alive)]
        M = _gather(jnp.concatenate([A.reshape(b, -1) for A, _ in parts], axis=1), front.entries)
        live = jnp.concatenate([v.reshape(b, -1) for _, v in parts] + [jnp.zeros((b, 1), bool)], axis=1)
        live = live[:, front.slots]
        if not front.children:
            M = jnp.where(live[..., None] & live[:, :, None], M, 0)
        M = M + jnp.asarray(front.bonds, Z.dtype)
        region, i, j = front.swaps
        odd = odd + front.odd + jnp.sum(live[:, region, i] & live[:, region, j], axis=1)
        c, (k, size) = front.closed, front.slots.shape
        if c == 0:
            done.append((M, live))
            continue
        inner = live[:, :, :c].reshape(b * k, c)
        root = number == len(fronts) - 1
        f, l, fits, rest = _eliminate(M.reshape(b * k, size, size), inner, c, root)
        phase = phase * jnp.prod(f.reshape(b, k), axis=1)
        logabs = logabs + jnp.sum(l.reshape(b, k), axis=1)
        valid &= jnp.all(fits.reshape(b, k), axis=1)
        left = jnp.sum(inner, axis=1) % 2 == 1
        if root:
            valid &= ~left
        else:
            left = left.reshape(b, k, 1)
            left = jnp.concatenate((left, jnp.ones((b, k, size - c), bool)), axis=2)
            done.append((rest.reshape(b, k, size - c + 1, size - c + 1), left))
    return jnp.where(odd % 2 == 1, -phase, phase), jnp.where(valid, logabs, -jnp.inf)
