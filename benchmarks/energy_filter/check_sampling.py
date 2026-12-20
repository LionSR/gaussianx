"""Preflight for the Metropolis plan. No Markov-chain results are claimed."""

import jax
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from gaussianx.gaussian.fermions import paired_fock_return
from gaussianx.lattice import PeriodicLattice
from gaussianx.models.ising_filter import momentum_modes
from gaussianx.observable.spectra import cosine_filter, filtered_moment


def support(x):
    n = 12
    c = PeriodicLattice.chain(n)
    bits = np.array(list(np.ndindex(*(2,) * n)))
    t, w = cosine_filter(n, 1, x=x)
    a = paired_fock_return(bits, *momentum_modes(c, 2, 1), c.q_neg_idx, t)
    d = np.asarray(filtered_moment(a, -10.0, t, w))
    ok = np.flatnonzero(d >= 0.01)
    # Vertex numbers are occupation bit strings. Connect all one-bit neighbours.
    flip = ok[:, None] ^ (1 << np.arange(n))
    r, s = np.nonzero(d[flip] >= 0.01)
    cols = np.searchsorted(ok, flip[r, s])
    graph = coo_matrix((np.ones(len(r)), (r, cols)), shape=(len(ok), len(ok)))
    count, labels = connected_components(graph, directed=False)
    mass = np.bincount(labels, d[ok]) / d[ok].sum()
    print(f"x={x}: {len(ok)} states, {count} components, largest mass {mass.max():.9f}")
    return ok


def canonical_tail():
    n = 100
    c = PeriodicLattice.chain(n)
    t, w = cosine_filter(n, 1)
    a = paired_fock_return(np.zeros(n), *momentum_modes(c, 0.3, 0.8), c.q_neg_idx, t)
    grid = np.arange(-n, n + 0.5, 0.5)
    d = np.asarray(filtered_moment(a, grid, t, w))
    # ||H|| <= N (|g| + |h|)/2 = 55; at E=-100 all angles are in [0.45,1.55].
    print("log10 exact upper bound:", 10000 * np.log10(np.cos(0.45)))
    print("D_x=3(-100):", d[0], "minimum D_x=3:", d.min())
    print("naive beta=5 maximum at:", grid[np.argmax(np.exp(-5 * grid) * d)])


if __name__ == "__main__":
    with jax.enable_x64():
        np.testing.assert_array_equal(support(3), support(8))
        canonical_tail()
