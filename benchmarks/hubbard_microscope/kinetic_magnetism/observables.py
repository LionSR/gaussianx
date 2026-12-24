r"""Correlation functions of arXiv:2612.33146 for one path of auxiliary fields on an L x L torus.

Positions are doubled integers relative to a dopant or to the centre of a
pair, so that a neighbouring pair sits at (1, 0) and (-1, 0).
"""

from functools import lru_cache
from itertools import combinations

import jax.numpy as jnp
import numpy as np

from gaussianx.lattice import PeriodicLattice
from gaussianx.observable.microscope import ChargedBonds, occupation_patterns

DISTANCES = ((1, 0), (1, 1), (2, 0), (2, 1), (2, 2), (3, 0))
CHARGES = ("hole", "doublon")
CLASSES = ("alternating", "split", "aligned", "single")
TURNS = [np.array(m) for m in ([[1, 0], [0, 1]], [[0, -1], [1, 0]], [[-1, 0], [0, -1]], [[0, 1], [-1, 0]],
                               [[1, 0], [0, -1]], [[0, 1], [1, 0]], [[-1, 0], [0, 1]], [[0, -1], [-1, 0]])]
PLACES = {"one": [(0, 0)], "axial": [(1, 0), (-1, 0)], "diagonal": [(1, 1), (-1, -1)]}
AXES = ((0.0, 4 / 9), (0.6**0.5, 5 / 9))
"""Cosines of the angle between the spin axis and z, with weights. This Gauss-Legendre rule averages four spins exactly."""


def label(bond):
    """Name of a bond from its undoubled end points."""
    return ";".join(",".join(f"{c / 2:g}" for c in site) for site in bond)


SQUARE = label(((2, 2), (2, 0)))
DIAMOND = label(((2, 0), (0, 2)))
ACROSS = label(((2, 0), (-2, 0)))
OPPOSITE = label(((1, 2), (-1, 2)))
BRIDGE = label(((1, -1), (-1, 1)))


def orbits(charges, reach):
    """Bonds of length 1 and sqrt(2) near the charges, and of length 2 across one, up to symmetry."""
    own = {tuple(c) for c in charges}
    turns = [m for m in TURNS if {tuple(m @ c) for c in charges} == own]
    parity = np.array(charges[0]) % 2
    axis = range(-reach, reach + 1)
    sites = [(x, y) for x in axis for y in axis if (x % 2, y % 2) == tuple(parity) and (x, y) not in own]
    region, groups, seen = [tuple(c) for c in charges] + sites, {}, set()
    for a, b in combinations(sites, 2):
        d2 = sum((p - q) ** 2 for p, q in zip(a, b)) // 4
        across = len(charges) == 1 and d2 == 4 and (a[0] + b[0], a[1] + b[1]) == (0, 0)
        if not (d2 in (1, 2) or across) or frozenset((a, b)) in seen:
            continue
        images = {frozenset((tuple(m @ a), tuple(m @ b))) for m in turns}
        seen |= images
        pairs = [tuple(sorted(i, reverse=True)) for i in images]
        groups[label(max(pairs))] = [(region.index(p), region.index(q)) for p, q in pairs]
    return region, groups


def turned(P, cosine):
    """Correlation matrix of both species on a few sites, spin down first, for a spin axis in the x-z plane."""
    down, up = P
    along, against, mixed = (1 + cosine) / 2, (1 - cosine) / 2, (1 - cosine**2) ** 0.5 / 2
    return jnp.block([[along * down + against * up, mixed * (down - up)], [mixed * (down - up), against * down + along * up]])


class Observables:
    """Callable on the correlation matrices `(2, N, N)`, spin down first. `names` lists the entries.

    With `isotropic`, the correlations next to a dopant are averages over all directions of the spin axis.
    """

    def __init__(self, size, isotropic=False):
        self.isotropic = isotropic
        lattice = PeriodicLattice.square(size, size)

        def move(site):
            return lattice.translate(tuple(int(c) // 2 for c in site))

        self.sites = lattice.n_sites
        distances = [d for d in DISTANCES if np.any(np.array(d) % size)]
        self.pairs = [np.concatenate([np.stack([np.arange(self.sites), move(2 * m @ d)]) for m in TURNS], axis=1) for d in distances]
        self.names = ["density", "doublons", "holes", *(f"{kind} {x},{y}" for kind in ("zz", "xy") for x, y in distances)]
        self.bonds = {}
        for place, charges in PLACES.items():
            region, groups = orbits(charges, 4 if size > 4 else 2)
            origin = np.array(charges[0]) % 2
            frames = TURNS[:1] if place == "one" else TURNS[:2]
            table = np.concatenate([np.stack([move(m @ s + origin) for s in region], axis=1) for m in frames])
            self.bonds[place] = ChargedBonds.create(table, len(charges), groups.values()), list(groups)
        for charge in CHARGES:
            for place, (_, names) in self.bonds.items():
                self.names += [f"{charge} {place}", *(f"{charge} {place} {n}" for n in names)]
        self.star = np.stack([move(s) for s in ((0, 0), (0, 2), (2, 0), (0, -2), (-2, 0))], axis=1)
        self.names += [f"{centre} {name}" for centre in (*CHARGES, "spin") for name in CLASSES]
        bits = (np.arange(16)[:, None] >> np.arange(4)) & 1
        total = bits.sum(1)
        alternating = (bits[:, 0] == bits[:, 2]) & (bits[:, 1] == bits[:, 3])
        self.classes = np.stack([(total == 2) & alternating, (total == 2) & ~alternating, total % 4 == 0, total % 2 == 1]).astype(float)

    def __call__(self, P):
        n = jnp.diagonal(P, axis1=1, axis2=2)
        m = n[1] - n[0]
        across = P.mT
        zz = m[:, None] * m - (P * across).sum(0)
        xy = -(P * across[::-1]).sum(0)
        out = [n.sum() / self.sites, (n[0] * n[1]).mean(), ((1 - n[0]) * (1 - n[1])).mean()]
        out += [corr[i, j].mean() for corr in (zz, xy) for i, j in self.pairs]
        moments = [bonds.moments(P, isotropic=self.isotropic) for bonds, _ in self.bonds.values()]
        for k in range(len(CHARGES)):
            for prob, joint in moments:
                out += [prob[k], *joint[k]]
        # The four neighbours carry one spin each: spin up on the sites of `up`, spin down on the others.
        star = P[:, self.star[:, :, None], self.star[:, None, :]]
        if self.isotropic:
            patterns = sum(w * occupation_patterns(turned(star, c)).mean(0) for c, w in AXES).reshape(32, 32)
        else:
            down, up = occupation_patterns(star)
            patterns = up.T @ down / self.sites
        first = 2 * np.arange(16)

        def centre(u, d):
            return self.classes @ patterns[first + u, 30 - first + d]

        out += [*centre(0, 0), *centre(1, 1), *(centre(1, 0) + centre(0, 1))]
        return jnp.stack(out)


@lru_cache
def observables(size, isotropic=False):
    return Observables(size, isotropic)
