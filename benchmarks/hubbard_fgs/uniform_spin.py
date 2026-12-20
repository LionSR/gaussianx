r"""Sharp bound at constant spin expectation in the dual of Fig. 6(c).

The spin vector is constant in the repulsive frame. Its direction is free.
The physical constraints concern mean populations in the attractive frame.
The comparison uses energies per site with hopping one. The adjoining
README proves the reduction to the kinetic energies of two Fermi seas.
"""

from __future__ import annotations

from fractions import Fraction
from itertools import accumulate, product
from math import isqrt
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from gaussianx.experiment import read_rows, write_rows
from gaussianx.gaussian import fermions
from gaussianx.lattice import PeriodicLattice
from gaussianx.models import hubbard_fgs as hf
from gaussianx.operator import Hubbard
from gaussianx.vqs import FermionGaussian

OUT = Path(__file__).parent
SHAPE = (10, 10)
V = 100
SCALE = 10**16


def enclose(a, b):
    """Enclose (a + b sqrt(5))/2 in units of 1/(2 SCALE)."""
    x = a * SCALE + b * isqrt(5 * SCALE**2)
    return x + min(0, b), x + max(0, b)


def kinetic():
    """Sorted one-spin levels and bounds for their cumulative sums."""
    half = [(-4, 0), (-1, -1), (1, -1), (-1, 1), (1, 1), (4, 0)]
    chain = half + half[-2:0:-1]
    levels = [(a + c, b + d) for (a, b), (c, d) in product(chain, repeat=2)]
    levels.sort(key=lambda pair: enclose(*pair))
    endpoints = [enclose(*p) for p in levels]
    assert all(x == y or x[1] < y[0] for x, y in zip(endpoints, endpoints[1:]))
    return levels, [list(accumulate(values, initial=0)) for values in zip(*endpoints)]


def band_energy(kin, n, g, j):
    """Attractive total energy of the two filled sets of orbitals."""
    interaction = (2 * SCALE // V) * g * (n * (V - n) + j**2)
    return tuple(k[n + j] + k[n - j] - interaction for k in kin)


def bound(kin, n, g):
    """Minimize over magnetizations. Keep the smaller one in a tie."""
    intervals = [band_energy(kin, n, g, j) for j in range(n + 1)]
    j = min(range(n + 1), key=lambda i: intervals[i][1])
    low = min(pair[0] for pair in intervals)
    high = intervals[j][1]
    return j, *rounded(low, high)


def rounded(low, high, sites=V):
    """Round bounds on the total energy outwards to 12 places per site."""
    unit = 2 * SCALE * sites // 10**12
    return Fraction(low // unit, 10**12), Fraction(-(-high // unit), 10**12)


def promotions(levels, n, j):
    """First and subsequent positive costs for fixed band populations.

    A change of occupations is a sum of promotions across the Fermi
    level. A zero cost comes only from identical pairs (a,b), since
    sqrt(5) is irrational. Retain one representative of each cost.
    """
    moves = {}
    for spin, count in ((1, n + j), (-1, n - j)):
        for i, k in product(range(count), range(count, V)):
            a, b = levels[i]
            c, d = levels[k]
            if (a, b) == (c, d):
                continue
            cost = enclose(c - a, d - b)
            assert cost[0] > 0
            moves.setdefault(cost, (spin, i, k))
    costs = sorted(moves)
    assert all(x[1] < y[0] for x, y in zip(costs, costs[1:]))
    first, second = costs[:2]
    # Either one positive promotion of a higher cost, or at least two.
    return first, min(2 * first[0], second[0]), moves[first]


def stationary(kin, levels, published):
    """Test the two unexplained readings at 13 particles per spin.

    In a stationary determinant with constant charge and spin, the
    occupied orbitals span an invariant subspace of the uniform Hartree
    Hamiltonian. See the README for the argument at a degenerate level.
    """
    n = 13
    rows, points = [], []
    scale = 2 * SCALE * V
    for g in (10, 11):
        r = published[n, g]
        y, dy = Fraction(r["published"]), Fraction(r["reading"])
        for j in range(n + 1):
            lo, hi = band_energy(kin, n, g, j)
            if lo > scale * (y + dy):
                continue
            assert hi < scale * (y - dy)
            (a, b), higher, move = promotions(levels, n, j)
            assert lo + higher > scale * (y + dy)
            if n - j == 1:
                # The sole minority particle cannot leave k=0.
                cost = enclose(*(v - u for u, v in zip(levels[0], levels[1])))
                assert lo + cost[0] > scale * (y + dy)
            fits = scale * (y - dy) <= lo + a <= hi + b <= scale * (y + dy)
            if not fits:
                assert hi + b < scale * (y - dy) or lo + a > scale * (y + dy)
            floor = rounded(lo, hi)
            first = rounded(lo + a, hi + b)
            cost = rounded(a, b, sites=1)
            spin, i, k = move
            points.append((n, g, j, spin, i, k))
            rows.append(
                dict(
                    U=-g,
                    n=n,
                    j=j,
                    published=r["published"],
                    reading=r["reading"],
                    filled_lower_per_site=float(floor[0]),
                    filled_upper_per_site=float(floor[1]),
                    promotion="majority" if spin == 1 else "minority",
                    hole_rank=i + 1,
                    particle_rank=k + 1,
                    first_cost_lower=float(cost[0]),
                    first_cost_upper=float(cost[1]),
                    next_cost_at_least=float(rounded(higher, higher, sites=1)[0]),
                    first_lower_per_site=float(first[0]),
                    first_upper_per_site=float(first[1]),
                    first_agrees=fits,
                )
            )
    assert [(r["U"], r["j"]) for r in rows] == [
        (-10, 8),
        (-11, 8),
        (-11, 12),
        (-11, 13),
    ]
    assert [r["first_agrees"] for r in rows] == [False, False, False, True]
    return points, rows


def direct(points):
    """Realize the determinants with plane waves and invert the particle–hole map."""
    lattice = PeriodicLattice.hypercube(SHAPE)
    h = lattice.hopping_matrix()
    orbitals = lattice.F_qr[jnp.argsort(lattice.dispersion())].T.conj()

    def check(point):
        n, g, j, spin, i, k = point
        rank = jnp.arange(V)

        def density(count, sign):
            select = rank < count
            promoted = (select & (rank != i)) | (rank == k)
            filled = jnp.where(sign == spin, promoted, select)
            return (orbitals.conj() * filled) @ orbitals.T

        # The unrotated determinant has spin populations n+j, n-j.
        zero = jnp.zeros_like(orbitals)
        C = jnp.block([[density(n + j, 1), zero], [zero, density(n - j, -1)]])
        rep = FermionGaussian.from_density(C)
        tilted = hf.align_spin_sz_zero(rep)
        att = hf.partial_particle_hole_state(tilted, SHAPE)
        obs = hf.hubbard_fgs_observables(att, h, -g)
        H = Hubbard(h, g)
        _, cov = fermions.density_correlations(att.Gamma_f)
        sign = jnp.repeat(jnp.array([1.0, -1.0]), V)
        return dict(
            var_difference=sign @ cov @ sign,
            var_sum=cov.sum(),
            real_space=obs.energy_per_site,
            repulsive_shifted=(H.energy(rep) - g * n) / V,
            rho_up=obs.rho_up,
            rho_dn=obs.rho_dn,
            unrotated_up=jnp.diag(C[V:, V:]).real.mean(),
            flow_residual=jnp.max(jnp.abs(tilted.imaginary_time_rhs(H).Gamma_f)),
        )

    @jax.jit
    def calculate(grid):
        return jax.lax.map(check, grid)

    return jax.device_get(calculate(jnp.asarray(points, dtype=float)))


def compare(folder=OUT):
    levels, kin = kinetic()
    data = read_rows(folder / "published_2308_06700.csv")
    published = {
        (V * Fraction(r["rho"]), -Fraction(r["U"])): r
        for r in data
        if r["panel"] == "6c" and r["method"] == "FGS"
    }
    points, rows = [], []
    for n, g in product((5, 13, 25, 50), range(13)):
        j, low, high = bound(kin, n, g)
        r = published[n, g]
        y, dy = Fraction(r["published"]), Fraction(r["reading"])
        points.append((n, g, j, 0, 0, 0))
        rows.append(
            dict(
                U=-g,
                n=n,
                j=j,
                lower=float(low),
                upper=float(high),
                published=r["published"],
                reading=r["reading"],
                above_uniform=float(max(0, y - dy - high)),
                below_uniform=float(max(0, low - y - dy)),
            )
        )
    assert len(rows) == len(published)
    moves, excited = stationary(kin, levels, published)
    with jax.enable_x64():
        results = direct(points + moves)
    for i, row in enumerate(rows + excited):
        row.update({name: float(values[i]) for name, values in results.items()})
        lo, hi = (
            ("lower", "upper")
            if i < len(rows)
            else ("first_lower_per_site", "first_upper_per_site")
        )
        for name in ("real_space", "repulsive_shifted"):
            assert row[lo] - 1e-13 <= row[name] <= row[hi] + 1e-13
        assert abs(row["var_difference"]) < 1e-11
        rho = row["n"] / V
        assert abs(row["rho_up"] - rho) < 1e-13
        assert abs(row["rho_dn"] - (1 - rho)) < 1e-13
        assert row["flow_residual"] < 1e-12
        if row["j"]:
            assert abs(row["unrotated_up"] - rho) > 0.009
    assert abs(excited[-1]["var_sum"] - 26) < 1e-11
    write_rows(
        folder / "2308_06700_uniform_excitations.csv", excited, lineterminator="\n"
    )
    write_rows(folder / "2308_06700_uniform_spin.csv", rows, lineterminator="\n")


if __name__ == "__main__":
    compare()
