"""Fig. 1(a) at ν = 0.60: three boundary criteria on fixed-temperature cuts."""

from functools import partial
from itertools import pairwise
from pathlib import Path

import jax
import jax.numpy as jnp
import pandas as pd
import tyro

from benchmarks.temperature.cuts import T0, seeds
from gaussianx import solvers
from gaussianx.experiment import process_map
from gaussianx.models import holstein
from gaussianx.models.holstein import branch
from gaussianx.models.holstein import two_sublattice as two
from gaussianx.observable import coexistence

HERE = Path(__file__).parent
NU = 0.60
G_TOP, G_LOW, DG = 5.0, 3.6, 0.05
# Seed histories, not labels of the returned roots: 'o' families start with
# both orders at strong coupling, 'u' families start as uniform superconductors.
FAMILIES = {"o59": 0.59, "o60": NU, "u59": 0.59, "u60": NU}
COLUMNS = (
    "g_increment",
    "order_59",
    "order_60",
    "g_checkerboard",
    "g_tangent",
    "mu",
    "nu_CDW",
    "rho_CDW",
    "order_uniform",
    "chi_CDW",
    "chi_uniform",
    "K_uniform",
    "pair_probe",
    "abs_dOmega",
)
stiffness = jax.jit(two.density_stiffness)


def is_uniform(name):
    return name[0] == "u"


def anchor(size):
    """Mixed and uniform roots at g = 5, T = 0.2 for both fillings."""
    model = holstein.nearest_neighbor((size, size), 10.0, G_TOP)
    mixed, uniform = seeds(model)
    return model, {
        name: branch.root(
            uniform if is_uniform(name) else mixed,
            model,
            T0,
            nu,
            uniform=is_uniform(name),
        )[0]
        for name, nu in FAMILIES.items()
    }


def move(roots, model, T, to):
    """Continue the four families independently along a segment in (g, T)."""
    return {
        name: branch.follow(
            x, model, T, FAMILIES[name], to, uniform=is_uniform(name)
        )[0]
        for name, x in roots.items()
    }


def spine(size, temperatures):
    """Yield (T, roots) at g = 5, cooling and then heating from the anchor."""
    model, start = anchor(size)
    for path in (
        sorted((t for t in temperatures if t <= T0), reverse=True),
        sorted(t for t in temperatures if t > T0),
    ):
        roots, last = start, T0
        for T in path:
            roots = move(roots, model, last, (G_TOP, T))
            last = T
            yield T, jax.device_get(roots)


def increment(at, g):
    """μ(0.60) − μ(0.59) between the lower-f tracked roots, and their orders."""
    left, right = (
        min((at("o" + n, g)[1], at("u" + n, g)[1]), key=lambda r: r["free_energy"])
        for n in ("59", "60")
    )
    return right["mu"] - left["mu"], branch.order(left), branch.order(right)


def checkerboard(x, row, model, T):
    """Inverse staggered response ∂b/∂r of a uniform root at its own density."""
    mu, density = jnp.full(2, x[1]), jnp.full(2, row["filling"])
    K, errors, ok = jax.device_get(stiffness(x[0], model, T, mu, density))
    if not ok.all():
        raise RuntimeError(f"Invalid tangent at g={model.g} {T=}: {errors=}")
    return float(K[1, 1])


def charge(model, T, mu):
    """Charge-ordered root without pairing at free filling, or None."""
    seed = two.initial_state(model, mu, pairing=0.0, staggered=1.0)
    try:
        x, row = branch.root(
            (branch.warm_start(seed, model, T, mu), mu), model, T, mu, coordinate="mu"
        )
    except RuntimeError:
        return None
    return (x, row) if branch.order(row) == "CDW" and row["filling"] < NU else None


def point(row):
    return row["filling"], row["free_energy"]


def mismatch(mu, charge_row, uniform_row):
    """Ω_uniform − Ω_CDW at the chemical potential of the uniform root."""
    c, u = (
        coexistence.grand_potential(mu, *point(r)) for r in (charge_row, uniform_row)
    )
    return u - c


def pairing_probe(x, model, T):
    """Fraction of a seeded onsite pair field left after 300 damped updates."""
    state, mu = x
    seeded = two.State(state.h, state.Delta + 0.05 * jnp.eye(2), state.K_p, state.lam)
    before, after = (
        branch.measure((s, mu), model, T)["Delta_0"]
        for s in (seeded, branch.warm_start(seeded, model, T, mu, 300))
    )
    return after / before


class Cut:
    """Roots of the four families on a grid in g at fixed temperature.

    Evaluate a scalar criterion as `evaluate(at, g)`, where `at(name, g)`
    returns the root and measurements of one family. None means that the
    criterion is undefined there.
    """

    def __init__(self, size, T, roots):
        self.T = T
        self.model = holstein.nearest_neighbor((size, size), 10.0, G_TOP)
        self.couplings = [
            round(G_TOP - i * DG, 10) for i in range(round((G_TOP - G_LOW) / DG) + 1)
        ]
        self.lost, self.residual, self._known = [], [], {}
        self.nodes = [
            {k: (x, branch.measure(x, self.model, T)) for k, x in roots.items()}
        ]
        for i, g in enumerate(self.couplings[1:]):
            self.nodes.append({name: self._below(i, name, g) for name in FAMILIES})

    def at_coupling(self, g):
        return self.model._replace(g=g)

    def _below(self, i, name, g):
        """Continue one family from node i to a smaller coupling."""
        if (i, name, g) not in self._known:
            start, model = self.nodes[i][name][0], self.at_coupling(self.couplings[i])
            try:
                x, _, row = branch.follow(
                    start,
                    model,
                    self.T,
                    FAMILIES[name],
                    (g, self.T),
                    uniform=is_uniform(name),
                )
            except RuntimeError:
                if is_uniform(name):
                    raise
                # Newton stalls where an ordered family merges into the uniform
                # one. Record the loss and use the uniform root from there on.
                self.lost.append((name, g))
                x, row = self._below(i, "u" + name[1:], g)
            self.residual.append(row["residual"])
            self._known[i, name, g] = x, row
        return self._known[i, name, g]

    def zero(self, evaluate, *, edge=False):
        """Return (at, bracket) for the only sign change on the grid, or None.

        With `edge`, also search a cell at whose lower end the criterion is
        undefined, by bisection down to 1e-7 in g.
        """
        values = [
            evaluate(lambda name, g, node=node: node[name], g)
            for g, node in zip(self.couplings, self.nodes, strict=True)
        ]
        found = [
            i
            for i, (a, b) in enumerate(pairwise(values))
            if a is not None and b is not None and a * b < 0
        ]
        if len(found) > 1:
            raise RuntimeError(f"{len(found)} sign changes at T={self.T}: {values}")
        if found:
            i = found[0]
            return partial(self._below, i), (self.couplings[i + 1], self.couplings[i])
        if edge:
            for i, (a, b) in enumerate(pairwise(values)):
                if a is not None and b is None:
                    at = partial(self._below, i)
                    lo, hi = self.couplings[i + 1], self.couplings[i]
                    while hi - lo > 1e-7:
                        mid = (lo + hi) / 2
                        value = evaluate(at, mid)
                        if value is None:
                            lo = mid
                        elif value * a > 0:
                            hi = mid
                        else:
                            return at, (mid, hi)
        return None


def zero(criterion, bracket):
    """Zero in g of a criterion on continued roots.

    The continuation caches its roots, halves its step on a failed search
    and replaces a lost family, so the criterion runs on the host as a callback.
    """
    return solvers.zero(solvers.host(criterion), *bracket, xtol=1e-9)[0]


@jax.enable_x64()
def tooth(size, start):
    """Locate the three criteria in g on the cut from g = 5 down to 3.6."""
    T, roots = start
    cut = Cut(size, T, roots)
    row = {"T": T, "size": size} | dict.fromkeys(COLUMNS)

    if found := cut.zero(lambda at, g: increment(at, g)[0]):
        at, bracket = found
        g = zero(lambda g: increment(at, g)[0], bracket)
        if any(bracket[0] <= lost <= bracket[1] for _, lost in cut.lost):
            raise RuntimeError(f"Lost an ordered family beside the zero: {T=} {g=}")
        row["g_increment"] = g
        row["order_59"], row["order_60"] = increment(at, g)[1:]

    def soft(at, g):
        return checkerboard(*at("u60", g), cut.at_coupling(g), T)

    if T and (found := cut.zero(soft)):
        at, bracket = found
        row["g_checkerboard"] = zero(partial(soft, at), bracket)

    def ends(at, g):
        """A charge-ordered root at the μ of the uniform root at ν = 0.60."""
        u = at("u60", g)
        c = charge(cut.at_coupling(g), T, u[1]["mu"])
        return None if c is None else (c, u)

    def gap(at, g):
        found = ends(at, g)
        if found is None:
            return None
        (_, charge_row), (_, uniform_row) = found
        return mismatch(uniform_row["mu"], charge_row, uniform_row)

    if found := cut.zero(gap, edge=True):
        at, bracket = found

        def phases(g):
            c, u = ends(at, g)
            return u[1]["mu"], point(c[1]), point(u[1])

        g, line = coexistence.endpoint(
            solvers.host(phases, (0.0, *coexistence.PAIR)), bracket, xtol=1e-11
        )
        c, u = ends(at, g)
        model = cut.at_coupling(g)

        def reoptimized(mu):
            pair = [
                branch.root(x, model, T, mu, coordinate="mu")[1] for x in (c[0], u[0])
            ]
            if [branch.order(p) for p in pair] != [
                branch.order(r) for r in (c[1], u[1])
            ]:
                raise RuntimeError(f"Changed order at {g=} {T=} {mu=}: {pair}")
            cut.residual.extend(p["residual"] for p in pair)
            return tuple(point(p) for p in pair)

        chi = coexistence.responses(
            solvers.host(reoptimized, coexistence.PAIR), line, 2e-5
        )
        row |= {
            "g_tangent": g,
            "mu": line.mu,
            "nu_CDW": line.filling_a,
            "rho_CDW": c[1]["rho_s"],
            "order_uniform": branch.order(u[1]),
            "chi_CDW": chi[0],
            "chi_uniform": chi[1],
            "K_uniform": checkerboard(*u, model, T) if T else None,
            "pair_probe": pairing_probe(c[0], model, T),
            "abs_dOmega": abs(mismatch(line.mu, c[1], u[1])),
        }
    return row | {
        "lost": " ".join(f"{name}@{g:.5f}" for name, g in cut.lost),
        "max_residual": max(cut.residual),
    }


def run(size, temperatures, jobs):
    """Continue the g = 5 roots in T and solve each cut in a worker process."""
    rows = process_map(partial(tooth, size), spine(size, temperatures), workers=jobs)
    return sorted(rows, key=lambda r: r["T"])


def blue_temperatures():
    return set(pd.read_csv(HERE / "fig1_blue.csv")["T_t"].abs().round(4))


def write(path, rows):
    pd.DataFrame(rows).to_csv(path, index=False, lineterminator="\n")


@jax.enable_x64()
def main(jobs: int = 1, sizes: tuple[int, ...] = ()):
    """Scan the three criteria.

    Args:
        jobs: Worker processes.
        sizes: Even lattice lengths for a size control at three temperatures,
            in place of the 50 × 50 scan.
    """
    if sizes:
        rows = [row for size in sizes for row in run(size, (0.2, 0.5, 0.8), jobs)]
        write(HERE / "sizes.csv", rows)
    else:
        grid = {round(0.02 * i, 2) for i in range(52)}
        write(HERE / "criteria.csv", run(50, grid | blue_temperatures(), jobs))


if __name__ == "__main__":
    tyro.cli(main)
