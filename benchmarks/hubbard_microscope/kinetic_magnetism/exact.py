r"""Check the sampler against exact diagonalization of a 3 x 3 torus.

The odd rings of this cluster frustrate the hopping, so negative weights appear
already at high temperature. The exact side uses QuSpin in momentum
sectors and evaluates every correlation function from the occupations of the
basis states. It shares no formula with the sampler, whose chains with periodic
boundaries are extrapolated from two time steps.
"""

from functools import partial
from itertools import product
from pathlib import Path

import numpy as np

from gaussianx import experiment as ex

from observables import ACROSS, BRIDGE, CLASSES, DIAMOND, OPPOSITE, SQUARE, TURNS
from sample import Batch, grid

SIZE = 3
SITES = SIZE**2
PLACES = {"one": [(0, 0)], "axial": [(0, 0), (1, 0)], "diagonal": [(0, 0), (1, 1)]}
BONDS = {("one", SQUARE): [(1, 1), (1, 0)], ("one", DIAMOND): [(1, 0), (0, 1)], ("one", ACROSS): [(1, 0), (-1, 0)],
         ("axial", OPPOSITE): [(0, 1), (1, 1)], ("diagonal", BRIDGE): [(1, 0), (0, 1)]}


class Options(ex.Config):
    """Compare the stored runs of a plan with exact values."""

    plan: Path = Path("exact-plan.csv")
    root: Path = Path("runs/kinetic-magnetism")
    output: Path | None = None
    workers: int = 1


def index(r):
    return (r[0] % SIZE) * SIZE + r[1] % SIZE


def evaluate(down, up):
    """Observables of occupation states `(states, sites)`, averaged over translations and the point group."""
    m = up - down
    charge = {"hole": (1 - up) * (1 - down), "doublon": up * down, "spin": m**2}
    images = [partial(lambda x, g, r: index(x + g @ np.array(r)), np.array(x), g) for x in np.ndindex(SIZE, SIZE) for g in TURNS]

    def mean(kind, charges, *spins):
        out = 0.0
        for site in images:
            term = np.ones(len(m))
            for r in charges:
                term = term * charge[kind][:, site(r)]
            for r in spins:
                term = term * m[:, site(r)]
            out = out + term
        return out / len(images)

    out = {"density": (up + down).mean(1), "doublons": charge["doublon"].mean(1), "holes": charge["hole"].mean(1),
           "zz 1,0": mean("hole", [], (0, 0), (1, 0)), "zz 1,1": mean("hole", [], (0, 0), (1, 1))}
    for kind in ("hole", "doublon"):
        out |= {f"{kind} {place}": mean(kind, charges) for place, charges in PLACES.items()}
        out |= {f"{kind} {place} {bond}": mean(kind, PLACES[place], *spins) for (place, bond), spins in BONDS.items()}
    for kind in ("hole", "doublon", "spin"):
        total = dict.fromkeys(CLASSES, 0.0)
        for x in np.ndindex(SIZE, SIZE):
            ring = m[:, [index(np.array(x) + r) for r in ((0, 1), (1, 0), (0, -1), (-1, 0))]]
            single = (ring**2).prod(1) * charge[kind][:, index(x)] / SITES
            net = np.abs(ring.sum(1))
            opposite = (ring[:, 0] == ring[:, 2]) & (ring[:, 1] == ring[:, 3])
            total["alternating"] += single * ((net == 0) & opposite)
            total["split"] += single * ((net == 0) & ~opposite)
            total["single"] += single * (net == 2)
            total["aligned"] += single * (net == 4)
        out |= {f"{kind} {name}": value for name, value in total.items()}
    return out


def sector(hopping, u, betas, block):
    """Unnormalized thermal sums of one particle-number and momentum sector at zero chemical potential."""
    from quspin.operators import hamiltonian

    from gaussianx.ed import basis_occupations, build_quspin_basis

    down, up, kx, ky = block
    x, y = np.divmod(np.arange(SITES), SIZE)
    shifts = {"kx": (index((x + 1, y)), kx), "ky": (index((x, y + 1)), ky)}
    basis = build_quspin_basis(kind="fermion", n_sites=SITES, n_particles=(down, up), blocks=shifts)
    if not basis.Ns:
        return None
    hop = [[hopping[i, j], i, j] for i, j in np.argwhere(hopping)]
    static = [["+-|", hop], ["|+-", hop], ["n|n", [[u, i, i] for i in range(SITES)]]]
    checks = dict(check_symm=False, check_herm=False, check_pcon=False)
    energies, vectors = np.linalg.eigh(hamiltonian(static, [], basis=basis, dtype=np.complex128, **checks).toarray())
    weights = np.abs(vectors) ** 2 @ np.exp(-np.multiply.outer(energies - u * (down + up) / 2, betas))
    values = evaluate(*np.split(basis_occupations(basis), 2, axis=1))
    return down + up, weights.sum(0), {name: v @ weights for name, v in values.items()}


def exact(batches, workers):
    """Thermal averages for every pair of inverse temperature and chemical potential."""
    first = batches[0]
    hopping = np.zeros((SITES, SITES))
    for r in np.ndindex(SIZE, SIZE):
        for t, steps in ((1.0, ((1, 0), (0, 1))), (first.diagonal, ((1, 1), (1, -1)))):
            for d in steps:
                a, b = index(r), index(np.add(r, d))
                hopping[a, b] -= t
                hopping[b, a] -= t
    betas = sorted({b.beta for b in batches})
    blocks = sorted(product(range(SITES + 1), range(SITES + 1), range(SIZE), range(SIZE)), key=lambda b: abs(b[0] - SITES / 2) + abs(b[1] - SITES / 2))
    parts = [p for p in ex.process_map(partial(sector, hopping, first.u, np.array(betas)), blocks, workers=workers) if p]
    out = {}
    for beta, mu in {(b.beta, b.mu) for b in batches}:
        k = betas.index(beta)
        z = sum(np.exp(beta * mu * n) * w[k] for n, w, _ in parts)
        out[beta, mu] = {name: sum(np.exp(beta * mu * n) * v[name][k] for n, _, v in parts) / z for name in parts[0][2]}
    return out


def sampled(runs):
    """Pooled estimate and error from the periodic chains of several runs."""
    data = [run.load_arrays() for run in runs]
    names = list(data[0]["observable"])
    chains = np.concatenate([d["signed"][::4].mean(1) for d in data])
    value = chains[:, 1:].sum(0) / chains[:, :1].sum()
    error = (chains[:, 1:] - value * chains[:, :1]).std(0, ddof=1) / np.sqrt(len(chains)) / abs(chains[:, 0].mean())
    return chains[:, 0].mean(), dict(zip(names[1:], zip(value, error)))


def main(options: Options):
    batches = list(grid(options.plan))
    runs = ex.sweep(batches, _missing, root=options.root)
    reference = exact(batches, options.workers)
    rows = []
    for (beta, mu), values in sorted(reference.items()):
        steps = sorted({b.dt for b in batches if (b.beta, b.mu) == (beta, mu)})
        (a, b) = steps
        found = [sampled([r for r, c in zip(runs, batches) if (c.beta, c.mu, c.dt) == (beta, mu, dt)]) for dt in steps]
        for name, value in values.items():
            (x, dx), (y, dy) = (f[1][name] for f in found)
            w = b**2 / (b**2 - a**2)
            rows.append({"beta": beta, "mu": mu, "observable": name, "exact": value, "extrapolated": w * x + (1 - w) * y,
                         "error": np.hypot(w * dx, (1 - w) * dy), "finest": x, "finest_error": dx, "coarse": y, "coarse_error": dy,
                         "sign": found[0][0]})
    pulls = np.array([(r["extrapolated"] - r["exact"]) / r["error"] for r in rows])
    print(f"{len(rows)} values: chi-square per value {np.mean(pulls**2):.2f}, largest deviation {np.abs(pulls).max():.1f} standard errors")
    if options.output:
        ex.write_rows(options.output, rows)


def _missing(batch: Batch, run):
    raise RuntimeError(f"Run sample.py for {batch} first.")


if __name__ == "__main__":
    ex.run_cli(Options, main)
