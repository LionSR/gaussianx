"""Lines of the phase diagram: Figs. 2 and S3 of `arXiv:2108.13730v2`, and the domain walls of Fig. S6."""

from collections.abc import Sequence
from functools import partial
from itertools import pairwise
from pathlib import Path

from compute_2108_figures import lowest
import numpy as np
import pandas as pd
import solve
import xarray as xr

from gaussianx import solvers
from gaussianx.experiment import Config, Run

HERE = Path(__file__).resolve().parent
THRESHOLD = 0.2  # of the imbalance and of the density wave, which are at most one
MAX_STEPS = 1000  # 2000 more steps lowered the total energies of four localized states by at most 5e-6.


def orders(density: np.ndarray) -> tuple[float, float, int]:
    """Imbalance between the halves of the chain, and the amplitude and period of the strongest density wave.

    Both are divided by the number of spins. The imbalance is the difference between the numbers of spins in the two
    halves. A wave of period d has the amplitude |A_left| + |A_right|, where A = Σ_n exp(2πi n/d) ⟨n⟩ runs over one half
    of the chain. The halves are summed separately because their waves can have opposite signs. For d = 2 and equal
    signs this is the staggered density (S38) in units of the mean density.
    """
    halves, spins = density.reshape(2, -1), density.sum()
    site = np.arange(halves.shape[1])
    waves = {d: abs(halves @ np.exp(2j * np.pi * site / d)).sum() / spins for d in (4, 3, 2)}
    period = max(waves, key=waves.get)
    left, right = halves.sum(axis=1)
    return abs(left - right) / spins, waves[period], period


def phase(density: np.ndarray) -> str:
    """Phase of Fig. 2, where `uniform` stands for SC.

    A wave of N_e spins with period d fills d N_e sites: the whole chain in the CDW, and one half in the pCDW, which has
    d = 2 at quarter filling. There the wave of period 3, which the paper does not mention, leaves a quarter empty.
    """
    imbalance, wave, period = orders(density)
    if wave <= THRESHOLD:
        return "PS" if imbalance > THRESHOLD else "uniform"
    if period == round(density.size / density.sum()):
        return "CDW"
    return "pCDW" if period == 2 else f"period {period}"


class Line(Config):
    """Lowest states along F_z at one elasticity ξ.

    Where the phase differs between two of the `couplings`, points are added until the change is known within
    `resolution`. Several stationary states compete near a transition, and `solve.start` may miss the lowest one.
    So the state of every point is also a start for the points next to it.
    """

    N: int
    N_e: int
    xi: float
    couplings: tuple[float, ...] = (0.9, 1.1, 1.35, 1.65, 2.0, 2.5, 3.1, 3.7, 4.2)
    paired: bool = False
    resolution: float = 0.02

    def starts(self, F_z: float) -> list:
        """One for every spacing, or for paired spins one for each energy that Slater states reach from these."""
        H = solve.model(self.N, self.xi, F_z)
        starts = [solve.start(H, self.N_e, spacing) for spacing in range(1, self.N // self.N_e + 1)]
        if not self.paired:
            return starts
        slater = [solve.minimize(H, state, max_steps=MAX_STEPS) for state in starts]
        return [*map(solve.paired, {round(float(r.objective), 3): r.value for r in slater}.values())]

    def compute(self, run: Run) -> tuple[dict, dict]:
        found, seen = {}, {}  # the lowest state so far for every F_z, and its observables

        def neighbors(F_z):
            order = sorted({F_z, *found})
            k = order.index(F_z)
            return [*order[max(k - 1, 0) : k], *order[k + 1 : k + 2]]

        def reach(F_z, starts):
            """Minimize from these states. A state of lower energy than before is a new start for the neighbors."""
            H = solve.model(self.N, self.xi, F_z)
            minimize = partial(solve.minimize_paired, N_e=self.N_e) if self.paired else solve.minimize
            best = solvers.lowest([minimize(H, state, max_steps=MAX_STEPS) for state in starts])
            if F_z in found and not best.objective < found[F_z].objective - 1e-4:
                return
            found[F_z] = best
            seen[F_z] = {key: np.asarray(value) for key, value in solve.observables(H, best.value).items()}
            for other in neighbors(F_z):
                if found[F_z] is best:  # otherwise a better state came back and has been passed on already
                    reach(other, [best.value])

        def add(F_z):
            reach(F_z, [*self.starts(F_z), *(found[other].value for other in neighbors(F_z))])

        def changes():
            """Neighboring points in different phases that are farther apart than the resolution."""
            phases = {F_z: phase(s["density"]) for F_z, s in seen.items()}
            return [(a, b) for a, b in pairwise(sorted(seen)) if phases[a] != phases[b] and b - a > self.resolution]

        for F_z in self.couplings:
            add(F_z)
        while intervals := changes():
            for low, high in intervals:
                add(round((low + high) / 2, 4))
        order = sorted(found)
        density, pairs = (np.stack([seen[F_z][key] for F_z in order]) for key in ("density", "pairs"))
        arrays = {
            "F_z": np.array(order),
            "energy": np.array([found[F_z].objective for F_z in order]),
            "residual": np.array([found[F_z].residual for F_z in order]),
            "converged": np.array([found[F_z].converged for F_z in order]),
            "density": density,
            "number_variance": np.sum(pairs - density[:, :, None] * density[:, None], axis=(1, 2)),
        }
        return {"points": len(order)}, arrays


def phase_diagram(runs: Sequence[Run]) -> pd.DataFrame:
    """Every point of the lines with its energy per 2N, order parameters and phase."""
    frames = []
    for run in runs:
        config, arrays = run.config, run.load_arrays()
        density = arrays.pop("density")
        imbalance, wave, period = zip(*map(orders, density))
        frame = pd.DataFrame(
            {**arrays, "imbalance": imbalance, "wave": wave, "period": period, "phase": [*map(phase, density)]}
        )
        frame["energy"] /= 2 * config.N
        settings = {"N": config.N, "N_e": config.N_e, "xi": config.xi, "paired": config.paired}
        frames.append(frame.rename(columns={"energy": "energy_per_2N"}).assign(**settings))
    table = pd.concat(frames, ignore_index=True)
    return table[["N", "N_e", "xi", "paired", *table.columns.difference(["N", "N_e", "xi", "paired"], sort=False)]]


def energies(runs: Sequence[Run]) -> pd.DataFrame:
    """The points of Fig. S3 with the published energies, which are read from the figure."""
    published = pd.read_csv(HERE / "s3.csv")[["xi", "F_z", "E_NGS_published", "E_DMRG_published"]]
    return phase_diagram(runs).merge(published, on=["xi", "F_z"], validate="many_to_one")


def boundaries(runs: Sequence[Run]) -> pd.DataFrame:
    """Changes of the phase along F_z: the midpoint of the last interval and its half width."""
    rows = []
    for (N, N_e, xi, paired), line in phase_diagram(runs).groupby(["N", "N_e", "xi", "paired"]):
        for (_, a), (_, b) in pairwise(line.iterrows()):
            if a["phase"] != b["phase"]:
                F_z, half = (a["F_z"] + b["F_z"]) / 2, (b["F_z"] - a["F_z"]) / 2
                ends = (a["imbalance"], b["imbalance"], a["converged"] and b["converged"])
                rows.append((N, N_e, xi, paired, a["phase"], b["phase"], F_z, half, *ends))
    columns = ["N", "N_e", "xi", "paired", "below", "above", "F_z", "half_width"]
    return pd.DataFrame(rows, columns=[*columns, "imbalance_below", "imbalance_above", "converged"])


def domain_walls(points: Sequence[Sequence[Run]]) -> pd.DataFrame:
    """Width of the wall between the phases: S46 in squared sites, its root, and the sum of 1 − |⟨σᶻ⟩|."""
    rows = []
    for row, arrays in map(lowest, points):
        weight = 1 - abs(2 * arrays["density"] - 1)
        site = np.arange(len(weight))
        center = np.average(site, weights=weight)
        second = np.sum((site - center) ** 2 * weight) / 2
        widths = {"W_S46": second, "W_root": np.sqrt(second), "W_sum": weight.sum()}
        kept = {key: row[key] for key in ("N", "F_z", "energy_per_2N", "residual", "converged")}
        rows.append({**kept, "imbalance": orders(arrays["density"])[0], **widths})
    return pd.DataFrame(rows)


def wall_profiles(points: Sequence[Sequence[Run]]) -> xr.Dataset:
    """Densities across the domain wall, from the empty to the filled side."""
    found = [lowest(runs) for runs in points]
    density = [n if n[0] < n[-1] else n[::-1] for n in (arrays["density"] for _, arrays in found)]
    return xr.Dataset({"density": (("F_z", "site"), np.stack(density))}, {"F_z": [row["F_z"] for row, _ in found]})
