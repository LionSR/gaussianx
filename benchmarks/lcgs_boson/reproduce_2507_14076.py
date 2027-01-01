"""Reproduce the figures of Tosca, Carnazza, Giacomelli and Ciuti, arXiv:2507.14076v2, on driven cavities with losses.

The state is a sum of Gaussian Wigner functions whose parameters follow the Lindblad equation projected onto these sums
(`gaussianx.models.wigner_vmg`). One cavity, a ring of three cavities and lattices of at most 5 x 5 cavities are
compared with exact results.
"""

from functools import partial
import math
from pathlib import Path

from exact_lattices import stationary_state
from figures_2507 import FIGURES
import jax.numpy as jnp
import numpy as np
import pandas as pd
import qutip
from scipy.optimize import minimize_scalar
import xarray as xr

from gaussianx.experiment import Config, SweepOptions, draw_figures, make_files, read_data, records, run_cli
from gaussianx.models.wigner_vmg import KerrLatticeSpec, evolve_wigner_vmg
from gaussianx.vqs import WignerGaussianSum

HERE = Path(__file__).resolve().parent
DATA = HERE / "data_2507" / "figures"
GRID = np.linspace(-4, 4, 161)  # positions and momenta of Fig. 2


def near_vacuum(n_modes: int, pairs: int, seed: int, *, displaced=False, correlated=False) -> WignerGaussianSum:
    """Gaussians with random parameters close to those of the vacuum, in the ranges of Appendix D.

    The displaced start has about half of the displacements stated there, which gives the published number of bosons
    at t = 0.
    """
    rng = np.random.default_rng(seed)
    if displaced:
        centre, width, squeezing = (0.0623, 0.0673), (1.6e-5, 1.4e-4), 1e-2
    else:
        centre, width, squeezing = (0.0, 1e-3), (1e-5, 1e-3), 1e-4
    if correlated:  # factors L of the covariances L^T L
        noise = rng.uniform(0, squeezing, (pairs, 1, 2 * n_modes))
        covariances = math.sqrt(0.5) * np.eye(2 * n_modes) * (1 + noise)
    else:  # size and angle of the squeezing of every mode
        covariances = rng.uniform(0, squeezing, (pairs, 2, n_modes))
    return WignerGaussianSum(
        c=jnp.full(pairs, 0.5 / pairs, float),
        alpha=jnp.asarray(rng.uniform(*centre, (pairs, 2 * n_modes))),
        beta=jnp.asarray(rng.uniform(*width, (pairs, 2 * n_modes))),
        cov_params=jnp.asarray(covariances),
        cov_kind="cholesky" if correlated else "squeezed",
        even_parity=True,
        min_eig=0.0,
    )


def observe(state: WignerGaussianSum):
    """Bosons per cavity, parity, trace, and the coherence between neighbours divided by the bosons per cavity."""
    values = state.observables()
    n = values["n_mean"]
    return jnp.stack([n, values["parity"], values["trace"], jnp.mean(jnp.diag(jnp.roll(values["g1"].real, -1, 1))) / n])


def evolution(
    run, state, spec, t_final: float, *, part: float, saves: int, reg: float, rtol: float, max_steps: int = 20_000
) -> dict[str, np.ndarray]:
    """Observables at `saves` times per unit of time, the parameters at the end, and the shift used in every part.

    The evolution is saved after every `part` of the time, from which a stopped run continues. The steps have adaptive
    lengths. Every part begins with the shift `reg` and is repeated with ten times larger shifts until it needs at
    most `max_steps` of them.
    """
    n, parts = round(part * saves), round(t_final / part)
    options = {"relative_reg": False, "integrator": "tsit5", "dt": 1e-3, "rtol": rtol, "atol": 1e-2 * rtol}
    options |= {"t_final": part, "n_save": n, "observe": observe, "max_steps": max_steps, "throw": False}

    def advance(carry):
        k, state, values, shifts = carry
        for shift in reg * 10.0 ** np.arange(8):
            final, _, new = evolve_wigner_vmg(state, spec, reg=shift, **options)
            if jnp.isfinite(new).all():
                return k + 1, final, values.at[int(k) * n : (int(k) + 1) * n + 1].set(new), shifts.at[int(k)].set(shift)
        raise RuntimeError(f"Part {int(k) + 1} of {parts} needs more than {max_steps} steps with every shift.")

    start = jnp.asarray(0), state, jnp.full((parts * n + 1, 4), jnp.nan), jnp.full(parts, jnp.nan)
    _, state, values, shifts = run.checkpointed(start, advance, lambda carry: int(carry[0]) == parts)
    arrays = dict(zip(("n", "parity", "trace", "g1"), np.asarray(values).T, strict=True))
    arrays |= {"parameters": np.asarray(state.pack_per_component()), "shifts": np.asarray(shifts)}
    return {"t": np.linspace(0, t_final, len(values))} | arrays


def late_means(arrays: dict, *names: str) -> dict[str, float]:
    """Means over the last quarter of an evolution, and the largest shift that it needed."""
    late = arrays["t"] >= 0.75 * arrays["t"][-1]
    return {name: arrays[name][late].mean() for name in names} | {"largest_reg": arrays["shifts"].max()}


class OneCavity(Config):
    """Parameters of one cavity with the drive G = (1 + i) * `drive`."""

    U: float
    drive: float
    Delta: float
    gamma: float
    eta: float
    t_final: float

    @property
    def spec(self) -> KerrLatticeSpec:
        G = self.drive * (1 + 1j)
        return KerrLatticeSpec(n_modes=1, U=self.U, Delta=self.Delta, G=G, gamma=self.gamma, eta=self.eta)


class ExactCavity(OneCavity):
    """Evolution from the vacuum in a Fock space of `states` states, and the Wigner function at the end."""

    states: int = 100

    def compute(self, run):
        a, t = qutip.destroy(self.states), np.linspace(0, self.t_final, 101)
        H, jumps = self.spec.lindblad_operators([a])
        observables = [a.dag() * a, qutip.qdiags((-1.0) ** np.arange(self.states))]
        options = {"method": "vern7", "rtol": 1e-8, "atol": 1e-10, "nsteps": 10**6, "store_final_state": True}
        found = qutip.mesolve(H, qutip.fock_dm(self.states, 0), t, jumps, e_ops=observables, options=options)
        wigner = qutip.wigner(found.final_state, GRID, GRID, g=math.sqrt(2))
        last = abs(found.final_state[-1, -1])
        return {"last_state": last}, {"t": t, "n": found.expect[0], "parity": found.expect[1], "wigner": wigner}


class Cavity(OneCavity):
    """Evolution from a start next to the vacuum as a sum of 2 * `pairs` Gaussians."""

    pairs: int
    reg: float
    rtol: float = 1e-5
    seed: int = 0

    def compute(self, run):
        state = near_vacuum(1, self.pairs, self.seed)
        times = {"part": self.t_final / 5, "saves": round(100 / self.t_final)}
        arrays = evolution(run, state, self.spec, self.t_final, reg=self.reg, rtol=self.rtol, **times)
        final = state.unpack_per_component(jnp.asarray(arrays["parameters"]))
        return {"trace": arrays["trace"][-1]}, arrays | {"wigner": final.eval_grid(GRID, GRID)}


def ring(kappa: float, G: float) -> KerrLatticeSpec:
    """Three cavities, where neighbouring ones also lose photons into a common bath with the rate kappa."""
    return KerrLatticeSpec.nonlocal_ring(3, U=10.0, G=G, gamma=1.0, eta=1.0, kappa=kappa)


class ExactRing(Config):
    """Stationary state of the ring with at most `photons` photons."""

    kappa: float
    G: float
    photons: int = 24

    def compute(self, run):
        return stationary_state(ring(self.kappa, self.G), (3,), self.photons)


class Ring(Config):
    """Evolution of the ring to the time 40 / kappa as a sum of 2 * `pairs` Gaussians with correlated cavities."""

    kappa: float
    G: float
    pairs: int = 64
    reg: float = 1e-7
    rtol: float = 1e-4
    seed: int = 0

    def compute(self, run):
        state, spec = near_vacuum(3, self.pairs, self.seed, correlated=True), ring(self.kappa, self.G)
        steps = {"part": 0.25, "saves": 40, "reg": self.reg, "rtol": self.rtol, "max_steps": 2000}
        arrays = evolution(run, state, spec, 40 / self.kappa, **steps)
        return late_means(arrays, "n", "g1", "trace"), arrays


def lattice(L: int, G: float) -> KerrLatticeSpec:
    """Square lattice of L x L cavities with periodic boundaries."""
    return KerrLatticeSpec.square_2d(L, U=40.0, Delta=-20.0, G=G, J=20.0, gamma=1.0, eta=1.0)


class ExactLattice(Config):
    """Stationary state of a square lattice with at most `photons` photons."""

    L: int
    G: float
    photons: int = 4

    def compute(self, run):
        return stationary_state(lattice(self.L, self.G), (self.L, self.L), self.photons)


class Lattice(Config):
    """Evolution of a square lattice as a sum of 2 * `pairs` Gaussians."""

    L: int
    G: float
    t_final: float
    displaced: bool = False
    pairs: int = 8
    reg: float = 1e-10
    rtol: float = 1e-4
    seed: int = 0

    def compute(self, run):
        state = near_vacuum(self.L**2, self.pairs, self.seed, displaced=self.displaced)
        steps = {"part": 5.0, "saves": 20, "reg": self.reg, "rtol": self.rtol, "max_steps": 5000}
        arrays = evolution(run, state, lattice(self.L, self.G), self.t_final, **steps)
        return late_means(arrays, "n", "parity", "trace"), arrays


SEEDS = range(16)
ONE = {  # The published Wigner function belongs to U = 2, the caption of Fig. 2 states U = 1.
    "fig2": {"U": 2.0, "drive": 3.0, "Delta": 0.0, "gamma": 0.0, "eta": 1.0, "t_final": 5.0},
    "fig3": {"U": 0.2, "drive": 0.3, "Delta": 0.1, "gamma": 1.0, "eta": 0.0, "t_final": 50.0},
}
EXACT = {figure: ExactCavity(**parameters) for figure, parameters in ONE.items()}
CAT = [Cavity(**ONE["fig2"], pairs=16, reg=1e-10, seed=k) for k in SEEDS]
# For every number of pairs, the smallest power of ten for which the steps of no start become too short.
SHIFTS = {3: 1e-6, 6: 1e-8, 12: 1e-10}
DRIVEN = [[Cavity(**ONE["fig3"], pairs=pairs, reg=reg, seed=k) for k in SEEDS] for pairs, reg in SHIFTS.items()]
RINGS = [{"kappa": kappa, "G": float(G)} for kappa in (2.0, 4.0, 8.0) for G in range(1, 21)]
TIMES = {5: 20.0, 6: 40.0, 8: 60.0, 10: 120.0, 12: 120.0}  # final times of the paper
DRIVES = [k / 10 for k in range(1, 16)]
STEADY = [Lattice(L=L, G=G, t_final=t) for L, t in TIMES.items() for G in DRIVES]
RELAXATION = [
    Lattice(L=L, G=G, t_final=t, displaced=True) for L, t in TIMES.items() for G in sorted([*DRIVES, 0.75, 0.85, 0.95])
]
OTHER_STARTS = [Lattice(L=12, G=1.0, t_final=TIMES[12], displaced=True, seed=k) for k in (1, 2, 3)]
PHOTONS = {3: 6, 4: 5, 5: 4}  # largest numbers of photons in the exact states of small lattices
SMALL = [
    (ExactLattice(L=L, G=G, photons=photons), Lattice(L=L, G=G, t_final=20.0))
    for L, photons in PHOTONS.items()
    for G in (0.5, 1.0, 1.5)
]


def error(run, exact) -> float:
    """Largest error of the Wigner function in Fig. 2, median relative error of the parity in Fig. 3."""
    found, exact = run.load_arrays(), exact.load_arrays()
    if run.config.gamma == 0:
        return np.max(np.abs(found["wigner"] - exact["wigner"]))
    return np.median(np.abs(found["parity"] / exact["parity"] - 1)[1:])


def median_start(runs, exact):
    return sorted(runs, key=lambda run: error(run, exact))[len(runs) // 2]


def starts(runs) -> pd.DataFrame:
    """Errors of all random starts."""
    rows = []
    for figure, (exact, group) in runs.items():
        for run in np.ravel(group):
            c = run.config
            row = {"figure": int(figure[-1]), "gaussians": 2 * c.pairs, "reg": c.reg, "seed": c.seed}
            rows.append(row | {"error": error(run, exact)})
    return pd.DataFrame(rows)


def fig2(runs) -> xr.Dataset:
    exact, sums = runs
    data = {"exact": exact.load_arrays()["wigner"], "gaussians": median_start(sums, exact).load_arrays()["wigner"]}
    axes = {"q": "position", "p": "momentum"}
    return xr.Dataset(
        {name: (("p", "q"), W, {"units": "1"}) for name, W in data.items()},
        {name: (name, GRID, {"units": "1", "long_name": text}) for name, text in axes.items()},
    )


def fig3(runs) -> pd.DataFrame:
    reference, groups = runs
    exact, tables = reference.load_arrays(), []
    for group in groups:
        run = median_start(group, reference)
        found = run.load_arrays()
        columns = {"gaussians": 2 * run.config.pairs, "t": exact["t"], "n": found["n"], "parity": found["parity"]}
        tables.append(pd.DataFrame(columns | {"exact_n": exact["n"], "exact_parity": exact["parity"]}))
    return pd.concat(tables, ignore_index=True)


def ring_table(runs) -> pd.DataFrame:
    table = pd.DataFrame(records(runs)).filter(["kappa", "G", "n", "g1", "last_states", "largest_reg"])
    return table.round({"largest_reg": 12})


def small_lattices(runs) -> pd.DataFrame:
    """Parity in the exact stationary state and in the sum of Gaussians."""
    rows = []
    for exact, gaussians in runs:
        row = {name: getattr(exact.config, name) for name in ("L", "G", "photons")}
        row |= {"last_states": exact.metrics["last_states"], "exact": exact.metrics["parity"]}
        rows.append(row | {"gaussians": gaussians.metrics["parity"]})
    return pd.DataFrame(rows)


def fig6(runs) -> pd.DataFrame:
    """Means over the last quarter of the evolution, from the vacuum and from the displaced start."""
    steady, displaced = (pd.DataFrame(records(group))[["L", "G", "n", "parity", "largest_reg"]] for group in runs)
    return steady.merge(displaced, on=["L", "G"], suffixes=("", "_displaced"))


def fig7(runs) -> pd.DataFrame:
    """Number of bosons on the whole 12 x 12 lattice, which is what the published axis shows."""
    tables = []
    for run in runs:
        data = run.load_arrays()
        some = data["t"] <= 20
        tables.append(pd.DataFrame({"G": run.config.G, "t": data["t"][some], "N": run.config.L**2 * data["n"][some]}))
    return pd.concat(tables, ignore_index=True)


def fig8_decay(runs) -> pd.DataFrame:
    """Distance of the parity from its stationary value, divided by the distance at the time one."""
    tables = []
    for run in runs:
        data = run.load_arrays()
        change = data["parity"] - run.metrics["parity"]
        some = (data["t"] >= 1) & (data["t"] <= 9)
        columns = {"L": run.config.L, "seed": run.config.seed, "t": data["t"][some]}
        tables.append(pd.DataFrame(columns | {"value": change[some] / change[some][0]}))
    return pd.concat(tables, ignore_index=True)


def decay_rate(t, parity) -> float:
    """Rate of the exponential function plus a constant that fits the whole evolution of the parity best.

    For a given rate, the constant and the amplitude follow from a linear fit, so that only the rate is searched for.
    """

    def misfit(rate):
        return np.polyfit(np.exp(-rate * t), parity, 1, full=True)[1][0]

    rates = np.geomspace(0.02, 20, 200)
    best = np.argmin([misfit(rate) for rate in rates[1:-1]]) + 1
    return minimize_scalar(misfit, bounds=(rates[best - 1], rates[best + 1]), method="bounded").x


def fig8_rates(runs) -> pd.DataFrame:
    """Decay rates of the parity from the displaced start."""
    found = ((run.config, run.load_arrays()) for run in runs)
    return pd.DataFrame({"L": c.L, "G": c.G, "rate": decay_rate(x["t"], x["parity"])} for c, x in found)


def agreement(stated) -> pd.DataFrame:
    """Distances of the published points from our curves, which are joined by straight lines."""
    tables = {path.stem: read_data(path) for path in DATA.glob("*.csv")}

    def curves(name: str, column: str, x: str, y: str) -> dict:
        return {key: (part[x], part[y]) for key, part in tables[name].groupby(column)}

    def cuts(W) -> dict:
        centre = len(GRID) // 2
        return {0: (GRID, W[centre]), 90: (GRID, W[:, centre])}

    ours = [
        ("2a", "exact", cuts(read_data(DATA / "fig2.nc")["exact"].values)),
        ("2a", "exact", cuts(stated.load_arrays()["wigner"]), "U = 1 as stated"),
        ("3a", "Gaussians", curves("fig3", "gaussians", "t", "n")),
        ("3b", "Gaussians", curves("fig3", "gaussians", "t", "parity")),
        ("4a", "Gaussians", curves("fig4_gaussians", "kappa", "G", "n")),
        ("4a", "exact", curves("fig4_exact", "kappa", "G", "n")),
        ("4b", "Gaussians", curves("fig4_gaussians", "kappa", "G", "g1")),
        ("4b", "exact", curves("fig4_exact", "kappa", "G", "g1")),
        ("6a", "corner space", curves("fig6", "L", "G", "parity")),
        ("6b", "Gaussians", curves("fig6", "L", "G", "parity")),
        ("7", "Gaussians", curves("fig7", "G", "t", "N")),
        ("8a", "Gaussians", curves("fig8_decay", "L", "t", "value")),
        ("8b", "Gaussians", curves("fig8_rates", "L", "G", "rate")),
    ]
    rows, published = [], dict(list(tables["published"].groupby(["figure", "kind", "curve"])))
    for figure, kind, lines, *setting in ours:
        for curve, line in lines.items():
            if (points := published.get((figure, kind, curve))) is not None:
                distance = np.abs(np.interp(points["x"], *line) - points["y"])
                row = {"figure": figure, "kind": kind, "curve": curve, "setting": "".join(setting)}
                rows.append(row | {"points": len(points), "median": distance.median(), "largest": distance.max()})
    return pd.DataFrame(rows)


FILES = {
    "fig2.nc": ((EXACT["fig2"], CAT), fig2),
    "fig3.csv": ((EXACT["fig3"], DRIVEN), fig3),
    "starts.csv": ({"fig2": (EXACT["fig2"], CAT), "fig3": (EXACT["fig3"], DRIVEN)}, starts),
    "fig4_exact.csv": ([ExactRing(**point) for point in RINGS], ring_table),
    "fig4_gaussians.csv": ([Ring(**point) for point in RINGS], ring_table),
    "fig6.csv": ((STEADY, RELAXATION), fig6),
    "small_lattices.csv": (SMALL, small_lattices),
    "fig7.csv": ([c for c in RELAXATION if c.L == 12 and c.G in DRIVES[:11]], fig7),
    "fig8_decay.csv": ([c for c in RELAXATION if c.G == 1.0], fig8_decay),
    "fig8_starts.csv": (OTHER_STARTS, fig8_decay),
    "fig8_rates.csv": (RELAXATION, fig8_rates),
    "agreement.csv": (ExactCavity(**ONE["fig2"] | {"U": 1.0}), agreement),
}


def main(options: SweepOptions) -> None:
    plot = partial(draw_figures, FIGURES, DATA, HERE / "fig_2507_{}.pdf")
    make_files(FILES, DATA, options, root=HERE / "runs", plot=plot)


if __name__ == "__main__":
    run_cli(SweepOptions, main)
