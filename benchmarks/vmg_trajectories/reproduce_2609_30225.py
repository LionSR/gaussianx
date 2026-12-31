"""Figs. 2, 3 and A1 of `arXiv:2609.30225`: quantum trajectories of driven cavities that lose photons.

    python benchmarks/vmg_trajectories/reproduce_2609_30225.py --shard 0 4      # compute a quarter of the trajectories
    python benchmarks/vmg_trajectories/reproduce_2609_30225.py --stage collect  # write the data and draw the figures

`README.md` explains the method and the settings. The loss rate `gamma` is the unit of energies and inverse times.
"""

import math
from collections.abc import Callable, Iterator
from functools import cache, partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import xarray as xr
from scipy.stats import sem

import figures_2609 as figures
from gaussianx import plotting
from gaussianx.experiment import Config, Run, SweepOptions, make_files, read_data, run_cli, stacked
from gaussianx.models import vmg_trajectories as vt

HERE = Path(__file__).resolve().parent
DATA = HERE / "data_2609"
UNITS = {"units": "hbar = gamma = 1"}


def system(shape: str, drive: float = 0.0) -> vt.DrivenBoseHubbardSpec:
    """The `dimer` of Fig. 2, or a ring (`32x1`) or square lattice (`6x6`) with periodic boundaries of Fig. 3."""
    if shape == "dimer":
        return vt.DrivenBoseHubbardSpec.dimer(U=2.0, J=-2.5, Delta=-1.4, F=drive, gamma=1.0)
    length, width = map(int, shape.split("x"))
    build = vt.DrivenBoseHubbardSpec.chain_1d if width == 1 else vt.DrivenBoseHubbardSpec.square_2d
    return build(length, U=1.0, zJ=-2.5, Delta=-1.4, F=drive, gamma=1.0)


# ---------------------------------------------------------------------------
# Ensembles of trajectories
# ---------------------------------------------------------------------------


def noise_keys(seed: int, first: int, count: int) -> jax.Array:
    """Keys of the trajectories `first, first + 1, ...`, whatever runs an ensemble is divided into."""
    return jax.vmap(partial(jax.random.fold_in, jax.random.PRNGKey(seed)))(jnp.arange(first, first + count))


@cache  # Runs of the same lattice get the same function, so that they share a compiled program.
def recorder(signs: tuple[float, ...]) -> Callable[[vt.MultiGaussianWavefunction], dict[str, jax.Array]]:
    """Function that records the staggered population and the weights of the packets, and for the dimer the entropy."""

    def observe(state: vt.MultiGaussianWavefunction) -> dict[str, jax.Array]:
        records = {"population": vt.pi_mode_occupation(state, signs), "weights": state.C.real**2 + state.C.imag**2}
        return records if len(signs) > 2 else {**records, "entropy": vt.bipartite_renyi2_entropy(state)}

    return observe


class Variational(Config):
    """Superpositions of Gaussian wave packets that begin near the vacuum, all with different noise."""

    shape: str
    drive: float
    components: int  # number of packets
    seed: int  # of the initial state
    noise: int  # seed of the noise
    first: int  # number of the first trajectory in its ensemble
    trajectories: int
    time: float = 120.0
    every: float = 0.3  # time between two records
    dt: float = 5e-3
    rank: int | None = 2  # of the off-diagonal part of the widths, None for dense widths
    shift: float = 1e-6  # of the metric
    limited: bool = True  # whether the changes of widths and centers in one step are limited
    amplitude: float = 1e-4  # of the packets after the first one at the beginning, relative to the first

    def compute(self, run: Run) -> tuple[dict, dict]:
        spec, steps = system(self.shape), round(self.every / self.dt)
        packets = {"n_components": self.components, "rank": self.rank, "spectator_weight": self.amplitude}
        _, records = vt.evolve_parameter_batch(
            vt.MultiGaussianWavefunction.vacuum(spec.n_modes, **packets, seed=self.seed),
            spec,
            F_batch=jnp.full(self.trajectories, self.drive),
            U_batch=jnp.full(self.trajectories, spec.U),
            keys=noise_keys(self.noise, self.first, self.trajectories),
            dt=self.dt,
            n_steps=round(self.time / self.every) * steps,
            reg=self.shift,
            stride=steps,
            observe=recorder(spec.sublattice_signs),
            **({} if self.limited else {"max_width_step": math.inf, "max_phase_step": math.inf}),
        )
        return {}, records


@partial(jax.jit, static_argnames=("levels", "dt", "n_steps", "stride"))
def exact_batch(spec, keys: jax.Array, *, levels: int, dt: float, n_steps: int, stride: int) -> dict[str, jax.Array]:
    """Staggered population and entropy of one site along exact trajectories."""

    def trajectory(key):
        noise = vt.sample_heterodyne_noise(key, n_steps, spec.n_modes, dt)
        records = vt.exact_fock_sse(spec, n_cut=levels, dt=dt, dZ_conj=noise, stride=stride)
        return dict(zip(("population", "entropy"), records))

    return jax.vmap(trajectory)(keys)


class Master(Config):
    """Average over all trajectories from the master equation, for few sites with `levels` Fock states each."""

    shape: str
    drive: float
    levels: int
    time: float = 40.0
    every: float = 0.5
    dt: float = 5e-3

    def compute(self, run: Run) -> tuple[dict, dict]:
        spec, steps = system(self.shape, self.drive), round(self.every / self.dt)
        n_steps = round(self.time / self.every) * steps
        population = vt.exact_fock_lindblad(spec, n_cut=self.levels, dt=self.dt, n_steps=n_steps, stride=steps)[1]
        return {}, {"population": population[None]}  # like the records of a single trajectory


class Exact(Config):
    """Exact trajectories from the vacuum, for few sites with `levels` Fock states each."""

    shape: str
    drive: float
    noise: int
    first: int
    trajectories: int
    time: float
    levels: int
    every: float = 0.2
    dt: float = 1e-3

    def compute(self, run: Run) -> tuple[dict, dict]:
        spec, steps = system(self.shape, self.drive), round(self.every / self.dt)
        keys = noise_keys(self.noise, self.first, self.trajectories)
        n_steps = round(self.time / self.every) * steps
        return {}, exact_batch(spec, keys, levels=self.levels, dt=self.dt, n_steps=n_steps, stride=steps)


def ensemble(kind: type[Config], drives, trajectories: int, block: int = 32, **settings) -> list[list[Config]]:
    """Runs of `block` trajectories, one list for every drive."""
    return [
        [
            kind(drive=float(drive), first=i * trajectories + j, trajectories=min(block, trajectories), **settings)
            for j in range(0, trajectories, block)
        ]
        for i, drive in enumerate(drives)
    ]


def mean_and_error(values: np.ndarray, axis: int = -1) -> tuple[np.ndarray, np.ndarray]:
    """Mean over the trajectories along an axis, and its standard error."""
    return values.mean(axis=axis), sem(values, axis=axis)


def seconds(runs) -> float:
    return sum(run.metrics["seconds"] for run in np.ravel(runs))


# ---------------------------------------------------------------------------
# Dimer, Fig. 2
# ---------------------------------------------------------------------------

COMPONENTS = (1, 2, 4, 6)
DRIVES = np.linspace(1.5, 4.5, 16)
SCALES = 2 ** np.arange(3, 11)
SCALED_DRIVES = np.array([1.5, 1.75, 2, 2.15, 2.25, 2.4, 2.6, 2.8, 3, 3.2, 3.38, 3.55, 3.75, 4, 4.25, 4.5])
TRAJECTORIES = {"exact": 1024, "vmg": 24, "gta": 32, "twa": 1024}  # at every drive of Fig. 2(c, d)
mean_field = partial(vt.mean_field_dimer_curve, zJ=-2.5, Delta=-1.4, gamma=1.0)


class SharedNoise(Config):
    """One trajectory with the same noise for the exact state and all numbers of packets in Fig. 2(a, b)."""

    drive: float = 3.0
    noise: int = 7
    time: float = 10.0
    every: float = 0.01
    dt: float = 1e-4

    def compute(self, run: Run) -> tuple[dict, dict]:
        spec, steps = system("dimer", self.drive), round(self.every / self.dt)
        noise = vt.sample_heterodyne_noise(jax.random.PRNGKey(self.noise), round(self.time / self.dt), 2, self.dt)
        exact = jax.jit(partial(vt.exact_fock_sse, n_cut=16, dt=self.dt, stride=steps))
        records = dict(zip(("exact", "entropy"), exact(spec, dZ_conj=noise)))
        evolve = partial(vt.evolve_trajectory, dt=self.dt, n_steps=len(noise), stride=steps)
        evolve = jax.jit(partial(evolve, observe=recorder(spec.sublattice_signs)))
        for components in COMPONENTS:
            state = vt.MultiGaussianWavefunction.vacuum(2, components, seed=100 + components)
            records[f"packets_{components}"] = evolve(state, spec, dZ_conj=noise)[1]["population"]
        return {}, records


def shared_noise(run: Run) -> xr.Dataset:
    records, config = run.results(), run.config
    exact = records["exact"]
    data = {"npi_exact": exact, "s2_exact": records["entropy"]}
    for components in COMPONENTS:
        population = records[f"packets_{components}"]
        data[f"npi_nc{components}"] = population
        data[f"err_nc{components}"] = abs(population - exact) / np.maximum(abs(exact), 1e-12)
    settings = {"dt": config.dt, "reg": vt.DEFAULT_REG, "noise_seed": config.noise, "wall_s": seconds(run)}
    times = config.every * np.arange(1, len(exact) + 1)
    return xr.Dataset({name: ("time", x) for name, x in data.items()} | settings, {"ts": ("time", times)}, UNITS)


def wigner() -> jax.Array:
    """Staggered population of the dimer in the truncated Wigner approximation, averaged over the times 10 to 30."""
    keys = noise_keys(2000, 0, len(DRIVES) * TRAJECTORIES["twa"]).reshape(len(DRIVES), TRAJECTORIES["twa"], -1)
    average = partial(vt.twa_dimer_steady, dt=5e-3, n_steps=6000, burn_in=2000)
    return jax.lax.map(lambda x: average(system("dimer", x[0]), keys=x[1])["n_pi"], (jnp.asarray(DRIVES), keys))


def packets(components: int, trajectories: int, noise: int) -> list[list[Variational]]:
    """Superpositions of `components` packets for the drives of Fig. 2(c, d)."""
    fixed = {"shape": "dimer", "components": components, "seed": components, "noise": noise}
    settings = {"time": 40.0, "every": 0.2, "dt": 2.5e-3, "rank": None, "shift": vt.DEFAULT_REG}
    return ensemble(Variational, DRIVES, trajectories, **fixed, **settings)


SWEEP = {
    "exact": ensemble(Exact, DRIVES, TRAJECTORIES["exact"], 256, shape="dimer", noise=1000, time=40.0, levels=16),
    "svmg": packets(6, TRAJECTORIES["vmg"], 4000),
    "gta": packets(1, TRAJECTORIES["gta"], 3000),
    "lindblad": [Master(shape="dimer", drive=float(drive), levels=12) for drive in DRIVES[::5]],
}


def dimer_sweep(runs: dict[str, list]) -> xr.Dataset:
    """Stationary averages for every drive of Fig. 2(c, d), over the times 10 to 40 (10 to 30 for `wigner`)."""
    lindblad = stacked(runs["lindblad"], "drive", "population")
    data = {"npi_twa": ("drive", wigner()), "npi_lindblad": ("lindblad_drive", lindblad["population"][:, 0, -1])}
    for method in ("exact", "svmg", "gta"):
        records = stacked(runs[method], "population", "entropy")
        for name, observable in (("npi", "population"), ("s2", "entropy")):
            mean, error = mean_and_error(records[observable][..., 50:].mean(axis=-1).reshape(len(DRIVES), -1))
            data |= {f"{name}_{method}": ("drive", mean), f"{name}_{method}_se": ("drive", error)}
    data |= {f"n_traj_{method}": count for method, count in TRAJECTORIES.items()}
    data |= {"reg": vt.DEFAULT_REG, "dt_svmg": 2.5e-3, "wall_s": sum(map(seconds, runs.values()))}
    return xr.Dataset(data, {"F_grid": ("drive", DRIVES), "F_lindblad": ("lindblad_drive", lindblad["drive"])}, UNITS)


CUTOFFS = [
    Exact(shape="dimer", drive=4.5, noise=1000, first=15 * 1024, trajectories=4, time=40.0, levels=levels)
    for levels in (16, 32)
]


def fock_cutoff(runs: list[Run]) -> xr.Dataset:
    """Exact trajectories at the largest drive with the same noise and two cutoffs."""
    records, axes = stacked(runs, "population", "entropy", "levels"), ("cutoff", "traj", "time")
    data = {"npi": (axes, records["population"]), "s2": (axes, records["entropy"])}
    config, times = runs[0].config, np.arange(1, records["population"].shape[-1] + 1)
    coords = {"n_cut": ("cutoff", records["levels"]), "ts": ("time", config.every * times)}
    return xr.Dataset(data | {"F": config.drive, "dt": config.dt, "wall_s": seconds(runs)}, coords, UNITS)


class Rescaled(Config):
    """16 trajectories at every drive of Fig. 2(e, f), from the mean-field states.

    The drive is F sqrt(scale) and the interaction U / scale.
    """

    scale: int
    components: int
    seed: int
    first: int

    def compute(self, run: Run) -> tuple[dict, dict]:
        spec, root = system("dimer"), math.sqrt(self.scale)
        fields = root * np.asarray(mean_field(SCALED_DRIVES, U=spec.U, t_final=220.0)["alphas"])
        states = [
            vt.MultiGaussianWavefunction.coherent(
                field, n_components=self.components, pos_spread=0.08, seed=self.seed + 10 * i + j
            )
            for i, field in enumerate(fields)
            for j in range(16)
        ]
        _, records = vt.evolve_parameter_batch(
            jax.tree.map(lambda *parts: jnp.stack(parts), *states),
            spec,
            F_batch=jnp.repeat(root * SCALED_DRIVES, 16),
            U_batch=jnp.full(len(states), spec.U / self.scale),
            keys=noise_keys(6000 + self.components, self.first, len(states)),
            dt=8e-3,
            n_steps=4000,
            stride=80,
            observe=recorder(spec.sublattice_signs),
        )
        return {}, {name: records[name].reshape(len(fields), 16, -1) for name in ("population", "entropy")}


RESCALED = [  # Four packets for the scales up to 64 and two above. All runs have different noise.
    Rescaled(scale=int(scale), components=4 if scale < 100 else 2, seed=5000 + 100 * i, first=i % 4 * 256)
    for i, scale in enumerate(SCALES)
]


def rescaled(runs: list[Run]) -> xr.Dataset:
    """Averages over the times 9.6 to 32 in Fig. 2(e, f), and the mean-field curves."""
    records, drives = stacked(runs, "population", "entropy"), np.linspace(1.0, 5.0, 81)
    population, entropy = (records[name][..., 15:].mean(axis=-1) for name in ("population", "entropy"))
    field = mean_field(drives, U=2.0, t_final=220.0)
    data = {"npi_mf": ("mf_drive", field["n_pi_dimer"]), "s2_mf": ("mf_drive", field["S2_mf"])}
    for name, averages in (("npi_norm", population / SCALES[:, None, None]), ("s2_mean", entropy)):
        mean, error = mean_and_error(averages)
        data |= {name: (("scale", "drive"), mean), f"{name}_se": (("scale", "drive"), error)}
    coords = {"F_mf": ("mf_drive", drives), "F_grid": ("drive", SCALED_DRIVES), "N_list": ("scale", SCALES)}
    settings = {"reg": vt.DEFAULT_REG, "n_traj": population.shape[-1], "wall_s": seconds(runs)}
    return xr.Dataset(data | settings, coords, UNITS)


# ---------------------------------------------------------------------------
# Lattices, Figs. 3 and A1
# ---------------------------------------------------------------------------

RINGS, SQUARES = ("4x1", "8x1", "16x1", "32x1"), ("2x2", "4x4", "6x6")
LATTICE_DRIVES = (2.0, 2.4, 2.8, 3.2, 3.5, 3.8, 4.0, 4.4, 4.8, 5.4, 6.0)
WINDOW = 15.0  # length of the windows whose averages show how an ensemble settles
SHIFTS = {2: ("1e-10", "1e-8", "1e-7"), 3: ("1e-10", "1e-8", "1e-4")}  # of the metric, for two and three packets


class Sites(Config):
    """Populations of all sites along one trajectory of Fig. 3(a, b)."""

    shape: str
    seed: int  # of the initial state and of the noise

    def compute(self, run: Run) -> tuple[dict, dict]:
        spec = system(self.shape, 4.0)
        state = vt.MultiGaussianWavefunction.vacuum(spec.n_modes, 2, rank=2, seed=self.seed)
        settings = {"dt": 5e-3, "n_steps": 12_000, "reg": 1e-6, "stride": 60, "observe": vt.site_occupations}
        evolve = partial(vt.evolve_trajectory, **settings)
        return {}, {"occupations": jax.jit(evolve)(state, spec, key=jax.random.PRNGKey(self.seed))[1]}


def sublattices(runs: list[Run]) -> xr.Dataset:
    """Mean and standard deviation of the populations on both sublattices, and all populations at the time 50."""
    times = 0.3 * np.arange(1, 201)
    at_50 = np.argmin(abs(times - 50))
    data = {"idx_t50": at_50, "dt": 5e-3, "wall_s": seconds(runs)}
    for name, run, shape in zip(("1d", "2d"), runs, ((36,), (6, 6)), strict=True):
        occupations = run.results()["occupations"]
        first = np.array(system(run.config.shape).sublattice_signs) > 0
        parts = [occupations[:, sites] for sites in (first, ~first)]
        stats = np.stack([statistic(part, axis=1) for part in parts for statistic in (np.mean, np.std)], axis=1)
        data |= {f"seed_{name}": run.config.seed, f"stats_{name}": (("time", "stat"), stats)}
        data[f"snap_{name}_t50"] = (("site",) if name == "1d" else ("x", "y"), occupations[at_50].reshape(shape))
    return xr.Dataset(data, {"ts": ("time", times)}, UNITS)


def lattice_field() -> xr.Dataset:
    """Mean-field curve of Fig. 3(c, d)."""
    drives = np.linspace(1.0, 7.0, 121)
    population = mean_field(drives, U=1.0, t_final=200.0)["n_pi_per_site"]
    return xr.Dataset({"npi_mf": ("drive", population)}, {"F_mf": ("drive", drives)}, UNITS)


def lattice_name(shape: str) -> str:
    return f"{'1d' if shape in RINGS else '2d'}_{shape}"


def lattice_ensembles() -> Iterator[tuple[str, list[list[Variational]]]]:
    """Names of the files for Figs. 3(c, d) and A1 and for the checks of Fig. A1, with their runs."""

    def runs(shape, components, seed, trajectories, drives=(3.8,), **settings):
        fixed = {"shape": shape, "components": components, "seed": seed, "noise": 100 * seed}
        return ensemble(Variational, drives, trajectories, **fixed, **settings)

    for seed, shape in enumerate((*RINGS, *SQUARES), 31):
        yield f"fig3cd_{lattice_name(shape)}", runs(shape, 2, seed, 32, LATTICE_DRIVES)
    for shape, seed, trajectories in (("6x6", 70, 256), ("32x1", 80, 512)):
        for components in range(1, 5):
            name = f"figA1_{lattice_name(shape)}_nc{components}"
            yield name, runs(shape, components, seed + components, trajectories)
    # These runs share the initial states and the noise of the first 128 trajectories in Fig. A1.
    for components, shifts in SHIFTS.items():
        for shift in shifts:
            changed = runs("32x1", components, 80 + components, 128, shift=float(shift))
            yield f"a1var_1d_32x1_nc{components}_shift{shift}", changed
    yield "a1var_1d_32x1_nc3_nolimit", runs("32x1", 3, 83, 128, limited=False)
    yield "a1var_1d_32x1_nc3_dt0.0025", runs("32x1", 3, 83, 128, dt=2.5e-3)
    for components in range(1, 5):
        yield f"a1long_1d_32x1_nc{components}", runs("32x1", components, 170 + components, 64, time=240.0)
    for dt in (0.01, 0.005, 0.0025):
        yield f"dtconv_1d_16x1_dt{dt:g}", runs("16x1", 2, 90, 32, dt=dt)


LATTICES = dict(lattice_ensembles())


def averages(runs: list[list[Run]]) -> xr.Dataset:
    """Staggered population per site: averages over the second half of the time and over windows, and ensemble means."""
    config = runs[0][0].config
    records = stacked(runs, "population")["population"]
    population = records.reshape(len(runs), -1, records.shape[-1]) / system(config.shape).n_modes
    windows = population.reshape(*population.shape[:2], -1, round(WINDOW / config.every))
    mean, error = mean_and_error(population, axis=1)
    data = {
        "per_traj": (("drive", "traj"), population[..., population.shape[-1] // 2 :].mean(axis=-1)),
        "window_means": (("drive", "traj", "window"), windows.mean(axis=-1)),
        "series_mean": (("drive", "time"), mean),
        "series_se": (("drive", "time"), error),
    }
    settings = {"nc": config.components, "dt": config.dt, "t_tot": config.time, "t_burn": config.time / 2}
    settings |= {"reg": config.shift, "seed": config.seed, "wall_s": seconds(runs)}
    drives, times = [run.config.drive for run, *_ in runs], config.every * np.arange(1, population.shape[-1] + 1)
    return xr.Dataset(data | settings, {"F": ("drive", drives), "ts": ("time", times)}, UNITS)


# ---------------------------------------------------------------------------
# Lattices whose packets begin with amplitudes of order one
# ---------------------------------------------------------------------------


def together(shape: str, components: int, drives=(3.8,), amplitude: float = 1.0, **settings) -> list[Variational]:
    """One run with all trajectories for every drive.

    With the default `amplitude` no packet stays behind at the beginning, in contrast to the ensembles above.
    """
    seed, count = 200 + (*RINGS, *SQUARES).index(shape), 256 if shape in ("4x1", "2x2") else 128
    fixed = {"shape": shape, "components": components, "seed": seed, "noise": 100 * seed + components}
    runs = ensemble(Variational, drives, count, block=count, amplitude=amplitude, **fixed, **settings)
    return [run for (run,) in runs]


POPULATIONS = [
    *(Master(shape="4x1", drive=drive, levels=8) for drive in LATTICE_DRIVES),
    *(run for number in (4, 1) for shape in (*RINGS, *SQUARES) for run in together(shape, number, LATTICE_DRIVES)),
    *(run for shape in ("4x1", "6x6", "32x1") for number in (2, 3, 6) for run in together(shape, number)),
    *(run for shape in ("6x6", "32x1") for number in (2, 3, 4) for run in together(shape, number, amplitude=1e-4)),
    *together("4x1", 4, (3.8, 4.4, 6.0), dt=1.25e-3),
    *(
        run
        for shift in (1e-8, 1e-10)
        for dt in (5e-3, 2.5e-3, 1.25e-3, 6.25e-4)
        for run in together("4x1", 4, shift=shift, dt=dt)
    ),
]


def populations(runs: list[Run]) -> pd.DataFrame:
    """Staggered population per site of every run, averaged over the second half of the time.

    `drift` is the change from the first to the second half of this window, and `packets` the mean number of packets
    with more than 1% of the weight of the largest one.
    """
    settings = ["shape", "drive", "levels", "components", "amplitude", "shift", "dt", "trajectories"]
    results, rows = ["population", "standard_error", "drift", "drift_error", "packets"], []
    for run in runs:
        records = run.results()
        population = records["population"] / system(run.config.shape).n_modes
        early, late = (part.mean(axis=1) for part in np.array_split(population, 4, axis=1)[2:])
        row = {name: records.get(name) for name in settings}
        if "weights" in records:
            weights = records["weights"][:, population.shape[1] // 2 :]
            alive = np.sum(weights > 0.01 * weights.max(axis=-1, keepdims=True), axis=-1)
            row |= zip(results, (*mean_and_error((early + late) / 2), *mean_and_error(late - early), alive.mean()))
        else:  # The master equation has no statistical error.
            row |= {"population": (early + late).item() / 2, "drift": (late - early).item()}
        rows.append(row)
    table = pd.DataFrame(rows, columns=settings + results).round(dict.fromkeys(results, 6))
    return table.astype(dict.fromkeys(("levels", "components", "trajectories"), "Int64"))


# ---------------------------------------------------------------------------
# Tables and figures
# ---------------------------------------------------------------------------


def load(name: str) -> dict[str, np.ndarray]:
    return read_data(DATA / f"{name}.nc", as_dict=True)


def summary() -> pd.DataFrame:
    """Numbers that the benchmark page quotes, with their standard errors over the trajectories."""
    rows = []

    def add(metric: str, value, error=None) -> None:
        rows.append((metric, f"{value:.6g}", "" if error is None else f"{error:.3g}"))

    names = "fig2ab_single_traj", "fig2cd_dimer_sweep", "fig2cd_fock_cutoff", "fig2ef_rescaled_dimer"
    shared, sweep, cutoff, large = map(load, names)
    for components in COMPONENTS:
        add(f"fig2ab_nc{components}_median_rel_err", np.median(shared[f"err_nc{components}"][50:]))  # after time 0.5
    checked = np.isin(sweep["F_grid"], sweep["F_lindblad"])
    add("fig2cd_exact_sse_vs_lindblad_npi_max_abs", max(abs(sweep["npi_exact"][checked] - sweep["npi_lindblad"])))
    for name in ("npi", "s2"):
        add(f"fig2cd_fock_cutoff_{name}_max_abs", np.max(abs(cutoff[name][1] - cutoff[name][0])))
    for name in ("npi", "s2"):
        add(f"fig2cd_svmg_vs_exact_{name}_max_abs", max(abs(sweep[f"{name}_svmg"] - sweep[f"{name}_exact"])))
    add("fig2ef_mf_peak_npi_per_N", max(large["npi_mf"]))
    add("fig2ef_N1024_peak_npi_per_N", max(large["npi_norm"][-1]))
    add("fig2ef_mf_peak_s2", max(large["s2_mf"]))

    ensembles = {name: load(name) for name in LATTICES}
    for name, data in ensembles.items():
        drives, windows = [f"{name}_F{drive:g}" for drive in data["F"]], data["window_means"]
        for drive, *result in zip(drives, *mean_and_error(data["per_traj"])):
            add(f"{drive}_npi_per_N", *result)
        if name.startswith(("figA1", "a1long")):
            for i, result in enumerate(zip(*mean_and_error(windows[0], axis=0))):
                add(f"{name}_window{i * WINDOW:g}-{(i + 1) * WINDOW:g}_npi_per_N", *result)
        early, late = np.split(windows[..., windows.shape[-1] // 2 :], 2, axis=-1)
        for drive, *result in zip(drives, *mean_and_error(late.mean(axis=-1) - early.mean(axis=-1))):
            add(f"{drive}_half_window_drift", *result)
    for reading in pd.read_csv(DATA / "paper_readings.csv").itertuples():
        if (data := ensembles.get(reading.comparison.removesuffix("_peak"))) is not None:
            value, error = max(zip(*mean_and_error(data["per_traj"])))  # the largest value of all drives
            for suffix, published in (("", reading.value), ("_min", reading.high), ("_max", reading.low)):
                add(f"{reading.comparison}_minus_paper_in_se{suffix}", (value - published) / error)
    for name, data in ensembles.items():
        if name.startswith("a1var") and "dt" not in name:  # Another time step has different noise.
            reference = ensembles[name.replace("a1var", "figA1").rsplit("_", 1)[0]]["per_traj"]
            change = data["per_traj"][0] - reference[0, : data["per_traj"].shape[1]]
            add(f"{name}_minus_figA1_npi_per_N", *mean_and_error(change))
    return pd.DataFrame(rows, columns=["metric", "value", "standard_error"])


def timings() -> dict[str, float]:
    """Wall times in seconds."""
    first = "fig2ab_single_traj", "fig2cd_dimer_sweep", "fig2ef_rescaled_dimer", "fig3ab_single_lattices"
    names = {name.split("_")[0]: name for name in first} | {name: name for name in LATTICES}
    times = {f"wall_{label}_s": load(name)["wall_s"].item() for label, name in names.items()}
    return times | {"wall_total_s": sum(times.values())}


def metrics() -> dict[str, dict[str, float]]:
    """Settings of the lattice runs that the benchmark page quotes."""
    window = "t_burn", "t_tot"
    groups = {"fig3cd_1d_4x1": ("nc", *window), "figA1_2d_6x6_nc1": window, "a1long_1d_32x1_nc1": window}
    return {name.split("_")[0]: {key: load(name)[key].item() for key in keys} for name, keys in groups.items()}


# Interaction U of the mean-field curve in a panel, and its name in the results of `mean_field`
LIMITS = {"2e": (2.0, "n_pi_dimer"), "2f": (2.0, "S2_mf"), "3c": (1.0, "n_pi_per_site"), "3d": (1.0, "n_pi_per_site")}


def curves() -> dict[tuple[str, str], tuple[np.ndarray, np.ndarray, np.ndarray | None]]:
    """Abscissas, values and standard errors of our curves, by the panel and the name in `published.csv`."""
    sweep, large, field = map(load, ("fig2cd_dimer_sweep", "fig2ef_rescaled_dimer", "fig3cd_mean_field"))
    found = {}
    for panel, name in (("2c", "npi"), ("2d", "s2")):
        for method in ("exact", "sVMG", "GTA"):
            key = f"{name}_{method.lower()}"
            found[panel, method] = sweep["F_grid"], sweep[key], sweep[f"{key}_se"]
    found["2c", "TWA"] = sweep["F_grid"], sweep["npi_twa"], None
    for panel, name, limit in (("2e", "npi_norm", "npi_mf"), ("2f", "s2_mean", "s2_mf")):
        errors = large.get(f"{name}_se", [None] * len(SCALES))  # not in the committed file
        for scale, values, error in zip(SCALES, large[name], errors, strict=True):
            found[panel, str(scale)] = large["F_grid"], values, error
        found[panel, "MF"] = large["F_mf"], large[limit], None

    def curve(rows: pd.DataFrame, abscissa: str) -> tuple[np.ndarray, ...]:
        return tuple(rows.sort_values(abscissa)[[abscissa, "population", "standard_error"]].to_numpy(float).T)

    table = pd.read_csv(DATA / "lattices.csv")
    usual = table.query("amplitude == 1 and shift == 1e-6 and dt == 5e-3")
    for panel, shapes in (("3c", RINGS), ("3d", SQUARES)):
        for shape in shapes:
            found[panel, shape] = curve(usual.query("shape == @shape and components == 4"), "drive")
        found[panel, "MF"] = field["F_mf"], field["npi_mf"], None
    found["3c", "4x1, exact"] = curve(table.query("levels == 8"), "drive")
    for shape in ("6x6", "32x1"):
        found["A1", shape] = curve(usual.query("shape == @shape and drive == 3.8 and components < 5"), "components")
    return found


def agreement() -> pd.DataFrame:
    """Distances between the published values and ours at the same drives, or numbers of packets in Fig. A1."""
    published, rows = pd.read_csv(DATA / "published.csv", dtype={"curve": str}), []
    for (panel, curve), (x, values, errors) in curves().items():
        chosen = (published["panel"] == panel) & (published["curve"] == curve.removesuffix(", exact"))
        points = published[chosen].set_index("x")["value"]
        if curve == "MF":  # The published corners lie between the drives of our lines.
            (interaction, name), x = LIMITS[panel], points.index.to_numpy()
            values = np.asarray(mean_field(x, U=interaction, t_final=1000.0)[name])
        distance = abs(points.reindex(np.round(x, 6)).to_numpy() - values)
        common = np.isfinite(distance)
        row = {"panel": panel, "curve": curve, "points": common.sum()}
        if errors is not None and np.isfinite(errors).all():
            row["within_two_errors"] = np.sum(distance[common] <= 2 * errors[common])
        rows.append(row | {"rms": np.sqrt(np.mean(distance[common] ** 2)), "largest": distance[common].max()})
    columns = ["panel", "curve", "points", "within_two_errors", "rms", "largest"]
    return pd.DataFrame(rows, columns=columns).astype({"within_two_errors": "Int64"}).round(5)


FILES = {
    "fig2ab_single_traj.nc": (SharedNoise(), shared_noise),
    "fig2cd_dimer_sweep.nc": (SWEEP, dimer_sweep),
    "fig2cd_fock_cutoff.nc": (CUTOFFS, fock_cutoff),
    "fig2ef_rescaled_dimer.nc": (RESCALED, rescaled),
    "fig3ab_single_lattices.nc": ([Sites(shape="36x1", seed=11), Sites(shape="6x6", seed=12)], sublattices),
    "fig3cd_mean_field.nc": (None, lattice_field),
    **{f"{name}.nc": (runs, averages) for name, runs in LATTICES.items()},
    "lattices.csv": (POPULATIONS, populations),
    "summary.csv": (None, summary),
    "timings.json": (None, timings),
    "metrics.json": (None, metrics),
    "agreement.csv": (None, agreement),
}


@plotting.style()
def plot() -> None:
    found = curves()
    drawn = {
        "2_dimer": figures.dimer(load("fig2ab_single_traj"), found),
        "3_lattices": figures.lattices(load("fig3ab_single_lattices"), found),
        "A1_convNc": figures.convergence(found),
    }
    for name, fig in drawn.items():
        plotting.savefig(fig, HERE / f"fig_2609_{name}.pdf", close=True)


def main(options: SweepOptions) -> None:
    make_files(FILES, DATA, options, root=HERE / "runs", plot=plot)


if __name__ == "__main__":
    run_cli(SweepOptions, main)
