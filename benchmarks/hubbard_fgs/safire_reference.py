r"""Independent square-lattice Hubbard checks with SAFIRE 1.0.

SAFIRE and its companion safiretools package are optional. The estimates
below use a population of Slater determinants. Energy is measured by the
mixed estimator. The double occupancy is measured separately from the
back-propagated two-body density, avoiding a mixed-estimator bias.
"""

from __future__ import annotations

from pathlib import Path
import subprocess
from time import perf_counter

import jax
import numpy as np

from gaussianx.experiment import Config, Run, records, run_cli, sweep, write_rows
from gaussianx.lattice import rectangular_hopping

OUT = Path(__file__).resolve().parent


class Population(Config):
    L: int
    n: int
    g: float
    seed: int
    dt: float
    walkers: int
    burn: int
    steps: int
    back: tuple[int, ...]


class Control(Population):
    """Separate the time step, field, trial determinant and number of walkers."""

    mode: str


class Options(Config):
    root: Path = Path("runs/hubbard_safire")
    pilot: bool = False
    controls: bool = False
    paired: bool = False
    trial: bool = False
    shell: bool = False
    point: int | None = None
    collect: bool = False
    timings: Path | None = None
    shard: tuple[int, int] | None = None


def inputs(c, path):
    """Match the Hubbard Hamiltonian site by site before writing the job."""
    from safiretools import Lattice, LatticeHamiltonian, Wavefunction, write_jobfile

    V = c.L**2
    shape = (c.L, c.L)
    lattice = Lattice.from_type(
        "square", shape, boundaries=("periodic",) * 2, twists=(0.0, 0.0)
    )
    method = c.mode if isinstance(c, Control) else "default"
    field = "continuous_charge" if method == "continuous" else "discrete_charge"
    ham = LatticeHamiltonian.from_lattice(
        lattice, t=1.0, U=-c.g, hst_types={"U": field}
    )
    h = np.asarray(rectangular_hopping(shape, pbc=True))
    np.testing.assert_allclose(
        ham.get_one_body().toarray().reshape(2, V, V), np.stack([h, h])
    )
    np.testing.assert_allclose(ham.get_U().diagonal(), -c.g)
    # A real site field splits the open shell of the trial determinant.
    # This field is absent from the propagating Hamiltonian.
    disorder = np.random.default_rng(c.seed).normal(size=V)
    trial = np.linalg.eigh(h + 0.05 * np.diag(disorder))[1][:, : c.n]
    if method == "paired":
        if __package__:
            from .projector import Chain
        else:
            from projector import Chain
        path_config = Chain(shape, c.n, c.g, c.dt, 32.0, 512, 2048, c.seed)
        tag = Run.of(path_config, root=path).id
        key = jax.random.fold_in(jax.random.key(c.seed), int(tag[:8], 16))
        disorder = jax.random.normal(jax.random.split(key)[0], (V,), dtype=h.dtype)
        trial = np.asarray(
            jax.numpy.linalg.eigh(h + 0.05 * jax.numpy.diag(disorder))[1][:, : c.n]
        )
    if method == "staggered":
        eta = (-1.0) ** np.indices(shape).sum(axis=0).ravel()
        trial = np.linalg.eigh(h + 1.4 * np.diag(eta))[1][:, : c.n]
    job = dict(
        hamiltonian=ham,
        wavefunction=Wavefunction.from_single_determinant(trial),
        timestep=c.dt,
        steps=c.burn + c.steps,
        equilibration_steps=c.burn,
        num_walkers=c.walkers,
        population_control_interval=5,
        walker_ortho_interval=5,
        measure_interval=5,
        estimators=dict(
            backprop=dict(
                walker_ortho_interval=5, propagation_steps=list(c.back), diag_twordm={}
            )
        ),
    )
    # A single real trial gives the square of a determinant and vanishes
    # on its real nodes. Test two ways of changing that nodal set without
    # changing either the Hamiltonian or the particle-number sector.
    if method == "conjugate":
        twisted = Lattice.from_type(
            "square",
            shape,
            boundaries=("periodic",) * 2,
            twists=(1 / np.sqrt(3252409.0), 1 / np.sqrt(105976.0)),
        )
        trial_h = LatticeHamiltonian.from_lattice(twisted, t=1.0, U=-c.g)
        w = Wavefunction.from_free_electron(source=trial_h, nelec=(c.n, c.n))
        a, _ = w.determinant(0)
        job["wavefunction"] = Wavefunction.from_single_determinant((a, a.conj()))
    if method == "sum":
        from safiretools import NOMSDWavefunction

        fields = np.random.default_rng(c.seed).normal(size=(4, V))
        matrices = h + 0.05 * fields[:, None, :] * np.eye(V)
        frames = np.linalg.eigh(matrices)[1][:, :, : c.n]
        job["wavefunction"] = NOMSDWavefunction(np.ones(4), frames)
    if method == "shell":
        # The number projection of a uniform pair on the open shell.
        # All core pairs are occupied. The sum over all subsets is
        # independent of real rotations within the degenerate shell.
        from itertools import combinations
        from safiretools import NOMSDWavefunction

        e, q = np.linalg.eigh(h)
        mu = e[c.n - 1]
        core = np.flatnonzero(e < mu - 1e-10)
        shell = np.flatnonzero(np.abs(e - mu) < 1e-10)
        frames = np.stack(
            [q[:, [*core, *active]] for active in combinations(shell, c.n - len(core))]
        )
        # Each component is orthogonal to the others. Initialize the
        # walkers separately to avoid singular overlaps at the first step.
        job["walker_set"] = {"from": {"wavefunction": job["wavefunction"]}}
        job["wavefunction"] = NOMSDWavefunction(np.ones(len(frames)), frames)
    if method == "energy":
        job["propagator"] = dict(hybrid=False)
    write_jobfile(path / "afqmc.json", dict(seed=c.seed, execute=job))


def measure(c, path):
    """Average opposite-spin on-site densities in the compressed 2-RDM."""
    from safiretools import Results

    V = c.L**2
    results = Results(path / "afqmc.results.h5")
    arrays = {"energy": results.timeseries("Energy").reshape(-1).real / V}
    arrays["phase"] = results.timeseries("Phase").real.reshape(-1)
    np.testing.assert_allclose(arrays["phase"], 1.0, atol=1e-10, rtol=0.0)
    i = np.arange(V)
    # Row i contains V-i-1 same-spin elements followed by V opposite-
    # spin elements. Their i-th entry is the on-site pair density.
    base = i * (2 * V - 1) - i * (i - 1) // 2
    for m in c.back:
        d = results.timeseries(f"BackPropEstimator/Steps={m}/DiagonalTwoRDM")
        # For collinear walkers the additional down-down triangle is last.
        if d.shape[1:] not in ((V * (3 * V - 1) // 2,), (V * (2 * V - 1),)):
            raise ValueError(f"Unexpected spin blocks {d.shape}")
        opposite = d[:, base[:, None] + (V - 1 - i)[:, None] + i[None, :]].real
        np.testing.assert_allclose(
            opposite.sum(axis=(1, 2)), c.n**2, atol=1e-6, rtol=1e-6
        )
        arrays[f"d_{m}"] = opposite[:, i, i].mean(axis=-1)
    if any(v.size == 0 or not np.isfinite(v).all() for v in arrays.values()):
        raise ArithmeticError("Empty or nonfinite measurements")
    return arrays


def compute(c: Population, run: Run):
    inputs(c, run.path)
    start = perf_counter()
    with (run.path / "safire.log").open("w") as log:
        subprocess.run(
            ["safire", "afqmc.json"],
            cwd=run.path,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )
    arrays = measure(c, run.path)
    metrics = {k: float(v.mean()) for k, v in arrays.items()}
    metrics["seconds"] = perf_counter() - start
    print(run.id, metrics, {k: len(v) for k, v in arrays.items()}, flush=True)
    return metrics, arrays


def cases(pilot):
    if pilot:
        return [Population(4, 8, 4.0, 23, 0.025, 64, 200, 800, (20, 40, 80))]
    return [
        Population(4, n, 4.0, seed, 0.025, 256, 640, 6400, (40, 80, 160))
        for n in (4, 8)
        for seed in range(1, 9)
    ]


def controls():
    return [
        Control(
            4,
            n,
            4.0,
            seed,
            0.025 / k,
            w,
            400 * k,
            2400 * k,
            (20 * k, 40 * k, 80 * k),
            mode,
        )
        for n in (4, 8)
        for k, w, mode in (
            (2, 256, "fine"),
            (4, 256, "fine"),
            (1, 1024, "population"),
            (1, 256, "continuous"),
            (1, 256, "energy"),
            (1, 256, "staggered"),
        )
        if mode != "staggered" or n == 8
        for seed in range(1, 4)
    ]


def paired():
    return [
        Control(4, n, 4.0, seed, 0.025, 256, 640, 6400, (40, 80, 160), "paired")
        for n in (4, 8)
        for seed in range(4)
    ]


def trial_cases():
    return [
        Control(4, n, 4.0, seed, 0.025, 256, 400, 2400, (20, 40, 80), mode)
        for mode in ("conjugate", "sum")
        for n in (4, 8)
        for seed in range(1, 4)
    ]


def shell_cases():
    return [
        Control(4, n, 4.0, seed, 0.025, 256, 400, 2400, (20, 40, 80), "shell")
        for n in (4, 8)
        for seed in range(1, 4)
    ]


def reference_table(root, configs):
    """Keep the back-propagation lengths and failed controls in the table."""
    entries = [Run.of(c, root=root) for c in configs]
    for r in entries:
        if not r.complete:
            raise FileNotFoundError(r.path)
    for c, run, row in zip(configs, entries, records(entries), strict=True):
        arrays = run.load_arrays()
        # Each entry in the summary must reproduce a sample average.
        for key in ("energy", "phase", *(f"d_{m}" for m in c.back)):
            np.testing.assert_allclose(arrays[key].mean(), row[key], rtol=0, atol=1e-14)
        site_min = -2 * 4 * c.n / c.L**2 - c.g * c.n / c.L**2
        d = [row[f"d_{m}"] for m in c.back]
        for m, value in zip(c.back, d, strict=True):
            yield dict(
                run=run.path.name,
                L=c.L,
                n=c.n,
                U=-c.g,
                mode=row.get("mode", "single"),
                seed=c.seed,
                dt=c.dt,
                walkers=c.walkers,
                burn=c.burn,
                steps=c.steps,
                back=m,
                tau=m * c.dt,
                samples=len(arrays[f"d_{m}"]),
                E_per_site=row["energy"],
                d=value,
                phase=row["phase"],
                seconds=row["seconds"],
                physical_range=bool(
                    row["energy"] >= site_min and 0 <= value <= c.n / c.L**2
                ),
                control_only=row.get("mode") == "energy",
            )


def paired_table(folder):
    """Individual elapsed times, with the same initial orbitals in each pair.

    Each time file holds the label 'paired', wall time, user CPU seconds,
    system CPU seconds and peak resident memory in KiB. Process startup is
    included. The two programs do different amounts of sampling.
    """
    if __package__:
        from .projector import Chain
    else:
        from projector import Chain

    for j, c in enumerate(paired()):
        path = Chain((c.L, c.L), c.n, c.g, c.dt, 32.0, 512, 2048, c.seed)
        for label, config in (("jax", path), ("safire", c)):
            run = Run.of(config, root=folder)
            if not run.complete:
                raise FileNotFoundError(run.path)
            tag, wall, user, system, mem = (
                (folder / f"{j}-{label}.time").read_text().split()
            )
            if tag != "paired":
                raise ValueError(f"Unrecognized timing for {j} {label}")
            a = run.metrics
            e, d = (
                (a["e"], a["d"])
                if label == "jax"
                else (a["energy"], a[f"d_{c.back[-1]}"])
            )
            yield dict(
                run=run.path.name,
                L=c.L,
                n=c.n,
                U=-c.g,
                dt=c.dt,
                seed=c.seed,
                method=label,
                order=(j + int(label == "safire")) % 2,
                seconds=float(wall),
                user_cpu=float(user),
                system_cpu=float(system),
                peak_KiB=int(mem),
                E_per_site=e,
                d=d,
            )


def collect(opts):
    controls_all = [*cases(False), *controls(), *trial_cases(), *shell_cases()]
    write_rows(
        OUT / "2308_06700_safire.csv",
        reference_table(opts.root, controls_all),
        lineterminator="\n",
    )
    if opts.timings is not None:
        write_rows(
            OUT / "2308_06700_projector_timing.csv",
            paired_table(opts.timings),
            lineterminator="\n",
        )


def main(opts: Options):
    if opts.collect:
        return collect(opts)
    grid = (
        shell_cases()
        if opts.shell
        else trial_cases()
        if opts.trial
        else paired()
        if opts.paired
        else controls()
        if opts.controls
        else cases(opts.pilot)
    )
    if opts.point is not None:
        grid = [grid[opts.point]]
    with jax.enable_x64():
        return sweep(grid, compute, root=opts.root, shard=opts.shard)


if __name__ == "__main__":
    run_cli(Options, main)
