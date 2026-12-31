r"""Table I and Fig. 2 of `arXiv:1305.4577`: products of pairs in the repulsive Hubbard model on a 10 x 10 lattice.

    python benchmarks/kraus_hubbard/reproduce_1305_4577.py --workers 71     # compute the runs, 150 core hours
    python benchmarks/kraus_hubbard/reproduce_1305_4577.py --stage collect  # write the tables and draw, 5 to 20 minutes
    python benchmarks/kraus_hubbard/reproduce_1305_4577.py --stage plot     # draw from the tables

`README.md` explains the method and the settings. Energies belong to the whole lattice, contain the term of the
chemical potential, and have the hopping as their unit.
"""

from functools import partial
from itertools import product
from pathlib import Path
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

from gaussianx import dynamics
from gaussianx.experiment import Config, Run, SweepOptions, draw_figures, make_files, records, run_cli
from gaussianx.minimizers import minimize
from gaussianx.models.kraus_hubbard import quartet_alternating_step, rotate_spin_axis
from gaussianx.operator import Hubbard
from gaussianx.vqs import CollinearGeminals, FermionGaussian, QuartetGaussian, SpinSlater

if __package__:
    from .figures_1305 import draw_fig2
else:
    from figures_1305 import draw_fig2

HERE = Path(__file__).resolve().parent
DATA = HERE / "data_1305"
PUBLISHED = HERE / "published_1305_4577_fig2.csv"
SHAPE, SITES = (10, 10), 100
TABLE_1 = pd.DataFrame(
    {
        "U": [3.0, 5.0, 6.0],
        "mu": [-0.5, -1.0, -1.5],
        "particles": [74, 80, 98],
        "gaussian": [-152.4284, -166.9931, -206.804],
        "quartet": [-155.0148, -172.1345, -209.3691],
        "pairing": [1.2, 1.3, 1.1],
    }
).set_index("U")


# ---------------------------------------------------------------------------
# Energies
# ---------------------------------------------------------------------------


def hamiltonian(U: float) -> Hubbard:
    return Hubbard.square(SHAPE, U=U).with_potential(TABLE_1["mu"][U])


def pairs_state(orbitals: jax.Array, beta: jax.Array) -> CollinearGeminals:
    """A product of `len(beta)` pairs, which occupy the first `len(beta)` of the 50 spaces of four orbitals."""
    return CollinearGeminals(orbitals, beta, tuple(space < len(beta) for space in range(SITES // 2)))


def random_state(U: float, state: str, fixed: bool, seed: int):
    """Random orbitals and angles. `fixed` states have the published number of particles, half of them for each spin."""
    pairs = TABLE_1["particles"][U] // 2
    key, other = jax.random.split(jax.random.key(seed))
    angles = np.pi * jax.random.uniform(other, (pairs if fixed else SITES // 2,), minval=-0.5, maxval=0.5)
    if not fixed:
        frame = jax.random.orthogonal(key, 4 * SITES)
        # Make the determinant 1. States with an odd number of particles have the determinant -1.
        frame = frame.at[:, 0].multiply(jnp.linalg.det(frame))
        if state == "gaussian":
            return FermionGaussian(QuartetGaussian(frame, jnp.zeros(SITES // 2)).nambu_covariance())
        return QuartetGaussian(frame, angles)
    if state == "gaussian":
        return SpinSlater(*jax.random.orthogonal(key, SITES, (2,))[:, :, :pairs])
    return pairs_state(jnp.tile(jax.random.orthogonal(key, SITES), (2, 1, 1)), angles)


def pairing(beta: jax.Array) -> jax.Array:
    """The measure M of Eq. (85) for a product of `len(beta)` pairs."""
    return 1 + abs(jnp.sin(2 * beta)).mean()


@jax.jit
def iterate(model: Hubbard, state: CollinearGeminals, frame_step: float, angle_step: float) -> dict:
    """Energy and pairing at the start and after every 1,000 of 50,000 steps of the iteration of the paper."""

    def step(state, _):
        return quartet_alternating_step(model, state, frame_step, angle_step)[0]

    def observe(state):
        return {"energy": model.energy(state), "pairing": pairing(state.beta)}

    times, _ = dynamics.strided(50_000, 1_000)
    return dynamics.record_steps(step, state, times, observe)[1]


@jax.jit
def iterate_to(energy: float, model: Hubbard, state: CollinearGeminals, frame_step: float, angle_step: float):
    """The iteration until it reaches the energy, for at most 400,000 steps. Returns the state and their number."""

    def step(carry):
        state, _, steps = carry
        return *quartet_alternating_step(model, state, frame_step, angle_step), steps + 1

    state, _, steps = jax.lax.while_loop(
        lambda carry: (carry[1] > energy) & (carry[2] < 400_000), step, (state, jnp.inf, 0)
    )
    return state, steps


class Descent(Config):
    """A minimization with L-BFGS that begins with a random state."""

    U: float
    state: Literal["gaussian", "quartet"]
    fixed: bool
    seed: int

    def compute(self, run: Run) -> tuple[dict, dict]:
        start = random_state(self.U, self.state, self.fixed, self.seed)
        found = minimize(hamiltonian(self.U), start, tol=1e-7, max_steps=200_000).checked()
        final = found.value
        metrics = {"energy": found.objective, "residual": found.residual, "steps": found.steps}
        if not self.fixed:
            particles = jnp.trace(final.density_matrix).real
            return metrics | {"particles": particles, "variance": final.number_variance()}, {}
        metrics["particles"] = TABLE_1["particles"][self.U]
        if self.state == "gaussian":
            return metrics, {}
        metrics["pairing"] = pairing(final.beta)
        return metrics, {"orbitals": final.orbitals, "beta": final.beta}


class Iteration(Config):
    """50,000 steps of the iteration of the paper with constant step lengths."""

    U: float
    seed: int
    frame_step: float
    angle_step: float

    def compute(self, run: Run) -> tuple[dict, dict]:
        start = random_state(self.U, "quartet", True, self.seed)
        return {}, iterate(hamiltonian(self.U), start, self.frame_step, self.angle_step)


class Stopped(Config):
    """The same iteration until it reaches the published energy, for at most 400,000 steps."""

    U: float
    seed: int
    frame_step: float = 0.16
    angle_step: float = 0.05

    def compute(self, run: Run) -> tuple[dict, dict]:
        model, start = hamiltonian(self.U), random_state(self.U, "quartet", True, self.seed)
        published = TABLE_1["quartet"][self.U]
        state, steps = iterate_to(published, model, start, self.frame_step, self.angle_step)
        metrics = {"energy": model.energy(state), "steps": steps, "pairing": pairing(state.beta)}
        return metrics, {"orbitals": state.orbitals, "beta": state.beta}


DESCENTS = [
    Descent(U=U, state=state, fixed=fixed, seed=seed)
    for state, fixed, *starts in (
        ("gaussian", True, 256, 256, 256),
        ("quartet", True, 256, 256, 1024),
        ("gaussian", False, 72, 72, 72),
        ("quartet", False, 24, 24, 0),
    )
    for U, count in zip(TABLE_1.index, starts, strict=True)
    for seed in range(count)
]
ITERATIONS = [
    Iteration(U=U, seed=seed, frame_step=frame_step, angle_step=angle_step)
    for frame_step, angle_step in ((0.08, 0.025), (0.16, 0.05))
    for U, seed in product(TABLE_1.index, range(48))
]
STOPPED = [Stopped(U=U, seed=seed) for U, seed in product((3.0, 6.0), range(48))]


def minima(runs: list[Run]) -> pd.DataFrame:
    """All minimizations. `variance` is that of the number of particles, for the runs in which it can change."""
    columns = ["U", "state", "fixed", "seed", "energy", "residual", "steps", "particles", "variance", "pairing"]
    table = pd.DataFrame(records(runs), columns=columns).round({"particles": 6})
    return table.sort_values(["U", "state", "fixed", "energy"])


def iterations(runs: list[Run]) -> pd.DataFrame:
    """The states after some of the 50,000 steps."""
    steps = 1_000 * np.array([1, 5, 10, 20, 30, 40, 50])
    tables = []
    for run in runs:
        samples = run.load_arrays()
        chosen = {name: samples[name][steps // 1_000] for name in ("energy", "pairing")}
        tables.append(pd.DataFrame({**run.raw_config, "step": steps, **chosen}))
    return pd.concat(tables)


def table1(runs: list[Run]) -> pd.DataFrame:
    """The published energies and the lowest ones with the published numbers of particles.

    `reached` counts the minimizations that end at the published energy, and `below` those that end below it.
    """
    rows = []
    for (U, state), energies in minima(runs).groupby(["U", "state"])["energy"]:
        published = TABLE_1.loc[U, state]
        digits = len(str(published).split(".")[1])
        difference = (energies.round(digits) - published).round(digits)
        row = {"U": U, "state": state, "particles": TABLE_1.loc[U, "particles"], "published": published}
        row |= {"lowest": energies.min(), "minimizations": len(energies)}
        rows.append(row | {"reached": (difference == 0).sum(), "below": (difference < 0).sum()})
    return pd.DataFrame(rows)


def free_number(runs: list[Run]) -> pd.DataFrame:
    """The minimizations in which the number of particles can change, grouped by the final number.

    `lowest` and `highest` are energies, and `variance` is the largest variance of the number of particles.
    """
    groups = minima(runs).groupby(["U", "state", "particles"])
    energies = groups["energy"].agg(minimizations="size", lowest="min", highest="max")
    return energies.join(groups["variance"].max()).reset_index()


# ---------------------------------------------------------------------------
# Correlations and Fig. 2
# ---------------------------------------------------------------------------

PATH = [(i, 0) for i in range(6)] + [(5, i) for i in range(1, 6)] + [(i, i) for i in range(4, -1, -1)]
ROW = [(0, i) for i in range(1, 10)]
HEIGHTS = {"C": 1.5, "S": 8.0, "A": 0.15}  # of the vertical axes of the figure


@jax.jit
def correlations(state: QuartetGaussian) -> tuple[jax.Array, jax.Array, jax.Array]:
    """C(y), A(y) and S(k) of Fig. 2 for every site x."""
    return jax.lax.map(lambda x: state.spin_correlations_from_origin(SHAPE, x), jnp.arange(SITES))


def final_state(run: Run) -> QuartetGaussian:
    arrays = run.load_arrays()
    return pairs_state(jnp.asarray(arrays["orbitals"]), jnp.asarray(arrays["beta"])).to_quartet()


def folded(displacement: np.ndarray) -> np.ndarray:
    """The equivalent displacement on the periodic square with 5 >= dx >= dy >= 0."""
    steps = abs(displacement)
    return np.sort(np.minimum(steps, np.subtract(SHAPE, steps)))[::-1]


def order(runs: list[Run]) -> pd.DataFrame:
    """The pairing and the largest S(k) of the quartet states with the lowest energy, averaged over the site x.

    The spins are measured along the axis on which the numbers of up and down spins are fixed. `kx` and `ky` are
    multiples of pi.
    """
    rows = []
    for U in TABLE_1.index:
        run = min((run for run in runs if run.config.U == U), key=lambda run: run.metrics["energy"])
        S = np.asarray(correlations(final_state(run))[2]).mean(axis=0)
        kx, ky = folded(np.array(np.unravel_index(S.argmax(), SHAPE))) / 5
        row = {"U": U, "energy": run.metrics["energy"]}
        row |= {"published_pairing": TABLE_1.loc[U, "pairing"], "pairing": run.metrics["pairing"]}
        rows.append(row | {"kx": kx, "ky": ky, "S": S.max(), "S_pi_pi": S[5, 5]})
    return pd.DataFrame(rows)


def views(state: QuartetGaussian) -> np.ndarray:
    """The 41 points of Fig. 2 for the eight symmetries of the square lattice and for every site x."""
    C, A, S = map(np.asarray, correlations(state))
    rows = []
    for direction, *signs in product((1, -1), repeat=3):
        path, row = ((np.array(line) * signs)[:, ::direction].T % 10 for line in (PATH, ROW))
        rows.append(np.hstack([C[:, *path], S[:, *path], A[:, *row]]))
    return np.concatenate(rows)


def orient(state: QuartetGaussian, published: pd.DataFrame) -> tuple[np.ndarray, float]:
    """The view that is closest to the published points, and the cosine of the angle of its spin axis.

    The distance is the sum of the squared differences in units of the heights of the vertical axes. The angle lies
    between the direction in which the figure measures the spins and the axis on which the numbers of up and down
    spins are fixed. Every point is a polynomial of second degree in the cosine.
    """
    up, across, down = (views(rotate_spin_axis(state, angle)) for angle in (0, np.pi / 2, np.pi))
    coefficients = np.stack([across, (up - down) / 2, (up + down) / 2 - across])
    offsets = coefficients.copy()
    offsets[0] -= published["published"].to_numpy()
    offsets /= published["observable"].map(HEIGHTS).to_numpy()
    cosines = np.linspace(-1, 1, 2001)
    powers = cosines ** np.arange(3)[:, None]
    distances = np.einsum("ic,jc,ivp,jvp->vc", powers, powers, offsets, offsets, optimize=True)
    view, place = np.unravel_index(distances.argmin(), distances.shape)
    return powers[:, place] @ coefficients[:, view], cosines[place]


def stopped(runs: list[Run]) -> pd.DataFrame:
    return pd.DataFrame(records(runs)).drop(columns=["run", "seconds"]).sort_values(["U", "steps"])


def fig2(runs: list[Run]) -> pd.DataFrame:
    """The points of the state that reaches the published energy after the smallest number of steps."""
    published = pd.read_csv(PUBLISHED)
    run = min(runs, key=lambda run: run.metrics["steps"])
    return published[["observable", "index"]].assign(value=orient(final_state(run), published)[0])


def agreement(runs: dict[str, list[Run]]) -> pd.DataFrame:
    """Root mean square and largest differences from the published points.

    `kind` is "stopped" for the iterations that stop at the published energy, and "minimum" for the 20 minimizations
    with the lowest energies. `angle` is the angle of the spin axis in degrees, see `orient`. `density_1` to
    `density_3` are the three smallest mean numbers of fermions on a site, and `dx` and `dy` give the displacement
    between the first two of these sites.
    """
    published = pd.read_csv(PUBLISHED)
    chosen = [("stopped", run) for run in sorted(runs["stopped"], key=lambda run: run.metrics["steps"])]
    chosen += [("minimum", run) for run in sorted(runs["minimum"], key=lambda run: run.metrics["energy"])[:20]]
    rows = []
    for kind, run in chosen:
        state = final_state(run)
        values, cosine = orient(state, published)
        off = abs(values - published["published"]).groupby(published["observable"])
        rms = off.agg(lambda x: np.sqrt((x**2).mean()))
        density = np.diag(state.density_matrix).real.reshape(2, SITES).sum(axis=0)
        emptiest = density.argsort()[:3]
        first, second, _ = np.transpose(np.unravel_index(emptiest, SHAPE))
        dx, dy = folded(first - second)
        row = {"kind": kind, "seed": run.config.seed} | {key: run.metrics[key] for key in ("energy", "pairing")}
        row["angle"] = np.degrees(np.arccos(abs(cosine)))
        row |= rms.add_prefix("rms_").to_dict() | off.max().add_prefix("largest_").to_dict()
        row |= {f"density_{i}": density[site] for i, site in enumerate(emptiest, 1)}
        rows.append(row | {"dx": dx, "dy": dy})
    return pd.DataFrame(rows)


FIGURES = {"fig2": (draw_fig2, "fig2.csv")}


def main(options: SweepOptions) -> None:
    fixed = [config for config in DESCENTS if config.fixed]
    quartets = [config for config in fixed if config.state == "quartet"]
    stopped_6 = [config for config in STOPPED if config.U == 6.0]
    quartets_6 = [config for config in quartets if config.U == 6.0]
    files = {
        "minima.csv": (DESCENTS, minima),
        "table1.csv": (fixed, table1),
        "free_number.csv": ([config for config in DESCENTS if not config.fixed], free_number),
        "order.csv": (quartets, order),
        "iterations.csv": (ITERATIONS, iterations),
        "stopped.csv": (STOPPED, stopped),
        "fig2.csv": (stopped_6, fig2),
        "agreement.csv": ({"stopped": stopped_6, "minimum": quartets_6}, agreement),
    }
    make_files(files, DATA, options, plot=partial(draw_figures, FIGURES, DATA, HERE / "repro_1305_{}.pdf"))


if __name__ == "__main__":
    run_cli(SweepOptions, main)
