r"""Figs. 2 to 24 and Table I of `arXiv:1005.5284`: Gaussian states of the Hubbard model on a square lattice.

    python benchmarks/kraus_hubbard/reproduce_1005_5284.py                  # compute the runs of the trap
    python benchmarks/kraus_hubbard/reproduce_1005_5284.py --stage collect  # write the tables and draw
    python benchmarks/kraus_hubbard/reproduce_1005_5284.py --stage plot     # draw from the tables

`README.md` explains the method and the settings. The Hamiltonian is H = -sum c^+ c + u sum n_up n_down + sum mu_x n_x
on 10 x 10 sites, so the uniform system is half filled at mu = -u/2. Energies belong to the whole lattice and have the
hopping as their unit. Where the published points need other settings than the paper states, the column `stated` holds
the results for the stated ones. Where the paper leaves the share of the pairing open, this column belongs to states
without a staggered density.
"""

from collections import deque
from copy import replace
from functools import cache, partial
from itertools import product
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from jax.scipy.linalg import block_diag
from scipy.interpolate import RegularGridInterpolator

from gaussianx.experiment import Config, SweepOptions, draw_figures, make_files, read_data, run_cli
from gaussianx.lattice import PeriodicLattice, dispersion_cubic, rectangular_hopping
from gaussianx.minimizers import minimize_multistart
from gaussianx.models import hubbard_equilibrium as equilibrium
from gaussianx.models.hubbard_evolution import half_filled_ramp, spin_block_ramp
from gaussianx.models.kraus_hubbard import harmonic_trap, rotate_spin_axis, spin_correlations, trapped_hubbard
from gaussianx.observable.mean_field import bcs_occupations, critical_beta
from gaussianx.solvers import lowest_from_neighbors
from gaussianx.vqs import FermionGaussian

if __package__:
    from . import figures_1005 as figures
else:
    import figures_1005 as figures

HERE = Path(__file__).resolve().parent
DATA = HERE / "data_1005" / "figures"
SHAPE, SITES = (10, 10), 100
CENTRE = 44  # one of the four sites next to the centre of the trap
TRAPS = (0.0, 0.05, 0.1, 0.25)
EXPONENTS = {-5: 0.87, -6: 0.90, -7: 0.80, -8: 1.04, -9: 1.14, -10: 1.00}  # Table I
CORNERS = [(0, 0), (5, 0), (5, 5), (0, 0)]


def levels(length: int = 10) -> jax.Array:
    return dispersion_cubic((length, length), double_bonds=False).reshape(length, length)


def published(figure: int, quantity: str | None = None) -> pd.DataFrame:
    """Points of a published figure with the reading errors `dx` and `dy`."""
    table = pd.read_csv(HERE / "published_1005_5284_equilibrium.csv")
    table = table[table["figure"] == figure]
    return table if quantity is None else table[table["quantity"] == quantity]


def published_ramps(figure: int) -> pd.DataFrame:
    """Points of the published Figs. 21 to 24. `T_f` is missing for the ground states."""
    return pd.read_csv(HERE / "published_1005_5284_ramps.csv").query("figure == @figure")


def grid_path(corners: list[tuple[int, int]]) -> np.ndarray:
    """Points of a grid on the straight lines between corners."""
    steps = [np.linspace(a, b, max(abs(np.subtract(b, a))) + 1)[1:] for a, b in zip(corners, corners[1:])]
    return np.vstack([corners[:1], *steps]).astype(int)


# ---------------------------------------------------------------------------
# The uniform system: attraction
# ---------------------------------------------------------------------------


@cache
def paired_weights() -> pd.Series:
    """Share of the pairing in the states of the paper at half filling, from the points for V_t = 0 in Fig. 18.

    A rotation between pairing and a staggered density leaves the energy unchanged and multiplies the pairing by a
    number between 0 and 1. The paper does not state this number, which can differ from one interaction to the next.
    """
    points = published(18).query("V_t == 0 and u < 0").set_index("u")["published"]
    return points / [equilibrium.half_filled_bcs(levels(), -u).pairing.item() for u in points.index]


def descent(u: float, mu: float) -> float:
    """Energy that the evolution in imaginary time reaches for an attraction u."""
    flow = equilibrium.uniform_descent(levels(), u, mu, 0.1 - u / 4, dt=0.035, max_steps=250_000)
    return flow.checked().objective.item()


def fig2() -> pd.DataFrame:
    """Energies at half filling. A particle-hole transformation of one spin shows that they are even in u."""
    g = np.arange(11)
    half = {
        "exact": [equilibrium.half_filled_bcs(levels(), x).energy.item() for x in g],
        "descent": [descent(-x, x / 2) for x in g],
    }
    table = pd.DataFrame({"u": g} | {name: values - SITES * g / 4 for name, values in half.items()})
    return pd.concat([table[:0:-1].assign(u=-g[:0:-1]), table])


def fig3() -> pd.DataFrame:
    """`stated` takes the potential of Eq. (27), which contains -u/2 in addition to the potential on the axis."""
    rows = []
    solve = jax.vmap(equilibrium.uniform_bcs, (None, None, 0))
    for u in (-2.0, -6.0, -10.0):
        mu = np.arange(101) / 20
        exact, stated = (np.asarray(solve(levels(), u, x).energy) + SITES * u / 4 for x in (mu, mu - u / 2))
        reached = [descent(u, x) + SITES * u / 4 if 2 * x % 1 == 0 else np.nan for x in mu]
        rows.append(pd.DataFrame({"u": u, "mu": mu, "exact": exact, "descent": reached, "stated": stated}))
    return pd.concat(rows)


@jax.jit
def cooling_curve(g, beta):
    """Free energies for falling beta, each from an iteration that starts at the gap of the one before."""

    def temperature(gap, beta):
        found = equilibrium.half_filled_gibbs(levels(), g, beta, gap)
        return found.value, (found.aux.free_energy, found.converged)

    return jax.lax.scan(temperature, equilibrium.half_filled_bcs(levels(), g).gap, beta, reverse=True)[1]


def fig4() -> pd.DataFrame:
    """Free energies at half filling without the constant u V / 4 of Eq. (27), which `stated` contains."""
    beta = np.arange(40, 161) / 100
    rows = []
    for g in range(1, 11):
        exact = jax.vmap(equilibrium.half_filled_bcs, (None, None, 0))(levels(), g, beta).free_energy
        iterated, converged = cooling_curve(g, beta)
        assert converged.all()
        curves = {"exact": exact, "iterated": iterated, "stated": exact - SITES * g / 4}
        rows.append(pd.DataFrame({"u": -g, "beta": beta} | curves))
    return pd.concat(rows)


@jax.jit
def updated_gaps(g, beta, updates):
    """Gap and pair amplitudes for falling beta, each after a given number of updates of the gap of the one before."""

    def temperature(gap, x):
        beta, updates = x

        def update(_, state):
            return equilibrium.half_filled_update(levels(), g, beta, state[0])

        end = jax.lax.fori_loop(0, updates, update, (gap, jnp.zeros(SHAPE)))
        return end[0], end

    start = equilibrium.half_filled_bcs(levels(), g).gap
    return jax.lax.scan(temperature, start, (beta, jnp.broadcast_to(updates, beta.shape)), reverse=True)[1]


def fig5() -> pd.DataFrame:
    """Pairing with the weights of Fig. 18, from the gap equation and after 100 updates for each temperature."""
    beta, rows = np.arange(1, 121) / 100, []
    for u, weight in paired_weights().loc[-10:-5].items():
        exact = jax.vmap(equilibrium.half_filled_bcs, (None, None, 0))(levels(), -u, beta).pairing
        amplitudes = np.asarray(updated_gaps(-u, beta, 100)[1])
        iterated = 2 * (amplitudes**2).mean(axis=(1, 2))
        curves = {"iterated": weight * iterated, "exact": weight * exact, "stated": exact}
        rows.append(pd.DataFrame({"u": u, "beta": beta} | curves))
    return pd.concat(rows)


def table1() -> pd.DataFrame:
    """Exponents from straight lines through log P against log(T_c - T) at the first nine temperatures below T_c.

    1/T_c is the value of the grid of inverse temperatures that lies next to the exact one, `beta_c`.
    """
    curves, weights, rows = fig5().groupby("u"), paired_weights(), []
    for u, printed in EXPONENTS.items():
        beta_c = critical_beta(levels(), -u / 2).item()
        nearest = round(beta_c, 2)
        points = curves.get_group(u).query("beta > @nearest + 1e-9")[:9]
        distance = np.log(1 / nearest - 1 / points["beta"])
        slopes = {name: np.polyfit(distance, np.log(points[name]), 1)[0] for name in ("iterated", "exact")}
        rows.append({"u": u, "beta_c": beta_c, "weight": weights[u], "published": printed} | slopes)
    return pd.DataFrame(rows)


def fig6() -> pd.DataFrame:
    """Pairing and number of particles in the ground states, with the weights of Fig. 18 at half filling."""
    weights, rows = paired_weights(), []
    for u, mu in product(range(-10, 0), np.arange(11) / 2):
        state = equilibrium.uniform_bcs(levels(), u, mu)
        weight = weights[u] if mu == -u / 2 else 1.0
        rows.append((u, mu, 2 * SITES * state.density.item(), weight * state.pairing.item(), state.pairing.item()))
    return pd.DataFrame(rows, columns=["u", "mu", "particles", "pairing", "stated"])


# ---------------------------------------------------------------------------
# The uniform system: repulsion at half filling
# ---------------------------------------------------------------------------


def fig7() -> pd.DataFrame:
    """Energies per site, and their relative differences from the Monte Carlo energies of Hirsch for T = 0."""
    monte_carlo = {2: -1.17, 4: -0.88, 8: -0.48}  # Phys. Rev. B 31, 4403 (1985)
    rows = []
    for (u, reference), length in product(monte_carlo.items(), (8, 10, 12)):
        energy = equilibrium.half_filled_bcs(levels(length), u).energy.item() / length**2
        rows.append((length, u, energy, reference, energy / reference))
    table = pd.DataFrame(rows, columns=["L", "u", "energy", "reference", "error"])
    return table.assign(error=1 - table["error"])


def neel_state(u: float, weight: float) -> FermionGaussian:
    """Ground state at half filling. `weight` is the squared projection of the Néel axis on the z axis."""
    signs = jnp.asarray(PeriodicLattice.hypercube(SHAPE).sublattice_signs())
    field = equilibrium.half_filled_bcs(levels(), u).gap * jnp.diag(signs)
    hopping = rectangular_hopping(SHAPE, pbc=True)
    state = FermionGaussian.fermi_sea(block_diag(hopping + field, hopping - field), SITES)
    return rotate_spin_axis(state, jnp.arccos(jnp.sqrt(weight)))


def magnetic_points() -> pd.DataFrame:
    """Points of Figs. 10 and 11: the correlation `C` at the distance (x, y), and `S` at the momentum pi (x, y) / 5."""
    return pd.read_csv(HERE / "published_1005_5284_fig10_11.csv")


@jax.jit
def neel_correlations(u, weight):
    """Correlations C(x, y) and S(x, y) for a squared projection `weight` of the Néel axis."""
    C, _, S = spin_correlations(neel_state(u, weight), SHAPE)
    return C, S


@cache
def neel_weights() -> pd.Series:
    """Squared projections of the Néel axis on the z axis for u = 1 to 10, from a fit to the points of Fig. 10.

    Every direction of the axis has the same energy. The correlations are linear functions of the squared projection.
    """
    weights = {}
    for u, points in magnetic_points().query("quantity == 'C'").groupby("u"):
        across, along = (np.asarray(neel_correlations(float(u), x)[0])[points["x"], points["y"]] for x in (0.0, 1.0))
        weights[u] = np.dot(along - across, points["value"] - across) / np.dot(along - across, along - across)
    return pd.Series(weights)


def fig8() -> pd.DataFrame:
    """Mean number of particles in plane waves with momenta pi (x, y) / 10, which are twice as dense as the levels."""
    x, y = grid_path([(0, 0), (10, 10), (10, 0), (0, 0)]).T
    waves = np.exp(1j * np.pi / 10 * (np.stack([x, y], axis=-1) @ np.indices(SHAPE).reshape(2, -1))) / 10
    rows = []
    for u in range(1, 11):
        blocks = np.asarray(neel_state(float(u), 1.0).density_matrix).reshape(2, SITES, 2, SITES)
        n = np.einsum("ka,sasb,kb->k", waves.conj(), blocks, waves).real / 2
        rows.append(pd.DataFrame({"u": u, "point": range(len(x)), "x": x, "y": y, "n": n}))
    return pd.concat(rows)


def fig9() -> pd.DataFrame:
    """Local moments, which do not depend on the direction of the Néel axis.

    `monte_carlo` holds the points in the figure from Fig. 4 of Varney et al., Phys. Rev. B 80, 075116 (2009).
    """
    moments = [0.5] + [neel_correlations(float(u), 1.0)[0][0, 0].item() for u in range(1, 11)]
    table = pd.DataFrame({"u": range(11), "moment": moments})
    return table.assign(monte_carlo=table["u"].map(published(9, "C0_QMC").set_index("u")["published"]))


def fig10_11() -> pd.DataFrame:
    """Correlations for the fitted directions of the Néel axis."""
    x, y = grid_path(CORNERS).T
    rows = []
    for u, weight in neel_weights().items():
        C, S = (np.asarray(values)[x, y] for values in neel_correlations(float(u), weight))
        table = {"u": u, "weight": weight, "point": range(len(x)), "x": x, "y": y, "C": C, "S": S}
        rows.append(pd.DataFrame(table))
    return pd.concat(rows)


def fig13() -> pd.DataFrame:
    """Correlations of opposite spins on the sites 1 to 10 of a row with the site 1 for u = 10.

    `A` belongs to one update for each temperature. `stated` is the solution of the gap equation for sites at the
    distance `site`.
    """
    beta = np.arange(1, 101) / 100
    exact = jax.vmap(equilibrium.half_filled_bcs, (None, None, 0))(levels(), 10.0, beta).gap
    amplitudes = {
        "A": updated_gaps(10.0, beta, 1)[1],
        "stated": jax.vmap(equilibrium.half_filled_update, (None, None, 0, 0))(levels(), 10.0, beta, exact)[1],
    }
    projection = np.sqrt(neel_weights()[10])
    sites = jax.vmap(lambda f: equilibrium.neel_opposite_spin(f, projection)[0])
    values = {name: np.asarray(sites(f)) for name, f in amplitudes.items()}
    values["stated"] = np.roll(values["stated"], -1, axis=1)
    axes = {"site": np.tile(np.arange(1, 11), 100), "beta": beta.repeat(10)}
    return pd.DataFrame(axes | {name: array.ravel() for name, array in values.items()})


def fig14() -> pd.DataFrame:
    """Correlation of neighbors and fluctuations of the density against the inverse temperature.

    The projection of the Néel axis follows from the last point of every curve of `A`. The iteration takes 200 updates
    for each temperature until the magnetization vanishes, and then one. For u = 25 it always takes 200. The columns
    with `stated` belong to the solution of the gap equation.
    """
    beta = np.arange(1, 401) / 1000
    ends = published(14, "A").query("x == 0.4").set_index("u")["published"]
    rows = []
    for u, end in ends.items():
        warm = np.arange(1, 401) < np.floor(1000 * critical_beta(levels(), u / 2).item())
        updates = np.where(warm & (u > 25), 1, 200)
        gaps = {
            "": updated_gaps(u, beta, updates)[0],
            "_stated": jax.vmap(equilibrium.half_filled_bcs, (None, None, 0))(levels(), u, beta).gap,
        }
        table = {"u": u, "beta": beta}
        for name, gap in gaps.items():
            m = 2 * np.asarray(gap) / u
            projection = (2 * np.sqrt(end) - 1) / m[-1]
            table |= {f"A{name}": (1 + projection * m) ** 2 / 4, f"O_M{name}": (1 - m**2) / 2}
        rows.append(pd.DataFrame(table | {"projection": projection}))
    return pd.concat(rows)


# ---------------------------------------------------------------------------
# The trap
# ---------------------------------------------------------------------------


def paired_state(H, mu, beta=jnp.inf, fields=None):
    """Solve the equations for the density and the anomalous amplitude of every site.

    Returns the matrix of the mean values, these fields, and the density and the pairing.
    """
    if fields is None:
        fields = jnp.stack([jax.nn.sigmoid(-jnp.diag(H.hopping) - mu), jnp.full(SITES, 0.27)])
    found = equilibrium.singlet_gibbs(*H, fields, beta, potential=mu, tol=1e-9, max_steps=100_000).checked()
    block = found.value
    state = {"density": 2 * jnp.diag(block)[SITES:], "pairing": 2 * jnp.sum(block[:SITES, SITES:] ** 2)}
    return block, found.aux["fields"], state


def momentum_densities(block):
    """Density of holes with the momentum k, and amplitude of a pair with the momenta k and -k, for every k."""
    waves = PeriodicLattice.square(*SHAPE).F_qr
    parts = {"holes": block[:SITES, :SITES], "pairs": block[:SITES, SITES:]}
    return {name: jnp.einsum("ka,ab,kb->k", waves, part, waves.conj()).real for name, part in parts.items()}


class AttractiveTrap(Config):
    """Ground states for an attraction u <= 0 and several potentials mu."""

    u: float
    V_t: float
    mu: tuple[float, ...]

    def compute(self, run):
        H, states = trapped_hubbard(SHAPE, self.u, self.V_t), []
        for mu in self.mu:
            block, _, state = paired_state(H, mu)
            states.append(state | momentum_densities(block))
        return arrays_of(states, mu=self.mu)


class ThermalTrap(Config):
    """Paired states at half filling for the inverse temperatures 0.01 to 2, each found from the colder one before."""

    u: float
    V_t: float

    def compute(self, run):
        H, mu, beta, states = trapped_hubbard(SHAPE, self.u, self.V_t), -self.u / 2, np.arange(200, 0, -1) / 100, []
        _, fields, _ = paired_state(H, mu)
        for x in beta:
            _, fields, state = paired_state(H, mu, x, fields)
            states.append(state)
        return arrays_of(states, beta=beta)


def arrays_of(states: list[dict], **axis):
    """Result of a run, without metrics, from the states for the values of one parameter."""
    arrays = {name: np.asarray(values) for name, values in axis.items()}
    return {}, arrays | {name: np.stack([np.asarray(state[name]) for state in states]) for name in states[0]}


class RepulsiveTrap(Config):
    """Lowest Slater determinants for a repulsion u with N = 0 to 200 particles and any directions of the spins.

    The minimizations for every N start from random fields, and then from the states for N - 1 and N + 1 until no
    energy falls.
    """

    u: float
    V_t: float
    starts: int = 16
    seed: int = 0

    def compute(self, run):
        H, numbers = trapped_hubbard(SHAPE, self.u, self.V_t), range(2 * SITES + 1)
        keys = jax.random.split(jax.random.key(self.seed), len(numbers))

        def from_random_fields(N):
            return lowest_determinant(H, N, random_fields(H, keys[N], self.starts))

        def solve(N, state):
            return lowest_determinant(H, N, mean_field(H, state)[None])

        def converged(N, best):
            """The result `best`, continued from its own mean field while the minimization stops early."""
            for _ in range(3):
                if best.converged:
                    break
                best = solve(N, best.value)
            return best.checked()

        def neighbors(N):
            return [M for M in (N - 1, N + 1) if M in numbers]

        def advance(carry):
            """25 more results from random fields. When all exist, 25 of them become starts for N - 1 and N + 1."""
            k, results, random_starts, queue = carry
            if k < len(numbers):
                part = numbers[k : k + 25]
                results = [converged(N, from_random_fields(N)) if N in part else old for N, old in enumerate(results)]
                return k + len(part), results, np.array([best.objective for best in results]), queue
            waiting = deque(queue[queue >= 0].tolist())
            found = dict(enumerate(results))
            found = lowest_from_neighbors(found, neighbors, solve, waiting=waiting, max_points=25)
            queue = np.array([*waiting, *[-1] * (len(numbers) - len(waiting))])
            return k, list(found.values()), random_starts, queue

        empty = jax.tree.map(lambda x: jnp.zeros(x.shape, x.dtype), jax.eval_shape(from_random_fields, 0))
        start = 0, [empty] * len(numbers), np.zeros(len(numbers)), np.array(numbers)
        finished = lambda carry: carry[0] == len(numbers) and carry[3].max() < 0
        _, results, random_starts, _ = run.checkpointed(start, advance, finished)
        states = []
        for N, best in enumerate(results):
            best = converged(N, best)
            density = jnp.diagonal(best.value.density_matrix).real.reshape(2, SITES).sum(axis=0)
            states.append({"energy": best.objective, "random_starts": random_starts[N], "density": density})
        return arrays_of(states, N=numbers)


@partial(jax.jit, static_argnames="starts")
def random_fields(H, key, starts):
    """Hopping of the 200 modes with random complex elements. Every other one has weaker ones and a staggered field."""
    signs = jnp.asarray(PeriodicLattice.hypercube(SHAPE).sublattice_signs())
    staggered = jnp.arange(starts) % 2 == 1

    def draw(key, staggered):
        noise = jax.random.normal(key, (2 * SITES, 2 * SITES), complex) / np.sqrt(4 * SITES)
        noise *= jnp.where(staggered, 0.5, 2.0)
        field = 0.3 * H.U * staggered * jnp.concatenate([signs, -signs])
        return block_diag(H.hopping, H.hopping) + noise + noise.conj().T + jnp.diag(field)

    return jax.vmap(draw)(jax.random.split(key, starts), staggered)


@jax.jit
def mean_field(H, state):
    """One-body Hamiltonian that has the derivatives of the energy with respect to the density matrix as its entries."""
    field = jax.grad(lambda C: H.energy(FermionGaussian.from_density(C)))(state.density_matrix)
    return 0.5 * (field + field.conj().T)


@jax.jit
def lowest_determinant(H, N, fields):
    """Minimize the energy from the determinants that fill the N lowest levels of every field.

    Without the energies from the single starts (`aux`) the result has the same shapes for any number of fields.
    """
    starts = jax.vmap(FermionGaussian.fermi_sea, (0, None))(fields, N)
    return replace(minimize_multistart(H, starts, normal_only=True, tol=1e-7, max_steps=4000), aux=None)


class TrapRamp(Config):
    """Paired state for u = -6 and mu = 3 while V_t grows from 0.1 to 0.25 in the time T_f, and returns to 0.1."""

    T_f: float
    steps: int = 20  # for each of the 800 changes of V_t

    def compute(self, run):
        V_t = 0.25 - 0.15 * np.abs(np.linspace(-1, 1, 801))
        block, _, _ = paired_state(trapped_hubbard(SHAPE, -6.0, 0.1), 3.0)
        hopping, potentials = rectangular_hopping(SHAPE), 3 + V_t[:, None] * harmonic_trap(SHAPE)
        ramp = spin_block_ramp(
            block, hopping, potentials, jnp.full(len(V_t), -6.0), 2 * self.T_f, substeps=self.steps
        )
        arrays = {"energy": ramp.energy, "pairing": SITES * ramp.pairing / ramp.particles}
        return {}, {"V_t": V_t} | jax.device_get(arrays)


# ---------------------------------------------------------------------------
# Tables of the figures for the trap
# ---------------------------------------------------------------------------

POTENTIALS = tuple(n / 2 for n in range(-10, 11))
ATTRACTIVE = {(V_t, u): AttractiveTrap(u=float(u), V_t=V_t, mu=POTENTIALS) for V_t in TRAPS[1:] for u in range(-10, 1)}
REPULSIVE = {(V_t, u): RepulsiveTrap(u=float(u), V_t=V_t) for V_t in TRAPS for u in range(1, 11)}
WEAK = AttractiveTrap(u=-5.0, V_t=0.01, mu=(2.5,))
HALVED = {V_t: AttractiveTrap(u=-6.0, V_t=V_t / 2, mu=(3.0,)) for V_t in TRAPS[1:]}
THERMAL = {(u, V_t): ThermalTrap(u=u, V_t=V_t) for u in (-10.0, -5.0) for V_t in (0.025, 0.05, 0.1, 0.125, 0.25)}
RAMPS = [TrapRamp(T_f=100.0), TrapRamp(T_f=200.0)]


def central_density(V_t: float, density: np.ndarray) -> np.ndarray:
    """Density at a site next to the centre of the trap. Without a trap all sites are equivalent, and it is the mean."""
    return density[:, CENTRE] if V_t else density.mean(axis=1)


def determinants(runs) -> pd.DataFrame:
    """Energies and central densities of the lowest determinants with N particles.

    `random_starts` holds the lowest energies from the random starts alone.
    """
    tables = []
    for (V_t, u), run in runs.items():
        results = run.load_arrays()
        columns = {name: results[name] for name in ("N", "energy", "random_starts")}
        columns["density"] = central_density(V_t, results["density"])
        tables.append(pd.DataFrame({"V_t": V_t, "u": u} | columns))
    return pd.concat(tables)


def lowest_densities(run, potentials) -> np.ndarray:
    """Densities of the states with the lowest energy E + mu N, for every potential mu."""
    results = run.load_arrays()
    energies = results["energy"] + np.multiply.outer(potentials, results["N"])
    return results["density"][energies.argmin(axis=1)]


def fig12(run) -> pd.DataFrame:
    """Densities for u = 6 and the potential -x - 3 at the abscissa x of the figure: the mean and the extreme sites."""
    x = np.arange(-4, 5) / 2
    density = lowest_densities(run, -x - 3)
    columns = {"mean": density.mean(axis=1), "smallest": density.min(axis=1), "largest": density.max(axis=1)}
    return pd.DataFrame({"x": x} | columns)


def fig15(runs) -> pd.DataFrame:
    """Central densities."""
    rows = [
        (0.0, u, mu, 2 * equilibrium.uniform_bcs(levels(), u, mu).density.item())
        for u, mu in product(range(-10, 1), POTENTIALS)
    ]
    densities = {key: run.load_arrays()["density"] for key, run in runs["attractive"].items()}
    densities |= {key: lowest_densities(run, POTENTIALS) for key, run in runs["repulsive"].items()}
    for (V_t, u), density in densities.items():
        rows += [(V_t, u, mu, n) for mu, n in zip(POTENTIALS, central_density(V_t, density), strict=True)]
    return pd.DataFrame(rows, columns=["V_t", "u", "mu", "density"]).sort_values(["V_t", "u", "mu"])


def half_filled(run) -> dict[str, np.ndarray]:
    """Results for the potential -u/2."""
    results = run.load_arrays()
    return {name: values[results["mu"] == -run.config.u / 2][0] for name, values in results.items()}


def fig16(runs) -> pd.DataFrame:
    x, y = np.indices(SHAPE).reshape(2, -1) + 1
    tables = [{"V_t": run.config.V_t, "h": x, "v": y, "density": half_filled(run)["density"]} for run in runs]
    return pd.concat([pd.DataFrame(table) for table in tables])


def fig17(runs) -> pd.DataFrame:
    """Pairing per particle, with the weights of Fig. 18 for the uniform system at half filling.

    It is set to zero for fewer than two particles, as in the published map.
    """
    free = [(0, mu, 2 * SITES * equilibrium.uniform_bcs(levels(), 0.0, mu).density.item(), 0.0) for mu in POTENTIALS]
    uniform = fig6().assign(pairing=lambda table: SITES * table["pairing"])[["u", "mu", "particles", "pairing"]]
    tables = [pd.concat([uniform, pd.DataFrame(free, columns=uniform.columns)]).assign(V_t=0.0)]
    for (V_t, u), run in runs.items():
        results = run.load_arrays()
        columns = {"mu": results["mu"], "particles": results["density"].sum(axis=1), "pairing": results["pairing"]}
        tables.append(pd.DataFrame({"u": u} | columns).assign(V_t=V_t))
    table = pd.concat(tables).query("mu >= 0")[["V_t", "u", "mu", "particles", "pairing"]]
    per_particle = table["pairing"] / table["particles"].clip(lower=2)
    return table.assign(pairing=per_particle.where(table["particles"] >= 2, 0))


def fig18(runs) -> pd.DataFrame:
    """Pairing per particle at mu = -u/2. For V_t = 0 it is the largest one, without a staggered density.

    There is no pairing in the ground states for a repulsion, see Theorem 2.11 of Bach, Lieb and Solovej.
    """
    rows = [(0.0, u, equilibrium.half_filled_bcs(levels(), -u).pairing.item()) for u in range(-10, 1)]
    for (V_t, u), run in runs.items():
        state = half_filled(run)
        rows.append((V_t, u, state["pairing"] / state["density"].sum()))
    rows += [(V_t, u, 0.0) for V_t, u in product(TRAPS, range(1, 11))]
    return pd.DataFrame(rows, columns=["V_t", "u", "pairing"])


def fig19(runs) -> pd.DataFrame:
    """Pairing per particle at half filling for half of the curvature that the labels `V_t` of the curves state.

    The uniform system has the weights of Fig. 18.
    """
    beta, weights, rows = np.arange(1, 201) / 100, paired_weights(), []
    for u in (-10.0, -5.0):
        uniform = jax.vmap(equilibrium.half_filled_bcs, (None, None, 0))(levels(), -u, beta).pairing
        curves = {0.0: (weights[u] * uniform, uniform)}
        for V_t in TRAPS[1:]:
            results = [runs[u, curvature].load_arrays() for curvature in (V_t / 2, V_t)]
            curves[V_t] = [(result["pairing"] / result["density"].sum(axis=1))[::-1] for result in results]
        for V_t, (pairing, stated) in curves.items():
            rows.append(pd.DataFrame({"u": u, "V_t": V_t, "beta": beta, "pairing": pairing, "stated": stated}))
    return pd.concat(rows)


def fig20(runs) -> pd.DataFrame:
    """Intensity of the pair function for the momenta 2 pi (kx - 6) / 10 and 2 pi (ky - 6) / 10 for u = -6.

    The curvature is half of the one that the labels `V_t` of the panels state, as in Fig. 19.
    """
    n, f, _ = bcs_occupations(levels(), equilibrium.half_filled_bcs(levels(), 6.0).gap, jnp.inf)
    uniform = {"holes": np.asarray(1 - n), "pairs": np.asarray(f)}
    x, y = np.indices(SHAPE).reshape(2, -1) + 1
    rows = []
    for V_t in TRAPS:
        table = {"V_t": V_t, "kx": x, "ky": y}
        states = [half_filled(run) for run in runs[V_t]] if V_t else [uniform, uniform]
        for name, state in zip(("intensity", "stated"), states, strict=True):
            ratio = (state["pairs"] / state["holes"]).reshape(SHAPE)
            table[name] = np.fft.fftshift(ratio**2).ravel()
        rows.append(pd.DataFrame(table))
    return pd.concat(rows)


# ---------------------------------------------------------------------------
# Ramps
# ---------------------------------------------------------------------------


def uniform_ramp(first: float, rate: float) -> pd.DataFrame:
    """Energy and pairing while the interaction changes from `first` to -`first` with a constant rate."""
    u = np.linspace(first, -first, round(80 * abs(first)) + 1)
    substeps = int(np.ceil(0.025 / rate / 0.005))
    ramp = half_filled_ramp(levels(), jnp.asarray(u), 2 * abs(first) / rate, substeps=substeps)
    assert ramp.length_error.max() < 1e-6
    return pd.DataFrame({"u": u.round(3), "energy": ramp.energy, "pairing": ramp.pairing})


def fig21() -> pd.DataFrame:
    """Energies during ramps, and of the ground states (`T_f` = inf).

    The rate is that of a ramp from -10 to 10 in the time T_f in all panels, and the ramps of the main panel also start
    at u = -10. `stated` belongs to ramps from -7 to 7, from -2 to 2 and from 2 to -2 in the time T_f.
    """
    rows = []
    for panel, first, times in (("main", -7.0, (1, 10, 100)), ("a", -2.0, (100, 250)), ("b", 2.0, (100, 250))):
        for T_f in times:
            table = uniform_ramp(-10.0 if panel == "main" else first, 20 / T_f)[["u", "energy"]]
            stated = uniform_ramp(first, 2 * abs(first) / T_f)[["u", "energy"]].rename(columns={"energy": "stated"})
            rows.append(table.merge(stated, on="u").assign(panel=panel, T_f=T_f))
    u = np.arange(-7, 8)
    ground = [equilibrium.half_filled_bcs(levels(), abs(x)).energy.item() - SITES * abs(x) / 4 for x in u]
    rows.append(pd.DataFrame({"u": u, "energy": ground, "stated": ground, "panel": "all", "T_f": np.inf}))
    return pd.concat(rows)[["panel", "T_f", "u", "energy", "stated"]]


def fig22() -> pd.DataFrame:
    """Pairing in the ramps of the insets, for the pairing of the published curves at the start and for pure pairing."""
    first_point = published_ramps(22).query("direction == 'fwd' and x == -2")["published"].mean()
    weight, rows = first_point / equilibrium.half_filled_bcs(levels(), 2.0).pairing.item(), []
    for first, T_f in product((-2.0, 2.0), (100, 250)):
        table = uniform_ramp(first, 20 / T_f)
        stated = uniform_ramp(first, 4 / T_f)["pairing"]
        curves = {"u": table["u"], "pairing": weight * table["pairing"], "stated": stated}
        rows.append(pd.DataFrame({"T_f": T_f, "start": first} | curves))
    return pd.concat(rows)


def fig23_24(runs) -> pd.DataFrame:
    """Energy without the trace of the Hamiltonian, and pairing per particle, while V_t grows and falls."""
    tables = []
    for run in runs:
        ramp = run.load_arrays()
        trace = SITES * (3 - 6 / 4) + harmonic_trap(SHAPE).sum().item() * ramp["V_t"]
        table = pd.DataFrame({"T_f": run.config.T_f, "V_t": ramp["V_t"], "energy": ramp["energy"] - trace})
        table["direction"] = np.where(np.arange(801) <= 400, "increase", "decrease")
        table["pairing"] = ramp["pairing"]
        tables.append(table)
    return pd.concat(tables)


# ---------------------------------------------------------------------------
# Comparison with the published figures
# ---------------------------------------------------------------------------


def on_curves(points: pd.DataFrame, table: pd.DataFrame, keys: list[str], x: str, column: str) -> int:
    """Number of published points that lie on calculated curves within the reading errors `dx` and `dy`."""
    met = 0
    for key, group in points.groupby(keys) if keys else [(None, points)]:
        curve = (table.groupby(keys).get_group(key) if keys else table).sort_values(x)
        values = np.interp(group["x"].values + np.outer([-1, 0, 1], group["dx"]), curve[x], curve[column])
        above = values.max(axis=0) >= group["published"] - group["dy"]
        met += int((above & (values.min(axis=0) <= group["published"] + group["dy"])).sum())
    return met


def in_classes(points: pd.DataFrame, table: pd.DataFrame, keys: list[str], column: str) -> int:
    """Number of published points whose range from `lower` to `upper` contains the calculated value.

    A value on the border of two ranges, such as one particle for each site, belongs to both.
    """
    both = points.merge(table, on=keys, validate="many_to_one")
    assert len(both) == len(points)
    return int(both[column].between(both["lower"] - 1e-6, both["upper"] + 1e-6).sum())


def at_vertices(points: pd.DataFrame, values: pd.DataFrame) -> np.ndarray:
    """Smallest and largest value of a map within the reading errors of vertices of contour lines.

    The columns of `values` belong to `x` and its rows to `y`. The vertices lie on the lines of this grid.
    """
    interpolate = RegularGridInterpolator((values.columns, values.index), values.values.T)
    places = {}
    for name, axis in (("x", values.columns.values), ("y", values.index.values)):
        places[name] = (points[name].values + np.outer([-1, 0, 1], points["d" + name])).clip(axis[0], axis[-1])
        places["line " + name] = axis[abs(points[name].values[:, None] - axis).argmin(axis=1)]
    found = []
    for name, other in (("x", "y"), ("y", "x")):
        line = places["line " + name]
        along = {name: np.broadcast_to(line, places[other].shape), other: places[other]}
        near = abs(line - points[name].values) <= points["d" + name].values
        found.append(np.where(near, interpolate((along["x"], along["y"])), np.nan))
    return np.array([np.nanmin(found, axis=(0, 1)), np.nanmax(found, axis=(0, 1))])


def agreement() -> pd.DataFrame:
    """Numbers of readings in the published figures that agree with the figures here and with the stated settings."""
    tables = {file.stem: read_data(file) for file in DATA.glob("fig*.csv")}
    rows = []

    def add(figure, quantity, points, count, agree, stated=None):
        counts = [count(points, column) if column else None for column in (agree, stated)]
        rows.append((figure, quantity, len(points), *counts))

    def curves(figure, quantity, points, keys, x, agree, stated=None, name=None):
        table = tables[name or f"fig{figure}"]
        add(figure, quantity, points, lambda p, column: on_curves(p, table, keys, x, column), agree, stated)

    def classes(figure, quantity, points, keys, agree, stated=None, name=None):
        table = tables[name or f"fig{figure}"]
        add(figure, quantity, points, lambda p, column: in_classes(p, table, keys, column), agree, stated)

    def map_points(figure):
        return pd.read_csv(HERE / f"published_1005_5284_fig{figure}.csv")

    curves(2, "energy", published(2), [], "u", "exact")
    curves(3, "energy", published(3), ["u"], "mu", "exact", "stated")
    curves(4, "free energy", published(4), ["u"], "beta", "exact", "stated")
    curves(5, "pairing", published(5, "P"), ["u"], "beta", "iterated", "stated")
    classes(6, "pairing", map_points(6), ["u", "mu"], "pairing", "stated")
    curves(7, "relative error", published(7).query("x < 10"), ["L"], "u", "error")
    curves(8, "occupation", published(8), ["u"], "point", "n")
    curves(9, "local moment", published(9, "C0"), [], "u", "moment")
    for figure, name, error in ((10, "C", 0.0013), (11, "S", 0.051)):
        points = magnetic_points().query("quantity == @name")
        points = points.assign(lower=points["value"] - error, upper=points["value"] + error)
        table = tables["fig10_11"].drop_duplicates(["u", "x", "y"])
        add(figure, name, points, lambda p, column, table=table: in_classes(p, table, ["u", "x", "y"], column), name)
    curves(12, "density", published(12), [], "x", "mean")
    points = map_points(13).rename(columns={"d": "site"})
    points = points.assign(lower=points["published"] - points["dy"], upper=points["published"] + points["dy"])
    classes(13, "correlation", points, ["site", "beta"], "A", "stated")
    # The last point of every curve of A determines the projection of the Néel axis.
    curves(14, "A", published(14, "A").query("x < 0.4"), ["u"], "beta", "A", "A_stated")
    curves(14, "O_M", published(14, "O_M"), ["u"], "beta", "O_M", "O_M_stated")
    points = map_points(15).rename(columns={"u_left": "u", "mu_low": "mu"})
    classes(15, "density, u < 0", points.query("u < 0"), ["V_t", "u", "mu"], "density")
    classes(15, "density, u >= 0", points.query("u >= 0"), ["V_t", "u", "mu"], "density")
    points = map_points(16)
    points = points.assign(lower=points["published"] - points["dy"], upper=points["published"] + points["dy"])
    classes(16, "density", points, ["V_t", "h", "v"], "density")
    printed = map_points(17)
    exchanged = printed.assign(u=-2 * printed["mu"], mu=-printed["u"] / 2)
    keys = ["V_t", "u", "mu"]
    counts = [in_classes(points, tables["fig17"], keys, "pairing") for points in (exchanged, printed)]
    rows.append((17, "pairing", len(printed), *counts))
    rows.append((17, "particles", *particle_lines(tables["fig17"], map_points("17_particles"))))
    points = published(18, "P")
    curves(18, "pairing, u < 0, trap", points.query("V_t > 0 and u < 0"), ["V_t"], "u", "pairing")
    curves(18, "pairing, u >= 0", points.query("u >= 0"), ["V_t"], "u", "pairing")
    curves(19, "pairing", published(19), ["u", "V_t"], "beta", "pairing", "stated")
    rows.append((20, "contour lines", *pair_lines(tables["fig20"], map_points(20))))
    panels = {"fwd": "a", "rev": "b", "main": "main"}
    points = published_ramps(21).assign(panel=lambda table: table["direction"].map(panels).fillna("all"))
    points = points.fillna({"T_f": np.inf})
    curves(21, "energy, ground states", points.query("panel == 'all'"), ["panel", "T_f"], "u", "energy")
    curves(21, "energy, ramps", points.query("panel != 'all'"), ["panel", "T_f"], "u", "energy", "stated")
    points = published_ramps(22).assign(start=lambda table: table["direction"].map({"fwd": -2.0, "rev": 2.0}))
    # The first points of the ramps from u = -2 determine the pairing at the start.
    curves(22, "pairing", points.query("start != x or x > 0"), ["start", "T_f"], "u", "pairing", "stated")
    for figure, name in ((23, "energy"), (24, "pairing")):
        points = published_ramps(figure).replace({"direction": {"inc": "increase", "dec": "decrease"}})
        curves(figure, name, points, ["direction", "T_f"], "V_t", name, name="fig23_24")
    return pd.DataFrame(rows, columns=["figure", "quantity", "readings", "agree", "stated"]).astype({"stated": "Int64"})


def particle_lines(table: pd.DataFrame, points: pd.DataFrame) -> tuple[int, int, int]:
    """Vertices of the lines of constant particle number in Fig. 17: all, and those on our lines with the axes
    exchanged and with the printed axes.
    """
    points = points.rename(columns={"u": "x", "mu": "y", "du": "dx", "dmu": "dy"})
    exchanged = {"x": -2 * table["mu"], "y": -table["u"] / 2}
    printed = {"x": table["u"], "y": table["mu"]}
    counts = []
    for axes in (exchanged, printed):
        agree = 0
        for V_t, group in points.groupby("V_t"):
            values = table.assign(**axes).query("V_t == @V_t").pivot(index="y", columns="x", values="particles")
            low, high = at_vertices(group, values)
            agree += ((low <= group["N"] + 1e-6) & (high >= group["N"] - 1e-6)).sum()
        counts.append(agree)
    return len(points), *counts


def pair_lines(table: pd.DataFrame, points: pd.DataFrame) -> tuple[int, int, int]:
    """Contour lines in Fig. 20: all, and those along which our intensities can be constant for both curvatures."""
    points = points.rename(columns={"kx": "x", "ky": "y"})
    counts = {"intensity": 0, "stated": 0}
    lines = points.groupby(["V_t", "level"])
    for (V_t, _), group in lines:
        for name in counts:
            values = table.query("V_t == @V_t").pivot(index="ky", columns="kx", values=name)
            low, high = at_vertices(group, values)
            counts[name] += int(low.max() <= high.min())
    return lines.ngroups, *counts.values()


TABLES = {5: ("fig5", "table1"), 10: ("fig10_11",), 11: ("fig10_11",), 23: ("fig23_24",), 24: ("fig23_24",)}
FIGURES = {
    f"fig{n}": (getattr(figures, f"draw_fig{n}"), *(f"{table}.csv" for table in TABLES.get(n, (f"fig{n}",))))
    for n in range(2, 25)
}


def main(options: SweepOptions) -> None:
    uniform = (fig2, fig3, fig4, fig5, table1, fig6, fig7, fig8, fig9, fig10_11, fig13, fig14, fig21, fig22)
    trapped = {
        "determinants.csv": (REPULSIVE, determinants),
        "fig12.csv": (REPULSIVE[0.0, 6], fig12),
        "fig15.csv": ({"attractive": ATTRACTIVE, "repulsive": REPULSIVE}, fig15),
        "fig16.csv": ([WEAK, *(ATTRACTIVE[V_t, -5] for V_t in TRAPS[1:])], fig16),
        "fig17.csv": (ATTRACTIVE, fig17),
        "fig18.csv": (ATTRACTIVE, fig18),
        "fig19.csv": (THERMAL, fig19),
        "fig20.csv": ({V_t: (HALVED[V_t], ATTRACTIVE[V_t, -6]) for V_t in TRAPS[1:]}, fig20),
        "fig23_24.csv": (RAMPS, fig23_24),
    }
    files = {f"{content.__name__}.csv": (None, content) for content in uniform} | trapped
    files["agreement.csv"] = (None, agreement)
    pictures = str(HERE / "figs_1005" / "repro_1005_{}.pdf")
    make_files(files, DATA, options, plot=partial(draw_figures, FIGURES, DATA, pictures))


if __name__ == "__main__":
    run_cli(SweepOptions, main)
