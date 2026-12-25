r"""Ground states and light pulses in the Hubbard–Holstein model on small periodic clusters, shared by these scripts.

A `Point` is one ground state with its observables and a `Pulse` one evolution in time. Energies are in units of the
hopping, times in units of its inverse, and $\lambda = g^2 / \omega$ is the coupling to phonons of frequency $\omega$.
Each script lists the configurations of its figures, computes them with `gaussianx.experiment.sweep_cli`, which skips
those that are stored in `runs/`, and writes its tables from the stored results.

Needs `gaussianx[benchmarks,quspin]`.
"""

from collections.abc import Callable, Mapping, Sequence
from functools import lru_cache, partial
from math import sqrt
from pathlib import Path
from typing import Literal

import jax
import numpy as np
import pandas as pd

from gaussianx import plotting, solvers
from gaussianx.ed import QuSpinEDBackend, plan
from gaussianx.experiment import Config, Run, records
from gaussianx.lattice import PeriodicLattice
from gaussianx.models import ngsed
from gaussianx.results import SolveResult
from gaussianx.vqs import EffectiveHubbardHamiltonian

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"
ASSETS = HERE.parents[1] / "docs" / "assets" / "benchmarks" / "wang_2020_ngsed"

CLUSTERS = {
    "dimer_2": PeriodicLattice.dimer,
    "square_2x2": partial(PeriodicLattice.square, 2, 2),
    "tilted_8": PeriodicLattice.tilted_8,
    "tilted_10": PeriodicLattice.tilted_10,
    "square_4x4": partial(PeriodicLattice.square, 4, 4),
}


@lru_cache
def cluster(name: str) -> PeriodicLattice:
    with jax.enable_x64():
        return CLUSTERS[name]()


@lru_cache
def matter_backend(name: str, n_up: int, n_dn: int) -> QuSpinEDBackend:
    """Exact electrons in the sectors of momentum and spin flip that a uniform vector potential preserves."""
    lattice = cluster(name)
    with jax.enable_x64():
        field = None if lattice.is_dimer else ngsed.peierls_test_field(lattice)  # no pulse acts on the dimer
        hopping = lattice.hopping_matrix(A_vec=field)
        H = EffectiveHubbardHamiltonian.from_hopping(hopping)
        sectors = plan(H, lattice=lattice, n_particles=(n_dn, n_up))
    return QuSpinEDBackend(lattice.n_sites, n_dn, n_up, sectors=sectors)


class Point(Config, kw_only=True):
    r"""Ground state of the model on a cluster.

    It is the variational state of lowest energy among those reached from the default starts of `solve_ngsed_ground`,
    or from another `start`:

    - `"weak"`: 0.05 times the Lang–Firsov displacements, with the plain iteration of the papers;
    - `"warm_up"`: continuation at fixed $\lambda$ from 16 times the phonon frequency (`1910.01792`, Appendix C);
    - `"cdw"`: displacements that favor charge order at $(\pi, \pi)$;
    - `"search"`: the default starts and one that favors $(\pi, 0)$ and $(0, \pi)$. On 8 sites with 6 electrons only
      this one reaches the lowest state at $u = 2 \lambda$ for $2.5 \le \lambda \le 4$.

    With `max_phonons` the phonons are exact instead, up to this number of quanta. Infinitely fast phonons
    (`omega=None`) leave the attraction $-2 \lambda$ between electrons on a site and the energy $-\lambda$ per electron.
    """

    cluster: str = "tilted_8"
    n_up: int = 4
    n_dn: int = 4
    u: float
    lam: float
    omega: float | None
    start: Literal["default", "weak", "warm_up", "cdw", "search"] = "default"
    max_phonons: int | None = None

    @property
    def lattice(self) -> PeriodicLattice:
        return cluster(self.cluster)

    @property
    def backend(self) -> QuSpinEDBackend:
        return matter_backend(self.cluster, self.n_up, self.n_dn)

    @property
    def model(self) -> dict[str, float]:
        """Couplings as the functions of `gaussianx.models.ngsed` name them."""
        if self.omega is None:
            return dict(U=self.u - 2.0 * self.lam, omega=1.0, g=0.0)
        return dict(U=self.u, omega=self.omega, g=sqrt(self.lam * self.omega))

    def solve(self, **options) -> SolveResult:
        """Solve with `options` of `solve_ngsed_ground`, or without any from `start`."""
        lattice = self.lattice
        solve = partial(ngsed.solve_ngsed_ground, lattice, self.n_up, self.n_dn, backend=self.backend, **self.model)
        if options or self.start == "default":
            return solve(**options)
        if self.start == "weak":
            return solve(init_lam_frac=0.05, accelerate=False)
        if self.start == "warm_up":
            state = None
            for omega in (16 * self.omega, 8 * self.omega, 4 * self.omega, 2 * self.omega, self.omega):
                result = solve(omega=omega, g=sqrt(self.lam * omega), init_state=state)
                state = result.checked().value
            return result
        axes = [lattice.momentum_index(q) for q in ((np.pi, 0.0), (0.0, np.pi))]
        if self.start == "cdw":
            fractions = np.full(lattice.n_sites, 0.15)
            fractions[axes] = 0.3  # away from half filling, keeps the symmetry of the cluster
            fractions[lattice.q_idx_pi] = 0.95
            return solve(init_lam_frac=fractions)
        fractions = np.full(lattice.n_sites, 0.25)
        fractions[axes] = 0.75, 0.55
        return solvers.lowest_start({"default": solve, "axes": partial(solve, init_lam_frac=fractions)})

    def observables(self, state) -> dict:
        return ngsed.ngsed_observables(self.lattice, state, backend=self.backend, **self.model)

    def gap(self, state) -> float:
        """First excitation energy of the electrons in the Hamiltonian that `state` leaves them, per site."""
        gap = ngsed.ngsed_excitation_gap(self.lattice, state, backend=self.backend, **self.model)
        return gap / self.lattice.n_sites

    def compute(self) -> dict:
        """Observables of `ngsed_observables`, the displacements `u_q`, `gap_per_site` and the number of `steps`, or
        the observables of `exact_hubbard_holstein_ed` for exact phonons."""
        if self.max_phonons is not None:
            return ngsed.exact_hubbard_holstein_ed(
                self.lattice, self.n_up, self.n_dn, **self.model, n_ph_max=self.max_phonons
            )
        result = self.solve().checked()
        state = result.value
        observables = self.observables(state)
        observables |= {"u_q": state.u_q, "gap_per_site": self.gap(state), "steps": result.steps}
        if self.omega is None:
            relaxation = self.lam * (self.n_up + self.n_dn)
            observables["E"] -= relaxation
            observables["E_per_site"] -= relaxation / self.lattice.n_sites
        return {name: np.asarray(value).real.tolist() for name, value in observables.items()}


@lru_cache
def ground_state(point: Point):
    """State of `point`, from which several pulses can start."""
    return point.solve().checked().value


class Pulse(Config, kw_only=True):
    r"""Evolution of the ground state `initial` in a light pulse along the diagonal of the lattice.

    The vector potential $A(t) = A_0 e^{-(t - t_0)^2 / 2 \sigma^2} \cos \Omega (t - t_0)$ is centered at $t_0$ =
    `center`. The evolution begins at `begin`, takes `steps` steps `dt` and stores every `stride`-th state. With `u`
    the interaction jumps to this value at the beginning.
    """

    initial: Point
    begin: float
    dt: float
    steps: int
    stride: int
    A0: float = 0.0
    Omega: float = 0.0
    sigma: float = 2.5
    center: float = 0.0
    u: float | None = None

    @property
    def model(self) -> dict[str, float]:
        """Couplings during the evolution."""
        return self.initial.model | ({} if self.u is None else {"U": self.u})

    def field(self, t):
        """Vector potential at time `t`."""
        return ngsed.gaussian_peierls_pulse(self.A0, self.Omega, self.sigma, t0=self.center)(t)

    def compute(self) -> tuple[dict, dict]:
        """Times `t` and the observables at these times."""
        point, model = self.initial, self.model
        lattice, grid = point.lattice, dict(dt=self.dt, n_steps=self.steps, stride=self.stride)
        if point.max_phonons is not None:
            exact = ngsed.exact_hubbard_holstein_ed(
                lattice, point.n_up, point.n_dn, **model, n_ph_max=point.max_phonons, A_fn=self.field, **grid
            )
            rows = exact["traj"]
            return {}, {"t": exact["times"]} | {name: np.array([row[name] for row in rows]) for name in rows[0]}
        model["backend"] = point.backend

        def observe(t, state):
            return ngsed.ngsed_observables(lattice, state, **model, A_vec=self.field(t))

        _, times, samples = ngsed.evolve_td_ngsed(
            lattice, ground_state(point), **model, A_fn=self.field, t0=self.begin, **grid, observe=observe
        )
        return {}, {"t": times} | samples


def compute(task: Point | Pulse, _run: Run):
    with jax.enable_x64():
        return jax.device_get(task.compute())


def table(points: Sequence[Point], root: Path = RUNS) -> pd.DataFrame:
    """One row per point with its observables, the `lattice`, the coupling `lambda` and the number `N` of sites."""
    rows = pd.DataFrame(records(Run.of(point, root) for point in points))
    rows = rows.rename(columns={"cluster": "lattice", "lam": "lambda"})
    return rows.assign(N=[point.lattice.n_sites for point in points])


@plotting.style()
def save_figures(figures: Mapping[str, Callable]) -> None:
    """Draw figures named `fig<number>_<paper>_<subject>`, as PDF files here and as pictures for the documentation."""
    for name, draw in figures.items():
        number, paper, _ = name.split("_", 2)
        picture = ASSETS / f"repro_{paper}_{number}.webp"
        plotting.savefig(draw(), HERE / f"{name}.pdf", webp=picture, dpi=200, max_width=1650, close=True)
