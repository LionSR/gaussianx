r"""Figures 1–11 and Tables I and II of S. Jiang and T. Shi, `arXiv:2607.08176`, on lattices of 8 to 12 sites.

The electrons are exact here (`gaussianx.ed.QuSpinEDBackend`). With `--cluster` they are matrix-product states
(`gaussianx.tn.QuimbMPSBackend`, `[tn]` extra) on the lattices of the paper: chains of 80 and 120 sites, rings of 16
and 120 sites, cylinders of $48 \times 4$ and $48 \times 3$ sites and a torus of $4 \times 4$ sites. Only states with
translation-invariant phonon parameters keep exact electrons. This is much too slow at present, because the tensors
do not use the conservation of the particle numbers.

Run from the repository root::

    python benchmarks/ngsmps/reproduce_2607_08176_gallery.py --stage run --workers 8
    python benchmarks/ngsmps/reproduce_2607_08176_gallery.py --stage collect  # `data_2607/` and the figures

`--stage plot` only draws the figures (`gallery_figures.py`) from `data_2607/`.
"""

import sys
from functools import lru_cache, partial
from math import prod, sqrt
from operator import attrgetter
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal

import gallery_figures
import jax
import jax.numpy as jnp
import numpy as np
import xarray as xr

from gaussianx import plotting
from gaussianx.ed import QuSpinEDBackend, plan
from gaussianx.experiment import Config, Run, read_arrays, sweep_cli, write_arrays, write_rows
from gaussianx.lattice import Lattice, PeriodicLattice
from gaussianx.models.ngsed import peierls_test_field, solve_ngsed_ground, solve_ngsmps_realspace_ground
from gaussianx.observable import microscope
from gaussianx.observable.pairing import cooper_channel_correlations, dressed_pair_correlations
from gaussianx.vqs import EffectiveHubbardHamiltonian, PairCorrelations

HERE = Path(__file__).resolve().parent
DATA, RUNS = HERE / "data_2607", HERE / "runs"
ASSETS = HERE.parents[1] / "docs" / "assets" / "benchmarks" / "jiang_2026_ngsmps"

# Published exponents (K_rho, K_sigma, K_d) and hopping amplitudes along x and y at (u, lambda)
TABLE_1 = {
    (4.0, 2.0): (1.68, 1.64, 1.68), (4.4, 2.0): (1.75, 1.49, 1.70), (4.8, 2.0): (2.08, 1.02, 1.90),
    (8.0, 4.0): (1.71, 1.63, 1.72), (8.3, 4.0): (1.97, 1.28, 1.82),
}
TABLE_2 = {(0.0, 0.0): (1.0, 1.0), (2.0, 1.0): (0.930, 0.929), (4.0, 2.0): (0.862, 0.861), (8.0, 4.0): (0.730, 0.730)}


@lru_cache
def periodic_lattice(geometry: str, shape: tuple[int, ...]) -> PeriodicLattice:
    return PeriodicLattice.tilted_8() if geometry == "tilted" else PeriodicLattice.hypercube(shape)


@lru_cache
def electrons(n_sites: int, n_dn: int, n_up: int, max_bond: int | None):
    """Exact electrons, or matrix-product states with a maximal bond dimension."""
    if max_bond is None:
        return QuSpinEDBackend(n_sites, n_dn, n_up)
    from gaussianx.tn import QuimbMPSBackend, QuimbMPSConfig  # optional packages

    config = QuimbMPSConfig(max_bond=max_bond, max_sweeps=16, dmrg_tol=1e-8, penalty=15.0, max_number_var=1e-5)
    return QuimbMPSBackend(n_sites, n_dn, n_up, config=config)


@lru_cache
def electrons_with_momentum(lattice: PeriodicLattice, n_dn: int, n_up: int) -> QuSpinEDBackend:
    """Exact electrons in sectors of translations and spin.

    The sectors belong to a hopping in a field without the point group, which the phonons of doped electrons can break.
    """
    H = EffectiveHubbardHamiltonian.from_hopping(lattice.hopping_matrix(A_vec=peierls_test_field(lattice)))
    return QuSpinEDBackend(lattice.n_sites, n_dn, n_up, sectors=plan(H, lattice=lattice, n_particles=(n_dn, n_up)))


class Point(Config, kw_only=True):
    r"""Hubbard–Holstein model on a small lattice, and the ansatz for its ground state.

    A cylinder is periodic along $y$, and `tilted` is the square torus of eight sites. The displacement of a site
    couples to its own density with $g_0 = \sqrt{\lambda \omega}$, and on chains with $g_0$ times `tail[d - 1]` to the
    densities at distance $d$. The `field` acts on the first site.

    The parameters of the phonons are free in real space (`ansatz="real"`) or invariant under translations
    (`"momentum"`). In real space, `start="uniform"` begins with equal sites, and the density stays uniform unless
    rounding errors grow.
    """

    geometry: Literal["open", "cylinder", "periodic", "tilted"]
    shape: tuple[int, ...]
    holes: int = 0
    U: float
    lam: float
    omega: float
    tail: tuple[float, ...] = ()
    field: float = 0.0
    ansatz: Literal["real", "momentum"] = "real"
    start: Literal["default", "uniform"] = "default"
    bond_pairs: bool = False
    max_bond: int | None = None

    @property
    def slug(self) -> str:
        sites = "x".join(map(str, self.shape))
        return f"{self.geometry}-{sites}-holes{self.holes}-U{self.U:g}-lam{self.lam:g}-omega{self.omega:g}"

    @property
    def n_sites(self) -> int:
        return prod(self.shape)

    @property
    def sector(self) -> tuple[int, int]:
        """Numbers of electrons with spin down and up."""
        n = self.n_sites - self.holes
        return n // 2, n - n // 2

    @property
    def lattice(self) -> Lattice | PeriodicLattice:
        if self.geometry in ("periodic", "tilted"):
            return periodic_lattice(self.geometry, self.shape)
        return Lattice.rectangular(self.shape, pbc=(False, self.geometry == "cylinder")[: len(self.shape)])

    @property
    def coupling(self) -> np.ndarray:
        """Coupling of the displacement of site `l` to the density of site `j`."""
        distance = np.abs(np.subtract.outer(np.arange(self.n_sites), np.arange(self.n_sites)))
        if self.geometry == "periodic":
            distance = np.minimum(distance, self.n_sites - distance)
        return sqrt(self.lam * self.omega) * np.array([1.0, *self.tail, *np.zeros(self.n_sites)])[distance]

    @property
    def bonds(self) -> np.ndarray:
        """Bonds of a chain or cylinder: first those along `y` from every site, and then those along `x`."""
        lattice = self.lattice
        return np.stack([lattice.sources, lattice.targets], axis=-1)[np.argsort(lattice.edge_bonds, kind="stable")]

    def solve(self):
        """Result of the solver, backend of the electrons, and their moments."""
        coupling, (n_dn, n_up) = jnp.asarray(self.coupling), self.sector
        if self.ansatz == "momentum":
            backend = electrons_with_momentum(self.lattice, n_dn, n_up)
            g_q = self.lattice.real_to_momentum_corr(coupling)
            solution = solve_ngsed_ground(self.lattice, n_up, n_dn, self.U, self.omega, g_q, backend=backend)
            return solution.checked(), backend, backend.moments(solution.value.matter_state)
        backend = electrons(self.n_sites, n_dn, n_up, self.max_bond)
        hopping = self.lattice.hopping_matrix().at[0, 0].add(self.field)
        start = {"init_W_x": 0.95 * coupling / self.omega} if self.start == "uniform" else {}
        solution = solve_ngsmps_realspace_ground(hopping, self.U, coupling, self.omega, backend, **start)
        return solution.checked(), backend, solution.value.moments

    def compute(self) -> tuple[dict[str, Any], dict[str, Any]]:
        r"""Energy and record of the solver, and the arrays from which the figures follow.

        `W_x` are the displacements that follow the electrons, and `dressing` is the reduction of the hopping by the
        phonons. `one_rdm` includes it, and the correlations between pairs on sites and on `bonds` include the
        corresponding reduction for pairs.
        """
        solution, backend, moments = self.solve()
        state = solution.value
        dressing = state.weyl.hopping_dressing(state.bosons.Delta_R, state.bosons.Gamma_b).real
        bonds = self.bonds if self.bond_pairs else []
        pairs = backend.pair_correlations(state.matter_state, bonds=bonds)
        pairs = dressed_pair_correlations(state.weyl, state.bosons, pairs, bonds=bonds)
        arrays = {
            "W_x": state.weyl.W_x,
            "dressing": dressing,
            "one_rdm": dressing * moments.one_rdm.real,
            "density": moments.density,
            "doublons": jnp.diag(moments.nn_du),
            "density_density": moments.density_density,
            "spin_spin": moments.spin_spin,
            "site_pairs": pairs.P_s_ij.real,
        }
        if self.bond_pairs:
            arrays["bond_pairs"] = pairs.P_bond.real
        record = {name: getattr(solution, name) for name in ("converged", "residual", "steps")}
        return {"energy": solution.objective, **record}, arrays


def compute(point: Point, _run: Run):
    with jax.enable_x64():
        return jax.device_get(point.compute())


def grid(published: bool = False) -> dict[str, Any]:
    r"""Points of the figures and tables, in nested lists that follow the axes of the arrays in `data_2607/`.

    With `published` they have the sizes of the paper. The small lattices have the fillings closest to those.
    """

    def size(small, paper):
        return paper if published else small

    point = partial(Point, max_bond=size(None, 1024))
    wide, holes = size((5, 2), (48, 4)), size(2, 24)
    cylinder = partial(point, geometry="cylinder", omega=5.0)
    undoped = partial(cylinder, shape=wide, bond_pairs=True)
    doped = partial(point, geometry="cylinder", shape=wide, holes=holes)
    extended = partial(point, U=8.0, lam=0.45, omega=0.2, tail=(0.5,))  # couplings 0.3 t and 0.15 t
    torus = partial(point, **size(dict(geometry="tilted", shape=(8,)), dict(geometry="periodic", shape=(4, 4))))
    momentum = partial(torus, ansatz="momentum", max_bond=None)

    def ranges(geometry, sites, dopings):
        r"""Couplings proportional to $1 / \sqrt{1 + d^2}$ up to the distance `r_g`."""
        chain = partial(point, geometry=geometry, shape=(sites,), U=8.0, omega=0.12)
        tails = [tuple(1.0 / sqrt(1.0 + d**2) for d in range(1, r_g + 1)) for r_g in range(5)]
        lams = (0.04, 0.15, 0.34, 0.61, 0.96, 1.37)
        return [[[chain(holes=n, tail=tail, lam=lam) for lam in lams] for tail in tails] for n in dopings]

    def both(us, **model):
        """Translation-invariant phonon parameters (`ed`) and free ones (`mps`), as the stored arrays call them."""
        return {"ed": [momentum(U=u, **model) for u in us], "mps": [torus(U=u, **model) for u in us]}

    us, lams = np.linspace(0.0, 9.0, 19).tolist(), np.linspace(1.0, 7.0, 13).tolist()
    chain, few, many = size((10, 1, 2), (120, 8, 18))
    rings = size(((10, range(5)), (8, (0, 2)), (12, (0, 2))), ((120, range(0, 21, 2)),))
    us_c, doped_torus = (2.0, 4.0, 6.0, 6.6, 7.0, 8.0, 10.0), dict(lam=4.0, omega=1.0, holes=2)
    return {
        "fig1": {
            "ring": ranges("periodic", *size((8, (1, 2)), (16, (2, 4)))),
            "chain": ranges("open", *size((10, (1, 2)), (80, (10, 20)))),
        },
        "fig2": {
            "separated": extended(geometry="open", shape=(chain,), holes=few),
            "uniform": extended(geometry="open", shape=(chain,), holes=many, bond_pairs=True),
        },
        "fig3": {
            "points": [
                [cylinder(shape=size((4, 2), (48, 4)), U=u, lam=lam) for u in us]
                for lam in (0.0, 0.4, 0.6, 1.0, 1.5, 2.0, 3.0, 4.0)
            ]
        },
        "fig4_tables": {
            "without_repulsion": undoped(U=0.0, lam=0.4),
            "cut": [undoped(U=u, lam=1.0) for u in (1.6, 1.8, 2.0, 2.4, 2.8)],
        },
        "tables": {
            "exponents_at": [undoped(U=u, lam=lam) for u, lam in TABLE_1],
            "hopping_at": [undoped(U=u, lam=lam) for u, lam in TABLE_2],
            "torus": [
                Point(geometry="tilted", shape=(8,), U=u, lam=lam, omega=5.0, ansatz="momentum") for u, lam in TABLE_2
            ],
        },
        "fig5_7": {"models": [doped(U=8.0, lam=lam, omega=w) for lam, w in ((0.0, 1.0), (1.0, 0.2), (1.0, 1.0))]},
        "fig6": {"cylinder": doped(U=2.0, lam=2.0, omega=1.0)},
        "fig8": {
            "extended": [[extended(geometry="periodic", shape=(L,), holes=n) for n in dopings] for L, dopings in rings],
            "onsite": [
                point(geometry="periodic", shape=(rings[0][0],), holes=n, U=8.0, lam=1.0, omega=0.2)
                for n in size((0, 2, 4), range(0, 21, 2))
            ],
        },
        "fig9": {
            "a": both((2.0, 3.2, 3.6, 4.0, 6.0, 8.0), lam=2.0, omega=5.0),
            "b": both((4.0, 6.0, 7.0, 7.2, 8.0, 10.0), lam=4.0, omega=5.0),
            "c": both(us_c, **doped_torus) | {"uniform": [torus(U=u, **doped_torus, start="uniform") for u in us_c]},
        },
        "fig10": {
            "cylinder": undoped(U=8.0, lam=4.0),
            "ladder": point(geometry="open", shape=wide, U=0.0, lam=0.4, omega=5.0, field=-0.02),
        },
        "fig11": {
            "odd": [cylinder(shape=(3, 3), U=10.0, lam=lam) for lam in lams],
            "even": [cylinder(shape=(4, 2), U=10.0, lam=lam) for lam in lams],
            "three_legs": cylinder(shape=size((4, 3), (48, 3)), U=10.0, lam=4.0, bond_pairs=True),
        },
    }


def load(point: Point, root: Path) -> SimpleNamespace:
    """Energy, record of the solver and arrays of a finished point."""
    run = Run.of(point, root)
    return SimpleNamespace(point=point, **run.metrics, **run.load_arrays())


def each(quantity, solutions) -> np.ndarray:
    """`quantity` of every solution in nested lists, as an array with their axes."""
    return np.array(jax.tree.map(quantity, solutions))


def solver_record(prefix: str, dims, solutions) -> dict[str, Any]:
    names = ("converged", "residual", "steps", "energy")
    return {f"{prefix}_{name}": (dims, each(attrgetter(name), solutions)) for name in names}


def spins(s) -> np.ndarray:
    r"""$\langle \mathbf{S}_i \cdot \mathbf{S}_j \rangle = 3 \langle S^z_i S^z_j \rangle$ of a spin singlet."""
    return 0.75 * s.spin_spin


def connected(s) -> np.ndarray:
    """Correlations between the deviations of the densities from their means."""
    return s.density_density - np.outer(s.density, s.density)


def structure_factor(s, correlations: np.ndarray, q=(np.pi, np.pi)) -> np.ndarray:
    r"""$\frac{1}{N} \sum_{ij} \mathrm{e}^{\mathrm{i} q (r_i - r_j)} C_{ij}$ at one momentum or an array of momenta."""
    lattice = s.point.lattice
    r = lattice.coords if isinstance(lattice, PeriodicLattice) else lattice.positions
    displacements = (r[:, None] - r).reshape(-1, r.shape[1])
    return np.asarray(microscope.structure_factor(displacements, correlations.ravel(), np.asarray(q))).real / len(r)


def legs(matrix: np.ndarray, Ly: int) -> np.ndarray:
    """Mean of `matrix` between the sites `(x, y)` and `(x', y)` over the legs `y` of a cylinder."""
    Lx = len(matrix) // Ly
    return np.einsum("xyzy->xz", matrix.reshape(Lx, Ly, Lx, Ly)) / Ly


def along_x(correlations: np.ndarray, Ly: int) -> np.ndarray:
    """Mean over the pairs of sites `(x, y)` and `(x + r, y)` for `r = 1, 2, ...`."""
    mean = legs(correlations, Ly)
    return np.array([np.diagonal(mean, r).mean() for r in range(1, len(mean))])


def pairs_along_x(s) -> tuple[np.ndarray, np.ndarray]:
    """Correlations between parallel singlets along `x`, and between singlets along `x` and along `y`."""
    N, Ly = s.point.n_sites, s.point.shape[1]
    x_bonds = s.bond_pairs[N:]
    return along_x(x_bonds[:, N:], Ly), along_x(x_bonds[:, : N - Ly], Ly)


def plaquette_pairs_along_x(s) -> np.ndarray:
    """Correlations of $d$-wave pairs on plaquettes, or of singlets on the rungs if the cylinder has two legs."""
    N, Ly = s.point.n_sites, s.point.shape[1]
    if Ly == 2:
        return along_x(np.abs(s.bond_pairs[:N, :N]), Ly)
    pairs = PairCorrelations(s.site_pairs, s.bond_pairs)
    d_wave = cooper_channel_correlations(pairs, s.point.bonds, "d_plaquette", shape=s.point.shape)
    return along_x(np.abs(np.asarray(d_wave).real), Ly)


def localized_polaron_V(s) -> np.ndarray:
    r"""Interaction $V = 2\omega W^T W - 2 g^T W - 2 W^T g$ of Eq. (10), where $W$ is `W_x` with shifted rows.

    A constant added to a row of $W$ changes $V$, but not the state at a fixed number of electrons. The paper does not
    state its choice. On rings the zero-momentum part of $W$ is reduced here like the part with the smallest momentum:
    $W_{q=0} = W_q g_{q=0} / g_q$ with $q = 2\pi/L$ from the first row. On open lattices the 15th percentile of each
    row vanishes, so that the elements between distant sites are small.
    """
    W, g = s.W_x, s.point.coupling
    if s.point.geometry == "periodic":
        wave = np.exp(-2j * np.pi * np.arange(len(W)) / len(W))
        ratio = (W[0] @ wave / (g[0] @ wave)).real
        W = W - np.mean(W - ratio * g, axis=1, keepdims=True)
    else:
        W = W - np.percentile(W, 15, axis=1, keepdims=True)
    return 2.0 * s.point.omega * W.T @ W - 2.0 * (g.T @ W + W.T @ g)


def fig1(ring, chain) -> dict[str, Any]:
    """Attraction between neighbors, and the spread of the density over the sites of a ring or inside a chain."""

    def around_ring(s):
        sites = np.arange(s.point.n_sites)
        return abs(localized_polaron_V(s)[sites, np.roll(sites, -1)].mean())

    def in_the_middle(s):
        center = s.point.n_sites // 2
        return abs(np.diagonal(localized_polaron_V(s), 1)[center - 2 : center + 2].mean())

    dims = ("doping", "r_g", "lambda")
    return {
        "L_pbc": ring[0][0][0].point.n_sites,
        "L_obc": chain[0][0][0].point.n_sites,
        "rgs": ("r_g", each(lambda s: len(s.point.tail), [row[0] for row in ring[0]])),
        "lams": ("lambda", each(lambda s: s.point.lam, ring[0][0])),
        "V_pbc": (dims, each(around_ring, ring)),
        "V_obc": (dims, each(in_the_middle, chain)),
        "nstd_pbc": (dims, each(lambda s: s.density.std(), ring)),
        "nstd_obc": (dims, each(lambda s: s.density[1:-1].std(), chain)),
        **solver_record("pbc", dims, ring),
        **solver_record("obc", dims, chain),
    }


def fig2(separated, uniform) -> dict[str, Any]:
    """Density of a chain with few holes, and decay of the correlations from three sites of one with more holes."""
    s, L = uniform, uniform.point.n_sites

    def decay(correlations):
        sites = range(L // 4 - 1, L // 4 + 2)
        return "r", np.mean([np.abs(correlations[i, i + 1 : i + 1 + L // 2]) for i in sites], axis=0)

    return {
        "L": L,
        "E_ps": separated.energy / L,
        "n_prof": ("site", separated.density),
        "rs": ("r", np.arange(1, L // 2 + 1)),
        "Fc": decay(s.one_rdm),
        "Frho": decay(connected(s)),
        "Fsig": decay(spins(s)),
        "Fsstar": decay(s.bond_pairs),
    }


def fig3(points) -> dict[str, Any]:
    """Staggered structure factors of density and spin, and the double occupancy."""
    dims = ("lambda", "u")
    Lx, Ly = points[0][0].point.shape
    return {
        "Lx": Lx,
        "Ly": Ly,
        "us": ("u", each(lambda s: s.point.U, points[0])),
        "lams": ("lambda", each(lambda s: s.point.lam, [row[0] for row in points])),
        "N_pi": (dims, each(lambda s: structure_factor(s, s.density_density), points)),
        "S_pi": (dims, each(lambda s: structure_factor(s, spins(s)), points)),
        "n_d": (dims, each(lambda s: s.doublons.mean(), points)),
        **solver_record("solve", dims, points),
    }


def exponents(s) -> np.ndarray:
    """Exponents of power laws fitted along a cylinder to the correlations of density, spin and plaquette pairs."""
    Lx, Ly = s.point.shape
    decays = along_x(np.abs(connected(s)), Ly), along_x(np.abs(spins(s)), Ly), plaquette_pairs_along_x(s)
    return -np.polyfit(np.log(np.arange(1, Lx)), np.log(decays).T, 1)[0]


def fig4_tables(without_repulsion, cut) -> dict[str, Any]:
    r"""Correlations along a cylinder at $u = 0$, and the exponents of three of them at $\lambda = 1$."""
    s, (Lx, Ly) = without_repulsion, without_repulsion.point.shape
    K_rho, K_sigma, K_d = each(exponents, cut).T
    return {
        "Lx": Lx,
        "Ly": Ly,
        "rs": ("r", np.arange(1, Lx)),
        "Fc": ("r", along_x(np.abs(s.one_rdm), Ly)),
        "Frho": ("r", along_x(np.abs(connected(s)), Ly)),
        "Fs": ("r", along_x(np.abs(s.site_pairs), Ly)),
        "Fsig": ("r", along_x(np.abs(spins(s)), Ly)),
        "Fd_plaq": ("r", plaquette_pairs_along_x(s)),
        "us_e": ("u", each(lambda s: s.point.U, cut)),
        "K_rho_e": ("u", K_rho),
        "K_sig_e": ("u", K_sigma),
        "K_d_e": ("u", K_d),
    }


def write_tables(exponents_at, hopping_at, torus) -> None:
    """Tables I and II next to the published values."""

    def rounded(values):
        return [f"{value:.4f}" for value in values]

    names = ("K_rho", "K_sigma", "K_d")
    write_rows(
        DATA / "table1_luttinger.csv",
        [[*at, *rounded(exponents(s)), *paper] for (at, paper), s in zip(TABLE_1.items(), exponents_at)],
        ["u", "lambda", *(f"{name}_repro" for name in names), *(f"{name}_pub" for name in names)],
    )

    def amplitudes(s):
        """Hopping from a site in the middle of the cylinder to its neighbors along `x` and `y`."""
        Lx, Ly = s.point.shape
        site = Lx // 2 * Ly
        return s.dressing[site, [site + Ly, site + 1]]

    neighbor = torus[0].point.lattice.pos_neighbors[0, 0]
    write_rows(
        DATA / "table2_teff.csv",
        [
            [*at, *rounded([*amplitudes(s), t.dressing[0, neighbor]]), *paper]
            for (at, paper), s, t in zip(TABLE_2.items(), hopping_at, torus)
        ],
        ["u", "lambda", "t_eff_x_cyl", "t_eff_y_cyl", "t_eff_torus8", "t_eff_x_pub", "t_eff_y_pub"],
    )


def fig5_7(models) -> dict[str, Any]:
    r"""Profiles along a doped cylinder without and with phonons, and an estimate of the double occupancy.

    The estimate is $\sum_j 2 (\tilde t_{ij} / \Delta E_{ij})^2 \langle P_{ij} \rangle$ over the neighbors $j$ of
    site $i$ (Eq. (A29)). $P_{ij} = n_i n_j / 4 - S_i \cdot S_j$ is the weight of a singlet, and
    $\Delta E_{ij} = U + 2 V_{ii} - (V_{ii} + V_{ij} + V_{jj}) / 2$, taken as at least $t$, is the energy of the virtual
    state with both electrons on site $i$.
    """
    Lx, Ly = models[0].point.shape
    kx = np.linspace(0.0, 2.0 * np.pi, 49)
    line = np.stack([kx, np.full_like(kx, np.pi)], axis=-1)

    def profiles(s):
        spin, V = spins(s), localized_polaron_V(s)
        own = np.diag(V)
        gap = np.maximum(s.point.U + 2.0 * own[:, None] - 0.5 * (own[:, None] + V + own), 1.0)
        amplitude, singlets = s.dressing / gap, 0.25 * s.density_density - spin
        adjacency = np.asarray(s.point.lattice.adjacency_matrix())
        estimate = np.sum(2.0 * adjacency * amplitude**2 * singlets, axis=1)
        sites = {"n_ax": s.density, "nd_ax": s.doublons, "nd_est_ax": estimate}
        bonds = {"P_sing_ax": singlets, "t_over_dE": amplitude, "t2_over_dE": s.dressing * amplitude}
        return {
            **{name: ("x", values.reshape(Lx, Ly).mean(axis=1)) for name, values in sites.items()},
            **{name: ("x_bond", np.diagonal(legs(values, Ly), 1)) for name, values in bonds.items()},
            "F_sig_r": ("r", along_x(np.abs(spin), Ly)),
            "S_kx_pi": ("kx", structure_factor(s, spin, line)),
        }

    rows = [profiles(s) for s in models]
    arrays = {name: (("case", dim), np.stack([row[name][1] for row in rows])) for name, (dim, _) in rows[0].items()}
    return {"Lx": Lx, "Ly": Ly, "rs": ("r", np.arange(1, Lx)), "kx_grid": ("kx", kx), **arrays}


def fig6(cylinder) -> dict[str, Any]:
    """Density of a doped cylinder and the interaction of one site in the middle with the others."""
    Lx, Ly = cylinder.point.shape
    x, y = Lx // 2, Ly // 2
    V = localized_polaron_V(cylinder)[x * Ly + y].reshape(Lx, Ly)
    V[x, y] = 0.0
    return {
        "Lx": Lx,
        "Ly": Ly,
        "ic_x": x,
        "ic_y": y,
        "n_map": (("x", "y"), cylinder.density.reshape(Lx, Ly)),
        "V_map": (("x", "y"), V),
    }


def fig8(extended, onsite) -> dict[str, Any]:
    """Energy per hole on rings. The first point of every list has no holes."""
    arrays = {}
    for name, rings in (("ext", extended), ("loc", [onsite])):
        rows = [
            (s.point.holes / s.point.n_sites, (s.energy - ring[0].energy) / s.point.holes)
            for ring in rings
            for s in ring[1:]
        ]
        dopings, energies = np.array(sorted(rows)).T
        arrays |= {f"deltas_{name}": (f"delta_{name}", dopings), f"ehole_{name}": (f"delta_{name}", energies)}
    return arrays


def fig9(a, b, c) -> dict[str, Any]:
    """Orders and pairs on a torus for both kinds of phonon parameters, and with holes also the uniform state."""
    arrays = {"N": c["mps"][0].point.n_sites}
    quantities = {
        "Srho": lambda s: structure_factor(s, s.density_density),
        "Ssig": lambda s: structure_factor(s, s.spin_spin),
        "P0": lambda s: s.site_pairs.sum() / s.point.n_sites,
    }
    for panel, methods in (("a", a), ("b", b)):
        dim = f"u_{panel}"
        arrays |= {f"us_{panel}": (dim, each(lambda s: s.point.U, methods["mps"]))}
        arrays |= {
            f"{name}_{panel}_{method}": (dim, each(quantity, solutions))
            for name, quantity in quantities.items()
            for method, solutions in methods.items()
        }
        arrays |= solver_record(panel, dim, methods["mps"])

    energies = {name: each(attrgetter("energy"), solutions) for name, solutions in c.items()}
    moments = {name: each(lambda s: np.mean(s.density - 2.0 * s.doublons), solutions) for name, solutions in c.items()}
    uniform = each(lambda s: s.density.std() < 1e-3, c["uniform"])  # see `Point`
    return arrays | {
        "us_c": ("u_c", each(lambda s: s.point.U, c["mps"])),
        "E_c_ed": ("u_c", energies["ed"]),
        "mz2_c_ed": ("u_c", moments["ed"]),
        "E_c_mps": ("u_c", np.where(uniform, energies["uniform"], np.nan)),
        "mz2_c_mps": ("u_c", np.where(uniform, moments["uniform"], np.nan)),
        "E_c_low": ("u_c", energies["mps"]),
        "mz2_c_low": ("u_c", moments["mps"]),
        "nstd_c_low": ("u_c", each(lambda s: s.density.std(), c["mps"])),
    }


def fig10(cylinder, ladder) -> dict[str, Any]:
    """Correlations between singlets along a cylinder, and the density of an open ladder with charge order."""
    F_xx, F_xy = pairs_along_x(cylinder)
    return {
        "rs_bond": ("r_bond", np.arange(1, len(F_xx) + 1)),
        "Fxx": ("r_bond", np.abs(F_xx)),
        "Fxy": ("r_bond", np.abs(F_xy)),
        "n_lad": (("x", "y"), ladder.density.reshape(ladder.point.shape)),
        "Npi_lad": structure_factor(ladder, ladder.density_density),
    }


def fig11(odd, even, three_legs) -> dict[str, Any]:
    """Double occupancy of cylinders with an odd and an even number of legs, and correlations with three legs."""
    s, (Lx, Ly) = three_legs, three_legs.point.shape
    Qx, Qy = np.linspace(0.0, 2.0 * np.pi, 37), 2.0 * np.pi * np.arange(1, 4) / 3
    momenta = np.stack(np.broadcast_arrays(Qx, Qy[:, None]), axis=-1)
    F_xx, F_xy = pairs_along_x(s)
    return {
        "Lx3": Lx,
        "Ly3": Ly,
        "lams_scan": ("lambda", each(lambda s: s.point.lam, odd)),
        "nd_3": ("lambda", each(lambda s: s.doublons.mean(), odd)),
        "nd_4": ("lambda", each(lambda s: s.doublons.mean(), even)),
        "Qx_vals": ("Qx", Qx),
        "Qy_vals": ("Qy", Qy),
        "S_3d": (("Qy", "Qx"), structure_factor(s, spins(s), momenta)),
        "rs": ("r", np.arange(1, Lx)),
        "Fsig": ("r", along_x(np.abs(spins(s)), Ly)),
        "Frho": ("r", along_x(np.abs(connected(s)), Ly)),
        "rs_bond": ("r_bond", np.arange(1, len(F_xx) + 1)),
        "Fxx": ("r_bond", F_xx),
        "Fxy": ("r_bond", F_xy),
        **solver_record("scan3", "lambda", odd),
        **solver_record("scan4", "lambda", even),
        **solver_record("cyl3", (), s),
    }


# File name of every figure, and the function above that computes its arrays. The function has the name of the points in
# `grid` and of the data file.
FIGURES = {
    "fig1_2607_1d_vnn": fig1,
    "fig2_2607_1d_ps_corrs": fig2,
    "fig3_2607_2d_phase_diagram": fig3,
    "fig4_2607_2d_corrs_ks": fig4_tables,
    "fig5_2607_doped_afm_stripe": fig5_7,
    "fig6_2607_bipolaronic_stripe": fig6,
    "fig7_2607_effective_theory": fig5_7,
    "fig8_2607_maxwell": fig8,
    "fig9_2607_torus_benchmark": fig9,
    "fig10_2607_supplemental_4leg": fig10,
    "fig11_2607_ny3_frustration": fig11,
}


def data_file(arrays, published: bool) -> Path:
    return DATA / f"{arrays.__name__}_{'cluster' if published else 'local'}.nc"


def collect(published: bool, root: Path) -> None:
    DATA.mkdir(exist_ok=True)
    with jax.enable_x64():
        solutions = jax.tree.map(partial(load, root=root), grid(published))
        for arrays in dict.fromkeys(FIGURES.values()):
            write_arrays(data_file(arrays, published), xr.Dataset(arrays(**solutions[arrays.__name__])))
        write_tables(**solutions["tables"])


@plotting.style()
def plot(published: bool) -> None:
    for name, arrays in FIGURES.items():
        number = name.split("_")[0]
        data = read_arrays(data_file(arrays, published), as_dict=True)
        figure = getattr(gallery_figures, number)(SimpleNamespace(**data))
        webp = ASSETS / f"repro_2607_{number}.webp"
        plotting.savefig(figure, HERE / f"{name}.pdf", webp=webp, dpi=200, max_width=1650, close=True)


if __name__ == "__main__":
    published = "--cluster" in sys.argv
    sweep_cli(
        {name: jax.tree.leaves(points) for name, points in grid(published).items()},
        compute,
        partial(collect, published),
        RUNS,
        plot=partial(plot, published),
        argv=[argument for argument in sys.argv[1:] if argument != "--cluster"],
    )
