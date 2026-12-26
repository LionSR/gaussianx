r"""Figures of Z.-Y. Wei, T. Shi, J. I. Cirac and E. A. Demler, `arXiv:2501.05562`: a Kondo impurity in superconductors.

The bath is an attractive Hubbard model at half filling: an open chain, an open square lattice, or two chains with a
bias between them. A unitary transformation decouples the impurity (`gaussianx.models.kondo_parity`), and a Gaussian
state describes the electrons. Its energy is minimized for even and for odd fermion parity, which gives a doublet and
a singlet, and the time-dependent variational principle gives the dynamics after a quench. Energies are in units of
the hopping.

Run from the repository root::

    python benchmarks/parity_impurity/reproduce_2501_05562.py --workers 6         # all runs
    python benchmarks/parity_impurity/reproduce_2501_05562.py --figures fig5_2l_jc fig5_b_profile
    python benchmarks/parity_impurity/reproduce_2501_05562.py --stage collect     # `data_2501/` and the figures

A name after `--figures` is that of a file in `data_2501/`. `--cluster` takes the sizes of the paper, also in
`--stage collect`: 401 sites, 41 x 41 sites, and leads of 200 sites (100 for Fig. 6 and the comparison of initial
states). Normal leads have one site more, because their singlet needs an odd length. `--stage plot` only draws the
figures (`figures_2501.py`).
"""

import math
from argparse import ArgumentParser
from collections.abc import Callable, Iterable, Mapping, Sequence
from functools import partial
from pathlib import Path
from time import perf_counter
from typing import Any, Literal, NamedTuple

import figures_2501
import jax
import numpy as np
import pandas as pd
import xarray as xr

from gaussianx import lattice, minimizers, plotting
from gaussianx.driver import RealTime
from gaussianx.experiment import Choice, Config, Run, finished, records, sweep_cli, write_arrays, write_rows
from gaussianx.models import kondo_parity as kp
from gaussianx.observable import spectra

HERE = Path(__file__).parent
DATA = HERE / "data_2501"
ASSETS = HERE.parents[1] / "docs" / "assets" / "benchmarks" / "wei_2025_sc_kondo"

SECTORS = {1: "doublet", -1: "singlet"}  # of the fermion parity

# Time at which the fit of the decay after a quench of the square lattice ends, for every attraction
PSP_FIT_T_HI = {1.6: 5.0, 2.0: 4.6, 2.4: 4.2, 3.2: 2.6, 4.0: 2.0}


# --- Baths and observables ---


def observables(state, H, start=None) -> dict[str, jax.Array]:
    """Energy, polarization of the impurity, profiles of the bath, and spin correlations with the impurity."""
    down, up = H.local_densities(state)
    spin = H.spin_correlations(state)
    return {
        "energy": H.energy(state),
        "impurity_mz": H.impurity_mz(state),
        "density": down + up,
        "magnetization": 0.5 * (up - down),
        "pairing": H.pairing_profile(state),
        "chi": spin.chi,
        "chi_z": spin.chi_z,
        "sum_chi": spin.sum_chi,
    }


def junction_observables(state, H, start=None) -> dict[str, jax.Array]:
    """The same, and the current of particles from the right to the left lead."""
    return observables(state, H) | {"current": -H.junction_current(state, H.n_sites // 2)}


class Sites(NamedTuple):
    """Sites of a bath, or its classes of equivalent sites."""

    r_squared: np.ndarray  # squared distance to the impurity
    count: np.ndarray
    bulk: np.ndarray  # weights of an average over the sites far from the impurity and from the ends


class Chain(Choice):
    """Open chain of `N` sites with the impurity at its center."""

    N: int = 151
    observables = staticmethod(observables)

    def hamiltonian(self, U: float, J: float, **options) -> kp.ParityKondoHamiltonian:
        return kp.sc_kondo_chain(self.N, U, J, **options)

    def start(self, H: kp.ParityKondoHamiltonian, parity: int, kink: bool | None):
        kink = parity < 0 if kink is None else kink
        return kp.bcs_parity_seeds(H, kink=kink)[0 if parity > 0 else 1]

    def positions(self) -> np.ndarray:
        return np.arange(self.N) - self.N // 2

    def sites(self) -> Sites:
        return Sites(self.positions() ** 2, np.ones(self.N), 1.0 * (abs(np.arange(self.N) - self.N // 4) <= 2))


class Square(Choice):
    """Open lattice of `size` x `size` sites with the impurity at its center, reduced by its point group."""

    size: int = 21
    observables = staticmethod(observables)

    def hamiltonian(self, U: float, J: float, **options) -> kp.D4SCKondoHamiltonian:
        return kp.sc_kondo_square_2d_d4(self.size, U, J, **options)

    def start(self, H: kp.D4SCKondoHamiltonian, parity: int, kink: None):
        return kp.d4_bcs_parity_seeds(H)[0 if parity > 0 else 1]

    def sites(self) -> Sites:
        orbits = kp.build_d4_square_geometry(self.size)
        r_squared, count = np.asarray(orbits.r2_orb), np.asarray(orbits.w_orb)
        r = np.sqrt(r_squared)
        return Sites(r_squared, count, count * ((r >= max(2.0, 0.22 * self.size)) & (r <= max(3.0, 0.42 * self.size))))


class Junction(Choice):
    """Two open chains of `L_lead` sites with the impurity between them. A bias `V` drives particles to the left."""

    L_lead: int = 64
    observables = staticmethod(junction_observables)

    def hamiltonian(self, U: float, J: float, V: float = 0.0, **options) -> kp.ParityKondoHamiltonian:
        # Normal leads conserve the electrons of each spin. The parity of one spin then decouples the impurity as well.
        mode = "global_sc" if U else "spin_up"
        return kp.two_lead_kondo_chain(self.L_lead, J, J, V_bias=-V, U_attr=U, mode=mode, **options)

    def start(self, H: kp.ParityKondoHamiltonian, parity: int, kink: bool | None):
        if not H.U_attr:
            return (kp.two_lead_fermi_sea_seed if parity > 0 else kp.two_lead_singlet_seed)(self.L_lead)[0]
        kink = parity > 0 if kink is None else kink
        return kp.bcs_parity_seeds(H, kink=kink)[0 if parity > 0 else 1]

    def positions(self) -> np.ndarray:
        return np.r_[-self.L_lead : 0, 1 : self.L_lead + 1]

    def sites(self) -> Sites:
        n = 2 * self.L_lead
        return Sites(self.positions() ** 2, np.ones(n), 1.0 * (abs(np.arange(n) - self.L_lead // 2) <= 2))


# --- Calculations ---


class GroundState(Config):
    """Lowest state with even (`parity` 1, a doublet) or odd fermion parity (-1, a singlet)."""

    bath: Chain | Square | Junction
    U: float
    J: float
    parity: int = 1
    kink: bool | None = None  # opposite signs of the pairing on the two sides, by default as in the lowest state
    pairing_only: bool = False  # without the Hartree and Fock terms of the attraction

    def solve(self):
        H = self.bath.hamiltonian(self.U, self.J, bcs_only=self.pairing_only)
        start = self.bath.start(H, self.parity, self.kink)
        return H, minimizers.minimize(H, start, tol=1e-6, max_steps=4000).checked().value

    def compute(self) -> tuple[dict[str, Any], dict[str, Any]]:
        H, state = self.solve()
        out = jax.device_get(jax.jit(self.bath.observables)(state, H))
        r_squared, count, bulk = self.bath.sites()
        pairing = out["pairing"].real
        out["pairing"] = pairing if bulk @ pairing >= 0 else -pairing
        return {
            "energy": out["energy"],
            "sum_chi": out["sum_chi"],
            "xi": kp.kondo_cloud_radius(out["chi"], r_squared, count),
            "Delta_0": out["pairing"][np.argmin(r_squared)],
            "Delta_bulk": bulk @ abs(pairing) / bulk.sum(),
        }, out


class Evolution(Config):
    """Dynamics from the ground state `start` after the exchange changes to `J` and a bias `V` is switched on."""

    start: GroundState
    J: float
    time: float
    V: float = 0.0
    step: float = 0.1
    stride: int = 2  # steps between two stored times

    def compute(self) -> tuple[dict[str, Any], dict[str, Any]]:
        bath = self.start.bath
        _, state = self.start.solve()
        bias = {"V": self.V} if self.V else {}
        H = bath.hamiltonian(self.start.U, self.J, bcs_only=self.start.pairing_only, **bias)
        steps = round(self.time / self.step) // self.stride * self.stride
        _, out = RealTime(H, state, dt=self.step).trajectory(steps, bath.observables, stride=self.stride)
        out = jax.device_get(out)
        times = self.step * np.arange(0, steps + 1, self.stride)
        return {"energy_drift": abs(out["energy"] - out["energy"][0]).max()}, {"t": times} | out


class KondoTemperature(Config):
    r"""$T_K = (4\, \partial \langle s^z_{\mathrm{imp}} \rangle / \partial h_z)^{-1}$ (Eq. (53)) without attraction.

    The impurity couples to the first site of a chain: to the even modes of a chain of 161 sites, to those of two
    leads of 61 sites, for which `J_K` is twice the exchange, or to the invariant modes of 19 x 19 sites.
    """

    geom: Literal["1D", "2leads", "2D"]
    J_K: float
    field: float = 2e-3

    def compute(self) -> tuple[dict[str, Any], None]:
        if self.geom == "1D":
            hopping = lattice.even_folded_chain_hopping(80)
        elif self.geom == "2leads":
            hopping = lattice.open_chain_hopping(61)
        else:
            hopping = kp.build_d4_square_geometry(19).h_blocks[0]
        start, sector = kp.kondo_singlet_seed(hopping)
        exchange = dict.fromkeys(("Jx", "Jy", "Jz"), self.J_K)
        H = kp.ParityKondoHamiltonian.create(hopping, **exchange, hz=self.field, sigma_x_imp=sector)
        state = minimizers.minimize(H, start, tol=1e-8, max_steps=4000).checked().value
        # Without the field the spin of the singlet vanishes.
        T_K = self.field / (4.0 * H.impurity_sz(state))
        return {"T_K": T_K, "sum_chi": H.spin_correlations(state).sum_chi}, None


def compute(config: GroundState | Evolution | KondoTemperature, run: Run) -> tuple[dict[str, Any], Any]:
    begin = perf_counter()
    with jax.enable_x64():
        metrics, arrays = config.compute()
    return {"seconds": perf_counter() - begin} | metrics, arrays


# --- Tables of ground states ---


def arrays(config: Config, root: Path) -> dict[str, np.ndarray]:
    return Run.of(config, root).load_arrays()


def summary(configs: Iterable[Config], root: Path) -> pd.DataFrame:
    """Settings and scalar results of the runs, one row for each."""
    rows = pd.DataFrame(records([Run.of(config, root) for config in configs]))
    return rows.rename(columns=lambda name: name.removeprefix("bath."))


def levels(configs: Iterable[GroundState], root: Path) -> pd.DataFrame:
    """The lower of doublet and singlet for every U and J with both energies, and the pairing of the bath alone."""
    rows = summary(configs, root)
    Delta = rows[rows["J"] == 0].set_index("U")["Delta_bulk"]
    rows = rows[rows["J"] > 0].sort_values("energy")
    energies = rows.pivot(index=["U", "J"], columns="parity", values="energy")
    lower = rows.drop_duplicates(["U", "J"]).set_index(["U", "J"]).sort_index()
    lower = lower.assign(E_d=energies[1], E_s=energies[-1], gap=energies[-1] - energies[1]).reset_index()
    return lower.assign(sector=lower["parity"].map(SECTORS), Delta=lower["U"].map(Delta))


def with_size(rows: pd.DataFrame, *columns: str) -> pd.DataFrame:
    """The size of the bath and those of the `columns` that have entries."""
    return rows[[name for name in ("N", "size", "L_lead", *columns) if name in rows]].dropna(axis=1, how="all")


def level_curves(configs, root) -> pd.DataFrame:
    """Fig. 1(d, e): energy of the singlet above the doublet in units of the pairing of the bath."""
    rows = levels(configs, root)
    return with_size(rows.assign(dE_over_Delta=rows["gap"] / rows["Delta"]), "U", "J", "dE_over_Delta", "Delta")


def crossings(configs, root) -> pd.DataFrame:
    """Insets of Fig. 1(d, e), and Fig. 5(a): exchange J_c above which the singlet is the ground state."""
    rows = levels(configs, root)
    J_c = {U: spectra.first_downward_zero(part["J"], part["gap"]) for U, part in rows.groupby("U")}
    return with_size(rows.drop_duplicates("U").assign(J_c=lambda part: part["U"].map(J_c)), "U", "J_c", "Delta")


def order_parameters(configs, root) -> pd.DataFrame:
    """Figs. 2(c, d) and A1(c, d): sum and radius of the correlations, and pairing at the impurity."""
    return with_size(levels(configs, root), "U", "J", "sector", "E_d", "E_s", "sum_chi", "xi", "Delta_0")


def profiles(configs: Sequence[GroundState], root: Path, *, width: int) -> pd.DataFrame:
    """Figs. 2(a) and 5(b): pairing and correlations at the sites up to `width` from the impurity.

    Of two runs that start without and with a kink the table holds the state of lower energy, and both energies as
    `E_0` and `E_pi`.
    """
    parts = []
    for parity, sector in SECTORS.items():
        energies = {c: Run.of(c, root).metrics["energy"] for c in configs if c.parity == parity}
        # Of equal energies the first one: a start with a kink can end in the same state with other phases.
        state = min(energies, key=lambda config: round(energies[config], 6))
        out, site = arrays(state, root), state.bath.positions()
        columns = {"site": site, "Delta_j": out["pairing"], "chi_j": out["chi"]}
        both = {"E_pi" if c.kink else "E_0": energy for c, energy in energies.items() if c.kink is not None}
        settings = {"N": site.size, "U": state.U, "J": state.J, "sector": sector}
        parts.append(pd.DataFrame(settings | columns | both)[abs(site) <= width])
    return pd.concat(parts)


def maps(configs: Sequence[GroundState], root: Path) -> xr.Dataset:
    """Fig. 2(b): pairing and correlations of a doublet (even parity) and a singlet (odd) on the square lattice."""
    size = configs[0].bath.size
    orbit = kp.build_d4_square_geometry(size).grid_oid
    axis = np.arange(size) - size // 2
    runs = [arrays(config, root) for config in configs]
    return xr.Dataset(
        {name: (("parity", "x", "y"), np.stack([out[name][orbit] for out in runs])) for name in ("pairing", "chi")},
        coords={
            "parity": [config.parity for config in configs],
            "J": ("parity", [config.J for config in configs]),
            "U": configs[0].U,
            "x": axis,
            "y": axis,
        },
    )


def bath_pairings(configs, root) -> pd.DataFrame:
    """Fig. A1(b): pairing at the center of a bath without the impurity."""
    rows = summary(configs, root)
    geom = rows["type"].map({"Chain": "1D", "Square": "2D"})
    return rows.assign(geom=geom, Delta=rows["Delta_0"])[["geom", "U", "Delta"]]


def kondo_temperatures(configs, root) -> pd.DataFrame:
    """Fig. A1(a)."""
    return summary(configs, root)[["geom", "J_K", "T_K", "sum_chi"]]


# --- Tables and arrays of the dynamics ---


def square_quenches(configs: Sequence[Evolution], root: Path) -> xr.Dataset:
    """Figs. 3 and A2: correlations against time, and magnetization and pairing of every class of equivalent sites."""
    orbits = kp.build_d4_square_geometry(configs[0].start.bath.size)
    axis = np.arange(orbits.L) - orbits.L // 2
    runs = [arrays(config, root) for config in configs]
    data = {
        name: (("run", "t", "orbit")[: runs[0][name].ndim + 1], np.stack([out[name].real for out in runs]))
        for name in ("sum_chi", "magnetization", "pairing")
    }
    return xr.Dataset(
        data | {"orbit_of_site": (("x", "y"), orbits.grid_oid), "diagonal": ("distance", orbits.diag_oids)},
        coords={
            "U": ("run", [config.start.U for config in configs]),
            "J": ("run", [config.J for config in configs]),
            "t": runs[0]["t"],
            "x": axis,
            "y": axis,
        },
    )


def decay_rates(configs: Iterable[Evolution], root: Path) -> pd.DataFrame:
    r"""Inset of Fig. 3(c), and Fig. A2(a): fits $m = m_0 e^{-\gamma t}$ of the largest magnetization on the diagonal.

    A fit starts at the maximum, but not before `t = 0.8`, and leaves out small values. `gamma_common` is the rate if
    all fits end at `t = 5`.
    """
    rows = []
    for config in configs:
        U, out = config.start.U, arrays(config, root)
        diagonal = kp.build_d4_square_geometry(config.start.bath.size).diag_oids
        t, peak = out["t"], out["magnetization"][:, diagonal[1:]].max(axis=1)

        def fit(stop):
            window = (t >= max(0.8, t[np.argmax(peak)])) & (t <= stop)
            chosen = window & (peak >= 3.0e-3)
            if chosen.sum() < 3:
                chosen = window & (peak >= 1.5e-3)
            slope, offset = np.polyfit(t[chosen], np.log(peak[chosen]), 1)
            return {"t_min": t[chosen][0], "t_max": t[chosen][-1], "gamma": -slope, "m_0": math.exp(offset)}

        rows.append({"U": U, "J": config.J} | fit(PSP_FIT_T_HI[U]) | {"gamma_common": fit(5.0)["gamma"]})
    return pd.DataFrame(rows).sort_values("U")


def settings(config: Evolution) -> dict[str, float]:
    """Attraction, exchange before and after the start, bias, and sites of one lead."""
    start = config.start
    return {"U": start.U, "J_initial": start.J, "J": config.J, "V": config.V, "L_lead": start.bath.L_lead}


def traces(configs: Sequence[Evolution], root: Path) -> xr.Dataset:
    """Current of several junctions against time."""
    runs = [arrays(config, root) for config in configs]
    columns = pd.DataFrame(map(settings, configs))
    return xr.Dataset(
        {"current": (("run", "t"), np.stack([out["current"] for out in runs]))},
        coords={name: ("run", column) for name, column in columns.items()} | {"t": runs[0]["t"]},
    )


def evolution(configs: Sequence[Evolution], root: Path, names: Sequence[str]) -> xr.Dataset:
    """Current and other observables of one junction against time."""
    [config] = configs
    out = arrays(config, root)
    data = {name: (("t", "site")[: out[name].ndim], out[name]) for name in ("current", *names)}
    return xr.Dataset(data, coords=settings(config) | {"t": out["t"], "site": config.start.bath.positions()})


def steady(configs: Iterable[Evolution], root: Path, start: float, stop: float, columns: Sequence[str]) -> pd.DataFrame:
    r"""Current of junctions between the times `start` and `stop`.

    `I_DC` and `I_AC` are the constant and the amplitude of a fit with the Josephson frequency $2V$. Without attraction,
    or if $2V$ times the length of the window is below one, `I_DC` is the mean. `omega` is the strongest frequency
    above 0.15, `G` the conductance $2\pi I_{\mathrm{DC}} / V$ in units of $e^2 / h$, and `dn_s` half of the density at
    the left contact minus that at the right one.
    """
    rows = []
    for config in configs:
        out, U, V, L = arrays(config, root), config.start.U, config.V, config.start.bath.L_lead
        window = (out["t"] >= start) & (out["t"] <= stop)
        t, current, density = out["t"][window], out["current"][window], out["density"][window]
        I_DC, I_AC = current.mean(), math.nan
        if U and 2.0 * V * (t[-1] - t[0]) > 1.0:
            I_DC, I_AC = kp.harmonic_dc_ac(t, current, V)
        omega, amplitude = map(np.asarray, spectra.hann_amplitude(current, t[1] - t[0], n_fft=8192))
        rows.append(settings(config) | {
            "I_DC": I_DC,
            "I_AC": I_AC,
            "omega": omega[np.argmax(np.where(omega >= 0.15, amplitude, 0.0))],
            "G": 2.0 * math.pi * I_DC / V,
            "dn_s": 0.5 * (density[:, L - 1] - density[:, L]).mean(),
        })
    return pd.DataFrame(rows)[list(columns)]


def thresholds(configs, root, start: float, stop: float) -> pd.DataFrame:
    """Fig. 6(d): bias at which the constant current reaches a fifth of its maximum, and twice the bulk pairing."""
    junctions = [config for config in configs if isinstance(config, Evolution)]
    rows = steady(junctions, root, start, stop, ("U", "V", "I_DC"))
    V_th = {
        U: spectra.first_downward_zero(part["V"], -part["I_DC"], level=-0.2 * part["I_DC"].max())
        for U, part in rows.groupby("U")
    }
    baths = summary([config for config in configs if isinstance(config, GroundState)], root)
    return pd.DataFrame({"U": baths["U"], "V_th": baths["U"].map(V_th), "two_Delta": 2.0 * baths["Delta_bulk"]})


def small_bias(configs, root, start: float, stop: float) -> pd.DataFrame:
    r"""Fig. 9(c): conductance with the whole interaction and with its pairing term alone.

    `G_corrected` has the bias $V + U \delta n$, to which the Hartree terms of the two contacts add.
    """
    columns = ("U", "V", "I_DC", "G", "dn_s")
    full, pairing = (
        steady([c for c in configs if c.start.pairing_only == alone], root, start, stop, columns).set_index("U")
        for alone in (False, True)
    )
    corrected = 2.0 * math.pi * full["I_DC"] / (full["V"] + full.index * full["dn_s"])
    table = {"G_hubbard": full["G"], "G_bcs": pairing["G"], "G_corrected": corrected, "dn_s": full["dn_s"]}
    return pd.DataFrame(table).reset_index()


def preparations(configs, root, start: float, stop: float) -> pd.DataFrame:
    """Currents and conductances of junctions that start in equilibrium or as disconnected leads (`J_initial` 0)."""
    rows = steady(configs, root, start, stop, ("U", "J_initial", "J", "V", "I_DC", "I_AC", "G"))
    for _, part in rows.groupby(["U", "J_initial", "J"]):
        if len(part) > 1:
            rows.loc[part.index, "dI_dV"] = kp.differential_conductance(part["V"], part["I_DC"])[1]
    return rows


# --- All runs ---


def both(bath: Chain | Square | Junction, couplings: Mapping[float, Iterable[float]]) -> list[GroundState]:
    """Doublet and singlet for every attraction U and the exchange couplings J that belong to it."""
    return [
        GroundState(bath=bath, U=float(U), J=float(J), parity=parity)
        for U, exchanges in couplings.items()
        for J in exchanges
        for parity in SECTORS
    ]


def alone(bath: Chain | Square, attractions: Iterable[float]) -> list[GroundState]:
    """The bath without the impurity."""
    return [GroundState(bath=bath, U=float(U), J=0.0) for U in attractions]


def around(center: float, width: float, count: int, lowest: float = 0.0) -> np.ndarray:
    return np.linspace(max(lowest, center - width), center + width, count)


Collector = Callable[[Sequence[Config], Path], pd.DataFrame | xr.Dataset]


def files(large: bool) -> dict[str, tuple[list[Config], Collector]]:
    """For every file of `data_2501/` its runs and the function that evaluates them."""

    def size(published: int, small: int) -> int:
        return published if large else small

    chain, square = Chain(N=size(401, 151)), Square(size=size(41, 21))

    def doublet_and_singlet(bath: Chain | Square) -> list[GroundState]:
        return [GroundState(bath=bath, U=2.0, J=1.6), GroundState(bath=bath, U=2.0, J=3.2, parity=-1)]

    def biased(leads: int, U: float, J: float, V: float, *, parity=1, pairing_only=False, **steps) -> Evolution:
        start = GroundState(bath=Junction(L_lead=leads), U=U, J=J, parity=parity, pairing_only=pairing_only)
        return Evolution(start=start, J=J, V=V, **steps)

    chain_curves = {U: np.linspace(0.4, 4.0, 11).round(2) for U in (1.6, 2.4, 3.2)}
    chain_scans = {U: around(1.0 + 0.5 * U, 0.5, 5) for U in (1.2, 1.6, 2.0, 2.4, 2.8, 3.2, 3.6, 4.0)}
    weak = {2.0: (0.4, 0.8, 1.2, 1.6, 1.8, 2.0, 2.2, 2.6, 3.2, 4.0, 5.0)}
    wide = (*np.linspace(0.4, 4.8, 12).round(1), 5.4, 6.0)
    square_curves = weak | {4.0: wide, 6.0: wide}
    square_scans = square_curves | {U: around(1.0 + 0.56 * U, 0.8, 5) for U in (3.0, 5.0, 7.0)}
    junction_scans = {
        U: around(0.05 + 0.4 * U, 0.35, 6, lowest=0.25) for U in (1.2, 1.4, 1.6, 1.8, 2.0, 2.2, 2.4, 2.8, 3.2, 3.6, 4.0)
    }

    quenched = Square(size=size(41, 25))
    quenches = [
        Evolution(start=GroundState(bath=quenched, U=U, J=0.0), J=J, time=10.0)
        for U, J in [(2.0, J) for J in (1.0, 2.0, 3.0, 4.0)] + [(U, 4.0) for U in (0.8, 1.6, 2.4, 3.2, 4.0)]
    ]

    long, slow = size(200, 64), {"time": 100.0, "stride": 4}
    regime_2, regime_3 = (biased(long, 2.0, J, 0.6, **slow) for J in (0.43, 0.65))
    regimes = [biased(long, 2.0, 0.20, 0.6, **slow), regime_2, regime_3]
    regimes += [biased(size(200, 36), 2.0, 1.50, 0.6, parity=-1, **slow)]
    maps_in_time = partial(evolution, names=("density", "magnetization", "pairing", "chi"))

    tunnel = size(100, 32)
    ac = partial(biased, tunnel, time=44.0 if large else 43.2, step=0.08)
    josephson = [ac(2.0, 0.1, 0.2), ac(2.0, 0.2, 0.2), ac(2.0, 0.1, 0.8)]
    bias_scan = [ac(2.0, 0.1, V) for V in (0.2, 0.4, 0.55, 0.65, 0.72, 0.8, 1.0, 1.2, 1.6, 2.0, 2.4, 2.8, 3.2, 3.6)]
    ac_window = {"start": 4.0, "stop": 1.25 * tunnel}
    onset = [run for run in bias_scan if run.V <= 1.2]
    # The biases lie around twice the pairing of the leads.
    for U, two_Delta in {1.4: 0.187, 1.8: 0.484, 2.4: 1.131, 2.8: 1.616}.items():
        onset += [ac(U, 0.1, V) for V in np.linspace(max(0.1, two_Delta - 0.18), two_Delta + 0.22, 6).tolist()]

    normal, short = size(201, 35), size(200, 24)
    dc = partial(biased, parity=-1, time=22.0)
    dc_window = {"start": 10.1, "stop": 21.1}
    conductances = [
        dc(leads, U, J, V)
        for leads, U in ((normal, 0.0), (short, 2.0))
        for J in (2.0, 3.0)
        for V in (0.1, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0)
    ]
    phase = biased(size(200, 36), 2.0, 2.0, 0.1, parity=-1, time=72.0 if large else 36.0)
    doublets = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.78, 0.83)
    singlets = (0.88, 0.95, 1.05, 1.15, 1.25, 1.35, 1.5)
    exchange_scan = [
        biased(short, 2.0, J, 0.2, parity=parity, time=32.0 if large else 28.2)
        for parity, exchanges in ((1, doublets), (-1, singlets))
        for J in exchanges
    ]

    # The same junctions with normal and with superconducting leads, disconnected or in equilibrium at first
    paired, odd = Junction(L_lead=size(100, 30)), Junction(L_lead=size(101, 31))
    L = paired.L_lead
    starts = (
        GroundState(bath=odd, U=0.0, J=0.0),
        GroundState(bath=odd, U=0.0, J=2.0, parity=-1),
        GroundState(bath=paired, U=2.0, J=0.0, kink=False),
        GroundState(bath=paired, U=2.0, J=2.0, parity=-1),
    )
    compared = [
        Evolution(start=start, J=2.0, V=V, time=0.85 * L, step=0.08)
        for start in starts
        for V in (0.15, 0.3, 0.45, 0.6, 0.8, 1.05, 1.35)
    ]
    compared += [biased(L, 2.0, J, 0.6, time=0.85 * L, step=0.08) for J in (0.25, 0.65)]
    front = Evolution(start=starts[0], J=2.0, V=0.6, time=1.55 * L, step=0.08, stride=4)

    J_1d = (0.4, 0.8, 1.2, 1.6, 1.8, 2.0, 2.2, 2.4, 2.8, 3.2, 3.6, 4.0)
    temperatures = [KondoTemperature(geom="1D", J_K=J_K) for J_K in (2.0, 2.5, 3.0, 3.5, 4.0)]
    temperatures += [
        KondoTemperature(geom=geom, J_K=J_K)
        for geom in ("2leads", "2D")
        for J_K in (2.0, 2.8, 3.6, 4.4, 5.2, 6.0, 6.8, 7.6, 8.0)
    ]
    return {
        "fig1_1d_ysr": (alone(chain, chain_curves) + both(chain, chain_curves), level_curves),
        "fig1_1d_jc": (alone(chain, chain_scans) + both(chain, chain_scans), crossings),
        "fig1_2d_ysr": (alone(square, square_curves) + both(square, square_curves), level_curves),
        "fig1_2d_jc": (alone(square, square_scans) + both(square, square_scans), crossings),
        "fig2_a_profile": (doublet_and_singlet(chain), partial(profiles, width=12)),
        "fig2_b_maps": (doublet_and_singlet(square), maps),
        "fig2_2d_Jscan": (both(square, weak), order_parameters),
        "fig2_2d_Uscan": (
            both(square, dict.fromkeys((1.6, 1.8, 2.0, 2.4, 2.8, 3.2, 3.5, 3.8, 4.2, 4.6, 5.0, 5.6, 6.2), (3.0,))),
            order_parameters,
        ),
        "fig3_12_2d_quench": (quenches, square_quenches),
        "fig3_c_decay": ([run for run in quenches if run.J == 4.0 and run.start.U in PSP_FIT_T_HI], decay_rates),
        "fig4c_regimes": (regimes, traces),
        "fig5_2l_jc": (both(Junction(L_lead=size(200, 32)), junction_scans), crossings),
        "fig5_b_profile": (
            [
                GroundState(bath=Junction(L_lead=size(200, 60)), U=2.0, J=J, parity=parity, kink=kink)
                for J, parity in ((0.6, 1), (1.2, -1))
                for kink in (False, True)
            ],
            partial(profiles, width=10),
        ),
        "fig6_a_traces": (josephson, traces),
        "fig6_e_density": (josephson[:1], partial(evolution, names=("density",))),
        "fig6_b_Vscan": (bias_scan, partial(steady, **ac_window, columns=("V", "omega", "I_DC", "I_AC"))),
        "fig6_c_Jscan": (
            [ac(2.0, J, 0.2) for J in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6)],
            partial(steady, **ac_window, columns=("J", "I_DC", "I_AC")),
        ),
        "fig6_d_Vth": (
            alone(Chain(N=2 * tunnel + 1), (1.4, 1.8, 2.0, 2.4, 2.8)) + onset, partial(thresholds, **ac_window)
        ),
        "fig7_reg2": ([regime_2], maps_in_time),
        "fig8_reg3": ([regime_3], maps_in_time),
        "fig9_a_traces": ([run for run in conductances if run.J == 2.0 and run.V in (0.1, 0.4, 0.8)], traces),
        "fig9_b_GV": (conductances, partial(steady, **dc_window, columns=("U", "J", "V", "I_DC", "G"))),
        "fig9_c_GU": (
            [
                dc(short, U, 2.5, 0.01, pairing_only=pairing_only)
                for U in (1.6, 2.0, 2.4, 2.8, 3.2, 3.6, 4.0)
                for pairing_only in (False, True)
            ],
            partial(small_bias, **dc_window),
        ),
        "fig10_ab": ([phase], partial(evolution, names=("pairing",))),
        "fig10_c_Jscan": (exchange_scan, partial(steady, start=10.0, stop=math.inf, columns=("J", "I_DC", "I_AC"))),
        "fig11_a_TK": (temperatures, kondo_temperatures),
        "fig11_b_gap": (
            alone(chain, np.linspace(1.0, 4.0, 13)) + alone(square, np.linspace(0.8, 6.2, 16)), bath_pairings
        ),
        "fig11_c_1dJ": (both(chain, {2.4: J_1d}), order_parameters),
        "fig11_d_1dU": (
            both(chain, dict.fromkeys((1.8, 2.0, 2.2, 2.4, 2.6, 2.8, 3.0, 3.2, 3.6, 4.0), (2.2,))),
            order_parameters,
        ),
        "fig13_bias_scan": ([biased(long, 2.0, 0.6, V, **slow) for V in (0.2, 0.4, 0.6)], traces),
        "preparations": (compared, partial(preparations, start=0.34 * L, stop=0.84 * L)),
        "preparations_currents": (compared, traces),
        "preparations_front": ([front], partial(evolution, names=("impurity_mz", "density", "chi_z"))),
    }


def collect(entries: Mapping[str, tuple[list[Config], Collector]], root: Path) -> None:
    grid = {name: configs for name, (configs, _) in entries.items()}
    with jax.enable_x64():
        for name, configs in finished(grid, root):
            data = entries[name][1](configs, root)
            if isinstance(data, pd.DataFrame):
                write_rows(DATA / f"{name}.csv", data)
            else:
                write_arrays(DATA / f"{name}.nc", data)


@plotting.style()
def plot() -> None:
    for name, figure in figures_2501.draw(DATA):
        asset = ASSETS / f"{name.replace('fig_2501_', 'repro_2501_fig')}.webp" if name.startswith("fig_2501_") else None
        plotting.savefig(figure, HERE / f"{name}.pdf", webp=asset, close=True)


if __name__ == "__main__":
    parser = ArgumentParser(add_help=False)
    parser.add_argument("--cluster", action="store_true")
    options, others = parser.parse_known_args()
    entries = files(options.cluster)
    grid = {name: configs for name, (configs, _) in entries.items()}
    sweep_cli(grid, compute, partial(collect, entries), HERE / "runs", plot=plot, argv=others)
