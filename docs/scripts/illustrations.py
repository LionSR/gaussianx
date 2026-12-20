"""Numerical illustrations for the guide and for sharing.

Each example names its source and keeps axes, units, sampling, and limitations
together. The renderer only maps coordinates. No fitting or smoothing.
"""

from __future__ import annotations

import csv
from collections.abc import Iterator
from dataclasses import dataclass, field
from math import pi
from pathlib import Path
from typing import Literal

import numpy as np
from benchmark_data import catalog, coverage, visible_tags, vocabulary

ROOT = Path(__file__).resolve().parents[2]
BENCH = ROOT / "benchmarks"


def wrap(sentence: str, limit: int) -> list[str]:
    """Split at the word boundary closest to the middle of a two-line caption."""
    if len(sentence) <= limit:
        return [sentence]
    split = min(
        (i for i, ch in enumerate(sentence) if ch == " "),
        key=lambda i: abs(i - len(sentence) / 2),
    )
    return [sentence[:split], sentence[split + 1 :]]


def arrays(path: Path) -> dict[str, np.ndarray]:
    """Read every array of a NetCDF file of a local benchmark."""
    from gaussianx.experiment import read_arrays  # imports JAX: only when a figure needs it

    return read_arrays(path, as_dict=True)


def columns(source: str, names: str, **where: str | float) -> np.ndarray:
    """Read just the selected columns of a local benchmark. Return one row per variable."""
    path = BENCH / source
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as data:
            return np.stack([data[key] for key in names.split()])
    if path.suffix == ".nc":
        data = arrays(path)
        return np.stack([data[key] for key in names.split()])
    with path.open(newline="") as stream:
        return np.array(
            [
                [float(row[key]) for key in names.split()]
                for row in csv.DictReader(stream)
                if all(
                    (row[k] if isinstance(v, str) else float(row[k])) == v
                    for k, v in where.items()
                )
            ]
        ).T


@dataclass(frozen=True)
class Plot:
    values: np.ndarray  # x, y (and optionally a second y)
    xlabel: str
    ylabel: str
    xticks: tuple[float, ...]
    yticks: tuple[float, ...]
    labels: tuple[str, str] | None = None
    kind: Literal["line", "points", "stems", "area"] = "line"
    log_y: bool = False

    def __post_init__(self):
        if self.values.ndim != 2 or self.values.shape[0] != (3 if self.labels else 2):
            raise ValueError(f"{self.ylabel}: expected one data series per label")
        if not np.all(np.isfinite(self.values)) or self.values.shape[1] < 2:
            raise ValueError(f"{self.ylabel}: empty or non-finite plot")
        if not np.all(np.diff(self.values[0]) > 0):
            raise ValueError(f"{self.xlabel}: x must be strictly increasing")
        for ticks, data in (
            (self.xticks, self.values[0]),
            (self.yticks, self.values[1:]),
        ):
            if (
                len(ticks) < 2
                or not np.all(np.diff(ticks) > 0)
                or data.min() < ticks[0] - 1e-8
                or data.max() > ticks[-1] + 1e-8
            ):
                raise ValueError(
                    f"{self.ylabel}: axis {ticks} clips range {data.min()} to {data.max()}"
                )

    def ypos(self, values: float | np.ndarray, size: int):
        """Map readings and ticks with the same linear or logarithmic scale."""
        low, high = self.yticks[0], self.yticks[-1]
        if self.log_y:
            if low <= 0 or self.kind in ("area", "stems"):
                raise ValueError(
                    f"{self.ylabel}: log plots need positive limits and no baseline"
                )
            low, high = np.log10([low, high])
            values = np.log10(values)
        return (values - low) * size / (high - low)

    def coordinates(self, width: int, height: int):
        """SVG coordinates, including the inverted y-axis."""

        def project(values, ticks, size):
            return np.round((values - ticks[0]) * size / (ticks[-1] - ticks[0]), 2)

        x = project(self.values[0], self.xticks, width)
        y = height - self.ypos(self.values[1:], height)
        return [list(zip(x, np.round(row, 2), strict=True)) for row in y]


@dataclass(frozen=True)
class Result:
    """Where to inspect a calculation, including related runs at another size."""

    label: str
    anchor: str
    # Give ledger refs only for the calculations shown here. A related
    # example at a different resolution can still link to a guide section.
    refs: tuple[str, ...] = ()
    page: str | None = None


@dataclass(frozen=True)
class Illustration:
    key: str
    topic: str
    question: str
    answer: str
    setup: str
    source: str
    plot: Plot
    # Two label anchors in the corresponding 144 × 88 physics icon.
    drawing: tuple[tuple[str, int, int], tuple[str, int, int]]
    motivation: str = field(kw_only=True)
    explanation: str = field(kw_only=True)
    result: Result | None = field(kw_only=True, default=None)
    paper: str = ""
    note: str = ""

    @property
    def scope(self) -> str:
        """Use the linked comparisons' summary labels once each."""
        if not self.result or not self.result.refs:
            return ""
        rows = coverage(catalog()[self.result.page or self.key])
        if missing := set(self.result.refs) - rows.keys():
            raise ValueError(f"{self.key}: missing coverage rows for {sorted(missing)}")
        labels = dict.fromkeys(
            vocabulary()[tag]["label"]
            for ref in self.result.refs
            for tag in visible_tags(rows[ref], "summary")
        )
        return " · ".join(labels)

    @property
    def setup_caption(self) -> str:
        return " · ".join(filter(None, (self.scope, self.setup)))

    @property
    def chart_description(self) -> str:
        keys = (
            f" Solid blue, {self.plot.labels[0]}. Dashed orange, {self.plot.labels[1]}."
            if self.plot.labels
            else ""
        )
        return f"{self.plot.ylabel} vs {self.plot.xlabel}.{keys} {self.setup_caption}."

    @property
    def description(self) -> str:
        return f"{self.answer} {self.chart_description}"

    @property
    def alt(self) -> str:
        return f"{self.topic}. {self.question}. {self.description}"


def systems() -> Iterator[Illustration]:
    source = "polaron/published/profiles_N50.csv"
    x, y = columns(source, "i x", model="Holstein", k=0, g=1)
    window = abs(x) <= 6
    yield Illustration(
        "phonon",
        "Electron–phonon coupling",
        "Lattice distortion around an electron",
        "The distortion fades within a few lattice sites.",
        "Holstein polaron",
        source,
        Plot(
            np.array([x[window], y[window]]),
            "Site relative to electron",
            "Shift in vacuum widths",
            (-6, -3, 0, 3, 6),
            (-2, -1, 0),
            kind="stems",
        ),
        (("Electron", 64, 15), ("Atom", 125, 38)),
        "1707.05902",
        result=Result(
            "Fig. 2a",
            "figure-2-holstein-phonon-quadrature-profiles-and-squeezing-correlations",
            refs=("fig2",),
        ),
        motivation="A mobile electron carries a cloud of lattice vibrations.",
        explanation="GaussianX follows the electron, so the center of the plot always marks its position.",
        note="On a 50-site ring at zero momentum and unit coupling, the shift three sites away is below 6% of its peak. Negative values give the direction of displacement.",
    )
    source = "bose_polaron/fig5_beyond_bogoliubov_profiles.csv"
    x, y = columns(source, "r_Lg rho_n0_GS", profile="heavy_Minf")
    window = x <= 10
    yield Illustration(
        "bose-polaron",
        "Bose polarons",
        "Boson density near an impurity",
        "Bosons form a dense cloud around the impurity.",
        "Fixed impurity · 3D gas",
        source,
        Plot(
            np.array([x[window], y[window]]),
            "Distance / interaction range",
            "Density / bulk density",
            (0, 2, 4, 6, 8, 10),
            (0, 100, 200, 300, 400),
            kind="area",
        ),
        (("Impurity", 66, 39), ("Bosons", 104, 57)),
        "2306.09075",
        result=Result(
            "Finer grid in Fig. 2b",
            "arxiv230609075-fig-2-infinitely-heavy-impurity-hybrid-born-renormalization-benchmark",
        ),
        motivation="An attractive impurity pulls bosons out of the surrounding gas.",
        explanation="Even a dense shell near the origin can hold few atoms because its volume is small.",
        note="The density is measured relative to the bulk gas, so one is the background level. The impurity is fixed. Figure 2b uses a finer grid.",
    )
    source = "fermi_polaron/fig3_2d_polaron_molecule.csv"
    cut = columns(source, "x y1 y2", section="radial_energy")
    yield Illustration(
        "fermi-polaron",
        "Fermi polarons",
        "Polaron–molecule energy crossing",
        "Past the crossing, a bound molecule has lower energy.",
        "2D gas · radial cut",
        source,
        Plot(
            cut[:, cut[0] >= 0.35],
            "1 / (Fermi momentum × scattering length)",
            "Shifted energy / Fermi energy",
            (0, 1, 2, 3, 4),
            (-0.8, -0.4, 0, 0.4),
            ("Polaron", "Molecule"),
            "points",
        ),
        (("Fermi sea", 39, 38), ("Bound pair", 108, 27)),
        "2209.10998",
        result=Result("Fig. 2a", "2209-fig2", refs=("2209-fig2",)),
        motivation="An impurity can disturb the Fermi sea or bind a fermion into a molecule.",
        explanation="To compare the branches, GaussianX subtracts the energy of the extra fermion at the Fermi surface.",
        note="This equal-mass radial cut covers only Fig. 2a. Both energies include the binding offset. The export labels this cut kF/20 regardless of grid. All four spot checks agree with the kF/40 values within 10⁻⁷ in Fermi energy units.",
    )
    source = "fermi_polaron/fig13_high_t_decoherence.csv"
    yield Illustration(
        "ramsey",
        "Heavy impurities",
        "Impurity coherence decay",
        "The decay rate rises with temperature, then levels off.",
        "Fixed impurity · Fermi gas",
        source,
        Plot(
            columns(source, "T_over_TF gamma_fda gamma_bosonization", inv_kFa=-1.5),
            "Temperature / Fermi temperature",
            "Decay rate / Fermi energy",
            (0, 0.2, 0.4, 0.6, 0.8),
            (0, 0.05, 0.1, 0.15, 0.2, 0.25),
            ("Ramsey", "Low T"),
            kind="points",
        ),
        (("Impurity", 10, 37), ("Fading signal", 109, 50)),
        "1702.08587",
        result=Result(
            "Fig. 13",
            "figure-13-high-temperature-decoherence-rate-fda-vs-toeplitz-vs-bosonization",
            refs=("fig13",),
        ),
        motivation="The gas scatters differently from the two impurity spin states, reducing their coherence.",
        explanation="GaussianX extracts the rate from the long-time decay of the Ramsey contrast.",
        note="At the highest temperature the low-temperature estimate from bosonization is nearly twice the fitted rate. We use 1/(kF a) = −1.5, kF r* = 0.8 and ℏ = 1.",
    )
    source = "ngsed/data_1910/fig5_6_8_17_cuts_w5.csv"
    yield Illustration(
        "charge-order",
        "Hubbard–Holstein model",
        "Charge and spin order",
        "Repulsion tips the balance from charge order to spin order.",
        "8 sites vs 16 published",
        source,
        Plot(
            columns(source, "u N_pi S_pi", **{"lambda": 2}),
            "Repulsion / hopping energy",
            "Alternating correlations",
            (0, 2, 4, 6, 8, 10),
            (0, 2, 4, 6, 8),
            ("Charge", "Spin"),
            "points",
        ),
        (("More charge", 17, 7), ("Less charge", 105, 78)),
        "1910.01792",
        result=Result(
            "Fig. 5a",
            "arxiv191001792-fig-5-structure-factors-phase-maps-and-excitation-gap-omega-5t",
            refs=("1910-fig5",),
        ),
        motivation="Phonons favor pairs on the same site, while repulsion pushes electrons apart.",
        explanation="The abrupt switch on eight sites hides a narrow intermediate regime in the larger published system.",
        note="We compare alternating charge and spin correlations at phonon coupling 2 on eight sites. The paper uses sixteen sites.",
    )

    source = "temperature/cuts.csv"
    yield Illustration(
        "thermal-pairing",
        "Superconductivity",
        "Pairing at finite temperature",
        "Uniform pairing weakens and then disappears.",
        "Uniform Holstein phase",
        source,
        Plot(
            columns(source, "T Delta_0", g=4.3),
            "Temperature / hopping energy",
            "Pair amplitude / hopping energy",
            (0, 0.3, 0.6, 0.9, 1.2),
            (0, 0.5, 1, 1.5),
            kind="area",
        ),
        (("Spin pair", 47, 17), ("Lattice", 112, 63)),
        "1912.11907",
        result=Result(
            "Fig. 3a",
            "figure-3ab-temperature-cuts-of-gaps-and-filling-response",
            refs=("fig3",),
        ),
        motivation="Heating disrupts the collective order of electron pairs.",
        explanation="This curve follows the uniform pairing amplitude, so it cannot tell you whether individual pairs survive locally.",
        note="The uniform pairing amplitude vanishes near T/t = 0.65 while the excitation gap remains finite. The 50 × 50 lattice has filling 0.60 per spin and electron–phonon coupling 4.3 times the hopping energy.",
    )
    source = "ions/s6_domain_wall.csv"
    yield Illustration(
        "trapped-ions",
        "Trapped ions",
        "Spin domain wall width",
        "A stronger force narrows the wall below one ion spacing.",
        "48 ions · finite chain",
        source,
        Plot(
            columns(source, "F_z W_z_rms", N=48),
            "Spin-dependent force (model units)",
            "RMS wall width (sites)",
            (4, 6, 8, 10),
            (0, 5, 10, 15, 20),
            kind="points",
        ),
        (("Laser", 28, 22), ("Ion", 98, 46)),
        "2108.13730",
        result=Result(
            "Fig. S6b",
            "figure-s6-phase-separated-domain-wall-width-w_z",
            refs=("figs6",),
        ),
        motivation="A spin-dependent force separates the ions into domains of opposite spin.",
        explanation="Partly polarized ions contribute more to the width when they sit farther from the center of the wall.",
        note="On the 48-ion branch the root-mean-square width falls from about 18 sites to less than one. We take the square root of the second moment in Eq. S46. The weakest force shown samples a metastable domain wall.",
    )
    source = "rabi_hubbard/exact_dynamics_n2.csv"
    t, weak = columns(source, "t_us sz_edge", g_khz=2)
    strong_t, strong = columns(source, "t_us sz_edge", g_khz=7)
    if not np.array_equal(t, strong_t):
        raise ValueError(f"{source}: spin traces use different times")
    yield Illustration(
        "rabi",
        "Rabi–Hubbard model",
        "Spin polarization reversal",
        "Only the stronger coupling reverses the spin polarization.",
        "Two ions · exact dynamics",
        source,
        Plot(
            np.array([t, weak, strong]),
            "Time (microseconds)",
            "Edge spin polarization",
            (0, 100, 200, 300, 400),
            (-1, 0, 1),
            ("2 kHz", "7 kHz"),
        ),
        (("Spin", 12, 16), ("Vibration", 115, 59)),
        "2110.03227",
        result=Result(
            "Fig. 3a",
            "arxiv211003227-fig-3-real-time-spinphonon-dynamics-n-2-4-16",
            refs=("fig3",),
        ),
        motivation="The motion of the ions can transfer population between spin states.",
        explanation="A negative polarization means a measurement is more likely to find the spin down than up.",
        note="The two frequencies, 2 and 7 kHz, label the coupling between a spin and its ion’s motion. Both ions start with polarization +1 and no phonons. The calculation uses a finite phonon cutoff.",
    )
    source = "nonuniform_dicke/echo.csv"
    yield Illustration(
        "nonuniform-dicke",
        "Nonuniform Dicke model",
        "Total spin under unequal couplings",
        "Unequal couplings reduce the total spin.",
        "60 ions · two clusters",
        source,
        Plot(
            columns(source, "time_ms s2", initial="x", clusters=2),
            "Time (ms)",
            "Normalized total spin ⟨S²⟩",
            (0, 1, 2, 3, 4),
            (0, 0.25, 0.5, 0.75, 1),
        ),
        (("Spins", 26, 15), ("Shared mode", 116, 71)),
        "2603.27627",
        result=Result("Fig. 1g", "guo-fig1"),
        motivation="All 60 spins start aligned along −x.",
        explanation="If every ion coupled identically to the shared vibration, the normalized total spin would stay at one.",
        note="The model groups the ions into two clusters with different couplings. We divide ⟨S²⟩ by its maximum, 30 × 31. Values below one show that part of the state has left the fully symmetric spin sector. This curve shows the model prediction for one of the two initial states in Fig. 1g.",
    )
    source = "dicke_ising/data/fig2_dicke.nc"
    data = arrays(BENCH / source)
    sizes = data["sizes"].tolist()
    photons = np.vstack(
        [data["g_grid"], data["n_ref"][[sizes.index(100), sizes.index(10)]]]
    )
    yield Illustration(
        "dicke",
        "Dicke model",
        "Ground-state photon number",
        "Strong coupling puts photons in the ground state.",
        "One mode · resonant spins",
        source,
        Plot(
            photons,
            "Coupling g (cavity frequency units)",
            "Mean photons per spin",
            (0.2, 0.4, 0.6, 0.8),
            (0, 0.2, 0.4, 0.6),
            ("100 spins", "10 spins"),
        ),
        (("Cavity mode", 45, 22), ("Spin", 110, 53)),
        "2607.17934",
        result=Result(
            "Fig. 2b", "fig-2-pure-dicke-model-j-0-n-10text100", refs=("fig2",)
        ),
        motivation="Many spins acting together can populate a cavity without an external drive.",
        explanation="Counting photons per spin reveals how the onset sharpens as the number of spins grows.",
        note="All spins couple to one light mode with no direct spin interaction. The photon count rises near g = 0.5. At g = 0.8 the ground state of 100 spins holds about 54 photons.",
    )
    source = "cavity_qed/data/fig2.npz"
    with np.load(BENCH / source, allow_pickle=False) as data:
        bands = np.vstack(
            [data["k"] * 4 / pi, data["tb_0.1"][0], data["tb_2"][0]]
        )
    yield Illustration(
        "polariton",
        "Electron in a cavity",
        "Band flattening in a cavity",
        "Strong coupling flattens the lowest band.",
        "One electron · one mode",
        source,
        Plot(
            bands,
            "Crystal momentum (π/d)",
            "Energy (cavity frequency units)",
            (-1, -0.5, 0, 0.5, 1),
            (0.1, 0.2, 0.3, 0.4, 0.5),
            ("Coupling 0.1", "Coupling 2"),
        ),
        (("Cavity mode", 45, 14), ("Electron", 100, 58)),
        "2010.03583",
        result=Result("Fig. 2e", "ashida-2021-fig-2"),
        motivation="Coupling to the cavity field makes the electron heavier, so it tunnels less between lattice sites.",
        explanation="A flat band means the energy no longer depends on the momentum, as for an electron confined to one site.",
        note="One electron moves in a cosine lattice and couples to one cavity mode. The lattice depth 5/16 is inferred from the published curves. The caption states 5. Between couplings 0.1 and 2 the band width falls from 0.177 to 0.001 cavity frequencies.",
    )
    source = "ngsmps/data_2607/table2_teff.csv"
    yield Illustration(
        "cylinder",
        "Electrons on a cylinder",
        "Phonon effects on electron hopping",
        "Vibrations reduce hopping on both cylinders.",
        "5 × 2 vs 48 × 4 published",
        source,
        Plot(
            columns(source, "lambda t_eff_x_cyl t_eff_x_pub"),
            "Electron–phonon coupling",
            "Fraction of bare hopping",
            (0, 1, 2, 3, 4),
            (0.7, 0.8, 0.9, 1),
            ("5 × 2", "48 × 4"),
            "points",
        ),
        (("Cylinder", 25, 10), ("Sites", 108, 61)),
        "2607.08176",
        result=Result(
            "Table II",
            "arxiv260708176-table-ii-bulk-polaronic-hopping-renormalization-along-u-2lambda",
            refs=("tableii",),
        ),
        motivation="An electron has to rearrange the lattice when it hops.",
        explanation="The two curves separate most at strong coupling, where the short cylinder predicts a larger reduction.",
        note="We compare hopping along a 5 × 2 cylinder with the published 48 × 4 result. Repulsion rises with the phonon coupling so the static attraction and repulsion cancel.",
    )
    source = "bose_hubbard/fig8_beliaev_survival.csv"
    yield Illustration(
        "bose-hubbard",
        "Bose–Hubbard chain",
        "Excitation decay and momentum",
        "The lower-momentum excitation largely survives.",
        "Two lattice momenta",
        source,
        Plot(
            columns(source, "t W_k50 W_k88"),
            "Time in hopping units",
            "Survival probability",
            (0, 100, 200, 300, 400, 500),
            (0, 0.5, 1),
            ("0.20π", "0.35π"),
        ),
        (("Boson", 18, 44), ("Lattice well", 88, 67)),
        "1907.04837",
        result=Result(
            "Fig. 8",
            "figure-8-real-time-1-particle-survival-weight-and-beliaev-damping",
            refs=("fig8",),
        ),
        motivation="Interactions can split a collective excitation into a pair.",
        explanation="Only at the higher momentum can two excitations share the original energy and momentum.",
        note="On a ring of 501 sites the momenta are 2π times 50/501 and 88/501. At a repulsion of 0.01 times the hopping, only the second enters the two-particle continuum.",
    )
    source = "dipolar_bec/dy162_critical_number.csv"
    yield Illustration(
        "droplet",
        "Dipolar droplets",
        "Critical atom number for a droplet",
        "Stronger repulsion raises the atom count needed for a liquid.",
        "Dysprosium-162 · 3D",
        source,
        Plot(
            columns(source, "a_s_aB N_crit_GST_129aB"),
            "Scattering length (Bohr radii)",
            "Critical atom count",
            (80, 85, 90, 95, 100, 106),
            (0, 3000, 6000, 9000, 12000),
            kind="points",
        ),
        (("Dilute gas", 20, 25), ("Liquid drop", 116, 68)),
        "2002.11298",
        result=Result(
            "Fig. 4",
            "fig-4-critical-atom-number-of-self-bound-liquid-droplets-in-dysprosium-162",
            refs=("fig4",),
        ),
        motivation="Contact repulsion competes with the attraction between aligned magnetic dipoles.",
        explanation="GaussianX varies the atom count until the lowest-energy state switches from a dilute gas to a dense liquid.",
        note="At a dipolar length of 129 Bohr radii, the threshold rises from 1,869 to 11,218 atoms as the scattering length grows from 80 to 106 Bohr radii. At 80 Bohr radii the paper reports 1,621 atoms. Both phases are self-bound.",
    )
    source = "kraus_hubbard/1005_5284_half_filling_gs.csv"
    yield Illustration(
        "hubbard",
        "Fermi–Hubbard model",
        "Double occupancy",
        "Attraction favors pairs and repulsion favors single electrons.",
        "10 × 10 lattice · half filled",
        source,
        Plot(
            columns(source, "u C00"),
            "On-site interaction / hopping energy",
            "Chance of single occupancy",
            (-10, -5, 0, 5, 10),
            (0, 0.25, 0.5, 0.75, 1),
            kind="points",
        ),
        (("Spin up", 16, 39), ("Spin down", 122, 59)),
        "1005.5284",
        result=Result(
            "Repulsive case in Fig. 9",
            "fig-9-10055284-repulsive-local-magnetic-moment-c00",
        ),
        motivation="At half filling, empty and doubly occupied sites are equally common on average.",
        explanation="The squared difference between up and down occupations counts only sites with a single electron.",
        note="On the 10 × 10 lattice, single occupancy reaches 93% at a repulsion of ten times the hopping energy. Figure 9 covers the repulsive side. This curve also shows attraction.",
    )
    source = "hubbard_fgs/2308_06700_fig1_two_body.csv"
    # The table lists negative U in increasing order. Plot the strength |U|.
    interaction, chain, square = columns(source, "U Eb_1D_L60 Eb_2D_L10")
    yield Illustration(
        "binding",
        "Hubbard pairs",
        "Pair binding energy and geometry",
        "At equal attraction, pairs bind more tightly on the chain.",
        "60 sites · 10 × 10 lattice",
        source,
        Plot(
            np.array([-interaction, chain, square])[:, ::-1],
            "Attraction / hopping energy",
            "Binding energy / hopping",
            (0, 2, 4, 6, 8, 10),
            (0, 2, 4, 6, 8),
            ("Chain", "Square"),
            kind="points",
        ),
        (("1D chain", 33, 15), ("2D lattice", 104, 79)),
        "2308.06700",
        result=Result(
            "Fig. 1", "fig-1-two-body-binding-energy-in-1d-and-2d", refs=("fig1",)
        ),
        motivation="A square lattice gives each fermion more directions to hop away from its partner.",
        explanation="The vertical gap measures how much more energy it takes to break a pair on the chain.",
        note="Place two fermions with opposite spins on a periodic chain or a square lattice. The binding energy measures the energy needed to separate them. These Gaussian calculations use a 60-site ring and a 10 × 10 square.",
    )
    source = "kraus_dispersion/fig2_uneg_slices.csv"
    k, energy = columns(source, "kx w1", u=-4, mu=1)
    yield Illustration(
        "dispersion",
        "Hubbard excitations",
        "Minimum excitation energy",
        "This branch has its minimum near momentum π.",
        "31 × 31 lattice · attraction",
        source,
        Plot(
            np.array([k / pi, energy]),
            "Momentum along the row (units of π)",
            "Frequency (paper units)",
            (0, 0.5, 1, 1.5, 2),
            (1, 2, 3, 4),
            kind="points",
        ),
        (("Higher modes", 36, 16), ("Lowest mode", 99, 52)),
        "1205.5113",
        result=Result(
            "Fig. 2",
            "figure-2-attractive-2d-hubbard-dispersion-on-31-times-31-12055113-fig-2-tables-iii",
            refs=("fig2",),
        ),
        motivation="At momentum π, neighboring sites oscillate exactly out of phase.",
        explanation="With an odd number of sites, the two nearest allowed momenta straddle π and share the minimum.",
        note="At zero transverse momentum, the paper’s frequency is a quarter of the physical two-particle frequency. Treating momentum blocks independently omits the gapless sound mode. With hopping set to one, the interaction is −4 and the chemical potential is 1.",
    )

    source = "boson_kondo/fig3_scaling.csv"
    density, frequency = columns(source, "x y", kind="freq_xxz")
    yield Illustration(
        "rydberg",
        "Rydberg impurities",
        "Central spin precession",
        "The spin precesses faster in a denser gas.",
        "Anisotropic spin coupling",
        source,
        Plot(
            np.array([density / 1e12, frequency]),
            "Gas density (10¹² atoms per cm³)",
            "Precession frequency (kHz)",
            (0, 1, 2, 3),
            (0, 200, 400, 600, 800),
            kind="points",
        ),
        (("Gas atom", 16, 23), ("Orbit", 102, 62)),
        "1905.08523",
        result=Result("Fig. 5a", "1905-fig5", refs=("1905a-fig5",)),
        motivation="A denser gas brings more atoms within reach of the central spin.",
        explanation="GaussianX extracts the dominant frequency from oscillations of the central spin’s magnetization.",
        note="As in Fig. 5a, the transverse spin coupling is √2 times the longitudinal coupling. The calculation uses 80 bath modes and zero magnetic field.",
    )
    source = "parity_impurity/data_1802/fig5_bethe.csv"
    yield Illustration(
        "kondo",
        "Kondo screening",
        "Impurity spin in a magnetic field",
        "The field only partly aligns the screened spin here.",
        "Zero temperature · L = 200",
        source,
        Plot(
            columns(source, "h_over_tk m", j=0.35),
            "Field energy / Kondo temperature",
            "Impurity magnetization",
            (0, 1, 2, 3),
            (0, 0.25, 0.5),
            kind="points",
        ),
        (("Bath spin", 29, 34), ("Impurity", 81, 52)),
        "1802.03861",
        result=Result(
            "Fig. 5",
            "arxiv180203861-fig-5-zero-temperature-magnetization-vs-bethe-ansatz",
            refs=("1802-fig5",),
        ),
        motivation="A magnetic field competes with the cloud of electrons screening an impurity spin.",
        explanation="As the spin aligns, the curve flattens and another increase in field has less effect.",
        note="The zero-temperature calculation uses exchange 0.35 and chain parameter L = 200. The magnetization reaches about 0.35, below the fully polarized value of ½.",
    )
    source = "structured_bath/data/van_hove_decay_2d.csv"
    t, weak, strong = columns(source, "tJ pop_g0.1 pop_g0.2")
    early = (t >= 10) & (t <= 400)
    yield Illustration(
        "structured-bath",
        "Emitter in a photonic lattice",
        "Nonexponential decay",
        "The excitation partially recovers before decaying slowly.",
        "One emitter · square lattice",
        source,
        Plot(
            np.array([t[early], weak[early], strong[early]]),
            "Time (inverse hopping rate)",
            "Excited-state population",
            (10, 100, 200, 300, 400),
            (1e-6, 1e-4, 1e-2, 1),
            ("coupling 0.1", "coupling 0.2"),
            log_y=True,
        ),
        (("Emitter", 84, 40), ("Lattice of modes", 30, 86)),
        "1705.06673",
        result=Result("Fig. 2a inset", "prl-fig-2"),
        motivation="At the centre of the band the density of lattice modes diverges.",
        explanation="A straight line on this logarithmic scale would be exponential decay. The dip is an interference between two decaying poles.",
        note="The emitter is resonant with the centre of the band of a square lattice in the thermodynamic limit. Couplings are in units of the hopping rate. The curves come from a contour integral of the resolvent.",
    )
    source = "cavity_kondo/data/fig2bd_kondo_length.csv"
    eta, ratio = columns(source, "eta xi_over_xi0", j=0.75)
    yield Illustration(
        "cavity-kondo",
        "Cavity Kondo effect",
        "Screening length in a cavity",
        "The screening cloud contracts slightly as coupling grows.",
        "122 electrons · one mode",
        source,
        Plot(
            np.array([eta, 100 * ratio]),
            "Light–matter coupling",
            "Cloud length (% of uncoupled)",
            (0, 0.7, 1.4, 2.1, 2.8),
            (97, 98, 99, 100),
            kind="points",
        ),
        (("Cavity field", 33, 14), ("Spin cloud", 96, 71)),
        "2404.14148",
        result=Result(
            "Fig. 2b",
            "fig-2-240414148-cavity-enhanced-kondo-temperature-screening-length-and-universal-scaling",
            refs=("fig2",),
        ),
        motivation="The cavity changes how far electrons spread out to screen a magnetic impurity.",
        explanation="GaussianX integrates spin correlations outward from the impurity to estimate the size of the cloud.",
        note="With 122 electrons and exchange 0.75, the cloud contracts by 2.7% relative to the uncoupled case at the strongest coupling. The published discrete grid gives a larger change than the continuous integral used here.",
    )
    source = "waveguide_qed/fig_xi_photons.csv"
    g, dressed, bare = columns(source, "g n_ad_gs n_coul_gs")
    window = (g >= 0.1) & (g <= 5)
    yield Illustration(
        "decoupling",
        "Emitter in a waveguide",
        "Bare and dressed photons",
        "The bare photon number increases as the dressed photon number approaches zero.",
        "19 cavities · up to two photons",
        source,
        Plot(
            np.array([g[window], dressed[window], bare[window]]),
            "Light–matter coupling / cavity frequency",
            "Ground-state photon number",
            (0, 1, 2, 3, 4, 5),
            (1e-4, 1e-3, 1e-2, 1e-1, 1, 10),
            ("Decoupled frame", "Coulomb gauge"),
            log_y=True,
        ),
        (("Bound photons", 72, 10), ("Emitter", 72, 82)),
        "2105.08833",
        result=Result(
            "Fig. 2c",
            "fig-2-renormalized-frequencies-displacements-and-photon-numbers",
        ),
        motivation="Strong coupling binds photons to an emitter even in its ground state.",
        explanation="A unitary change of frame moves those photons into the emitter’s effective mass and potential, leaving few excitations to truncate.",
        note="The emitter moves in a double well with barrier 0.5 and minima at ±1.2, coupled to 19 cavities with hopping 0.2. The photon cutoff is two in the decoupled frame.",
    )
    source = "boson_impurity_bound/data/variational.csv"
    coupling, five = columns(source, "Omega xi_g", N=5, Delta=0)
    two = columns(source, "Omega xi_g", N=2, Delta=0)[1]
    yield Illustration(
        "bound-state",
        "Bound bosons",
        "Size of the bound boson cloud",
        "The bound cloud widens as the coupling weakens.",
        "Infinite chain · resonant impurity",
        source,
        Plot(
            np.array([coupling, five, two]),
            "Coupling Ω (hopping units)",
            "Cloud size (sites)",
            (0, 0.25, 0.5, 0.75, 1, 1.25),
            (1, 10, 100),
            ("5 excitations", "2 excitations"),
            log_y=True,
        ),
        (("Impurity", 100, 17), ("Bound bosons", 36, 44)),
        "1512.07238",
        result=Result("Fig. 3a", "shi-2016-fig-3"),
        motivation="An impurity can trap several lattice bosons in a cloud around itself.",
        explanation="The cloud size is the root-mean-square distance of the bosons from the impurity when it is in its lower state.",
        note="The curves use the two-mode ansatz of the paper on an infinite chain with the impurity resonant with the band edge. Both follow Ω to the power −2/3. Exact diagonalization on finite chains gives sizes 1% to 2% larger.",
    )
    source = "cavity_ferroelectric/fig6_cavity_bands.csv"
    yield Illustration(
        "ferroelectric",
        "Cavity ferroelectric",
        "Phonon softening in a cavity",
        "The lowest mixed mode lies below the phonon frequency at every momentum.",
        "Slab between metal mirrors",
        source,
        Plot(
            columns(source, "q rtm0"),
            "In-plane momentum (Ω/c)",
            "Mode frequency / phonon frequency",
            (0, 1.75, 3.5, 5.25, 7),
            (0.5, 0.6, 0.7, 0.8),
        ),
        (("Metal mirror", 72, 5), ("Polarized slab", 72, 68)),
        "2003.13695",
        result=Result("Fig. 6d", "ashida-2020-fig-6"),
        motivation="Light between two mirrors mixes with the vibration behind ferroelectricity.",
        explanation="The curve starts near half the phonon frequency and levels off at three quarters, where the mode is bound to the two surfaces.",
        note="The slab is one phonon wavelength thick (d = c/Ω) with coupling g = 3.5 Ω and plasma frequency 5 Ω. Phonon interactions, which decide whether the mode reaches zero, are not included in this curve.",
    )
    source = "lcgs_impurity/data_2105/fig4_L60_W20_R10.npz"
    yield Illustration(
        "screening",
        "Kondo cloud",
        "Kondo screening length",
        "The fitted length exceeds the uniform part of the chain.",
        "60 vs 1,000 uniform sites",
        source,
        Plot(
            columns(source, "ug_list xi_K"),
            "Repulsion / hybridization width",
            "Fitted cloud length (sites)",
            (1, 4, 7, 10),
            (0, 200, 400, 600, 800),
            kind="points",
        ),
        (("Cloud", 36, 41), ("Impurity", 79, 73)),
        "2105.01088",
        result=Result(
            "Fig. 4",
            "figure-4-siam-screening-cloud-collapse-and-exponential-kondo-length-scaling",
            refs=("fig4",),
        ),
        motivation="Weakening the link between an impurity and its neighbors can extend its influence.",
        explanation="GaussianX fits the spin correlations over the uniform part of the chain and extrapolates longer lengths.",
        note="The fit uses 60 sites with constant hopping and 20 more with decreasing hopping. The paper uses 1,000 plus 20. Lengths beyond the uniform chain are extrapolations.",
    )
    source = "parity_impurity/data_1904/fig6.npz"
    yield Illustration(
        "junction",
        "Molecular junctions",
        "Kondo and polaron resonances",
        "A polaron peak replaces the Kondo resonance.",
        "101 vs 100 bath sites",
        source,
        Plot(
            columns(source, "omega a_Aw c_Aw"),
            "Energy / hopping energy",
            "Spectral density (scaled)",
            (-4, -2, 0, 2, 4),
            (-1, 0, 4, 8),
            ("Weaker", "Stronger"),
        ),
        (("Lead", 16, 36), ("Vibration", 76, 63)),
        "1904.00932",
        result=Result(
            "Fig. 6a and 6c",
            "figure-6-andersonholstein-phonon-dressed-spectral-function",
            refs=("fig6",),
        ),
        motivation="Adding an electron to a molecule can also excite a vibration.",
        explanation="At stronger coupling the orbital nearly empties. The smaller peak to the right of the polaron peak costs one extra quantum of vibration.",
        note="At coupling 0.3, the Kondo resonance lies near zero energy. At 0.8, the polaron peak and its sideband lie near 1.8 and 2.8 in hopping units. The slight negative dip in the calculated spectrum is unphysical. We use 101 bath sites versus 100 in the paper.",
    )
    source = "parity_impurity/data_2501/fig6_b_Vscan.csv"
    yield Illustration(
        "josephson",
        "Josephson junctions",
        "Current oscillations under bias",
        "Doubling the bias doubles the oscillation frequency.",
        "32 vs 100 sites per lead",
        source,
        Plot(
            columns(source, "V omega"),
            "Bias energy / hopping energy",
            "Angular frequency in hopping units",
            (0, 1, 2, 3, 4),
            (0, 2, 4, 6, 8),
            kind="points",
        ),
        (("Lead", 20, 36), ("Spin", 81, 55)),
        "2501.05562",
        result=Result(
            "Fig. 6b",
            "fig-6-regime-i-ac-josephson-effect-and-quasiparticle-threshold",
            refs=("fig6",),
        ),
        motivation="A voltage makes the phase difference between two superconductors change steadily.",
        explanation="The slope reflects the charge of a Cooper pair, which carries twice the charge of an electron.",
        note="The two superconducting leads each contain 32 sites. We extract the angular frequency from their oscillating current. The reference calculation uses 100 sites per lead.",
    )
    source = "lgt/fig1_u1_potential.csv"
    yield Illustration(
        "gauge",
        "Lattice gauge fields",
        "String breaking by pair creation",
        "A new pair of charges screens the ends of the string.",
        "220 sites · unit charges",
        source,
        Plot(
            columns(source, "Lg V_over_g", panel="b", m_over_g=0.5),
            "Separation × gauge coupling",
            "Potential energy / gauge coupling",
            (0, 5, 10, 15),
            (0, 0.5, 1, 1.5, 2),
            kind="points",
        ),
        (("String", 61, 21), ("New pair", 86, 73)),
        "1805.05190",
        result=Result(
            "Fig. 1b",
            "figure-1-mathrmu1-schwinger-static-potential-and-partial-string-breaking",
            refs=("1805-fig1",),
        ),
        motivation="Separating opposite charges stretches a string of electric flux that costs energy.",
        explanation="The curve flattens once two short strings cost less energy than a single long one.",
        note="In this one-dimensional gauge theory, the flux between opposite charges costs energy. Once a pair forms, two short strings take the place of the long one.",
    )
    source = "qsk/fig2_chi_sg.csv"
    yield Illustration(
        "spins",
        "Spin glasses",
        "Spin order in a transverse field",
        "A strong transverse field weakens frozen spin order.",
        "200 spins · 1,000 samples",
        source,
        Plot(
            columns(source, "g chi_sg_per_N", N=200, method="GCS"),
            "Transverse field / exchange scale",
            "Mean squared spin correlation",
            (1, 1.5, 2, 2.5),
            (0, 0.05, 0.1, 0.15),
            kind="points",
        ),
        (("Spin", 27, 18), ("Coupling", 87, 67)),
        "2204.02923",
        result=Result(
            "Fig. 2", "figure-2-spin-glass-susceptibility-and-transition-shift"
        ),
        motivation="Random couplings can freeze spins into a pattern even when their average magnetization vanishes.",
        explanation="Squaring each correlation before averaging keeps aligned and oppositely aligned pairs from canceling.",
        note="The calculation averages over 1,000 random coupling patterns for 200 spins. Each spin also correlates with itself, leaving a small background even at high field.",
    )
    source = "lcgs_fermion/data_2611/minvar_figs1_2.npz"
    initial, final = columns(source, "V4_init V4_opt")
    # Compare quantiles. The state at a given rank may change after optimization.
    ranks = np.arange(1, initial.size + 1)
    yield Illustration(
        "fermions",
        "Interacting fermions",
        "Energy variance after optimization",
        "Optimization reduces the energy variance.",
        "4 × 4 lattice · 126 states",
        source,
        Plot(
            np.array([ranks, np.sort(initial), np.sort(final)]),
            "Rank by variance within each set",
            "Energy variance / hopping²",
            (1, 32, 64, 96, 126),
            (0, 5, 10, 15, 20, 25),
            ("Before", "After"),
        ),
        (("Fermion", 18, 19), ("Empty site", 98, 48)),
        "2611.19313",
        result=Result(
            "Fig. 1a", "figure-1-constrained-variance-minimization-flow-vj-1"
        ),
        motivation="A true eigenstate gives the same energy on every measurement.",
        explanation="GaussianX narrows the spread while holding each trial state’s mean energy fixed.",
        note="The median variance falls from 6.63 to 1.15 in units of hopping squared. We rank the same 126 trial states independently before and after optimization, so a given rank can refer to different states.",
    )

    source = "lcgs_fermion/data_1408/fig3_kappa_6x6_8x8.npz"
    (fraction,) = columns(source, "kappa_L6")
    yield Illustration(
        "symmetry",
        "Symmetry restoration",
        "Energy gain per determinant",
        "Each extra determinant recovers a little less energy.",
        "6 × 6 lattice · small basis",
        source,
        Plot(
            np.array([np.arange(1, 5), fraction]),
            "Number of projected determinants",
            "Correlation energy recovered (%)",
            (1, 2, 3, 4),
            (95.4, 95.6, 95.8, 96, 96.2),
            kind="points",
        ),
        (("Spin pattern", 10, 17), ("Rotated copy", 115, 64)),
        "1408.2567",
        result=Result(
            "Fig. 3",
            "arxiv14082567-fig-3-correlation-energy-recovery-kappa1n-on-6times-6-and-8times-8",
            refs=("fig3",),
        ),
        motivation="Projection restores spin and lattice symmetries in a Slater state.",
        explanation="GaussianX measures the gain against the gap between restricted Hartree–Fock and a quantum Monte Carlo reference.",
        note="One projected determinant recovers 95.5% of the correlation energy on the half-filled 6 × 6 lattice. We stop at four determinants, a smaller basis than in the paper.",
    )
    source = "lcgs_boson/kerr_trajectories.csv"
    time, one, six = columns(source, "t x_M1_coh x_M6_coh")
    yield Illustration(
        "superposition",
        "Kerr oscillator",
        "Collapse and revival",
        "The oscillation revives when the phases line up again.",
        "Coherent wave packets",
        source,
        Plot(
            np.array([time / (4 * pi), one, six]),
            "Fraction of a revival period",
            "Position in vacuum widths",
            (0, 0.25, 0.5, 0.75, 1),
            (-2.5, 0, 2.5),
            ("One", "Six"),
        ),
        (("Packet", 32, 19), ("Second packet", 111, 54)),
        result=Result(
            "Kerr benchmark",
            "3-bosonic-multi-gaussian-ad-tdvp-cat-revivals-and-bosehubbard-tunneling",
        ),
        motivation="A single Gaussian misses the collapse and revival that six packets capture.",
        explanation="Halfway through the cycle, opposite lobes nearly cancel in the mean position even though the wave packet still has structure.",
        note="The Kerr oscillator starts in a coherent state of amplitude 1.2. The six-packet solution stays above 99.9% fidelity with exact Fock-space evolution at every recorded time.",
    )
    source = "lcgs_boson/data_2103/fig10_homodyne_sampling.npz"
    yield Illustration(
        "bosonic-code",
        "Bosonic qubits",
        "Grid state position distribution",
        "Position measurements cluster at evenly spaced peaks.",
        "One oscillator · grid code",
        source,
        Plot(
            columns(source, "xs gkp_q_pdf"),
            "Position / √π",
            "Probability density",
            (-6, -4, -2, 0, 2, 4, 6),
            (0, 0.5, 1, 1.5, 2),
            kind="area",
        ),
        (("Grid point", 34, 29), ("Peak weight", 92, 63)),
        "2103.05530",
        result=Result(
            "Fig. 10",
            "figure-10-homodyne-measurement-rejection-sampling-for-cat-and-gkp-states",
            refs=("fig10",),
        ),
        motivation="A small displacement moves the peaks off the grid, making the error detectable.",
        explanation="The finite energy of the oscillator suppresses the outer peaks, so most readings lie near the center.",
        note="The grid encodes a qubit in one oscillator. The curve is the position density in units of √π for the finite-width grid state.",
    )
    source = "vmg_trajectories/data_2609/fig2cd_dimer_sweep.npz"
    yield Illustration(
        "trajectories",
        "Monitored cavities",
        "Can six wave packets follow two monitored cavities?",
        "Six Gaussians track the exact photon count at every drive.",
        "Two cavities · six Gaussians",
        source,
        Plot(
            columns(source, "F_grid npi_svmg npi_exact"),
            "Drive strength (loss-rate units)",
            "Photons in the antisymmetric mode",
            (1.5, 2.5, 3.5, 4.5),
            (0, 0.2, 0.4, 0.6),
            ("Six Gaussians", "Exact"),
        ),
        (("Cavities", 28, 6), ("Detector", 106, 50)),
        "2609.30225",
        result=Result("Fig. 2c", "fig-2"),
        motivation="Measuring the escaping light keeps each run in a pure state.",
        explanation="The antisymmetric mode fills when the two cavities hold different fields, and the count peaks at intermediate drive.",
        note="Each run follows one pure state of two coupled lossy cavities whose escaping light is measured. The six-Gaussian curve averages 24 runs per drive and the exact curve 1024. The largest difference is 0.014 photons, within the sampling error.",
    )
    source = "lcgs_boson/data_2507/fig2_fig3_1mode.npz"
    time, number = columns(source, "ts3 n_NG12")
    window = time <= 20
    yield Illustration(
        "cavity",
        "Driven cavity",
        "Steady-state photon number",
        "The cavity settles below one photon on average.",
        "One mode · 12 Gaussians",
        source,
        Plot(
            np.array([time[window], number[window]]),
            "Time in photon lifetimes",
            "Mean photon number",
            (0, 5, 10, 15, 20),
            (0, 0.2, 0.4, 0.6),
            kind="points",
        ),
        (("Mirror", 22, 32), ("Photon", 123, 32)),
        "2507.14076",
        result=Result(
            "Fig. 3a",
            "figure-3-single-mode-observable-dynamics-and-exponential-n_g-convergence",
            refs=("fig3",),
        ),
        motivation="The photon count levels off when the drive replaces photons as fast as they escape.",
        explanation="Individual measurements count whole photons, and some find the cavity empty.",
        note="We use the same 12 Gaussians as Fig. 3a. The plot shows the first 20 photon lifetimes, with time in units of the cavity lifetime.",
    )
    source = "geometry/fig4_trajectories.csv"
    yield Illustration(
        "geometry",
        "Variational geometry",
        "Energy conservation under projection",
        "Only the Lagrangian projection conserves energy here.",
        "Two modes · two rules",
        source,
        Plot(
            columns(source, "t E_lagrangian E_mclachlan", panel="a"),
            "Time (model units)",
            "Energy",
            (0, 1.5, 3, 4.5),
            (0.5, 0.6, 0.7, 0.8),
            ("Lagrangian", "McLachlan"),
        ),
        (("State space", 29, 22), ("Tangent plane", 96, 42)),
        "2004.01015",
        result=Result(
            "Energy check",
            "figure-4-diagnostics-conservation-laws-schrodinger-residual-and-berry-phase",
            refs=("fig4",),
        ),
        motivation="Both approximations start from the same state and use the same fixed Hamiltonian.",
        explanation="The McLachlan projection minimizes the instantaneous error in Schrödinger’s equation, which leaves room for energy drift.",
        note="The two modes have a mixing angle of 0.3 radians and the trial states have a squeezing parameter of 0.3. We use McLachlan evolution without an energy constraint.",
    )
    source = "bosonic_entanglement/data/fig5_smax_vs_U.csv"
    strength, peak = columns(source, "U S_A_max", delta=1.5)
    yield Illustration(
        "instability",
        "Entanglement growth",
        "Maximum entanglement entropy",
        "A weaker interaction lets the entropy climb higher before it turns over.",
        "Two unstable modes · weak repulsion",
        source,
        Plot(
            np.array([np.log10(strength), peak]),
            "Interaction strength (powers of ten)",
            "First entropy maximum (nats)",
            (-4, -3, -2, -1),
            (2, 4, 6, 8, 10),
        ),
        (("Mode 1", 34, 38), ("Shared pairs", 72, 19)),
        "1710.04279",
        result=Result("Fig. 5a inset", "hackl-2018-fig-5"),
        motivation="An unstable pair of modes creates bosons two at a time, one in each mode.",
        explanation="Each tenfold reduction of the interaction adds about 2.2 nats, a logarithmic dependence.",
        note="Both modes start empty with a pair-creation amplitude of 1.5 times the mode frequency. Without the interaction the entropy grows linearly forever.",
    )
    source = "foundations/fig1_metaplectic_rotation.csv"
    angle, overlap = columns(source, "theta_over_pi re_ov_fermion")
    yield Illustration(
        "phase-space",
        "Gaussian rotations",
        "Phase change under a full rotation",
        "A full rotation changes the sign of the state. Two rotations restore it.",
        "Two fermion modes",
        source,
        Plot(
            np.array([angle / 2, overlap]),
            "Number of full rotations",
            "Real overlap with the initial state",
            (0, 0.5, 1, 1.5, 2),
            (-1, -0.5, 0, 0.5, 1),
        ),
        (("Orbit", 39, 38), ("Rotated state", 92, 37)),
        "2409.11628",
        result=Result(
            "Rotation check",
            "diagnostics-kahler-bipartitions-4pi-double-cover-and-u3-parity-filter",
        ),
        motivation="Interference reveals a change in sign that the covariance matrix misses.",
        explanation="Halfway through the first turn only the real part vanishes, so the two states still overlap.",
        note="This two-mode control calculation tracks the sign of a fermionic state relative to the starting state. Its covariance alone cannot reveal the sign.",
    )
    source = "gaussian_purification/data/results_2009_11884.npz"
    # Table VI, first column. Physical sites 0 and d+1 each get one auxiliary mode.
    (table,) = columns(source, "t6_ising_vals")
    yield Illustration(
        "purification",
        "Gaussian purification",
        "Entanglement of purification",
        "The cost is lowest for sites nearly half a ring apart.",
        "100-site Ising ring",
        source,
        Plot(
            np.array([[10, 30, 50, 70, 90], 1000 * table[:, 0]]),
            "Sites in the gap around the ring",
            "Entanglement of purification (10⁻³ nats)",
            (10, 30, 50, 70, 90),
            (0, 1, 2, 3, 4, 5),
            kind="points",
        ),
        (("Physical modes", 25, 21), ("Added modes", 99, 67)),
        "2009.11884",
        result=Result(
            "Table VI",
            "critical-transverse-field-ising-model-n-100-j-h-1-gaussianx-vs-published-table-vi",
            refs=("tablevi",),
        ),
        motivation="Adding one auxiliary mode per site lets us represent the two sites’ mixed state in a pure state.",
        explanation="Beyond half a ring, the shorter path between the sites runs the other way, so the curve rises again.",
        note="Each side contains one physical site and its auxiliary mode. GaussianX minimizes the entanglement between the sides. The points use the first column of Table VI.",
    )

    source = "gfpeps/wahl_1405_boundary_hopping.csv"
    separation, edge, bulk = columns(source, "y hop_amp bulk_axis")
    # Compare decay rates using each quantity's own nearest-neighbor value.
    window = separation <= 100
    yield Illustration(
        "chiral",
        "Chiral tensor networks",
        "Edge hopping and bulk correlations",
        "Edge hopping decays more slowly than bulk correlations.",
        "Published edge and bulk grids",
        source,
        Plot(
            np.array(
                [separation[window], bulk[window] / bulk[0], edge[window] / edge[0]]
            ),
            "Separation (sites)",
            "Relative magnitude",
            (1, 25, 50, 75, 100),
            (1e-6, 1e-4, 1e-2, 1),
            ("Bulk", "Edge"),
            log_y=True,
        ),
        (("Edge hopping", 51, 10), ("Bulk pair", 93, 65)),
        "1405.0447",
        result=Result(
            "Figs. 2 and 10", "wahl-2014-fig-2", refs=("1405-fig2", "1405-fig10")
        ),
        motivation="Cutting a two-dimensional state reveals how distant sites interact along the boundary.",
        explanation="Each curve starts at one because we divide by its own nearest-neighbor value.",
        note="We compare hopping along the edge with correlations along an axis in the bulk. The bulk grid is 2,000 × 2,000 and the edge has 20,000 sites, as in the paper.",
    )

    source = "topological_wqed/data/fig2.nc"
    data = arrays(BENCH / source)
    decay = np.vstack([data["t"], data["pop"][[1, 4]]])[:, ::5]
    yield Illustration(
        "waveguide",
        "Topological waveguide",
        "Residual excitation in a band gap",
        "The atom keeps about 86% of its excitation with a wide gap and 31% with a narrow one.",
        "One emitter · dimerized chain",
        source,
        Plot(
            decay,
            "Time (inverse hopping)",
            "Excited-state probability",
            (0, 25, 50, 75, 100),
            (0, 0.25, 0.5, 0.75, 1),
            ("Gap 2 J", "Gap 0.2 J"),
        ),
        (("Emitter", 48, 22), ("Trapped photon", 88, 54)),
        "1811.04390",
        result=Result("Fig. 2", "bello-2019-fig-2"),
        motivation="A photon that cannot propagate stays bound to the atom.",
        explanation="Each curve levels off at the share of the excitation that stays with the atom. The rest is the trapped photon.",
        note="The emitter sits in the middle of the gap of a chain with alternating hopping J(1 ± δ) and couples to one site with strength 0.4 J. The curves are for δ = 0.5 and δ = 0.05 on a ring of 512 unit cells. The long-time probability is (1 + g²/(4J²δ))⁻².",
    )

    source = "gauged_gfpeps/data/matter_gauge.nc"
    yield Illustration(
        "confinement",
        "Gauged tensor networks",
        "Static charge screening",
        "The order parameter levels off in one phase and falls in another.",
        "Cylinder of circumference 8",
        source,
        Plot(
            columns(source, "l rho_C rho_B"),
            "Length of the string (sites)",
            "Horseshoe order parameter",
            (1, 6, 11, 16, 21),
            (1e-4, 1e-3, 1e-2, 1e-1, 1),
            ("Phase C", "Phase B"),
            log_y=True,
        ),
        (("Wilson loop", 72, 28), ("Matter", 72, 84)),
        "1507.08837",
        result=Result("Fig. 17", "zohar-2015-fig-17"),
        motivation="Dynamical charges can bind to a static charge and screen it.",
        explanation="A constant value means an open string ending on matter costs as much as half a closed loop.",
        note="The order parameter divides the expectation value of a half loop ending on two matter fermions by the square root of the full Wilson loop. Phases B and C are the points (1.32, 1.77) and (0.1, 0.1) of the paper at matter coupling t = 1.",
    )


def problems() -> Iterator[Illustration]:
    source = "lcgs_fermion/tv_ground_state.csv"
    yield Illustration(
        "ground",
        "Ground states",
        "Ground-state energy error",
        "More determinants bring the energy closer to the exact value.",
        "Ten sites · half filled",
        source,
        Plot(
            columns(source, "task.M err_per_site", **{"task.L": 10, "task.V": 2.5}),
            "Number of Slater determinants",
            "Energy error per site / hopping",
            (1, 2, 4, 8),
            (1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1),
            kind="points",
            log_y=True,
        ),
        (("Energy", 13, 14), ("Minimum", 57, 75)),
        result=Result(
            "Ground-state errors",
            "1-fermionic-superpositions-exact-variance-and-repulsive-2d-hubbard",
            page="superposition",
        ),
        motivation="A single Slater determinant misses correlations between repelling fermions.",
        explanation="Each step down the vertical axis means the energy error has shrunk tenfold.",
        note="At half filling the repulsion is 2.5 times the hopping energy. Increasing the basis from one determinant to eight reduces the error per site by a factor of about 106,000 against exact diagonalization.",
    )
    source = "lcgs_fermion/tv_thermal.csv"
    t, two = columns(source, "task.T S_vn", **{"task.M": 2, "task.objective": "vn"})
    t_eight, eight = columns(
        source, "task.T S_vn", **{"task.M": 8, "task.objective": "vn"}
    )
    if not np.array_equal(t, t_eight):
        raise ValueError(f"{source}: mixture traces use different temperatures")
    yield Illustration(
        "thermal",
        "Thermal states",
        "Entropy of a two-state mixture",
        "A mixture of two pure states has at most one bit of entropy.",
        "Eight sites · four particles",
        source,
        Plot(
            np.array([t, two / np.log(2), eight / np.log(2)]),
            "Temperature / hopping energy",
            "Entropy (bits)",
            (0, 0.5, 1, 1.5, 2),
            (0, 1, 2, 3),
            ("2 states", "8 states"),
            "points",
        ),
        (("Cold", 27, 24), ("Warm", 119, 71)),
        result=Result(
            "Thermal mixtures",
            "1-fermionic-superpositions-exact-variance-and-repulsive-2d-hubbard",
            page="superposition",
        ),
        motivation="Heating spreads probability over more states, so a small mixture soon hits its limit.",
        explanation="The flat curve shows that the two states already contribute equally at the lowest temperature shown.",
        note="GaussianX minimizes the free energy for four fermions on eight sites at a repulsion of 1.5 times the hopping energy. The eight-state mixture can hold up to three bits. The linked comparison shows the free energy for the same runs.",
    )
    t = np.linspace(0, 2, 201)
    yield Illustration(
        "quench",
        "Real-time dynamics",
        "Spin dynamics after a field quench",
        "The spin reverses and returns to its initial orientation.",
        "One spin · sudden quench",
        "",
        Plot(
            np.array([t, np.cos(2 * pi * t)]),
            "Time in precession periods",
            "Vertical spin polarization",
            (0, 0.5, 1, 1.5, 2),
            (-1, -0.5, 0, 0.5, 1),
        ),
        (("Initial field", 9, 15), ("Turning spin", 106, 60)),
        result=Result("Spin precession", "gaussianx.vqs.SpinCoherent"),
        motivation="A sudden sideways field makes the spin precess about a new axis.",
        explanation="At each zero crossing the spin points sideways, so measuring it vertically gives up and down with equal probability.",
        note="For an initially up spin precessing about a horizontal field, the vertical polarization is cos(2πt) with t in periods.",
    )
    t = np.linspace(0, 5, 101)
    excited = np.exp(-t)
    yield Illustration(
        "open",
        "Open systems",
        "Photon emission times",
        "Short waits are more common than long ones.",
        "One atom · no driving",
        "",
        Plot(
            np.array([t, excited, 1 - excited]),
            "Time in lifetimes",
            "Probability",
            (0, 1, 2, 3, 4, 5),
            (0, 0.25, 0.5, 0.75, 1),
            ("Excited", "Emitted"),
        ),
        (("Excited atom", 56, 23), ("Photon", 117, 51)),
        result=Result(
            "Photon loss", "gaussianx.models.wigner_vmg.KerrLatticeSpec"
        ),
        motivation="An undriven atom emits only once, and the waiting time varies from run to run.",
        explanation="Where the curves cross, half the atoms have already emitted and half are still excited.",
        note="In units of the lifetime the excited fraction is exp(−t), so about 63% of atoms have emitted by one lifetime. A cavity initially holding one photon and losing it at a constant rate follows the same law.",
    )
    source = "bose_hubbard/fig2_dispersion.csv"
    k, mode, edge = columns(source, "theta omega_G continuum_min", dim=1, U=0.1)
    yield Illustration(
        "spectrum",
        "Excitations",
        "Two-particle decay threshold",
        "The mode has too little energy to split into two.",
        "501 sites · weak repulsion",
        source,
        Plot(
            np.array([k / pi, mode, edge]),
            "Momentum (units of π)",
            "Energy / hopping",
            (0, 0.25, 0.5, 0.75, 1),
            (0, 2, 4, 6, 8),
            ("Mode", "Pair edge"),
        ),
        (("Mode", 52, 58), ("Pair states", 115, 32)),
        "1907.04837",
        result=Result(
            "1D spectrum in Fig. 2",
            "figure-2-excitation-spectra-in-1d-2d-and-3d",
            refs=("fig2",),
            page="bose-hubbard",
        ),
        motivation="The two excitations would have to share both the original energy and momentum.",
        explanation="The mode comes closest to the pair threshold near the middle of the momentum range.",
        note="This 501-site Bose–Hubbard calculation has repulsion 0.1 times the hopping. For each momentum the dashed curve gives the lowest energy available to two excitations.",
    )
    source = "qsk/fig3_entropy.csv"
    yield Illustration(
        "entanglement",
        "Entanglement",
        "Entropy versus subsystem size",
        "The entropy peaks when the two subsystems have equal size.",
        "Spin glass · 200 spins",
        source,
        Plot(
            columns(source, "L S2_bits", N=200, ensemble="QSK_GCS_g1"),
            "Spins on one side of the cut",
            "Rényi-2 entropy (bits)",
            (0, 50, 100, 150, 200),
            (0, 1, 2, 3),
            kind="points",
        ),
        (("Linked spins", 42, 26), ("Cut", 74, 73)),
        "2204.02923",
        result=Result(
            "Fig. 3",
            "figure-3-subsystem-renyi-2-entanglement-entropy-and-random-wgs-variance-audit",
            refs=("2204-fig3",),
            page="spins",
        ),
        motivation="Cutting a spin glass into two groups exposes correlations across the cut.",
        explanation="The curve is symmetric because both groups have equal entropy when the full state is pure.",
        note="The exchange and transverse field have equal strength. We average the second Rényi entropy over 1,000 sets of random spin couplings.",
    )


def gaussian(x, width=1.0):
    """Normalized position or momentum density in units of vacuum noise."""
    return np.exp(-0.5 * (x / width) ** 2) / (np.sqrt(2 * pi) * width)


def oscillator_density(x, shift: float):
    """Equal mixture of the empty and occupied site's vacuum distributions."""
    return (gaussian(x) + gaussian(x - shift)) / 2


def methods() -> Iterator[Illustration]:
    x = np.linspace(-4, 4, 241)
    yield Illustration(
        "squeezing",
        "Gaussian states",
        "Position and momentum widths",
        "The packet narrows in position and spreads in momentum.",
        "One mode · minimum uncertainty",
        "",
        Plot(
            np.array([x, gaussian(x), gaussian(x, 0.5)]),
            "Position in vacuum widths",
            "Probability density",
            (-4, -2, 0, 2, 4),
            (0, 0.2, 0.4, 0.6, 0.8),
            ("Vacuum", "Squeezed"),
        ),
        (("Vacuum", 26, 27), ("Squeezed", 117, 72)),
        motivation="The two widths trade off because the packet saturates the uncertainty bound.",
        explanation="The peak rises as the packet narrows because the total area must stay equal to one.",
        note="Both densities are normalized Gaussians. The position standard deviation changes from 1 to ½, while its conjugate momentum spread changes from 1 to 2.",
    )
    x = np.linspace(-4, 8, 241)
    yield Illustration(
        "dressing",
        "Phonon dressing",
        "Displacement by an occupied site",
        "An electron shifts the oscillator when it occupies the site.",
        "Half occupancy · one oscillator",
        "",
        Plot(
            np.array([x, oscillator_density(x, 0), oscillator_density(x, 4)]),
            "Position in vacuum widths",
            "Probability density",
            (-4, -2, 0, 2, 4, 6, 8),
            (0, 0.1, 0.2, 0.3, 0.4),
            ("No shift", "Shift 4"),
        ),
        (("Empty site", 32, 15), ("Occupied site", 110, 47)),
        motivation="The oscillator’s position carries information about whether the site is occupied.",
        explanation="The two peaks have equal area because the electron is equally likely to be present or absent.",
        note="As in the non-Gaussian notebook, average the empty and occupied positions with equal probability. Each distribution has unit width and their centers are separated by 0 or 4.",
    )
    p = np.linspace(-4, 4, 321)
    d = 2.5
    # In vacuum units [x,p] = 2i. Opposite displacements contribute
    # exp(±ipd/2) to the momentum amplitude. The overlap fixes normalization.
    mixture = gaussian(p)
    coherent = mixture * (1 + np.cos(d * p)) / (1 + np.exp(-(d**2) / 2))
    yield Illustration(
        "interference",
        "Gaussian superpositions",
        "Interference in momentum space",
        "A coherent superposition leaves dark fringes in momentum.",
        "Packets centered at ±2.5",
        "",
        Plot(
            np.array([p, coherent, mixture]),
            "Momentum in vacuum widths",
            "Probability density",
            (-4, -2, 0, 2, 4),
            (0, 0.2, 0.4, 0.6, 0.8),
            ("Sum", "Mixture"),
        ),
        (("Packet", 22, 16), ("Fringes", 78, 64)),
        motivation="The two amplitudes cancel at momenta where their phases differ by half a turn.",
        explanation="A mixture adds probabilities, so its smooth curve fills the gaps between bright fringes.",
        note="The two unit-width packets sit at positions ±2.5. For equal, in-phase amplitudes, multiply the mixture’s standard normal density by (1 + cos(2.5p)) / (1 + exp(−2.5²/2)).",
    )
    source = "lcgs_boson/data_2507/fig2_fig3_1mode.npz"
    errors = columns(source, "err_NG6 err_NG12 err_NG24")
    yield Illustration(
        "wigner",
        "Wigner functions",
        "Photon parity error",
        "Adding Gaussians sharply reduces the parity error.",
        "One driven, lossy mode",
        source,
        Plot(
            np.array([[6, 12, 24], errors[:, -1]]),
            "Gaussian terms in phase space",
            "Relative parity error vs exact",
            (6, 12, 18, 24),
            (1e-5, 1e-4, 1e-3, 1e-2, 1e-1),
            kind="points",
            log_y=True,
        ),
        (("Gaussian", 29, 42), ("Inversion", 97, 72)),
        "2507.14076",
        motivation="Photon parity measures the imbalance between even and odd photon counts.",
        explanation="GaussianX reads the parity from the value of the Wigner function at the origin.",
        note="We compare with a Fock-space calculation at 50 photon lifetimes. With 6 Gaussian terms the relative parity error is 7.3 × 10⁻³. With 24 it falls to 4.2 × 10⁻⁷.",
    )
    source = "ngsmps/bond_convergence_2x6.csv"
    yield Illustration(
        "hybrid",
        "Matrix product states",
        "Energy versus bond dimension",
        "The energy gain shrinks at larger bond dimensions.",
        "2 × 6 ladder · phonons",
        source,
        Plot(
            columns(source, "max_bond E_per_site", lam=0.8, ansatz="ngsmps"),
            "Maximum bond dimension",
            "Energy per site / hopping",
            (16, 32, 48, 64, 80, 96),
            (-1.66, -1.64, -1.62, -1.6),
            kind="points",
        ),
        (("Phonons", 47, 19), ("Electron bond", 74, 65)),
        motivation="A larger bond lets the electron state capture more correlations across a cut.",
        explanation="GaussianX uses a matrix product state for the electrons and a Gaussian state for the lattice vibrations.",
        note="The bond dimension limits the number of states that can be shared across a cut in the electron chain. This comparison uses electron–phonon coupling λ = 0.8 on a 2 × 6 ladder.",
    )
    source = "geometry/fig4_trajectories.csv"
    yield Illustration(
        "tdvp",
        "Variational dynamics",
        "Phase error in projected dynamics",
        "The projected motion runs ahead of the exact trajectory.",
        "Two modes · Lagrangian flow",
        source,
        Plot(
            columns(source, "t q_exact q_lagrangian", panel="a"),
            "Time (model units)",
            "Position (model units)",
            (0, 1.5, 3, 4.5),
            (-1, -0.5, 0, 0.5, 1),
            ("Exact", "Projected"),
        ),
        (("Exact step", 78, 22), ("Projected step", 97, 43)),
        "2004.01015",
        motivation="Even an energy-conserving approximation can give the wrong oscillation frequency.",
        explanation="When the projected position crosses zero a second time, the exact position is still near its minimum.",
        note="Projecting a time step onto the tangent plane keeps the state in the chosen family. The plot tracks position on the same two-mode trajectory as the energy comparison.",
    )
