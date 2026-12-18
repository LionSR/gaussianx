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

ROOT = Path(__file__).resolve().parents[2]
BENCH = ROOT / "benchmarks"


def columns(source: str, names: str, **where: str | float) -> np.ndarray:
    """Read just the selected columns of a local benchmark. Return one row per variable."""
    path = BENCH / source
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as data:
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
    result: Result | None = field(kw_only=True, default=None)
    paper: str = ""
    partial: bool = False
    note: str = ""

    @property
    def chart_description(self) -> str:
        scope = "Partial comparison. " if self.partial else ""
        keys = (
            f" Solid blue, {self.plot.labels[0]}. Dashed orange, {self.plot.labels[1]}."
            if self.plot.labels
            else ""
        )
        return f"{self.plot.ylabel} vs {self.plot.xlabel}.{keys} {scope}{self.setup}."

    @property
    def description(self) -> str:
        return f"{self.answer} {self.chart_description}"

    @property
    def alt(self) -> str:
        return f"{self.topic}. {self.question} {self.description}"


def systems() -> Iterator[Illustration]:
    source = "polaron/published/profiles_N50.csv"
    x, y = columns(source, "i x", model="Holstein", k=0, g=1)
    window = abs(x) <= 6
    yield Illustration(
        "phonon",
        "Electron–phonon coupling",
        "How far does the lattice distortion reach?",
        "Three sites away, the shift falls below 6% of its peak.",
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
        ),
        motivation="An electron pulls on nearby atoms. The distortion travels with it as a phonon cloud.",
        note="On the 50-site ring, the ground-state shift at zero momentum and unit coupling is largest at the electron. Negative values indicate the displacement direction.",
    )
    source = "bose_polaron/fig5_beyond_bogoliubov_profiles.csv"
    x, y = columns(source, "r_Lg rho_n0_GS", profile="heavy_Minf")
    window = x <= 10
    yield Illustration(
        "bose-polaron",
        "Bose polarons",
        "What gathers around an impurity?",
        "Bosons crowd around the impurity and form a dense cloud.",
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
        motivation="The impurity attracts a cloud of bosons. Far away, the gas returns to its bulk density.",
        note="We hold the impurity fixed. A density of one means the gas is as dense as it is far from the impurity. The comparison in Fig. 2b uses a finer grid.",
    )
    source = "fermi_polaron/fig3_2d_polaron_molecule.csv"
    cut = columns(source, "x y1 y2", section="radial_energy")
    yield Illustration(
        "fermi-polaron",
        "Fermi polarons",
        "When does a molecule win?",
        "Past the crossing, binding one fermion costs less energy.",
        "2D gas · coarser grid",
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
        partial=True,
        result=Result("Fig. 2a", "2209-fig2"),
        motivation="Where the curves cross, binding a fermion into a molecule becomes energetically favorable.",
        note="The impurity and bath particles have equal masses. Energies include the binding-energy offset. The radial grid uses 20 steps per Fermi momentum, versus 40 in the finer check.",
    )
    source = "fermi_polaron/fig13_high_t_decoherence.csv"
    yield Illustration(
        "ramsey",
        "Heavy impurities",
        "How fast does an impurity lose coherence?",
        "At the highest temperature the cold-gas formula gives nearly twice the rate.",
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
        ),
        motivation="The cold-gas approximation overestimates how fast a warm Fermi gas erases spin coherence.",
        note="The gas scatters differently from the two spin states of a heavy impurity. The fading Ramsey signal measures the loss of coherence. We fit the decay rate and compare it with a low-temperature estimate from bosonization. We use 1/(kF a) = −1.5, kF r* = 0.8 and ℏ = 1.",
    )
    source = "ngsed/data_1910/fig5_6_8_17_cuts_w5.csv"
    yield Illustration(
        "charge-order",
        "Hubbard–Holstein model",
        "Do charges or spins alternate?",
        "Stronger repulsion suppresses charge order and favors alternating spins.",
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
        partial=True,
        result=Result(
            "Fig. 5a",
            "arxiv191001792-fig-5-structure-factors-phase-maps-and-excitation-gap-omega-5t",
        ),
        motivation="On-site repulsion breaks up electron pairs, favoring alternating spins over alternating charges.",
        note="We measure alternating charge and spin correlations on eight sites at phonon coupling 2. The paper uses sixteen sites.",
    )

    source = "temperature/cuts.csv"
    yield Illustration(
        "thermal-pairing",
        "Superconductivity",
        "What happens to pairs as the lattice heats up?",
        "The uniform pairing gap closes near 0.65 times the hopping energy.",
        "Uniform Holstein phase",
        source,
        Plot(
            columns(source, "T Delta_0", g=4.3),
            "Temperature / hopping energy",
            "Pairing gap / hopping energy",
            (0, 0.3, 0.6, 0.9, 1.2),
            (0, 0.5, 1, 1.5),
            kind="area",
        ),
        (("Spin pair", 47, 17), ("Lattice", 112, 63)),
        "1912.11907",
        result=Result(
            "Fig. 3a", "figure-3ab-temperature-cuts-of-gaps-and-filling-response"
        ),
        motivation="Heating closes the pairing gap, signaling the loss of uniform pairing.",
        note="The 50 × 50 lattice has a filling of 0.60 per spin. The electron–phonon coupling is 4.3 times the hopping energy.",
    )
    source = "ions/s6_domain_wall.csv"
    yield Illustration(
        "trapped-ions",
        "Trapped ions",
        "How sharp is a spin boundary?",
        "Stronger forces narrow the boundary from 18 sites to less than one.",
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
        partial=True,
        result=Result("Fig. S6b", "figure-s6-phase-separated-domain-wall-width-w_z"),
        motivation="A stronger spin-dependent force sharpens the boundary between opposite spin domains.",
        note="The spins separate into two domains. The width is the square root of the second moment in Eq. S46, measured on the 48-ion branch.",
    )
    source = "rabi_hubbard/exact_dynamics_n2.csv"
    t, weak = columns(source, "t_us sz_edge", g_khz=2)
    strong_t, strong = columns(source, "t_us sz_edge", g_khz=7)
    if not np.array_equal(t, strong_t):
        raise ValueError(f"{source}: spin traces use different times")
    yield Illustration(
        "rabi",
        "Rabi–Hubbard model",
        "Can vibrations flip a spin?",
        "At 7 kHz the spin flips. At 2 kHz it barely moves.",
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
            "Fig. 3a", "arxiv211003227-fig-3-real-time-spinphonon-dynamics-n-2-4-16"
        ),
        motivation="Stronger coupling to the ions’ motion lets the edge spin flip.",
        note="The two frequencies label the coupling between a spin and the ions’ motion. The initial polarization is +1. A negative value means the spin favors the opposite direction.",
    )
    source = "dicke_ising/data/fig2_dicke.npz"
    with np.load(BENCH / source, allow_pickle=False) as data:
        sizes = data["sizes"].tolist()
        photons = np.vstack(
            [data["g_grid"], data["n_ref"][[sizes.index(100), sizes.index(10)]]]
        )
    yield Illustration(
        "dicke",
        "Dicke model",
        "Can an undriven cavity hold light?",
        "At g = 0.8, the ground state of 100 spins holds about 54 photons.",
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
        result=Result("Fig. 2b", "fig-2-pure-dicke-model-j-0-n-10text100"),
        motivation="Strong collective coupling puts photons in the ground state even without a drive.",
        note="All spins couple to one light mode. With more spins the rise near g = 0.5 sharpens. The curves count photons inside the cavity in the lowest-energy state, with no direct interaction between spins.",
    )
    source = "ngsmps/data_2607/table2_teff.csv"
    yield Illustration(
        "cylinder",
        "Electrons on a cylinder",
        "Do vibrations slow electrons down?",
        "In both sizes, stronger coupling reduces hopping along the cylinder.",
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
        partial=True,
        result=Result(
            "Table II",
            "arxiv260708176-table-ii-bulk-polaronic-hopping-renormalization-along-u-2lambda",
        ),
        motivation="An electron hops less readily when it has to rearrange the lattice along the way.",
        note="We compare the short cylinder with the published long cylinder. Repulsion increases alongside the phonon coupling so the static attraction and repulsion cancel.",
    )
    source = "bose_hubbard/fig8_beliaev_survival.csv"
    yield Illustration(
        "bose-hubbard",
        "Bose–Hubbard chain",
        "Which excitation survives?",
        "At the higher momentum a single excitation can decay into two.",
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
        ),
        motivation="At the higher momentum a single excitation can split into two while conserving energy and momentum.",
        note="On a ring of 501 sites the momenta are 2π times 50/501 and 88/501. At a repulsion of 0.01 times the hopping, only the second enters the two-particle continuum.",
    )
    source = "dipolar_bec/dy162_critical_number.csv"
    yield Illustration(
        "droplet",
        "Dipolar droplets",
        "When does the gas become a liquid?",
        "As repulsion increases, the threshold rises from 1,869 to 11,218 atoms.",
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
        ),
        motivation="Stronger repulsion means more atoms are needed for a droplet to hold itself together.",
        note="Aligned magnetic dipoles attract along their axis. A larger scattering length increases contact repulsion. The curve marks the transition between a self-bound gas and a denser liquid for a dipolar length of 129 Bohr radii. At 80 Bohr radii the calculation gives 1,869 atoms and the paper reports 1,621.",
    )
    source = "kraus_hubbard/1005_5284_half_filling_gs.csv"
    yield Illustration(
        "hubbard",
        "Fermi–Hubbard model",
        "Will two electrons share a site?",
        "With strong repulsion, over 90% of sites hold just one electron.",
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
        motivation="At half filling, repulsion favors one electron per site. Attraction favors pairs.",
        note="At half filling the squared difference between the two spin occupations counts singly occupied sites. Negative interaction favors pairs and positive interaction favors single occupancy.",
    )
    source = "hubbard_fgs/2308_06700_fig1_two_body.csv"
    # The table lists negative U in increasing order. Plot the strength |U|.
    interaction, chain, square = columns(source, "U Eb_1D_L60 Eb_2D_L10")
    yield Illustration(
        "binding",
        "Hubbard pairs",
        "Where do two fermions bind more tightly?",
        "Pairs on the chain take more energy to break at the same attraction.",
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
        result=Result("Fig. 1", "fig-1-two-body-binding-energy-in-1d-and-2d"),
        motivation="At equal attraction, pairs bind more tightly on the chain than on the square lattice.",
        note="Place two fermions with opposite spins on a periodic chain or a square lattice. The binding energy measures the energy needed to separate them. These Gaussian calculations use a 60-site ring and a 10 × 10 square.",
    )
    source = "kraus_dispersion/fig2_uneg_slices.csv"
    k, energy = columns(source, "kx w1", u=-4, mu=1)
    yield Illustration(
        "dispersion",
        "Hubbard excitations",
        "Which waves cost the least energy?",
        "The lowest energy occurs near π, where adjacent sites move out of phase.",
        "31 × 31 lattice · attraction",
        source,
        Plot(
            np.array([k / pi, energy]),
            "Momentum along the row (units of π)",
            "Mode energy / hopping energy",
            (0, 0.5, 1, 1.5, 2),
            (1, 2, 3, 4),
            kind="points",
        ),
        (("Higher modes", 36, 16), ("Lowest mode", 99, 52)),
        "1205.5113",
        result=Result(
            "Fig. 2",
            "figure-2-attractive-2d-hubbard-dispersion-on-31-times-31-12055113-fig-2-tables-iii",
        ),
        motivation="The lowest energy lies near π, where neighboring sites oscillate out of phase.",
        note="These points trace the lowest excitation along a row of the momentum grid. With the hopping set to one, the interaction is −4 and the chemical potential is 1.",
    )

    source = "boson_kondo/fig3_scaling.csv"
    density, frequency = columns(source, "x y", kind="freq_iso")
    yield Illustration(
        "rydberg",
        "Rydberg impurities",
        "How fast does the central spin turn?",
        "Ten times the gas density gives nearly three times the frequency.",
        "Isotropic coupling",
        source,
        Plot(
            np.array([density / 1e12, frequency]),
            "Gas density (10¹² atoms per cm³)",
            "Precession frequency (kHz)",
            (0, 2, 4, 6),
            (0, 200, 400, 600, 800),
            kind="points",
        ),
        (("Gas atom", 16, 23), ("Orbit", 102, 62)),
        "1905.08523",
        result=Result("Isotropic curve in Fig. 5a", "1905-fig5"),
        motivation="In a denser gas, more atoms interact with the central spin and it precesses faster.",
        note="This is the isotropic reference curve added by GaussianX at zero field with 80 modes. The published panel uses anisotropic coupling.",
    )
    source = "parity_impurity/data_1802/fig5_bethe.csv"
    yield Illustration(
        "kondo",
        "Kondo screening",
        "Can a magnetic field free a screened spin?",
        "The field aligns the impurity, but it stays below the full moment of ½.",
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
        ),
        motivation="The field tends to align the impurity spin. Electrons around it screen its magnetic moment.",
        note="The impurity spin is surrounded by bath spins that tend to cancel its magnetic moment. This zero-temperature calculation uses exchange 0.35 and chain parameter L = 200.",
    )
    source = "cavity_kondo/data/fig2bd_kondo_length.csv"
    eta, ratio = columns(source, "eta xi_over_xi0", j=0.75)
    yield Illustration(
        "cavity-kondo",
        "Cavity Kondo effect",
        "Can light shrink a screening cloud?",
        "The screening cloud around a spin shrinks by 2.7% at the strongest coupling.",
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
        ),
        motivation="Coupling to the cavity slightly shortens the distance over which electrons screen the impurity spin.",
        note="At exchange 0.75 the cloud length is measured relative to its value with the light switched off. The curve shows a calculation with 122 electrons.",
    )
    source = "lcgs_impurity/data_2105/fig4_L60_W20_R10.npz"
    yield Illustration(
        "screening",
        "Kondo cloud",
        "How far does a spin reach?",
        "The fitted screening length grows beyond the uniform chain.",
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
        partial=True,
        result=Result(
            "Fig. 4",
            "figure-4-siam-screening-cloud-collapse-and-exponential-kondo-length-scaling",
        ),
        motivation="The fitted cloud outgrows the uniform chain. Its full length is an extrapolation.",
        note="The fit uses 60 uniformly spaced sites and 20 extra sites with decreasing hopping. The paper uses 1,000 plus 20. The long length is an estimate from the fit.",
    )
    source = "parity_impurity/data_1904/fig6.npz"
    yield Illustration(
        "junction",
        "Molecular junctions",
        "Can a vibration move a spectral peak?",
        "Raising the coupling from 0.3 to 0.8 pushes the peak to higher energy.",
        "101 vs 100 bath sites",
        source,
        Plot(
            columns(source, "omega a_Aw c_Aw"),
            "Energy / hopping energy",
            "Spectral density (scaled)",
            (-4, -2, 0, 2, 4),
            (-1, 0, 4, 8),
            ("0.3", "0.8"),
        ),
        (("Lead", 16, 36), ("Vibration", 76, 63)),
        "1904.00932",
        partial=True,
        result=Result(
            "Fig. 6a and 6c",
            "figure-6-andersonholstein-phonon-dressed-spectral-function",
        ),
        motivation="Stronger coupling to molecular vibrations shifts the spectral peak to higher energy.",
        note="Compare panels a and c at the same vibrational frequency. The two numbers label electron–vibration coupling in hopping units. The bath contains one extra site.",
    )
    source = "parity_impurity/data_2501/fig6_b_Vscan.csv"
    yield Illustration(
        "josephson",
        "Josephson junctions",
        "What sets the rhythm of the current?",
        "Double the bias and the current oscillates twice as fast.",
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
        partial=True,
        result=Result(
            "Fig. 6b", "fig-6-regime-i-ac-josephson-effect-and-quasiparticle-threshold"
        ),
        motivation="A voltage changes the superconducting phase difference. Doubling the voltage doubles the current’s oscillation frequency.",
        note="The two superconducting leads each contain 32 sites. We extract the angular frequency from their oscillating current. The reference calculation uses 100 sites per lead.",
    )
    source = "lgt/fig1_u1_potential.csv"
    yield Illustration(
        "gauge",
        "Lattice gauge fields",
        "What breaks a string between charges?",
        "A new charge pair screens the ends, so the energy stops growing.",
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
        ),
        motivation="A new charge pair screens the original charges, so the energy levels off as they separate.",
        note="In this one-dimensional gauge theory, the flux between opposite charges costs energy. Once a pair forms, two short strings take the place of the long one.",
    )
    source = "qsk/fig2_chi_sg.csv"
    yield Illustration(
        "spins",
        "Spin glasses",
        "Can a field disrupt frozen spins?",
        "As the transverse field grows, the spins lose their correlations.",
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
        motivation="Squaring the correlations reveals frozen spin order. A transverse field weakens it.",
        note="Squaring the correlations keeps opposite signs from canceling. We average over 1,000 random coupling patterns, including each spin’s correlation with itself.",
    )
    source = "lcgs_fermion/data_2611/minvar_figs1_2.npz"
    initial, final = columns(source, "V4_init V4_opt")
    # Compare quantiles. The state at a given rank may change after optimization.
    ranks = np.arange(1, initial.size + 1)
    yield Illustration(
        "fermions",
        "Interacting fermions",
        "Can we make a state’s energy more precise?",
        "Optimization cuts the median energy variance from 6.63 to 1.15.",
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
        motivation="An eigenstate has zero energy variance. Optimization brings the trial states closer to that limit.",
        note="Energy variance measures how far a state is from having a definite energy. The curves rank the same 126 trial states independently before and after the optimization.",
    )

    source = "lcgs_fermion/data_1408/fig3_kappa_6x6_8x8.npz"
    (fraction,) = columns(source, "kappa_L6")
    yield Illustration(
        "symmetry",
        "Symmetry restoration",
        "What does each extra spin pattern buy?",
        "The first projected state captures 95.5% of the correlation energy.",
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
        partial=True,
        result=Result(
            "Fig. 3",
            "arxiv14082567-fig-3-correlation-energy-recovery-kappa1n-on-6times-6-and-8times-8",
        ),
        motivation="The first symmetry-projected determinant captures most of the correlation energy. Additional determinants make smaller corrections.",
        note="Projection restores the required symmetry. The plot measures how much of the energy missing in restricted Hartree–Fock is recovered with up to four determinants.",
    )
    source = "lcgs_boson/kerr_trajectories.csv"
    time, one, six = columns(source, "t x_M1_coh x_M6_coh")
    yield Illustration(
        "superposition",
        "Kerr oscillator",
        "Why does the oscillation return?",
        "Six packets capture the collapse and revival of the mean position.",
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
        motivation="One Gaussian misses the revival of the mean position. Six capture it.",
        note="We evolve one oscillator starting in a coherent state of amplitude 1.2. The mean position can vanish even when the wave packet still has structure.",
    )
    source = "lcgs_boson/data_2103/fig10_homodyne_sampling.npz"
    yield Illustration(
        "bosonic-code",
        "Bosonic qubits",
        "Where does a grid state show up?",
        "A position measurement lands near one of several evenly spaced peaks.",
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
        ),
        motivation="The spacing between peaks sets the scale for detecting position shifts in a grid code.",
        note="The grid encodes a qubit in one oscillator. The curve is the position density in units of √π for the finite-width grid state.",
    )
    source = "lcgs_boson/data_2507/fig2_fig3_1mode.npz"
    time, number = columns(source, "ts3 n_NG24")
    window = time <= 20
    yield Illustration(
        "cavity",
        "Driven cavity",
        "How full can a leaky cavity get?",
        "Here the drive balances photon loss at about 0.6 photons on average.",
        "One mode · 24 Gaussians",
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
            "12-Gaussian run in Fig. 3",
            "figure-3-single-mode-observable-dynamics-and-exponential-n_g-convergence",
        ),
        motivation="The photon count settles when the drive replaces photons as fast as they escape.",
        note="Here 24 Gaussians describe the first 20 photon lifetimes. The comparison in Fig. 3a uses 12. The mean can fall below one because measurements give different photon counts.",
    )
    source = "geometry/fig4_trajectories.csv"
    yield Illustration(
        "geometry",
        "Variational geometry",
        "Does approximate motion conserve energy?",
        "Energy stays fixed for one projection and drifts for the other.",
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
        ),
        motivation="Lagrangian motion conserves energy here. Unconstrained McLachlan motion drifts.",
        note="The two projections choose different motions on the same restricted set of states. The two modes have a mixing angle of 0.3 radians. The trial states use a squeezing parameter of 0.3.",
    )
    source = "foundations/fig1_metaplectic_rotation.csv"
    angle, overlap = columns(source, "theta_over_pi re_ov_fermion")
    yield Illustration(
        "phase-space",
        "Gaussian rotations",
        "Why does it take two turns?",
        "One full turn flips the state’s sign. A second restores it.",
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
        motivation="One full turn flips the state’s sign. Interference reveals a change invisible in the covariance matrix.",
        note="This two-mode control calculation tracks the sign of a fermionic state relative to the starting state. Its covariance alone cannot reveal the sign.",
    )
    source = "gaussian_purification/data/results_2009_11884.npz"
    # Table VI, first column. Physical sites 0 and d+1 each get one auxiliary mode.
    (table,) = columns(source, "t6_ising_vals")
    yield Illustration(
        "purification",
        "Gaussian purification",
        "How much entanglement do two sites need?",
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
        ),
        motivation="The least entanglement is needed for two sites nearly half a ring apart.",
        note="One extra mode per physical site lets us represent the mixed state as part of a pure state. We minimize the entanglement across the split in Table VI.",
    )

    source = "gfpeps/wahl_1405_boundary_hopping.csv"
    separation, edge, bulk = columns(source, "y hop_amp bulk_axis")
    # Compare decay rates using each quantity's own nearest-neighbor value.
    window = separation <= 100
    yield Illustration(
        "chiral",
        "Chiral tensor networks",
        "What makes the edge different?",
        "Hopping along the edge fades much more slowly than correlations inside.",
        "Reduced edge and bulk grids",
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
        partial=True,
        result=Result(
            "Figs. 2 and 10",
            "companion-published-panels-arxiv14050447-figs-2-3-8-10-12-13",
        ),
        motivation="Hopping along the edge reaches farther than correlations in the bulk.",
        note="Each curve is normalized at a separation of one site. The bulk grid is 512 × 512 versus 2,000 × 2,000 in the paper. The edge has 4,096 sites versus 20,000.",
    )


def problems() -> Iterator[Illustration]:
    source = "lcgs_fermion/tv_ground_state.csv"
    yield Illustration(
        "ground",
        "Ground states",
        "How close are we to the lowest energy?",
        "Eight determinants cut the error per site by a factor of about 7,100.",
        "Eight sites · half filled",
        source,
        Plot(
            columns(source, "task.M err_per_site", **{"task.L": 8, "task.V": 2.5}),
            "Number of Slater determinants",
            "Energy error per site / hopping",
            (1, 2, 4, 8),
            (1e-6, 1e-5, 1e-4, 1e-3, 1e-2),
            kind="points",
            log_y=True,
        ),
        (("Energy", 13, 14), ("Minimum", 57, 75)),
        result=Result(
            "Ground-state errors",
            "1-fermionic-superpositions-exact-variance-and-repulsive-2d-hubbard",
        ),
        motivation="Adding determinants captures correlations that lower the energy toward the exact ground state.",
        note="At half filling, with repulsion 2.5 times the hopping, the reference is an exact diagonalization. Each vertical tick represents a factor of ten in the error.",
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
        "How much entropy fits in a mixture?",
        "A mix of two pure states holds at most one bit, even at high temperature.",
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
        ),
        motivation="A mixture of two pure states can hold at most one bit of entropy, however hot it gets.",
        note="The mixtures contain four fermions on eight sites. We plot the entropy in bits. The linked comparison shows the free energy for the same runs.",
    )
    t = np.linspace(0, 2, 201)
    yield Illustration(
        "quench",
        "Real-time dynamics",
        "What happens when the field turns?",
        "The spin starts up. A sideways field takes it down and back up again.",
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
        motivation="A sudden sideways field makes the spin precess, flipping its vertical polarization every half turn.",
        note="For an initially up spin precessing about a horizontal field, the vertical polarization is cos(2πt) with t in periods.",
    )
    t = np.linspace(0, 5, 101)
    excited = np.exp(-t)
    yield Illustration(
        "open",
        "Open systems",
        "When does an atom emit a photon?",
        "After one lifetime, about 63% of excited atoms have emitted light.",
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
            "Photon loss", "gaussianx.models.wigner_vmg.kerr_fock_lindblad_rhs"
        ),
        motivation="Without a drive, the atom emits only once. The rising curve gives the probability it has emitted.",
        note="With no re-excitation, the excited fraction is exp(−t) for time in lifetimes. A cavity initially holding one photon and losing it at a constant rate follows the same law.",
    )
    source = "bose_hubbard/fig2_dispersion.csv"
    k, mode, edge = columns(source, "theta omega_G continuum_min", dim=1, U=0.1)
    yield Illustration(
        "spectrum",
        "Excitations",
        "Can one mode decay into two?",
        "Here the mode lies below the two-particle threshold, so it cannot split.",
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
            "1D spectrum in Fig. 2", "figure-2-excitation-spectra-in-1d-2d-and-3d"
        ),
        motivation="The mode cannot decay into two excitations because it lies below their minimum energy.",
        note="This 501-site Bose–Hubbard calculation has repulsion 0.1 times the hopping. For each momentum the dashed curve gives the lowest energy available to two excitations.",
    )
    source = "qsk/fig3_entropy.csv"
    yield Illustration(
        "entanglement",
        "Entanglement",
        "Where does a cut reveal the most?",
        "The two sides share the most entanglement at an even split.",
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
        ),
        motivation="In this spin glass, splitting the spins into equal halves reveals the most entanglement.",
        note="At equal exchange and transverse-field scales, we average the second Rényi entropy over random spin-glass couplings. A pure state gives equal entropy on either side.",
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
        "What does squeezing change?",
        "Halving the position spread doubles the momentum spread in a pure packet.",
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
        motivation="Squeezing narrows the position distribution at the cost of a wider spread in momentum.",
        note="Both densities are normalized Gaussians. The position standard deviation changes from 1 to ½, while its conjugate momentum spread changes from 1 to 2.",
    )
    x = np.linspace(-4, 8, 241)
    yield Illustration(
        "dressing",
        "Phonon dressing",
        "Why does one peak split in two?",
        "An electron shifts the oscillator only when it occupies the site.",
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
        motivation="An electron shifts the oscillator when it occupies the site. Its presence leaves a second peak.",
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
        "Can two packets cancel each other?",
        "A superposition has dark fringes in momentum. A mixture fills them in.",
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
        motivation="A superposition creates dark fringes where amplitudes cancel. A mixture adds probabilities instead.",
        note="The two unit-width packets sit at positions ±2.5. For equal, in-phase amplitudes, multiply the mixture’s standard normal density by (1 + cos(2.5p)) / (1 + exp(−2.5²/2)).",
    )
    source = "lcgs_boson/data_2507/fig2_fig3_1mode.npz"
    errors = columns(source, "err_NG6 err_NG12 err_NG24")
    yield Illustration(
        "wigner",
        "Wigner functions",
        "How well can we predict photon parity?",
        "More Gaussians sharpen the difference between even and odd photon counts.",
        "One driven, lossy mode",
        source,
        Plot(
            np.array([[6, 12, 24], errors[:, -1]]),
            "Gaussian terms in phase space",
            "Relative parity error vs exact",
            (6, 12, 18, 24),
            (1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2),
            kind="points",
            log_y=True,
        ),
        (("Gaussian", 29, 42), ("Inversion", 97, 72)),
        "2507.14076",
        motivation="More Gaussian terms resolve the small difference between even and odd photon probabilities.",
        note="Parity is the probability of an even photon count minus the probability of an odd count. The reference is a Fock-space calculation at 50 photon lifetimes.",
    )
    source = "ngsmps/bond_convergence_2x6.csv"
    yield Illustration(
        "hybrid",
        "Matrix product states",
        "How much can a larger bond buy?",
        "A larger bond captures more correlations and lowers the energy.",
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
        motivation="A larger bond captures more electronic correlations and lowers the energy while the phonons stay Gaussian.",
        note="The bond dimension limits the number of states that can be shared across a cut in the electron chain. Gaussian states describe the vibrations on the ladder.",
    )
    source = "geometry/fig4_trajectories.csv"
    yield Illustration(
        "tdvp",
        "Variational dynamics",
        "Is conserving energy enough?",
        "The projected motion keeps its energy but runs ahead of the exact motion.",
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
        motivation="The projected motion conserves energy but runs ahead of the exact trajectory.",
        note="Projecting a time step onto the tangent plane keeps the state in the chosen family. The plot tracks position on the same two-mode trajectory as the energy comparison.",
    )
