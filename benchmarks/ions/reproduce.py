r"""Figures of Knörzer et al., `arXiv:2108.13730v2`: spin–Holstein chains of trapped ions.

`gaussianx.models.ions` explains the Hamiltonian and the variational states, and README.md the units.
Run from the repository root::

    python benchmarks/ions/reproduce.py --workers 8        # all runs
    python benchmarks/ions/reproduce.py --stage collect    # the data files and the figures

A name after `--figures` is that of a data file in `data/`. `--stage plot` only draws the figures.
"""

from pathlib import Path

from compare import Exact, exact_comparison
import compute_2108_figures as single
import compute_figS6_and_fig2 as scans
from plot_2108_figures import FIGURES

from gaussianx import plotting
from gaussianx.experiment import SweepOptions, make_files, read_data, run_cli

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
ASSETS = HERE.parents[1] / "docs" / "assets" / "benchmarks" / "knoerzer_2021_ions"

S3_COUPLINGS = tuple(round(1.9 + 0.1 * k, 1) for k in range(17))
WALL_COUPLINGS = [round(3.5 + 0.5 * k, 1) for k in range(14)]
LARGE_FORCES = (2.0, 2.6, 3.3, 4.2, 5.5, 7.5, 10.0, 13.0, 16.0)


def exact_points() -> list[tuple]:
    points = [(4, 2, xi, F_z, (16, 24)) for xi in (-2.0, 0.0, 2.0) for F_z in (0.0, 0.4, 0.8, 1.2, 1.6)]
    points += [(6, N_e, xi, 0.8, (10, 14)) for xi in (-2.0, 0.0, 2.0) for N_e in (2, 3)]
    return [
        (single.minima(N, N_e, xi, F_z), [Exact(N=N, N_e=N_e, xi=xi, F_z=F_z, levels=n) for n in levels])
        for N, N_e, xi, F_z, levels in points
    ]


def lines() -> list[scans.Line]:
    """Slater states for all elasticities, and paired states where the chain is soft and at two other points."""
    xi = [round(-3.0 + 0.1 * k, 1) + 0.0 for k in range(61)]
    slater = [scans.Line(N=48, N_e=N_e, xi=x) for N_e in (24, 12) for x in xi]
    soft = [x for x in xi if x >= 1.0]
    return slater + [scans.Line(N=48, N_e=N_e, xi=x, paired=True) for N_e in (24, 12) for x in (-2.1, 0.0, *soft)]


def files() -> dict[str, tuple]:
    """The runs of every data file, and the function that makes the file of them."""
    s3 = [(xi, paired) for paired in (False, True) for xi in (-3.0, 3.0)]
    energies = [scans.Line(N=48, N_e=12, xi=xi, couplings=S3_COUPLINGS, paired=paired) for xi, paired in s3]
    panels = [single.minima(48, 12, xi, F_z, paired=p) for _, xi, F_z, *_ in single.PANELS for p in (False, True)]
    structure = [single.minima(48, *point) for point in ((24, -2.4, 2.1), (12, -2.1, 0.6), (12, -2.1, 1.2))]
    walls = {N: [single.minima(N, N // 2, 3.0, F_z) for F_z in WALL_COUPLINGS] for N in (32, 48, 64, 96)}
    sizes = [scans.Line(N=N, N_e=N // 2, xi=3.0, couplings=LARGE_FORCES) for N in (24, 32, 48, 64)]
    sizes += [scans.Line(N=96, N_e=48, xi=3.0, couplings=(2.0, 2.6, 3.3, 4.2))]
    return {
        "modes.nc": (None, single.modes),
        "exchange.csv": (None, single.exchange),
        "energies.csv": (energies, scans.energies),
        "panels.csv": (panels, single.panels),
        "textures.nc": (panels, single.textures),
        "structure.nc": (structure, single.structure),
        "phase_diagram.csv": (lines(), scans.phase_diagram),
        "boundaries.csv": (lines(), scans.boundaries),
        "sizes.csv": (sizes, scans.boundaries),
        "domain_walls.csv": ([*walls[32], *walls[48], *walls[64], *walls[96]], scans.domain_walls),
        "wall_profiles.nc": (walls[48], scans.wall_profiles),
        "exact.csv": (exact_points(), exact_comparison),
    }


@plotting.style()
def plot() -> None:
    for name, (draw, *sources) in FIGURES.items():
        fig = draw(*(read_data(DATA / source) for source in sources))
        plotting.savefig(fig, HERE / f"repro_{name}.pdf", webp=ASSETS / f"repro_{name}.webp", close=True)


def main(options: SweepOptions) -> None:
    make_files(files(), DATA, options, root=HERE / "runs", plot=plot)


if __name__ == "__main__":
    run_cli(SweepOptions, main)
