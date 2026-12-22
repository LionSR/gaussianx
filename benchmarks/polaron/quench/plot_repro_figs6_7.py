"""Plot standalone gaussianx versions of Shi, Demler & Cirac (1707.05902) Figs. 6 & 7.

Evolves the four N=50 LLP vacuum-injection trajectories (Holstein k=0, pi/2;
SSH k=0, 0.88 at g=1, omega_0=0.5, t_0=1) to t=100 via ``maps.evolve``, each once
in its own run directory, and renders the 2x3 figures ``fig6_holstein_quench.pdf``
and ``fig7_ssh_quench.pdf`` in ``gaussianx.plotting.style()``.
"""

from pathlib import Path

import jax
import matplotlib.pyplot as plt
import numpy as np
import tyro

from benchmarks.polaron.quench.maps import CASES, evolve
from gaussianx import plotting
from gaussianx.experiment import Config, Run, sweep

ROOT = Path(__file__).resolve().parent


class Quench(Config):
    case: str
    n: int = 50
    duration: float = 100.0
    spacing: float = 0.05
    step: float = 0.005


@jax.enable_x64()
def compute(cfg: Quench, run: Run) -> dict[str, float]:
    y = evolve(CASES[cfg.case], cfg.n, cfg.duration, cfg.spacing, cfg.step)
    site = ("time", "site")
    run.save_arrays(
        {"t": cfg.spacing * np.arange(len(y.energy)), "x": y.x, "p": y.p, "var_x": y.var_x},
        dims={"t": ("time",), "x": site, "p": site, "var_x": site},
    )
    return {"energy_drift": float(np.abs(y.energy - y.energy[0]).max())}


def _plot_quench_figure(
    rows: list[tuple[str, str, dict[str, np.ndarray]]],
    panel_labels: tuple[tuple[str, str, str], tuple[str, str, str]],
    out_path: Path,
) -> None:
    """Render a 2x3 space-time map figure for (<x_i>, <p_i>, <delta x_i^2>)."""
    quantities = [
        ("x", r"\langle x_i \rangle"),
        ("p", r"\langle p_i \rangle"),
        ("var_x", r"\langle \delta x_i^2 \rangle"),
    ]
    with plotting.style():
        fig, axes = plt.subplots(2, 3, figsize=(9.2, 5.2))
        for r_idx, ((_, k_label, data), labels_row) in enumerate(
            zip(rows, panel_labels, strict=True)
        ):
            t = data["t"]
            n = data["x"].shape[1]
            half = n // 2
            extent = (float(t[0]), float(t[-1]), -half - 0.5, n - half - 0.5)
            for c_idx, ((key, sym), panel_tag) in enumerate(
                zip(quantities, labels_row, strict=True)
            ):
                ax = axes[r_idx, c_idx]
                arr = np.roll(data[key].T, half, axis=0)
                vmin = float(arr.min())
                vmax = float(arr.max())
                im = ax.imshow(
                    arr,
                    origin="lower",
                    extent=extent,
                    aspect="auto",
                    cmap="viridis",
                    vmin=vmin,
                    vmax=vmax,
                    interpolation="nearest",
                )
                ax.set_title(rf"({panel_tag}) ${sym}$, ${k_label}$", fontsize=9.5)
                ax.set_xticks([0, 50, 100])
                ax.set_yticks([-20, 0, 20])
                if r_idx == 1:
                    ax.set_xlabel(r"$t$")
                if c_idx == 0:
                    ax.set_ylabel("lattice site")
                cb = fig.colorbar(im, ax=ax, pad=0.025, shrink=0.92)
                cb.ax.tick_params(labelsize=7.5)
                cb.locator = plt.MaxNLocator(nbins=5)
                cb.update_ticks()

        plotting.savefig(fig, out_path)
        plt.close(fig)


def main(
    n: int = 50,
    duration: float = 100.0,
    spacing: float = 0.05,
    step: float = 0.005,
    jobs: int = 4,
) -> None:
    """Compute or load the four quench maps and save Figs. 6 and 7.

    Args:
        n: Lattice sites (paper uses 50).
        duration: Final time in units of 1/t_0 (paper shows 100).
        spacing: Sampling interval in time.
        step: RK4 time step.
        jobs: Parallel worker processes across the four cases.
    """
    grid = [Quench(case=case, n=n, duration=duration, spacing=spacing, step=step) for case in CASES]
    runs = sweep(grid, compute, root=ROOT / "runs", workers=jobs)
    results = {point.case: run.load_arrays() for point, run in zip(grid, runs, strict=True)}

    _plot_quench_figure(
        rows=[
            ("fig6_k0", r"k = 0", results["fig6_k0"]),
            ("fig6_khalfpi", r"k = \pi/2", results["fig6_khalfpi"]),
        ],
        panel_labels=(("a", "b", "c"), ("d", "e", "f")),
        out_path=ROOT / "fig6_holstein_quench.pdf",
    )
    _plot_quench_figure(
        rows=[
            ("fig7_k0", r"k = 0", results["fig7_k0"]),
            ("fig7_k088", r"k = 0.88", results["fig7_k088"]),
        ],
        panel_labels=(("a", "b", "c"), ("d", "e", "f")),
        out_path=ROOT / "fig7_ssh_quench.pdf",
    )


if __name__ == "__main__":
    tyro.cli(main)
