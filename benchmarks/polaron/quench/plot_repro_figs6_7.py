"""Plot clean standalone 1-to-1 VarGaussX reproductions of Shi, Demler & Cirac (1707.05902) Figs. 6 & 7.

Evolves the four N=50 LLP vacuum-injection trajectories (Holstein k=0, pi/2;
SSH k=0, 0.88 at g=1, omega_0=0.5, t_0=1) to t=100 via ``maps.evolve`` (or loads
precomputed archives when ``--maps`` points to a directory containing them) and
renders standalone 2x3 figures ``fig6_holstein_quench.pdf`` and
``fig7_ssh_quench.pdf`` in ``vargaussx.plotting.style()``.
"""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tyro

from vargaussx import plotting

ROOT = Path(__file__).resolve().parent


def _run_case(
    args: tuple[str, int, float, float, float, str | None],
) -> tuple[str, dict[str, np.ndarray]]:
    """Compute one quench trajectory in a single-threaded worker process."""
    name, n, duration, spacing, step, cache_dir = args
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

    cache_path = (
        Path(cache_dir) / f"{name}_N{n}_dt{spacing:g}_h{step:g}.npz"
        if cache_dir is not None
        else None
    )
    if cache_path is not None and cache_path.exists():
        with np.load(cache_path) as data:
            return name, {
                "t": data["t"].copy(),
                "x": data["x"].copy(),
                "p": data["p"].copy(),
                "var_x": data["var_x"].copy(),
            }

    import jax

    jax.config.update("jax_enable_x64", True)
    from benchmarks.polaron.quench.maps import CASES, evolve

    y = evolve(CASES[name], n, duration, spacing, step)
    drift = float(np.abs(y.energy - y.energy[0]).max())
    print(
        f"{name} N={n} h={step:g}: drift={drift:.2e}, "
        f"x in [{y.x.min():.4f}, {y.x.max():.4f}], "
        f"p in [{y.p.min():.4f}, {y.p.max():.4f}], "
        f"var_x in [{y.var_x.min():.4f}, {y.var_x.max():.4f}]",
        flush=True,
    )
    t = spacing * np.arange(len(y.energy))
    payload = {
        "t": t,
        "x": np.asarray(y.x),
        "p": np.asarray(y.p),
        "var_x": np.asarray(y.var_x),
    }
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_path, **payload)
    return name, payload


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

        plotting.savepdf(fig, out_path)
        plt.close(fig)


def main(
    maps: Path | None = None,
    n: int = 50,
    duration: float = 100.0,
    spacing: float = 0.05,
    step: float = 0.005,
    jobs: int = 4,
) -> None:
    """Compute or load the four quench maps and save Figs. 6 and 7.

    Args:
        maps: Optional directory to read/write cached ``.npz`` trajectories.
        n: Lattice sites (paper uses 50).
        duration: Final time in units of 1/t_0 (paper shows 100).
        spacing: Sampling interval in time.
        step: RK4 time step.
        jobs: Parallel worker processes across the four cases.
    """
    case_names = ["fig6_k0", "fig6_khalfpi", "fig7_k0", "fig7_k088"]
    cache_str = str(maps) if maps is not None else None
    tasks = [(name, n, duration, spacing, step, cache_str) for name in case_names]

    if jobs > 1:
        with ProcessPoolExecutor(
            max_workers=min(jobs, len(tasks)),
            mp_context=get_context("spawn"),
        ) as pool:
            results = dict(pool.map(_run_case, tasks))
    else:
        results = dict(map(_run_case, tasks))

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
