"""Read the colour maps of 1707.05902v1 Figs. 6–7 and compare them with `maps.py`."""

from pathlib import Path

import numpy as np
import pandas as pd
import tyro

from gaussianx import plotting
from gaussianx.experiment.digitize import calibrate, embedded_images, runs

HERE = Path(__file__).parent
STEP = 0.0025
# panel: (embedded image, quantity, case, colour-bar tick marks as (pixel row, value)).
# An embedded image is named by its figure file and its position in it.
PANELS = {
    "6a": (
        ("RGtH1D", 3),
        "x",
        "fig6_k0",
        [(43.5, 0), (100, -0.5), (156, -1), (212, -1.5)],
    ),
    "6b": (("RGtH1D", 4), "p", "fig6_k0", [(55, 0.5), (139, 0), (223, -0.5)]),
    "6c": (
        ("RGtH1D", 5),
        "var_x",
        "fig6_k0",
        [(72, 2.5), (126, 2), (179, 1.5), (232, 1)],
    ),
    "6d": (
        ("RGtH1D", 2),
        "x",
        "fig6_khalfpi",
        [(69.5, 0), (121, -1), (173, -2), (225, -3)],
    ),
    "6e": (("RGtH1D", 1), "p", "fig6_khalfpi", [(66, 1), (137, 0), (208, -1)]),
    "6f": (
        ("RGtH1D", 0),
        "var_x",
        "fig6_khalfpi",
        [(55, 4), (112, 3), (169, 2), (226.5, 1)],
    ),
    "7a": (("RGtS1D", 0), "x", "fig7_k0", [(29, 1), (87, 0.5), (144, 0), (202, -0.5)]),
    "7b": (("RGtS1D", 1), "p", "fig7_k0", [(35, 0.5), (144, 0), (253, -0.5)]),
    "7c": (("RGtS1D", 2), "var_x", "fig7_k0", [(80, 10), (161, 6), (242, 2)]),
    "7d": (("RGtS1D", 5), "x", "fig7_k088", [(29, 1), (86, 0.5), (144, 0), (201, -0.5)]),
    "7e": (("RGtS1D", 4), "p", "fig7_k088", [(44, 0.5), (146, 0), (249, -0.5)]),
    "7f": (
        ("RGtS1D", 3),
        "var_x",
        "fig7_k088",
        [(28, 13), (105, 9), (182, 5), (259, 1)],
    ),
}
TICK_PX = 1.5  # reading allowance of a tick mark or a bar end, in pixels
BINS = 100  # unit time bins on 0 ≤ t ≤ 100
BANDS = 49  # drawn sites −25…23


def boxes(image):
    """Pixel boxes (col0, col1, row0, row1) of the map and of the colour bar."""
    coloured = np.ptp(image, axis=-1) > 40
    found = []
    for first, last in runs(coloured.sum(0) > 0.5 * image.shape[0]):
        rows = np.flatnonzero(coloured[:, first : last + 1].mean(1) > 0.8)
        found.append((first, last, rows[0], rows[-1]))
    if len(found) != 2:
        raise ValueError("Expected one map and one colour bar.")
    return found


def read(image, ticks):
    """Invert the colour bar: (sites × unit-time bins) values and the bar limits."""
    (c0, c1, r0, r1), (b0, b1, top, bottom) = boxes(image)
    rows, values = np.array(ticks, float).T
    to_value = calibrate(rows, values)
    # Interior of the bar, away from its one-pixel border.
    bar_rows = np.arange(top + 2, bottom - 1)
    table = image[bar_rows, b0 + 3 : b1 - 2].mean(1)
    scale = to_value(bar_rows)
    limits = np.sort(to_value(np.array([top - 0.5, bottom + 0.5])))
    inside = image[r0 : r1 + 1, c0 : c1 + 1]
    # Match each distinct colour once instead of every pixel against every bar row.
    colours, inverse = np.unique(inside.reshape(-1, 3), axis=0, return_inverse=True)
    nearest = ((colours[:, None] - table[None]) ** 2).sum(-1).argmin(-1)
    field = scale[nearest[inverse.reshape(-1)].reshape(inside.shape[:2])]
    # The panels are MATLAB `pcolor` plots of 50 sites −25…24: 49 flat cells,
    # the cell between i and i+1 showing site i (site 24 is not drawn).
    height, width = field.shape
    site_edges = np.linspace(0, height, BANDS + 1)
    time_edges = np.linspace(0, width, BINS + 1).astype(int)
    out = np.empty((BANDS, BINS))
    for i in range(BANDS):
        band = field[int(site_edges[i]) + 2 : int(site_edges[i + 1]) - 1]
        for j in range(BINS):
            out[i, j] = np.median(band[:, time_edges[j] : time_edges[j + 1]])
    return out[::-1], limits, abs(to_value.coef[1]) * TICK_PX


def computed(maps: Path, case, quantity, n=50, step=STEP):
    """Our map as (sites −25…23) × unit-time bins, and its sampled extremes."""
    with np.load(maps / f"{case}_N{n}_h{step:g}.npz") as data:
        t, y = data["t"], data[quantity]
    per_bin = round(1 / (t[1] - t[0]))
    binned = y[:-1].reshape(-1, per_bin, n).mean(1).T
    return np.roll(binned, n // 2, axis=0)[:BANDS], (y.min(), y.max())


def statistics(published, ours):
    """Correlation, least-squares scale through the mean and residual."""
    a, b = published - published.mean(), ours - ours.mean()
    scale = (a * b).sum() / (b * b).sum()
    r = (a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum())
    return r, scale, np.sqrt(np.mean((a - scale * b) ** 2))


@plotting.style()
def figure(rows, path):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(12, 11))
    axes = fig.subplots(6, 4)
    for k, (panel, published, ours, factor) in enumerate(rows):
        pair = axes[k // 2, 2 * (k % 2) : 2 * (k % 2) + 2]
        lo, hi = ours.min() * factor, ours.max() * factor
        for ax, data, title in zip(
            pair,
            (published, ours * factor),
            (f"Fig. {panel} read from the colour bar", f"gaussianx × {factor:g}"),
            strict=True,
        ):
            image = ax.imshow(
                data,
                origin="lower",
                extent=(0, 100, -25, 24),
                aspect="auto",
                vmin=lo,
                vmax=hi,
                cmap="viridis",
                interpolation="nearest",
            )
            ax.set_title(title, fontsize=8)
            ax.set(xticks=[0, 50, 100], yticks=[-20, 0, 20])
        fig.colorbar(image, ax=list(pair), shrink=0.9, pad=0.02)
    for ax in axes[-1]:
        ax.set_xlabel("$t\\,t_0$")
    for ax in axes[:, 0]:
        ax.set_ylabel("site")
    plotting.savepdf(fig, path)


def main(source: Path, maps: Path, write: bool = False):
    """Compare all twelve panels.

    Args:
        source: Directory with the extracted arXiv e-print of 1707.05902v1.
        maps: Directory with the archives written by `maps.py`.
        write: Regenerate `ranges.csv`, `comparison.csv`, `center.csv` and `maps.pdf`.
    """
    ranges, comparison, center, plots = [], [], [], []
    images = {
        name: embedded_images(source / f"{name}.pdf") for name in ("RGtH1D", "RGtS1D")
    }
    for panel, ((name, index), quantity, case, ticks) in PANELS.items():
        image = images[name][index].astype(float)
        published, limits, allowance = read(image, ticks)
        ours, extremes = computed(maps, case, quantity)
        _, coarse = computed(maps, case, quantity, step=2 * STEP)
        r, scale, residual = statistics(published, ours)
        ranges.append(
            {
                "panel": panel,
                "quantity": quantity,
                "case": case,
                "published_min": limits[0],
                "published_max": limits[1],
                "allowance": allowance,
                "computed_min": extremes[0],
                "computed_max": extremes[1],
                "ratio_min": extremes[0] / limits[0],
                "ratio_max": extremes[1] / limits[1],
                "step_change": max(abs(np.subtract(extremes, coarse))),
            }
        )
        other = {"fig7_k0": "fig7_k088", "fig7_k088": "fig7_k0"}.get(case)
        swapped = np.nan
        if other is not None:
            swapped = statistics(published, computed(maps, other, quantity)[0])[0]
        comparison.append(
            {
                "panel": panel,
                "quantity": quantity,
                "case": case,
                "correlation": r,
                "scale": scale,
                "residual": residual,
                "residual_over_range": residual / (limits[1] - limits[0]),
                "correlation_other_k": swapped,
            }
        )
        factor = 1.0 if quantity == "var_x" else 0.5
        plots.append((panel, published, ours, factor))
        for site in (-1, 0, 1):
            for j in range(BINS):
                center.append(
                    (
                        panel,
                        site,
                        j + 0.5,
                        published[site + 25, j],
                        factor * ours[site + 25, j],
                    )
                )
    ranges, comparison = pd.DataFrame(ranges), pd.DataFrame(comparison)
    by_panel = {panel: published for panel, published, _, _ in plots}
    duplicate = statistics(by_panel["7a"], by_panel["7d"])
    print(f"published 7(a) against published 7(d): correlation {duplicate[0]:.4f}")
    print(ranges.round(4).to_string(index=False))
    print(comparison.round(4).to_string(index=False))
    if write:
        for name, table in [
            ("ranges", ranges),
            ("comparison", comparison),
            (
                "center",
                pd.DataFrame(
                    center, columns=["panel", "site", "t", "published", "computed"]
                ),
            ),
        ]:
            table.to_csv(
                HERE / f"{name}.csv",
                index=False,
                lineterminator="\n",
                float_format="%.6g",
            )
        figure(plots, HERE / "maps.pdf")


if __name__ == "__main__":
    tyro.cli(main)
