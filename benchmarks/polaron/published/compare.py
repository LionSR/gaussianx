"""Point-by-point comparison with the digitized Figs. 1–4 of 1707.05902v1."""

from pathlib import Path

import numpy as np
import pandas as pd
import tyro

from benchmarks.polaron.published.grid import LATTICE
from vargaussx import plotting

HERE = Path(__file__).parent
KEY = ["model", "g", "k"]
# Profile panels: model, g and the momentum of the caption.
CLOUDS = {
    (2, "a"): ("Holstein", 1.0, 0.0),
    (2, "b"): ("Holstein", 1.0, np.pi / 2),
    (4, "a"): ("SSH", 0.5, 0.0),
    (4, "b"): ("SSH", 1.0, 0.88),
}


def lowest(table):
    """Lower of the two continuation directions in every sector."""
    return table.loc[table.groupby(KEY).E.idxmin()].sort_values(KEY)


def load(n):
    bands = lowest(pd.read_csv(HERE / f"bands_N{n}.csv"))
    coupling = lowest(pd.read_csv(HERE / f"coupling_N{n}.csv"))
    return bands, coupling, pd.read_csv(HERE / f"profiles_N{n}.csv")


def near(column, value):
    return abs(column - value) < 1e-9


def predict(points, bands, coupling, profiles):
    """Calculated value at every digitized abscissa."""
    out = np.full(len(points), np.nan)
    for i, p in enumerate(points.itertuples()):
        quantity = "E" if p.panel in "ac" else "Z"
        if p.figure in (1, 3) and p.panel in "ab":
            model = "Holstein" if p.figure == 1 else "SSH"
            band = bands[(bands.model == model) & near(bands.g, float(p.series[2:]))]
            band = band[np.isin(band.k.round(9), LATTICE.round(9))]
            # The drawn line is a polyline through the ring momenta.
            out[i] = np.interp(p.x, band.k, band[quantity])
        elif p.figure == 1:
            # Markers sit at g = j/16; the stored abscissa g²/ω₀ has six digits.
            row = coupling[abs(coupling.g - np.sqrt(p.x / 2)) < 1e-5]
            out[i] = row[quantity].iloc[0]
        else:
            model, g, k = CLOUDS[p.figure, p.panel]
            row = profiles[
                (profiles.model == model)
                & near(profiles.g, g)
                & near(profiles.k, k)
                & (profiles.i == round(p.x))
            ]
            out[i] = row[p.series].iloc[0]
    return out


def slope_allowance(points):
    """Reading allowance including one pixel of abscissa on a sloping stroke."""
    total = []
    for _, group in points.groupby(["figure", "panel", "series"], sort=False):
        if group.figure.iloc[0] in (2, 4) or len(group) < 3:
            total.append(group.d_value)
            continue
        slope = np.gradient(group.value, group.x)
        total.append(np.hypot(group.d_value, slope * group.d_x))
    return pd.concat(total)


@plotting.style()
def figure(table, path):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(11, 9.5))
    axes = fig.subplots(3, 4)
    order = [
        (1, "a"),
        (1, "b"),
        (3, "a"),
        (3, "b"),
        (1, "c"),
        (1, "d"),
        (2, "a"),
        (2, "b"),
        (4, "a"),
        (4, "b"),
    ]
    labels = {"a": "$E_k$", "b": "$Z_k$", "c": "$E_0$", "d": "$Z_0$"}
    for ax, (number, panel) in zip(axes.flat, order):
        data = table[(table.figure == number) & (table.panel == panel)]
        for (series, group), colour in zip(
            data.groupby("series", sort=True),
            [plotting.BLUE, plotting.RUST, plotting.INK, plotting.GRAY],
        ):
            ax.errorbar(
                group.x,
                group.published,
                yerr=group.allowance,
                fmt="o",
                ms=2.5,
                color=colour,
                capsize=1.5,
                label=series,
            )
            ax.plot(group.x, group.computed, "-", color=colour, lw=0.9)
        profile = number in (2, 4)
        ax.set_title(
            f"Fig. {number}({panel})"
            + (
                "   $\\langle x_i\\rangle,\\langle p_i\\rangle$"
                if profile
                else f"   {labels[panel]}"
            )
        )
        ax.set_xlabel(
            "site $i$"
            if profile
            else ("$k$" if panel in "ab" else "$g^2/\\omega_0t_0$")
        )
        ax.legend(fontsize=7)
    for ax in axes.flat[len(order) :]:
        ax.axis("off")
    axes.flat[-2].text(
        0,
        0.5,
        "Markers: digitized arXiv rasters with reading allowances.\n"
        "Lines: VarGaussX, $N=50$, lowest stationary Gaussian\n"
        "LLP sector found from all starts. No fit.",
        va="center",
        linespacing=1.5,
    )
    plotting.savepdf(fig, path)


def main(write: bool = False):
    """Compare at N=50 and report the size dependence.

    Args:
        write: Regenerate `comparison.csv`, `summary.csv`, `sizes.csv` and `comparison.pdf`.
    """
    points = pd.read_csv(HERE / "digitized.csv")
    bands, coupling, profiles = load(50)
    table = points[["figure", "panel", "series", "x"]].copy()
    table["published"] = points.value
    table["allowance"] = slope_allowance(points)
    table["computed"] = predict(points, bands, coupling, profiles)
    table["difference"] = table.computed - table.published
    table["pull"] = table.difference / table.allowance
    summary = table.groupby(["figure", "panel", "series"]).agg(
        points=("x", "size"),
        allowance=("allowance", "median"),
        max_difference=("difference", lambda d: abs(d).max()),
        rms_difference=("difference", lambda d: np.sqrt((d**2).mean())),
        max_pull=("pull", lambda d: abs(d).max()),
        within=("pull", lambda d: (abs(d) <= 1).sum()),
    )
    print(summary.round(4).to_string())

    sizes = []
    reference = bands.set_index(KEY)
    scan = coupling.set_index(KEY)
    for n in (25, 100):
        other, other_scan, _ = load(n)
        for name, a, b in [("bands", reference, other), ("coupling", scan, other_scan)]:
            b = b.set_index(KEY).reindex(a.index)
            for model, index in a.groupby(
                ["model", "g"] if name == "bands" else "model"
            ).groups.items():
                dE, dZ = (abs(a.loc[index, q] - b.loc[index, q]) for q in "EZ")
                sizes.append(
                    {
                        "table": name,
                        "series": model
                        if isinstance(model, str)
                        else f"{model[0]} g={model[1]:g}",
                        "N": n,
                        "sectors": len(index),
                        "max_dE": dE.max(),
                        "k_or_g_at_max": dE.idxmax()[2 if name == "bands" else 1],
                        "max_dZ": dZ.max(),
                    }
                )
    sizes = pd.DataFrame(sizes)
    print(sizes.to_string(index=False))
    if write:
        for name, data in [
            ("comparison", table),
            ("summary", summary.reset_index()),
            ("sizes", sizes),
        ]:
            data.to_csv(
                HERE / f"{name}.csv",
                index=False,
                lineterminator="\n",
                float_format="%.6g",
            )
        figure(table, HERE / "comparison.pdf")


if __name__ == "__main__":
    tyro.cli(main)
