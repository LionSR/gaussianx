"""Compare the computed tables with the digitized panels of Figs. 8, 10 and 11."""

from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from benchmarks.impurity.digitize import FIELDS
from gaussianx import plotting

HERE = Path(__file__).parent
KONDO = {
    "d": "kondo_Jperp0.1_Jpar0.2",
    "e": "kondo_Jperp0.1_Jpar-0.2",
    "f": "kondo_Jperp1_Jpar-0.2",
}
# Panel of Fig. 11 and the couplings that the caption or the text assign to it.
QUENCHES = {"a": (0.1,), "b": (0.5,), "c": (1.0, 1.2)}
# Contour levels of Fig. 8; a band is drawn in the colour of its lower edge.
LEVELS = {
    "fig8a": np.arange(-0.6, -0.05, 0.1),
    "fig8b": np.arange(0.1, 0.95, 0.1),
    "fig8d": np.arange(0.002, 0.0145, 0.002),
}
FIELD_COLUMN = {"fig8a": "E", "fig8b": "mx", "fig8d": "N_perp"}
GAPS = (0.01, 0.1, 1.0)


@cache
def table(name, **options):
    """Read a table once; callers must not mutate the result."""
    return pd.read_csv(HERE / name, **options)


def published(kind, panel):
    rows = table(f"published/{kind}.csv")
    return rows[rows["panel"] == panel]


def pixel(panel):
    """Calibration row: axis units per pixel of the source bitmap."""
    rows = table("published/calibration.csv")
    return rows[rows["panel"] == panel].iloc[0]


def deviation(panel, quantity, candidate, difference, per_pixel, unit):
    """Summary row of published minus computed at the published vertices."""
    return {
        "panel": panel,
        "quantity": quantity,
        "computed": candidate,
        "vertices": difference.size,
        "mean": difference.mean(),
        "rms": np.sqrt((difference**2).mean()),
        "max_abs": np.abs(difference).max(),
        "unit": unit,
        "one_pixel": per_pixel,
    }


def log_distance(curve, x, y):
    """log10(published / computed), with the computed curve interpolated in log."""
    return np.log10(curve["y"].to_numpy()) - np.interp(curve["x"], x, np.log10(y))


def quench_rows(traces):
    """Fig. 11(a)-(c): every candidate coupling, gap and normalization of N_perp."""
    rows = []
    for letter, alphas in QUENCHES.items():
        panel = f"fig11{letter}"
        curves, decade = published("curves", panel), pixel(panel)["y_per_pixel"]
        # After the initial rise a pixel of time is a small error in the value.
        curves = curves[curves["x"] >= 3]
        for alpha in alphas:
            for Delta in (0.01, 0.1):
                run = traces[(traces["alpha"] == alpha) & (traces["Delta"] == Delta)]
                run = run[run["t"] > 0]
                label = f"alpha={alpha:g} Delta={Delta:g}"
                for quantity, scale, note in (
                    ("mx", 1, ""),
                    ("N_perp", 1, " Eq. (115)"),
                    ("N_perp", 1 / Delta, " Eq. (115)/Delta"),
                ):
                    d = log_distance(
                        curves[curves["curve"] == quantity],
                        run["t"],
                        scale * run[quantity],
                    )
                    rows.append(
                        deviation(panel, quantity, label + note, d, decade, "decades")
                    )
    return rows


def cell_mean(density, x, y, cell):
    """Mean of the computed map over the digitized cell centred on (x, y)."""
    inside_t = np.abs(density.index.to_numpy() - y) <= cell[1] / 2
    inside_r = np.abs(density.columns.to_numpy() - x) <= cell[0] / 2
    return density.to_numpy()[np.ix_(inside_t, inside_r)].mean()


def density(case):
    return table(f"quench/density/{case}_N200_dt0.125.csv", index_col=0).rename(
        columns=float
    )


def map_rows():
    """Fig. 11(d)-(f): cell means of the computed density at the published cells."""
    rows, cells = [], {}
    for letter, case in KONDO.items():
        panel = f"fig11{letter}"
        cell, rho, drawn = FIELDS[panel].cell, density(case), published("fields", panel)
        ours = np.array(
            [cell_mean(rho, x, y, cell) for x, y in zip(drawn["x"], drawn["y"])]
        )
        cells[panel] = drawn.assign(computed=ours)
        row = deviation(
            panel,
            "rho_plus",
            case,
            drawn["value"].to_numpy() - ours,
            pixel(panel)["value_per_pixel"],
            "density",
        )
        causal = drawn["x"] > drawn["y"] + 10
        rows.append(
            row
            | {
                "correlation": np.corrcoef(drawn["value"], ours)[0, 1],
                "published_zero_level": drawn["value"][causal].median(),
                "rms_computed": np.sqrt((ours**2).mean()),
            }
        )
        origin = cells[panel][cells[panel]["x"] == 0]
        rows.append(
            deviation(
                panel,
                "rho_plus at the impurity cell",
                case,
                (origin["value"] - origin["computed"]).to_numpy(),
                pixel(panel)["value_per_pixel"],
                "density",
            )
        )
    return rows, cells


def cloud_rows():
    """Fig. 10(b)-(d): stationary conditional density against the blue strokes."""
    clouds, rows = table("kondo.csv"), []
    for letter, case in zip("bcd", clouds.columns[1:], strict=True):
        panel = f"fig10{letter}"
        drawn = published("curves", panel)
        difference = drawn["y"].to_numpy() - np.interp(
            drawn["x"], clouds["radius"], clouds[case]
        )
        row = deviation(
            panel, "rho_plus", case, difference, pixel(panel)["y_per_pixel"], "density"
        )
        rows.append(row | {"rms_about_mean": difference.std()})
    return rows


def cuts(flows, tau, seed="vacuum"):
    """m_x(alpha) on the three cuts of Fig. 8(c) at imaginary time tau."""
    rows = flows[(flows["tau"] == tau) & (flows["seed"] == seed)]
    return {D: rows[rows["Delta"] == D].sort_values("alpha") for D in GAPS}


def cut_distance(curves_by_gap):
    """log10(published / computed) on all vertices of Fig. 8(c)."""
    drawn = published("curves", "fig8c")
    return np.concatenate(
        [
            log_distance(
                drawn[drawn["curve"] == f"Delta={D:g}"], rows["alpha"], rows["mx"]
            )
            for D, rows in curves_by_gap.items()
        ]
    )


def cut_rows(by_gap, computed):
    """Fig. 8(c) deviation rows: one per cut, then all cuts together."""
    decade = pixel("fig8c")["y_per_pixel"]
    return [
        deviation(
            "fig8c",
            f"mx Delta={D:g}",
            computed,
            cut_distance({D: r}),
            decade,
            "decades",
        )
        for D, r in by_gap.items()
    ] + [
        deviation(
            "fig8c", "mx all cuts", computed, cut_distance(by_gap), decade, "decades"
        )
    ]


def magnetization_rows(equilibrium, flows):
    """Fig. 8(c) against the fixed points and against every sampled flow time."""
    fixed = {D: equilibrium[np.isclose(equilibrium["Delta"], D)] for D in GAPS}
    rows = cut_rows(fixed, "fixed point")
    scan = []
    for seed in ("vacuum", "displaced"):
        for tau in sorted(flows["tau"].unique())[1:]:
            d = cut_distance(cuts(flows, tau, seed))
            scan.append(
                {
                    "seed": seed,
                    "tau": tau,
                    "rms_decades": np.sqrt((d**2).mean()),
                    "mean_decades": d.mean(),
                }
            )
    scan = pd.DataFrame(scan)
    best = scan.loc[scan.groupby("seed")["rms_decades"].idxmin()]
    for _, row in best.iterrows():
        label = f"flow from {row['seed']} at tau={row['tau']:g}"
        rows += cut_rows(cuts(flows, row["tau"], row["seed"]), label)
    return rows, scan, best


def band_rows(equilibrium):
    """Fig. 8(a), (b), (d): is each fixed point inside the band drawn at its cell?

    A cell counts as on a contour when the computed value is within half the
    largest difference to its four neighbours of the drawn band.
    """
    rows = []
    grid = equilibrium[equilibrium["alpha"] < 1.01]
    for panel, levels in LEVELS.items():
        field = grid.pivot(index="Delta", columns="alpha", values=FIELD_COLUMN[panel])
        padded = np.pad(field.to_numpy(), 1, mode="edge")
        slack = 0.5 * np.max(
            [
                np.abs(np.roll(padded, s, a) - padded)[1:-1, 1:-1]
                for a in (0, 1)
                for s in (1, -1)
            ],
            axis=0,
        )
        slack = pd.DataFrame(slack, index=field.index, columns=field.columns)
        drawn = published("fields", panel)
        drawn = drawn[drawn["y"].round(2).isin(field.index.round(2))]
        edges = np.r_[-np.inf, levels, np.inf]
        band = np.abs(
            drawn["value"].to_numpy()[:, None]
            - np.r_[levels[0] - np.diff(levels)[0], levels]
        ).argmin(axis=1)
        at = [
            (
                field.index[np.argmin(abs(field.index - y))],
                field.columns[np.argmin(abs(field.columns - x))],
            )
            for x, y in zip(drawn["x"], drawn["y"])
        ]
        value = np.array([field.loc[i] for i in at])
        allowed = np.array([slack.loc[i] for i in at])
        outside = np.maximum(edges[band] - value, value - edges[band + 1]).clip(min=0)
        rows.append(
            {
                "panel": panel,
                "quantity": FIELD_COLUMN[panel],
                "computed": "fixed point",
                "vertices": value.size,
                "cells_in_drawn_band": int((outside == 0).sum()),
                "cells_on_a_contour": int(((outside > 0) & (outside <= allowed)).sum()),
                "cells_off": int((outside > allowed).sum()),
                "max_abs": (outside - allowed).clip(min=0).max(),
                "unit": "field",
                "one_pixel": pixel(panel)["value_per_pixel"],
                "top_band_from": levels[-1],
                "largest_computed": value.max(),
            }
        )
    return rows


def edge(flows, tau):
    """N_perp along alpha = 1 at imaginary time tau from the vacuum."""
    rows = flows[
        (flows["tau"] == tau) & (flows["seed"] == "vacuum") & (flows["alpha"] == 1.0)
    ]
    return rows.sort_values("Delta")


@plotting.style()
def plot(equilibrium, flows, best, traces, cells):
    fig = Figure(figsize=(11.5, 9.2))
    axes = fig.subplots(3, 4)
    tau = best[best["seed"] == "vacuum"]["tau"].iloc[0]

    ax = axes[0, 0]
    drawn = published("curves", "fig8c")
    at = cuts(flows, tau)
    for D, color in zip(
        GAPS, (plotting.BLUE, plotting.RUST, plotting.INK), strict=True
    ):
        rows = equilibrium[
            np.isclose(equilibrium["Delta"], D) & (equilibrium["alpha"] < 1.01)
        ]
        ax.semilogy(rows["alpha"], rows["mx"], color=color, label=rf"$\Delta={D:g}$")
        ax.semilogy(at[D]["alpha"], at[D]["mx"], color=color, ls="--")
        stroke = drawn[drawn["curve"] == f"Delta={D:g}"].iloc[::6]
        ax.semilogy(stroke["x"], stroke["y"], "o", color=color, mfc="none", ms=2.5)
    ax.set(
        xlabel=r"$\alpha$", title=rf"Fig. 8(c): $m_x$; dashed: flow at $\tau={tau:g}$"
    )
    ax.legend(loc="lower left")

    ax = axes[0, 1]
    fixed = equilibrium[np.isclose(equilibrium["alpha"], 1.0)]
    ax.plot(fixed["Delta"], fixed["N_perp"], color=plotting.BLUE, label="fixed point")
    early = edge(flows, tau)
    ax.plot(
        early["Delta"],
        early["N_perp"],
        "--",
        color=plotting.BLUE,
        label=rf"flow at $\tau={tau:g}$",
    )
    band = published("fields", "fig8d")
    band = band[band["x"] == 1.0]
    ax.errorbar(
        band["y"],
        band["value"] + 0.001,
        yerr=0.001,
        fmt="none",
        ecolor=plotting.RUST,
        label="drawn band",
    )
    ax.axhline(0.015, color=plotting.GRAY, lw=0.5)
    ax.set(xlabel=r"$\Delta$", title=r"Fig. 8(d): $N_\perp$ at $\alpha=1$")
    ax.legend()

    clouds = table("kondo.csv")
    ax = axes[0, 2]
    for letter, case, color in zip(
        "bc", clouds.columns[1:3], (plotting.BLUE, plotting.RUST), strict=True
    ):
        stroke = published("curves", f"fig10{letter}")
        ax.plot(clouds["radius"], clouds[case], color=color, label=f"10({letter})")
        ax.plot(stroke["x"], stroke["y"], ".", color=color, ms=1.5)
    ax.set(xlabel="radius", title=r"Fig. 10(b), (c): $\rho^+_{\rm spin}$", xlim=(0, 60))
    ax.legend()
    ax = axes[0, 3]
    stroke = published("curves", "fig10d")
    ax.plot(clouds["radius"], clouds.iloc[:, 3], color=plotting.BLUE)
    ax.plot(stroke["x"], stroke["y"], ".", color=plotting.RUST, ms=1.5)
    ax.set(xlabel="radius", title=r"Fig. 10(d): $\rho^+_{\rm spin}$", xlim=(0, 60))

    for ax, (letter, alphas) in zip(axes[1], QUENCHES.items()):
        strokes = published("curves", f"fig11{letter}")
        for curve, color in (("mx", plotting.BLUE), ("N_perp", plotting.RUST)):
            stroke = strokes[strokes["curve"] == curve].iloc[::4]
            ax.semilogy(stroke["x"], stroke["y"], "o", color=color, mfc="none", ms=2.5)
        for alpha, style in zip(alphas, ("-", ":")):
            run = traces[(traces["alpha"] == alpha) & (traces["Delta"] == 0.01)]
            run = run[run["t"] > 0]
            ax.semilogy(
                run["t"],
                run["mx"],
                style,
                color=plotting.BLUE,
                label=rf"$m_x$, $\alpha={alpha:g}$",
            )
            ax.semilogy(
                run["t"], run["N_perp"], style, color=plotting.RUST, label=r"$N_\perp$"
            )
            ax.semilogy(
                run["t"],
                100 * run["N_perp"],
                style,
                color=plotting.GRAY,
                label=r"$N_\perp/\Delta$",
            )
        ax.set(
            xlabel="$t$", title=rf"Fig. 11({letter}), $\Delta=0.01$", ylim=(1e-10, 2)
        )
    axes[1, 2].legend(fontsize=6)
    ax = axes[1, 3]
    sizes = table("quench/crossover.csv").dropna()
    ax.loglog(sizes["N_b"], sizes["t_sign_change"], "o-", color=plotting.BLUE)
    ax.set(
        xlabel="$N_b$",
        title=r"Fig. 11(f): time at which $\rho^+_{\rm spin}(0)$ turns negative",
    )

    for ax, (letter, case) in zip(axes[2], KONDO.items()):
        panel = f"fig11{letter}"
        both = cells[panel]
        drawn = both.pivot(index="y", columns="x", values="value")
        ours = both.pivot(index="y", columns="x", values="computed")
        gap = np.full((drawn.shape[0], 2), np.nan)
        limit = np.nanmax(np.abs(ours.to_numpy()))
        image = ax.pcolormesh(
            np.hstack((ours.to_numpy(), gap, drawn.to_numpy())),
            cmap=plotting.signed_colors()["cmap"],
            vmin=-limit,
            vmax=limit,
            rasterized=True,
        )
        fig.colorbar(image, ax=ax, format="%.2g")
        ax.set(
            xticks=[0, 25, 50, 53, 78, 103],
            xticklabels=[0, 50, 100, 0, 50, 100],
            yticks=np.linspace(0, drawn.shape[0], 4),
            yticklabels=np.linspace(0, drawn.index[-1], 4).astype(int),
            xlabel="radius: computed | published",
            ylabel="$t$",
            title=f"Fig. 11({letter})",
        )
    ax = axes[2, 3]
    f = cells["fig11f"]
    for radius, color in ((0, plotting.BLUE), (4, plotting.RUST), (20, plotting.INK)):
        column = f[f["x"] == radius]
        ax.plot(column["y"], column["computed"], color=color, label=f"$r={radius}$")
        ax.plot(column["y"], column["value"], "o", color=color, mfc="none", ms=2.5)
    ax.set(xlabel="$t$", title="Fig. 11(f): cuts; circles published")
    ax.legend()
    plotting.savefig(fig, HERE / "published.pdf")


def main():
    """Write comparison.csv, flow_times.csv and published.pdf from the tables."""
    equilibrium, flows = table("equilibrium.csv"), table("flow_cuts.csv")
    traces = table("quench/traces.csv")
    traces = traces[traces["dt"] == 0.125]
    cuts_rows, scan, best = magnetization_rows(equilibrium, flows)
    maps, cells = map_rows()
    rows = (
        cuts_rows + band_rows(equilibrium) + cloud_rows() + quench_rows(traces) + maps
    )
    comparison = pd.DataFrame(rows)
    for name, frame in (("comparison", comparison), ("flow_times", scan)):
        frame.to_csv(
            HERE / f"{name}.csv", index=False, lineterminator="\n", float_format="%.5g"
        )
    print(comparison.to_string())
    print(best.to_string())
    plot(equilibrium, flows, best, traces, cells)


if __name__ == "__main__":
    main()
