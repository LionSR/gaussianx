"""Compare the computed scans and maps with the traced panels of Figs. 12–13."""

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from benchmarks.sublattice.scans.scan import WINDOWS, centre, published
from vargaussx import plotting

HERE = Path(__file__).parent
CURVES = {"Delta": "Delta_0", "n_sigma": "filling", "rho_s": "rho_s"}
COLORS = {"Delta": plotting.BLUE, "n_sigma": plotting.RUST, "rho_s": plotting.INK}
LABELS = {"Delta": r"$\Delta$", "n_sigma": r"$n_\sigma$", "rho_s": r"$\rho_s$"}
MAPS = {
    "a": ("Delta_k", r"$\Delta_k$, $\mu=-5.3$", "$k_x$", "$k_y$"),
    "b": ("d_j", r"$d_j$, $\mu=-5$", "site", "site"),
    "c": ("X_q SC", r"$(\Gamma_{b,q})_{xx}$, $\mu=-5.3$", "$q_x$", "$q_y$"),
    "d": ("X_q CDW", r"$(\Gamma_{b,q})_{xx}$, $\mu=-5$", "$q_x$", "$q_y$"),
}
# Reading error of a traced position: frame, tick and stroke edges together.
PIXELS = 2
# Trial spacings of the published samples.
SPACINGS = (0.2, 0.1, 0.05, 0.04, 0.03, 0.025, 0.02)


def table(name):
    return pd.read_csv(HERE / name)


def lowest(scan):
    """One row per (L, g, μ) on the branch of lowest Ω, orders made positive."""
    rows = scan[scan["lowest"]].drop_duplicates(["L", "g", "mu"]).copy()
    rows[["Delta_0", "rho_s"]] = rows[["Delta_0", "rho_s"]].abs()
    return rows.sort_values(["L", "g", "mu"])


def nodes(rows, g, size=10, step=None):
    """The rows of one coupling and size at the published sample positions."""
    rows = rows[(rows["g"] == g) & (rows["L"] == size)]
    return rows[rows["mu"].round(6).isin(published(g, step))]


def stroke_distance(trace, x, y, axes):
    """Pixels from both ends of each traced column to the polyline (x, y)."""
    scale = np.array([axes["mu_per_pixel"], axes["value_per_pixel"]])
    line = np.column_stack((x, y)) / scale
    a, b = line[:-1], line[1:]

    def to_polyline(points):
        p = points[:, None] / scale
        t = np.clip(((p - a) * (b - a)).sum(-1) / ((b - a) ** 2).sum(-1), 0, 1)
        return np.linalg.norm(p - a - t[..., None] * (b - a), axis=-1).min(axis=1)

    return np.maximum(
        *(to_polyline(trace[["mu", end]].to_numpy()) for end in ("low", "high"))
    )


def curves(low, traced, axes, edges):
    """Per panel: stroke distances, transition cells, maxima and plateaus."""
    rows = []
    for g, trace in traced.groupby("g"):
        ax = axes.set_index("g").loc[g]
        ours, step = nodes(low, g), WINDOWS[g][3]
        row = {"g": g, "step": step, "nodes": len(ours)}
        for curve, key in CURVES.items():
            d = stroke_distance(
                trace[trace["curve"] == curve], ours["mu"], ours[key], ax
            )
            row |= {
                f"{curve}_columns": len(d),
                f"{curve}_median_pixels": np.median(d),
                f"{curve}_max_pixels": d.max(),
                f"{curve}_columns_beyond_4": (d > 4).sum(),
            }
        blue = trace[trace["curve"] == "Delta"]
        top = blue["high"].max()
        peak = ours.loc[ours["Delta_0"].idxmax()]
        # The apex of a mitred stroke lies about one pixel above its node.
        row |= {
            "Delta_max_published": top - ax["value_per_pixel"],
            "Delta_max": peak["Delta_0"],
            "mu_of_max": peak["mu"],
        }
        black = trace[
            (trace["curve"] == "rho_s") & (abs(trace["mu"] - centre(g)) < 0.1)
        ]
        row |= {
            "rho_s_published": (black["low"] + black["high"]).median() / 2,
            "rho_s": ours.loc[ours["mu"] == round(centre(g), 6), "rho_s"].item(),
            "value_error": PIXELS * ax["value_per_pixel"],
        }
        # Half height of the steep strokes between the two maxima of Δ.
        tops = blue.loc[blue["high"] > top - 1.5 * ax["value_per_pixel"], "mu"]
        steep = blue[
            (blue["low"] < top / 2)
            & (blue["high"] > top / 2)
            & blue["mu"].between(tops.min(), tops.max(), inclusive="neither")
        ]
        charge = ours.loc[ours["order"] == "CDW", "mu"]
        sides = {
            "lower": (steep["mu"] < centre(g), charge.min() - step / 2),
            "upper": (steep["mu"] > centre(g), charge.max() + step / 2),
        }
        exact = edges.loc[edges["g"] == g, "mu_edge"].sort_values()
        for (side, (mask, middle)), edge in zip(sides.items(), exact, strict=True):
            row |= {
                f"{side}_half_height_published": steep.loc[mask, "mu"].mean(),
                f"{side}_cell_middle": middle,
                f"{side}_edge": edge,
                f"{side}_edge_to_nearest_node": step / 2 - abs(edge - middle),
            }
        row["mu_error"] = PIXELS * ax["mu_per_pixel"]
        rows.append(row)
    return pd.DataFrame(rows)


def spacings(low, traced, axes):
    """Share of the Δ columns over 4 pixels from the polyline, per trial spacing.

    Only spacings whose samples all lie on the fine grid are tried.
    """
    rows = []
    for g, trace in traced[traced["curve"] == "Delta"].groupby("g"):
        for step in SPACINGS:
            ours = nodes(low, g, step=step)
            if len(ours) == len(published(g, step)):
                d = stroke_distance(
                    trace, ours["mu"], ours["Delta_0"], axes.set_index("g").loc[g]
                )
                rows.append(
                    {
                        "g": g,
                        "step": step,
                        "share_beyond_4": (d > 4).mean(),
                        "max_pixels": d.max(),
                    }
                )
    return pd.DataFrame(rows)


def ranges(computed, bars):
    """Computed extrema of the Fig. 13 maps against the ends of the colour bars."""
    out = computed.merge(bars, left_on="map", right_on="quantity")
    out["error"] = PIXELS * out["value_per_pixel"]
    out["min_minus_low"] = out["min"] - out["low"]
    out["max_minus_high"] = out["max"] - out["high"]
    columns = ["panel", "map", "L", "mu", "min", "low", "min_minus_low"]
    return out[[*columns, "max", "high", "max_minus_high", "error"]].sort_values(
        ["L", "panel"]
    )


def sizes(low, edges):
    """Lower edge and the lowest branch at the published nodes against size."""
    rows = []
    first = edges.loc[edges.groupby(["g", "L"])["mu_edge"].idxmin()]
    for _, edge in first.sort_values(["g", "L"]).iterrows():
        g, size = edge["g"], int(edge["L"])
        ours = nodes(low, g, size).set_index("mu")
        base = nodes(low, g).set_index("mu").reindex(ours.index)
        metal = (ours["order"] == "normal") & ours["filling"].between(1e-9, 1 - 1e-9)
        rows.append(
            {
                "g": g,
                "L": size,
                "lower_edge": edge["mu_edge"],
                "Delta_at_edge": edge["Delta_SC"],
                "filling_at_edge": edge["filling_SC"],
                "rho_s": edge["rho_s_CDW"],
                "nodes": len(ours),
                "orders_changed": (ours["order"] != base["order"]).sum(),
                "max_Delta_change": abs(ours["Delta_0"] - base["Delta_0"]).max(),
                "max_filling_change": abs(ours["filling"] - base["filling"]).max(),
                "unpaired_metal_nodes": metal.sum(),
            }
        )
    return pd.DataFrame(rows)


def windows(scan):
    """Ranges of μ in which each seed ends in the checkerboard on 10 × 10.

    `points` counts the scan points inside; it equals `expected` when the
    range has no hole.
    """
    rows = []
    for (g, seed), part in scan[scan["order"] == "CDW"].groupby(["g", "seed"]):
        lo, hi = part["mu"].min(), part["mu"].max()
        rows.append(
            {
                "g": g,
                "seed": seed,
                "first": lo,
                "last": hi,
                "points": len(part),
                "expected": round((hi - lo) / WINDOWS[g][2]) + 1,
            }
        )
    return pd.DataFrame(rows)


def fig12(ax, g, low, traced):
    trace, fine = traced[traced["g"] == g], low[(low["g"] == g) & (low["L"] == 10)]
    ours = nodes(low, g)
    for curve, key in CURVES.items():
        part, color = trace[trace["curve"] == curve], COLORS[curve]
        ax.vlines(part["mu"], part["low"], part["high"], color=color, alpha=0.3)
        ax.plot(fine["mu"], fine[key], color=color, lw=0.6)
        ax.plot(ours["mu"], ours[key], "o", color=color, mfc="none", ms=2.5)
        ax.plot([], [], "o-", color=color, mfc="none", ms=2.5, label=LABELS[curve])
    ax.set_title(rf"12, $g={g:g}$: traced strokes and lowest $\Omega$")
    ax.set(xlabel=r"$\mu$", ylim=(0, None))


def crossing(ax, g, scan, edges):
    step = WINDOWS[g][3]
    edge = edges.loc[edges["g"] == g, "mu_edge"].min()
    near = scan[(scan["g"] == g) & (abs(scan["mu"] - edge) < 2.5 * step)]
    charge = near[near["seed"] == "charge"].set_index("mu")["grand_potential"]
    for seed, style in (("paired", "-"), ("both", ":")):
        part = near[(near["seed"] == seed) & (near["order"] != "failed")]
        excess = part["grand_potential"] - charge.reindex(part["mu"]).to_numpy()
        ax.plot(part["mu"], excess, style, color=plotting.INK, label=f"{seed} seed")
    ax.axhline(0, color=plotting.GRAY, lw=0.5)
    for mu in published(g)[abs(published(g) - edge) < 2.5 * step]:
        ax.axvline(mu, color=plotting.RUST, lw=0.6, ls=":")
    ax.set_title(r"$\Omega-\Omega_{\mathrm{CDW}}$; dotted: published nodes")
    ax.set(xlabel=r"$\mu$")


def control(ax, g, low):
    for size, marker in zip(sorted(low["L"].unique()), "os^", strict=True):
        part = nodes(low, g, size)
        part = part[part["mu"] <= centre(g)]
        for key, color in (("Delta_0", plotting.BLUE), ("filling", plotting.RUST)):
            label = rf"$L={size}$" if key == "Delta_0" else None
            ax.plot(
                part["mu"],
                part[key],
                marker + "-",
                color=color,
                mfc="none",
                lw=0.4,
                label=label,
            )
    ax.set_title(r"Published nodes: $\Delta$ and $n_\sigma$ against size")
    ax.set(xlabel=r"$\mu$", ylim=(0, None))


@plotting.style()
def plot(scan, low, traced, edges, maps):
    fig = Figure(figsize=(11.5, 11))
    grid = fig.subplots(4, 4)
    for column, g in enumerate(WINDOWS):
        fig12(grid[0, column], g, low, traced)
        crossing(grid[1, column], g, scan, edges)
        control(grid[2, column], g, low)
    for ax in grid[:3, 0]:
        ax.legend(loc="upper left")
    for ax, (panel, (name, title, *labels)) in zip(grid[3], MAPS.items(), strict=True):
        part = maps[maps["map"] == name].pivot(index="y", columns="x", values="value")
        mesh = ax.pcolormesh(part.columns, part.index, part.to_numpy(), cmap="viridis")
        fig.colorbar(mesh, ax=ax)
        ax.set_title(f"13({panel}) {title}")
        ax.set(xlabel=labels[0], ylabel=labels[1], aspect="equal")
    plotting.savepdf(fig, HERE / "fig12_13.pdf")


if __name__ == "__main__":
    scan = pd.concat((table("scan.csv"), table("sizes.csv")), ignore_index=True)
    edges = pd.concat((table("edges.csv"), table("size_edges.csv")), ignore_index=True)
    traced, axes, low = table("fig12.csv"), table("fig12_axes.csv"), lowest(scan)
    published_size = edges[edges["L"] == 10]
    outputs = {
        "fig12_compare.csv": curves(low, traced, axes, published_size),
        "spacing.csv": spacings(low, traced, axes),
        "fig13_compare.csv": ranges(table("ranges.csv"), table("fig13_bars.csv")),
        "size_compare.csv": sizes(low, edges),
        "windows.csv": windows(scan[scan["L"] == 10]),
    }
    for name, frame in outputs.items():
        frame.to_csv(HERE / name, index=False, lineterminator="\n")
        wide = name == "fig12_compare.csv"
        print(frame.T.to_string() if wide else frame.to_string(index=False))
    plot(scan[scan["L"] == 10], low, traced, published_size, table("maps.csv"))
