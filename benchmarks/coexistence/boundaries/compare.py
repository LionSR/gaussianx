"""Compare the computed criteria with the digitized strokes of Fig. 1(a)."""

import csv
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from scipy.optimize import brentq

from benchmarks.coexistence.boundaries.criteria import write
from flowngs import plotting

HERE = Path(__file__).parent


def table(name):
    """Rows of a CSV file with floats where possible and None for blanks."""

    def value(text):
        try:
            return float(text)
        except ValueError:
            return text or None

    with (HERE / name).open() as stream:
        return [{k: value(v) for k, v in row.items()} for row in csv.DictReader(stream)]


def column(rows, key, x="T"):
    """Abscissae and values of the rows in which `key` is defined."""
    return np.array([(r[x], r[key]) for r in rows if r[key] is not None]).T


def blue(cuts):
    """Each blue vertex against the cut at its own temperature."""
    by_T = {round(r["T"], 4): r for r in cuts}
    for vertex in table("fig1_blue.csv"):
        cut = by_T[abs(round(vertex["T_t"], 4))]
        row = {"branch": vertex["branch"], "T": cut["T"], "g_blue": vertex["g_t"]}
        for key in ("g_increment", "g_tangent", "g_checkerboard"):
            row[key] = cut[key]
            row[key[2:] + "_minus_blue"] = (
                None if cut[key] is None else cut[key] - vertex["g_t"]
            )
        yield row


def red(heated, cuts):
    """Each red vertex against three temperatures at its coupling.

    Interpolate the pairing and upper soft temperatures of the uniform root
    linearly in g, and the upper zero of the increment from the cuts above
    its smallest coupling.
    """
    pairing = column(heated, "T_pairing", "g")
    soft = column(heated, "T_soft_upper", "g")
    T, g = column(cuts, "g_increment")
    upper = slice(int(np.argmin(g)), None)
    for vertex in table("fig1_red.csv"):
        x, published = vertex["g_t"], vertex["T_t"]
        row = {"g": x, "T_red": published, "T_pairing": np.interp(x, *pairing)}
        row["T_soft"] = np.interp(x, *soft) if soft[0][0] <= x else None
        row["T_increment"] = (
            np.interp(x, g[upper], T[upper]) if g[upper][0] <= x <= g[-1] else None
        )
        highest = max(v for v in (row["T_pairing"], row["T_soft"]) if v is not None)
        yield row | {"highest_minus_red": highest - published}


@plotting.style()
def plot(cuts, heated):
    fig = Figure(figsize=(9.4, 3.3))
    wide, zoom, error = fig.subplots(1, 3)
    strokes = table("fig1_blue.csv"), table("fig1_red.csv")
    for ax in (wide, zoom):
        ax.plot(
            *column(cuts, "g_tangent")[::-1], color=plotting.INK, label="tangent ends"
        )
        ax.plot(
            *column(cuts, "g_checkerboard")[::-1],
            color=plotting.GRAY,
            ls="--",
            label="checkerboard soft",
        )
        ax.plot(*column(heated, "T_soft_upper", "g"), color=plotting.GRAY, ls="--")
        ax.plot(
            *column(heated, "T_pairing", "g"),
            color=plotting.RUST,
            label="uniform pairing ends",
        )
        ax.plot(
            *column(cuts, "g_increment")[::-1],
            color=plotting.BLUE,
            label=r"$\mu(0.60)=\mu(0.59)$",
        )
        for rows, color, marker in zip(
            strokes, (plotting.BLUE, plotting.RUST), "os", strict=True
        ):
            ax.plot(
                [r["g_t"] for r in rows],
                [abs(r["T_t"]) for r in rows],
                marker,
                color=color,
                mfc="none",
            )
        ax.set(xlabel=r"$g/t$", ylabel=r"$T/t$")
    wide.set_title("Published strokes (markers) and criteria")
    wide.set(xlim=(3, 6), ylim=(0, 1.8))
    wide.legend(loc="upper left")
    zoom.set_title("Near the superconductor")
    zoom.set(xlim=(3.7, 4.75), ylim=(0, 0.9))

    rows = list(blue(cuts))
    error.set_title("Distance from the blue stroke")
    error.axhline(0, color=plotting.GRAY, lw=0.5)
    for key, color, label in (
        ("increment_minus_blue", plotting.BLUE, "increment"),
        ("tangent_minus_blue", plotting.INK, "tangent"),
    ):
        error.plot(*column(rows, key), "o", color=color, mfc="none", label=label)
    error.set(xlabel=r"$T/t$", ylabel=r"$g-g_{\mathrm{blue}}$")
    error.set_yscale("symlog", linthresh=0.01)
    error.legend()
    plotting.savepdf(fig, HERE / "fig1.pdf")


def summary(cuts, heated):
    """Print the extreme distances and where the uniform endpoint stops pairing."""
    # The two strokes share their first vertex.
    vertices = list({(r["T"], r["g_blue"]): r for r in blue(cuts)}.values())
    for key in ("increment_minus_blue", "tangent_minus_blue"):
        d = np.array([r[key] for r in vertices])
        print(f"{key}: {d.min():+.6f} to {d.max():+.6f} at {len(d)} vertices")
    d = np.array([r["highest_minus_red"] for r in red(heated, cuts)])
    print(f"highest_minus_red: {d.min():+.6f} to {d.max():+.6f}, mean {d.mean():+.6f}")
    T, g = column(cuts, "g_tangent")
    pairing = column(heated, "T_pairing", "g")
    meet = brentq(lambda t: np.interp(np.interp(t, T, g), *pairing) - t, 0.6, 0.75)
    print(
        f"tangent end meets uniform pairing: g={np.interp(meet, T, g):.4f} T={meet:.4f}"
    )


if __name__ == "__main__":
    cuts, heated = table("criteria.csv"), table("transitions.csv")
    write(HERE / "blue.csv", list(blue(cuts)))
    write(HERE / "red.csv", list(red(heated, cuts)))
    plot(cuts, heated)
    summary(cuts, heated)
