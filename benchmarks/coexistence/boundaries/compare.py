"""Compare the computed criteria with the digitized strokes of Fig. 1(a)."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from gaussianx import plotting, solvers

HERE = Path(__file__).parent
CRITERIA = ("g_increment", "g_tangent", "g_checkerboard")


def table(name):
    return pd.read_csv(HERE / name)


def column(frame, key, x="T"):
    """Abscissae and values of the rows in which `key` is defined."""
    return frame[[x, key]].dropna().to_numpy(float).T


def blue(cuts):
    """Each blue vertex against the cut at its own temperature."""
    stroke = table("fig1_blue.csv")
    at = cuts.set_index(cuts["T"].round(4)).loc[stroke["T_t"].round(4).abs()]
    out = pd.DataFrame(
        {"branch": stroke["branch"], "T": at["T"].to_numpy(), "g_blue": stroke["g_t"]}
    )
    for key in CRITERIA:
        out[key] = at[key].to_numpy()
        out[key[2:] + "_minus_blue"] = out[key] - out["g_blue"]
    return out


def red(heated, cuts):
    """Each red vertex against three temperatures at its coupling.

    Interpolate the pairing and upper soft temperatures of the uniform root
    linearly in g, and the upper zero of the increment from the cuts above
    its smallest coupling. Blank outside the computed range.
    """
    stroke = table("fig1_red.csv")
    x = stroke["g_t"].to_numpy(float)
    T, g = column(cuts, "g_increment")
    upper = slice(int(np.argmin(g)), None)
    out = pd.DataFrame(
        {
            "g": x,
            "T_red": stroke["T_t"].astype(float),
            "T_pairing": np.interp(x, *column(heated, "T_pairing", "g")),
            "T_soft": np.interp(x, *column(heated, "T_soft_upper", "g"), left=np.nan),
            "T_increment": np.interp(x, g[upper], T[upper], left=np.nan, right=np.nan),
        }
    )
    highest = out[["T_pairing", "T_soft"]].max(axis=1)
    return out.assign(highest_minus_red=highest - out["T_red"])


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
            ax.plot(rows["g_t"], rows["T_t"].abs(), marker, color=color, mfc="none")
        ax.set(xlabel=r"$g/t$", ylabel=r"$T/t$")
    wide.set_title("Published strokes (markers) and criteria")
    wide.set(xlim=(3, 6), ylim=(0, 1.8))
    wide.legend(loc="upper left")
    zoom.set_title("Near the superconductor")
    zoom.set(xlim=(3.7, 4.75), ylim=(0, 0.9))

    rows = blue(cuts)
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
    plotting.savefig(fig, HERE / "fig1.pdf")


def above(t, T, g, pairing):
    """Uniform pairing temperature at the coupling of the tangent end, minus t."""
    return jnp.interp(jnp.interp(t, T, g), *pairing) - t


def summary(cuts, heated):
    """Print the extreme distances and where the uniform endpoint stops pairing."""
    # The two strokes share their first vertex.
    vertices = blue(cuts).drop_duplicates(["T", "g_blue"])
    for key in ("increment_minus_blue", "tangent_minus_blue"):
        d = vertices[key]
        print(f"{key}: {d.min():+.6f} to {d.max():+.6f} at {len(d)} vertices")
    d = red(heated, cuts)["highest_minus_red"]
    print(f"highest_minus_red: {d.min():+.6f} to {d.max():+.6f}, mean {d.mean():+.6f}")
    T, g = column(cuts, "g_tangent")
    pairing = column(heated, "T_pairing", "g")
    meet, _, _ = solvers.zero(above, 0.6, 0.75, T, g, pairing, xtol=2e-12)
    print(
        f"tangent end meets uniform pairing: g={np.interp(meet, T, g):.4f} T={meet:.4f}"
    )


if __name__ == "__main__":
    cuts, heated = table("criteria.csv"), table("transitions.csv")
    blue(cuts).to_csv(HERE / "blue.csv", index=False, lineterminator="\n")
    red(heated, cuts).to_csv(HERE / "red.csv", index=False, lineterminator="\n")
    plot(cuts, heated)
    with jax.enable_x64():
        summary(cuts, heated)
