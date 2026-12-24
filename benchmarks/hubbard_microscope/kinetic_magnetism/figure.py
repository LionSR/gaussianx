r"""Redraw Figs. 2 to 4 and S7 of arXiv:2612.33146 from the digitized values, with and without the calculated curves."""

from pathlib import Path

from matplotlib.figure import Figure
import numpy as np

from gaussianx import experiment as ex, plotting

from compare import PANELS, SIDES, Fit, number, read_points
from sample import HERE

COLORS = {"hole": plotting.TEAL, "doublon": plotting.PLUM}
ISOTHERMS = {0.25: plotting.BLUE, 0.35: plotting.GOLD, 0.5: plotting.RUST}
LABELS = {
    "2A": r"$C^{(2)}(1)$", "2B": r"$C^{(2)}(\sqrt{2})$", "2C": r"$C^{(2)}(2)$", "3C": r"$C^{(3)}$", "3D": r"$C^{(3)}$", "3E": r"$\tilde C^{(3)}$",
    "3F": r"$E_{\mathcal{S}}/E_{\mathcal{A}}$", "4C": r"$C^{(4)}$", "4D": r"$C^{(4)}$",
}


class Options(ex.Config):
    """Draw the published values alone, with the signed sum, with the unsigned mixture, and the thermometer."""

    folder: Path = HERE
    assets: Path = HERE.parents[2] / "docs/assets/benchmarks/hubbard_microscope"
    pdf: Path | None = None


def columns(rows, *names):
    rows = sorted(rows, key=lambda r: r["doping"])
    return (np.array([r[k] for r in rows]) for k in names)


def panels(rows, lines, theory):
    """The nine panels. Without a theory show the published values only."""
    fig = Figure(figsize=(7.2, 5.6), layout="constrained")
    for ax, (panel, (title, *_)) in zip(fig.subplots(3, 3, sharex=True).flat, PANELS.items()):
        for side, sign in SIDES.items():
            color = COLORS[side]
            for kind in ("band", "line"):
                x, y = np.array([(r["doping"], r["value"]) for r in lines if r["panel"] == panel and r["curve"] == f"{kind} {side}s"]).T
                if kind == "line":
                    ax.plot(x, y, color=color, lw=0.8, ls=(0, (4, 2)))
                elif theory is None:
                    ax.fill(x, y, color=color, alpha=0.15, lw=0)
            here = [r for r in rows if r["observable"].startswith(panel) and r["doping"] * sign > 0]
            if theory is not None:
                x, y, dy = columns((r for r in here if r["theory"] == theory), "doping", "prediction", "mc_se")
                ax.fill_between(x, y - dy, y + dy, color=color, alpha=0.3, lw=0)
                ax.plot(x, y, color=color, lw=1.5)
            x, y, dy = columns((r for r in here if r["theory"] == "signed"), "doping", "value", "err_lo")
            ax.errorbar(x, y, yerr=dy, fmt="o", ms=3, mfc="white", mec=color, ecolor=color, elinewidth=0.7, mew=0.9, zorder=4)
        ax.axhline(1 if panel == "3F" else 0, color="0.75", lw=0.5, zorder=0)
        ax.set(ylabel=LABELS[panel], xlim=(-0.32, 0.33), xticks=[-0.2, 0, 0.2])
        ax.set_title(f"{panel}  {title}", fontsize=7.5)
        ax.yaxis.label.set_size(8)
    if theory == "signed":
        fig.axes[0].text(0.5, 0.93, "sets the temperature", transform=fig.axes[0].transAxes, ha="center", va="top", fontsize=7.5)
    for ax in fig.axes[6:]:
        ax.set_xlabel(r"Doping $\delta$", fontsize=8)
    handles = [fig.axes[0].errorbar([], [], yerr=[], fmt="o", ms=3, mfc="white", color=plotting.INK, elinewidth=0.7),
               fig.axes[0].plot([], [], color=plotting.INK, lw=0.8, ls=(0, (4, 2)))[0]]
    names = ["Experiment", "Published 16 × 4 cylinder, T/t = 0.25"]
    if theory is not None:
        handles.append(fig.axes[0].plot([], [], color=plotting.INK, lw=1.5)[0])
        names.append({"signed": "Signed sum of Gaussian operators", "unsigned": "Unsigned mixture of Gaussian states"}[theory])
    fig.legend(handles, names, loc="outside upper left", ncols=3, fontsize=7.5)
    return fig


def differences(rows):
    """Hole minus doublon at equal distance from half filling, for the panels with dopants."""
    fig = Figure(figsize=(7.6, 3.6), layout="constrained")
    names = list(dict.fromkeys(r["observable"] for r in rows))
    for ax, name in zip(fig.subplots(2, 3, sharex=True).flat, names):
        here = [r for r in rows if r["observable"] == name]
        x = np.array([(r["doublon_doping"] - r["hole_doping"]) / 2 for r in here])
        value, dv, y, dy, line = (np.array([r[k] for r in here]) for k in ("value", "value_err", "prediction", "prediction_err", "cylinder"))
        handles = [ax.errorbar(x, value, yerr=dv, fmt="o", ms=3.5, mfc="white", color=plotting.INK, elinewidth=0.8, zorder=4),
                   ax.plot(x, y, color=plotting.BLUE, lw=1.5)[0], ax.plot(x, line, color=plotting.INK, lw=0.8, ls=(0, (4, 2)))[0]]
        ax.fill_between(x, y - dy, y + dy, color=plotting.BLUE, alpha=0.25, lw=0)
        ax.axhline(0, color="0.75", lw=0.5, zorder=0)
        ax.set_title(name.replace(" · ", "  "), fontsize=7.5)
        ax.set(ylabel=r"$\Delta$" + LABELS[name[:2]], xlim=(0, 0.31))
        ax.yaxis.label.set_size(8)
    for ax in fig.axes[3:]:
        ax.set_xlabel(r"Distance from half filling $|\delta|$", fontsize=8)
    fig.legend(handles, ["Experiment, hole minus doublon", "Signed sum of Gaussian operators", "Published 16 × 4 cylinder, T/t = 0.25"],
               loc="outside upper left", ncols=3, fontsize=7.5)
    return fig


def thermometer(folder, measured, lines, temperatures):
    """Nearest-neighbour correlation with isotherms of the torus and the cylinder, and the temperatures they give."""
    fig = Figure(figsize=(6.6, 2.7), layout="constrained")
    left, right = fig.subplots(1, 2)
    for side, rows in read_points(folder).items():
        fit = Fit(rows, "C2 1,0")
        x = SIDES[side] * np.linspace(0, 0.31, 63)
        for T, color in ISOTHERMS.items():
            left.plot(x, fit(x, T)[0], color=color, lw=1.4)
    for T, color in ISOTHERMS.items():
        x, y = columns((r for r in lines if r["panel"] == "S7A" and r["T"] == T), "doping", "value")
        left.plot(x, y, color=color, lw=0.9, ls=(0, (4, 2)))
        left.annotate(f"T/t = {T:g}", (0.02, {0.25: 0.05, 0.35: 0.14, 0.5: 0.23}[T]), xycoords="axes fraction", color=color, fontsize=7.5)
    x, y, dy = columns((r for r in measured if r["panel"] == "2A"), "doping", "value", "value_err")
    left.errorbar(x, y, yerr=dy, fmt="o", ms=3, mfc="white", color=plotting.INK, elinewidth=0.7, zorder=4)
    left.set(xlabel=r"Doping $\delta$", ylabel=r"$C^{(2)}(1)$", xlim=(-0.32, 0.33))
    left.set_title("Nearest neighbours", fontsize=8)
    x, T, dT, authors = columns(temperatures, "doping", "T", "T_err", "published")
    right.errorbar(x, T, yerr=dT, fmt="o", ms=3, color=plotting.BLUE, elinewidth=0.7, label="8 × 8 torus, this work")
    right.plot(x, authors, "s", ms=3, mfc="white", color=plotting.INK, label="16 × 4 cylinder, published")
    right.set(xlabel=r"Doping $\delta$", ylabel="Temperature T/t", xlim=(-0.32, 0.33), ylim=(0.18, 0.52))
    right.set_title("Inferred temperature", fontsize=8)
    right.legend(loc="upper center", fontsize=7.5)
    return fig


@plotting.style()
def main(options: Options):
    def read(name):
        text = dict.fromkeys(("panel", "curve", "task", "theory", "id", "observable", "finding", "reason"), str)
        return ex.read_rows(options.folder / name, types=text, default=number)

    rows, lines = read("comparison.csv"), read("tensor_network.csv")
    figures = {name: panels(rows, lines, theory) for name, theory in (("published", None), ("signed", "signed"), ("unsigned", "unsigned"))}
    figures["asymmetry"] = differences(read("asymmetry.csv"))
    figures["thermometer"] = thermometer(options.folder, read("measured.csv"), lines, read("temperatures.csv"))
    for folder in filter(None, (options.assets, options.pdf)):
        folder.mkdir(parents=True, exist_ok=True)
    for name, fig in figures.items():
        stem = f"qiu26_{name}"
        plotting.savefig(fig, options.pdf and options.pdf / f"{stem}.pdf", webp=options.assets / f"{stem}.webp")


if __name__ == "__main__":
    ex.run_cli(Options, main)
