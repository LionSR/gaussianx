"""Reproduce the two short bonds in Chalopin et al. Fig. 2a and tabulate all settings."""
from hashlib import sha256
from pathlib import Path

import matplotlib as mpl
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from gaussianx import experiment as ex
from gaussianx import plotting

from measurements import HERE, PROFILES

ASSETS = HERE.parents[2] / "docs/assets/benchmarks/hubbard_microscope"
PAPER_SHA = "44fb49477a1d5457237524dbab8b35dda651b1c5c16a79800594c19b225b331d"
METHODS = {
    "exchange": "Spin projection + exchange",
    "tdvp": "One determinant",
    "real20": "Real-time basis",
    "ed": "Exact diagonalization",
}
GREENS = ("#00441b", "#18823d", "#56b567")


class Options(ex.Config):
    paper: Path | None = None
    assets: Path = ASSETS
    pdf: Path | None = None
    check: bool = False


def comparison(data, predictions):
    """Match both directed-distance classes on the original rows before rectification."""
    pairs = data[data.d2.isin([1, 2])].merge(
        predictions, on=["id", "row"], how="outer", validate="one_to_one"
    )
    if len(pairs) != 238 or pairs.isna().any().any():
        raise ValueError("The four calculations must cover the same 238 spin products")
    pairs["observable"] = pairs.d2.map({1: "Axial neighbours", 2: "Diagonal neighbours"})
    pairs["task"] = "chalopin-bonds"
    pairs["err_lo"] = pairs["err_hi"] = pairs.err_ssFlip
    table = pairs.melt(
        id_vars=["task", "id", "row", "observable", "T", "delta", "value", "err_lo", "err_hi"],
        value_vars=list(METHODS), var_name="theory", value_name="prediction"
    )
    table["mc_se"] = table["reason"] = ""
    table["residual"], table["finding"] = ex.compare_intervals(
        table.prediction, table.value, table.err_lo, table.err_hi
    )
    return table.sort_values(["row", "theory"]).reset_index(drop=True)


def axes(fig, left, inset):
    """Match the coordinates of the three main axes and their log-scale insets."""
    if inset:
        rect = (left + 0.102, 0.492, 0.139, 0.327)
    else:
        rect = (left, 0.252, 0.252, 0.594)
    ax = fig.add_axes(rect)
    ax.set_xlim(0.5, 5.5 if inset else 7.4)
    ax.set_xticks([1, 3, 5] if inset else [1, 3, 5, 7])
    ax.set_xticks([2, 4] if inset else [2, 4, 6], minor=True)
    ax.tick_params(which="both", direction="in", length=1.9, width=0.56, pad=2)
    ax.tick_params(which="minor", length=1.1, width=0.45)
    if inset:
        plotting.box_spines(ax, color="black", linewidth=0.59)
        ax.tick_params(which="both", top=True, right=True, labelsize=5.1, pad=1.5)
        ax.set_yscale("log")
        ax.set_ylim(0.007, 0.3)
        ax.set_yticks([0.01, 0.1], labels=["0.01", "0.1"])
        ax.yaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    else:
        ax.set_ylim(-0.02, 0.28)
        ax.set_yticks([0, 0.1, 0.2])
        ax.set_yticks([0.05, 0.15, 0.25], minor=True)
        ax.set_xlabel(r"Distance $|\mathbf{d}|$ (sites)", labelpad=1.2)
        ax.axhline(0, color=".55", lw=0.54, zorder=0)
    return ax


def profile(ax, obs, theory, inset, clipped):
    delta = obs.delta.iloc[0]
    color = GREENS[round(abs(delta) / 0.075)]
    face = 0.4 * np.array(mpl.colors.to_rgb(color)) + 0.6
    ax.errorbar(obs.dist, obs.ssFlip, yerr=obs.err_ssFlip,
                fmt="s" if delta > 0 else "o", ms=2.3 if inset else 2.95,
                mfc=face, mec=color, mew=0.6, ecolor=color, elinewidth=0.57)
    # Only the two short bonds were calculated. Do not extrapolate their slope.
    x = obs.dist.iloc[:2].to_numpy()
    y = theory.loc[obs.row.iloc[:2]].to_numpy() * np.array([-1, 1])
    top = ax.get_ylim()[1]
    ax.plot(x, y, marker="D", ms=2.3 if inset else 3.1, color=color, lw=0.77,
            markeredgecolor="white", mew=0.3, zorder=4)
    high = y > top
    for i in np.flatnonzero(high):
        # Distinct bins can overflow at the same distance. Stack their
        # triangles inward from the frame, leaving the abscissa unchanged.
        offset = -clipped[i] * (3.4 if inset else 4.2)
        shift = mpl.transforms.ScaledTranslation(0, offset / 72, ax.figure.dpi_scale_trans)
        ax.plot(x[i], top, "^", ls="", ms=2.6 if inset else 3.4,
                color=color, clip_on=False, zorder=5, transform=ax.transData + shift)
        clipped[i] += 1
    return high.sum()


@plotting.style()
def figure(data, predictions, method):
    with mpl.rc_context({
        "font.size": 6.25, "axes.labelsize": 6, "axes.edgecolor": "black",
        "axes.labelcolor": "black", "text.color": "black", "axes.linewidth": 0.59,
        "xtick.labelsize": 6.2, "ytick.labelsize": 6.2, "savefig.pad_inches": 0.04,
    }):
        # A GUI window can round the page dimensions to whole screen pixels.
        fig = Figure(figsize=(4.69, 1.62), layout="none")
        fig.text(0.012, 0.897, "a", fontsize=7.6, weight="bold")
        off_scale = 0
        for j, (starts, temp) in enumerate(zip(PROFILES, ("0.27", "0.41", "0.55"), strict=True)):
            left = 0.081 + j * 0.298
            ax, inset = axes(fig, left, False), axes(fig, left, True)
            if j:
                ax.tick_params(labelleft=False)
            else:
                ax.set_ylabel(r"$(-1)^{|\mathbf{d}|^2}\,C_{\mathrm{ss}}^{(2)}(|\mathbf{d}|)$", labelpad=1.2)
            main_clip, inset_clip = [0, 0], [0, 0]
            for start in starts:
                obs = data[data.row.between(start, start + 25)].sort_values("dist")
                if len(obs) != 26 or obs["T"].nunique() != 1 or tuple(obs.d2.iloc[:2]) != (1, 2):
                    raise ValueError(f"Check the released profile starting on line {start}")
                off_scale += profile(ax, obs, predictions[method], False, main_clip)
                profile(inset, obs, predictions[method], True, inset_clip)
            mid = left + 0.126
            fig.add_artist(Line2D([mid], [0.07], transform=fig.transFigure, marker="o",
                                  ms=2.3, color="black"))
            fig.text(mid, 0.002, rf"$T/t\approx {temp}$", ha="center", size=6.7)
        fig.add_artist(mpl.patches.FancyArrowPatch(
            (0.079, 0.07), (0.94, 0.07), arrowstyle="-|>", mutation_scale=5.3,
            lw=0.55, color="black", transform=fig.transFigure))
        scale = fig.add_axes([0.94, 0.30, 0.014, 0.45])
        scale.imshow(np.arange(3)[:, None], origin="lower", aspect="auto",
                     cmap=mpl.colors.ListedColormap(GREENS))
        scale.yaxis.tick_right()
        scale.set_yticks([0, 1, 2], labels=["0%", "7.5%", "15%"])
        scale.tick_params(direction="in", labelsize=5.6, length=1.6, pad=1.5)
        scale.set_xticks([])
        plotting.box_spines(scale, color="black", linewidth=0.58)
        fig.text(0.947, 0.781, r"$|\delta|$", ha="center")
        handles = [Line2D([], [], marker=m, ls="", mfc=".8", mec=".3", ms=3, label=s)
                   for m, s in (("o", "Hole-doped & half-filling"), ("s", "Doublon-doped"))]
        handles.append(Line2D([], [], marker="D", color=".2", lw=0.8, ms=2.6, label=METHODS[method]))
        if off_scale:
            handles.append(Line2D([], [], marker="^", ls="", color=".2", ms=3, label="Off scale"))
        fig.legend(handles=handles, loc="center left", bbox_to_anchor=(0.07, 0.917),
                   ncol=len(handles), fontsize=5.65, columnspacing=1.1, handletextpad=0.5)
        print(f"{method}: {off_scale} of 16 predictions above the main axes")
        return fig


def main(opt: Options):
    data = pd.read_csv(HERE / "measurements.csv")
    pred = pd.read_csv(HERE.parent / "short_range/predictions.csv")
    table = comparison(data, pred)
    output = HERE / "comparison.csv"
    if opt.check:
        pd.testing.assert_frame_equal(pd.read_csv(output, keep_default_na=False), table,
                                      atol=1e-12, rtol=0)
        return
    ex.write_rows(output, table, float_format="%.14g")
    if opt.paper is not None:
        if sha256(opt.paper.read_bytes()).hexdigest() != PAPER_SHA:
            raise ValueError("Expected the arXiv:2412.17801v2 PDF")
        plotting.render_webp(opt.paper, opt.assets / "orig_2412_fig2a.webp", page=3,
                             dpi=432, max_width=1800, crop_box_frac=(52/612, 48/792, 393/612, 169/792))
    if opt.pdf is not None:
        opt.pdf.mkdir(parents=True, exist_ok=True)
    for method in METHODS:
        name = f"chalopin_fig2a_{method}"
        fig = figure(data, pred.set_index("row"), method)
        path = None if opt.pdf is None else opt.pdf / f"{name}.pdf"
        plotting.savefig(fig, path, webp=opt.assets / f"{name}.webp",
                         dpi=432, max_width=1800, close=True)


if __name__ == "__main__":
    ex.run_cli(Options, main)
