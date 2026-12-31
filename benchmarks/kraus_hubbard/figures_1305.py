"""Fig. 2 of `arXiv:1305.4577` with the shape, places, limits and symbols of the published panels."""

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

from gaussianx import plotting

# Left, upper, right and lower edges of the page and of the frames in points
PAGE = (0, 0, 885.3, 537.3)
PANELS = {  # observable, argument, frame, place of the letter, labels of the horizontal axis, marks of the vertical one
    "a": ("C", "y", (72.2, 15.9, 419.4, 220.2), (37.8, 24.0), ["(0,0)", "(5,0)", "(5,5)", "(0,0)"], [-0.5, 0, 0.5, 1]),
    "b": ("S", "k", (498.5, 19.7, 845.7, 224.0), (474.0, 24.5), ["(0,0)", "(π,0)", "(π,π)", "(0,0)"], [0, 4, 8]),
    "c": ("A", "y", (285.8, 297.6, 641.6, 506.9), (224.6, 305.0), ["(1,2)", "(1,6)", "(1,10)"], [0.1, 0.25]),
}


def draw_fig2(points: pd.DataFrame) -> plt.Figure:
    fig = plotting.page_figure(PAGE, width=6.3)
    for letter, (observable, argument, frame, (x, y), labels, marks) in PANELS.items():
        values = points.loc[points["observable"] == observable, "value"]
        last = len(values) - 1
        ax = plotting.framed_axes(
            fig,
            frame,
            PAGE,
            xlim=(0, last),
            ylim=(marks[0], marks[-1]),
            xticks=np.linspace(0, last, len(labels)),
            yticks=marks,
            xticklabels=labels,
            yticklabels=[f"{mark:g}".replace("-", "\N{MINUS SIGN}") for mark in marks],
        )
        line = ax.plot(range(last + 1), values, "ks", ls=(0, (1.3, 1.5)), lw=1.2, clip_on=False, zorder=3)
        plt.setp(line, ms=3.6, mew=1.2, mfc="none")
        ax.tick_params(axis="x", labelsize=11, pad=6)
        ax.tick_params(axis="y", labelsize=11, pad=2)
        ax.set_ylabel(rf"${observable}(\vec {argument})$", fontsize=12, labelpad=3)
        if letter != "c":
            ax.set_xlabel(rf"$\vec {argument}$", fontsize=12, labelpad=1)
        fig.text(x / PAGE[2], 1 - y / PAGE[3], f"{letter})", family="serif", fontsize=13, ha="right", va="center")
    return fig
