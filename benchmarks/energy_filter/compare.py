"""Join every Fig. 4–6 vertex to the independent calculation and render comparisons."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from gaussianx import plotting

HERE = Path(__file__).resolve().parent
WEB = HERE.parents[1] / "docs/assets/benchmarks/lu_2021_filter"
KEY = ["figure", "panel", "delta", "coordinate"]


def match():
    p = pd.read_csv(HERE / "published.csv").rename(columns={"magnetization": "paper"})
    p["coordinate"] = p.coordinate.round(8)
    t = pd.read_csv(HERE / "tails.csv")
    thermal = pd.read_csv(HERE / "ensemble.csv").query("figure==6").copy()
    thermal["panel"] = np.where(thermal.g == 0.3, "a", "b")
    thermal["coordinate"] = thermal.beta
    thermal["delta"] = 1
    ref = pd.concat([t, thermal])[KEY + ["magnetization"]].rename(
        columns={"magnetization": "trace"}
    )
    ref["coordinate"] = ref.coordinate.round(8)
    p = p.merge(ref, on=KEY, how="left", validate="m:1")
    for tag in ("mc", "guard", "refine", "positive"):
        d = pd.concat(pd.read_csv(HERE / f"{tag}{f}.csv") for f in (4, 5, 6))
        d["coordinate"] = d.coordinate.round(8)
        d["kind"] = (
            "mc" if tag == "positive" else np.where(d.cutoff > 0, "cutoff", "mc")
        )
        cols = (
            ["mean", "mcse", "ess"] if tag == "positive" else ["mean", "mcse", "mixed"]
        )
        d = d[KEY + ["kind"] + cols].rename(
            columns={s: tag if s == "mean" else tag + "_" + s for s in cols}
        )
        p = p.merge(d, on=KEY + ["kind"], how="left", validate="1:1")
    assert len(p) == 989 and p.trace.notna().all()
    assert (
        p.mc.notna().sum() == 289
        and p.guard.notna().sum()
        == p.refine.notna().sum()
        == p.positive.notna().sum()
        == 207
    )
    p.to_csv(HERE / "comparison.csv", index=False, float_format="%.12g")
    return p


@plotting.style()
def plot(p):
    fig, axes = plt.subplots(3, 2, figsize=(10, 9), layout="constrained")
    colors = {1: "#145DA0", 4: "#CD5C21"}
    for (f, panel), frame in p.groupby(["figure", "panel"]):
        ax = axes[f - 4, int(panel == "b")]
        for d, part in frame.groupby("delta"):
            col = colors[d]
            for k, series in part.groupby("kind"):
                x = series.coordinate
                if k in ("line", "dotted"):
                    ax.plot(
                        x,
                        series.paper,
                        ls=":" if k == "dotted" else "-",
                        lw=3.5,
                        color=".80",
                        label="Paper line",
                    )
                    ax.plot(
                        x,
                        series.trace,
                        color=col,
                        lw=1.2,
                        label=f"Trace, δ={d}" if f < 6 else "Gibbs trace",
                    )
                else:
                    cut = k == "cutoff"
                    ax.plot(
                        x,
                        series.paper,
                        "s" if cut else "o",
                        ms=5,
                        markeredgewidth=0.8,
                        mfc="none",
                        color=col,
                        label="Paper, cutoff" if cut else "Paper MC",
                    )
                    ax.plot(
                        x,
                        series.mc,
                        "+" if cut else "x",
                        ms=5,
                        color="#009578" if cut else "#B63255",
                        label="MC, cutoff" if cut else "MC, no cutoff",
                    )
                    if not cut:
                        ax.plot(
                            x,
                            series.guard,
                            ".",
                            color="#231942",
                            ms=4,
                            label="MC, guard",
                        )
        g, h = (((1, 2), (2, 1)) if f < 6 else ((0.3, 0.8), (0.4, 0.4)))[panel == "b"]
        ax.set(
            title=f"Fig. {f}{panel}    g = {g}, h = {h}",
            xlabel="Total energy E" if f < 6 else "Inverse temperature β",
            ylabel="Mean occupation",
        )
        ax.grid(axis="y", alpha=0.15)
    entries = {
        label: handle
        for ax in axes.flat
        for handle, label in zip(*ax.get_legend_handles_labels())
    }
    fig.legend(
        entries.values(),
        entries.keys(),
        loc="outside lower center",
        ncols=5,
        fontsize=9,
    )
    fig.savefig(HERE / "magnetization.png", dpi=180)
    plt.close(fig)
    WEB.mkdir(exist_ok=True, parents=True)
    for name in ("filter", "magnetization"):
        with Image.open(HERE / f"{name}.png") as im:
            im.save(WEB / f"{name}.webp", lossless=True)


if __name__ == "__main__":
    p = match()
    plot(p)
    for (f, k), part in p.groupby(["figure", "kind"]):
        print(
            f,
            k,
            len(part),
            {
                v: float(abs(part[v] - part.paper).mean())
                for v in ["trace", "mc", "guard", "refine", "positive"]
                if part[v].notna().all()
            },
        )
