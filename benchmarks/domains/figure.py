"""Maps of the lowest converged states and their excess over the bulk tangent."""

from pathlib import Path

import pandas as pd
from matplotlib.figure import Figure

from vargaussx import plotting
from vargaussx.observable.coexistence import Tangent

HERE = Path(__file__).parent
CASE = ["size", "filling"]
SHOWN = 20  # The lattice of the published panels.


def bulk():
    """The 50 × 50 common tangent at the same g, ω_b and T."""
    cdw, sc = pd.read_csv(HERE.parent / "coexistence" / "stationary.csv").iloc[:2].iloc
    assert (cdw["branch"], sc["branch"], cdw["mu"]) == ("CDW", "SC", sc["mu"])
    return Tangent(cdw["mu"], cdw["grand_potential"], cdw["filling"], sc["filling"])


def lowest(states):
    """The lowest free energy of each size and filling, with its excess.

    The excess per site times L is an energy per unit length of the lattice
    edge. It includes every finite-size effect, not only an interface.
    """
    line = bulk()
    best = states.loc[states.groupby(CASE)["free_energy"].idxmin()]
    uniform = states[states["seed"] == "uniform"].set_index(CASE)["free_energy"]
    best = best.set_index(CASE)[["seed", "rng", "mu", "free_energy"]]
    filling = best.index.get_level_values("filling")
    excess = best["free_energy"] - line.free_energy(filling)
    return best.assign(
        below_uniform=uniform - best["free_energy"],
        above_tangent=excess,
        above_tangent_times_L=excess * best.index.get_level_values("size"),
        SC_fraction_bulk=filling.map(line.fraction),
    ).reset_index()


@plotting.style()
def plot(best, sites):
    shown = best[best["size"] == SHOWN]
    fig = Figure(figsize=(2.6 * (len(shown) + 1), 5.0))
    axes = fig.subplots(2, len(shown) + 1)
    key = [*CASE, "seed", "rng"]
    maps = sites.merge(shown[key]).assign(pair=lambda f: f["pair"].abs())
    for column, (filling, local) in zip(axes.T, maps.groupby("filling"), strict=False):
        for ax, name, vmax in zip(column, ("density", "pair"), (1, None), strict=True):
            grid = local.pivot(index="y", columns="x", values=name)
            image = ax.imshow(grid, origin="lower", cmap="viridis", vmin=0, vmax=vmax)
            fig.colorbar(image, ax=ax, shrink=0.8)
            ax.set(xticks=[], yticks=[])
        column[0].set_title(rf"$\nu={filling}$, $L={SHOWN}$: density per spin")
        column[1].set_title(r"onsite pair $|\langle c_\downarrow c_\uparrow\rangle|$")
    top, bottom = axes[:, -1]
    for (filling, rows), color in zip(
        best.groupby("filling"), (plotting.BLUE, plotting.RUST), strict=False
    ):
        x = 1 / rows["size"]
        top.plot(x, rows["above_tangent"], "o-", color=color, label=filling)
        bottom.plot(x, rows["below_uniform"], "o-", color=color)
    top.set_title("Above the bulk tangent")
    top.set(xlim=(0, None), ylim=(0, None), ylabel=r"$f-f_{\mathrm{tangent}}$")
    top.legend(title=r"$\nu$")
    bottom.set_title("Below the uniform state")
    bottom.set(xlim=(0, None), ylim=(0, None), xlabel=r"$1/L$", ylabel=r"$f_u-f$")
    plotting.savepdf(fig, HERE / "domains.pdf")


if __name__ == "__main__":
    best = lowest(pd.read_csv(HERE / "states.csv"))
    best.to_csv(HERE / "lowest.csv", index=False, lineterminator="\n")
    plot(best, pd.read_csv(HERE / "sites.csv"))
