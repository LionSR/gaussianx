"""Fixed points of Figs. 8-10: E, m_x, N_perp, squeezing and Kondo clouds."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import tyro

from flowngs import dynamics, plotting
from flowngs.models import impurity as sb

jax.config.update("jax_enable_x64", True)
OUT = Path(__file__).parent
N = 200
SLICES = (0.01, 0.1)
RADIUS = jnp.linspace(0, 100, 201)
KONDO = [(0.1, 0.2), (0.1, -0.2), (1.0, -0.2)]


def purity_error(state):
    _, G = state
    n = G.shape[0] // 2
    sigma = jnp.block(
        [[jnp.zeros((n, n)), jnp.eye(n)], [-jnp.eye(n), jnp.zeros((n, n))]]
    )
    return jnp.max(abs(G @ sigma @ G - sigma))


def save(name, header, rows):
    pd.DataFrame(rows, columns=header.split(",")).to_csv(
        OUT / f"{name}.csv", index=False, lineterminator="\n", float_format="%.11g"
    )


@jax.jit
def equilibrium(model, seed):
    state, steps = sb.stationary(*model, seed)
    E, mx, r, sx = sb.observables(state, *model)
    defect = dynamics.max_abs(sb.imaginary_time_rhs(state, *model))
    return jnp.stack([E, mx, r, defect, purity_error(state), steps]), sx, state[0]


def solve(model):
    k, g, _ = model
    branches = [equilibrium(model, x) for x in (0 * k, g / k)]
    for result, _, _ in branches:
        if not (result[-1] < 3000 and result[3:5].max() < 1e-9):
            raise RuntimeError(f"not converged: {result}")
    return min(branches, key=lambda branch: float(branch[0][0]))


def scan():
    """Write equilibrium.csv, kondo.csv and equilibrium.pdf for Figs. 8-10."""
    alphas = np.linspace(0, 1.2, 25)
    gaps = np.insert(np.linspace(0, 1, 21), 1, 0.01)
    rows = []
    squeezing = []
    for gap in gaps:
        for alpha in alphas:
            vals, sx, _ = solve((*sb.ohmic(N, alpha), gap))
            rows.append([alpha, gap, *np.asarray(vals), float(sx.max())])
            if gap in SLICES:
                squeezing.append(np.asarray(sx))
    data = np.array(rows).reshape(len(gaps), len(alphas), -1)
    print(
        "max N_perp, RHS, purity defect, iterations, peak S_X:",
        data[:, :, 4:].max(axis=(0, 1)),
    )
    save(
        "equilibrium",
        "alpha,Delta,E,mx,N_perp,rhs_inf,purity_inf,iterations,max_SX",
        rows,
    )
    plot(
        alphas,
        gaps,
        data,
        np.split(np.asarray(squeezing), len(SLICES)),
        kondo_profiles(),
    )


def kondo_profiles():
    profiles = []
    for params in KONDO:
        model, _ = sb.kondo(N, *params)
        vals, _, d = solve(model)
        rho = sb.spin_density(d, model[0], RADIUS)
        print(
            params, "Delta, mx, rho(0):", float(model[2]), float(vals[1]), float(rho[0])
        )
        profiles.append(rho)
    table = pd.DataFrame(
        np.asarray(profiles).T,
        index=pd.Index(np.asarray(RADIUS), name="radius"),
        columns=[f"Jperp{a:g}_Jpar{b:g}" for a, b in KONDO],
    )
    table.to_csv(OUT / "kondo.csv", lineterminator="\n", float_format="%.9g")
    return profiles


@plotting.style()
def plot(alphas, gaps, data, squeezing, profiles):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(12.5, 5.8))
    axes = fig.subplots(2, 4)

    def field(ax, y, values, title, ylabel, cmap="Blues"):
        image = ax.pcolormesh(
            alphas, y, values, cmap=cmap, shading="nearest", rasterized=True
        )
        fig.colorbar(image, ax=ax, shrink=0.85)
        ax.set(
            xlabel=r"$\alpha$", ylabel=ylabel, title=title, xticks=[0, 0.4, 0.8, 1.2]
        )

    for i, title in enumerate(("$E$", "$m_x$", r"$N_\perp$")):
        field(
            axes[0, i],
            gaps,
            data[:, :, i + 2],
            title,
            r"$\Delta$",
            "Blues_r" if i == 0 else "Blues",
        )
    ax = axes[0, 3]
    for gap in (*SLICES, 1.0):
        ax.semilogy(
            alphas, data[np.argmin(abs(gaps - gap)), :, 3], label=rf"$\Delta={gap:g}$"
        )
    ax.set(xlabel=r"$\alpha$", title="$m_x$", xticks=[0, 0.4, 0.8, 1.2])
    ax.legend(loc="lower left")
    for ax, a, gap in zip(axes[1], squeezing, SLICES):
        field(ax, np.arange(1, 21) / N, a.T[:20], rf"$S_X$   ·   $\Delta={gap}$", "$k$")
    for (j_perp, j_parallel), rho in zip(KONDO, profiles):
        ax = axes[1, 2] if j_perp == 0.1 else axes[1, 3]
        ax.plot(RADIUS, rho, label=rf"$J_\parallel={j_parallel:g}$")
        ax.set(
            xlabel="Radius $r$",
            title=rf"$\rho^+_{{\rm spin}}$   ·   $J_\perp={j_perp:g}$",
        )
    for ax in axes[1, 2:]:
        ax.legend(loc="lower right")
    plotting.savepdf(fig, OUT / "equilibrium.pdf")


if __name__ == "__main__":
    tyro.cli(scan)
