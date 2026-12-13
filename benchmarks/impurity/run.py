"""Run from the workspace root with .venv/bin/python -B (see README)."""

import argparse
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

from flowngs import impurity as sb

jax.config.update("jax_enable_x64", True)
OUT = Path(__file__).parent
N = 200
RADIUS = jnp.linspace(0, 100, 201)
KONDO = [(0.1, 0.2), (0.1, -0.2), (1.0, -0.2)]


def purity_error(state):
    _, G = state
    n = G.shape[0] // 2
    sigma = jnp.block(
        [[jnp.zeros((n, n)), jnp.eye(n)], [-jnp.eye(n), jnp.zeros((n, n))]]
    )
    return jnp.max(abs(G @ sigma @ G - sigma))


@partial(jax.jit, static_argnames=("samples", "stride"))
def trajectory(initial, model, samples, stride):
    k, g, Delta = model
    dt = 0.5 / stride

    def sample(y, time):
        # Only the linear force contribution to E is frame dependent.
        d = sb.lab_mean(y[0], k, time)
        E, mx, residual, _ = sb.observables(y, k, jnp.zeros_like(g), Delta)
        E -= g @ d[: k.size] / 2
        return jnp.stack([E, mx, residual]), sb.spin_density(d, k, RADIUS)

    def advance(y, t):
        y = jax.lax.fori_loop(
            0, stride, lambda i, s: sb.rotating_step(s, *model, t + i * dt, dt), y
        )
        return y, sample(y, t + 0.5)

    final, history = jax.lax.scan(advance, initial, 0.5 * jnp.arange(samples))
    return (
        *jax.tree.map(
            lambda a, b: jnp.concatenate((a[None], b)), sample(initial, 0.0), history
        ),
        purity_error(final),
    )


def dynamics(n):
    fig, axes = plt.subplots(2, 3, figsize=(11, 6), layout="constrained")
    rows = []
    for i, label in enumerate([0.1, 0.5, 1.0, 1.2, *KONDO]):
        cloud = isinstance(label, tuple)
        if cloud:
            model, initial = sb.kondo(n, *label)
        else:
            model = (*sb.ohmic(n, label), 0.01)
            initial = (jnp.zeros(2 * n), jnp.eye(2 * n))
        samples = 600 if i == 6 and n == N else 60
        t = np.arange(samples + 1) / 2
        coarse, rho0, _ = trajectory(initial, model, samples, 2)
        fine, rho, error = trajectory(initial, model, samples, 4)
        E, mx, residual = np.asarray(fine).T
        drift = abs(E - E[0]).max()
        dm = float(abs(fine[:, 1] - coarse[:, 1]).max())
        dr = float(abs(rho - rho0).max()) if cloud else 0.0
        print(
            label,
            "energy drift, final purity defect, dm, drho:",
            drift,
            float(error),
            dm,
            dr,
            flush=True,
        )
        if not (error < 1e-8 and drift < 1e-6 and dm < 1e-5 and dr < 1e-5):
            raise RuntimeError("refine timestep")
        if cloud:
            ax = axes[1, i - 4]
            im = ax.pcolormesh(
                RADIUS,
                t,
                rho,
                cmap="RdBu_r",
                vmin=-abs(rho).max(),
                vmax=abs(rho).max(),
                rasterized=True,
            )
            fig.colorbar(im, ax=ax, format="%.3g")
            ax.set(
                xlabel="radius",
                ylabel="t",
                title=rf"$\rho^+_{{\rm spin}}$, $(J_\perp,J_\parallel)={label}$",
            )
            print(
                "rho(0) min/max/end:",
                float(rho[:, 0].min()),
                float(rho[:, 0].max()),
                float(rho[-1, 0]),
            )
        else:
            for ax, series in zip(axes[0], (mx, residual, E - E[0])):
                ax.plot(t, series, label=rf"$\alpha={label}$")
            print("final mx, max N_perp:", mx[-1], residual.max())
        for j, time in enumerate(t):
            params = ["", *label] if cloud else [label, "", ""]
            rows.append(
                [
                    *params,
                    time,
                    E[j],
                    mx[j],
                    residual[j],
                    float(rho[j, 0]) if cloud else "",
                ]
            )
    for ax, title in zip(axes[0], ("$m_x$", r"$N_\perp$", "$E(t)-E(0)$")):
        ax.set(xlabel="t", title=title)
    axes[0, 0].set_yscale("log")
    axes[0, 0].legend()
    fig.suptitle(f"Quench, N = {n}")
    fig.savefig(OUT / f"quench{n}.pdf")
    save(f"quench{n}", "alpha,J_perp,J_parallel,t,E,mx,N_perp,rho_plus_origin", rows)


def save(name, header, rows):
    import csv

    with (OUT / f"{name}.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(header.split(","))
        writer.writerows(
            [[f"{v:.11g}" if v != "" else "" for v in row] for row in rows]
        )


@jax.jit
def equilibrium(model, seed):
    state, steps = sb.stationary(*model, seed)
    E, mx, r, sx = sb.observables(state, *model)
    dx, dG = sb.imaginary_time_rhs(state, *model)
    defect = jnp.maximum(abs(dx).max(), abs(dG).max())
    return jnp.stack([E, mx, r, defect, purity_error(state), steps]), sx, state[0]


def solve(model):
    k, g, _ = model
    branches = [equilibrium(model, x) for x in (0 * k, g / k)]
    for result, _, _ in branches:
        if not (result[-1] < 3000 and result[3:5].max() < 1e-9):
            raise RuntimeError(f"not converged: {result}")
    return min(branches, key=lambda branch: float(branch[0][0]))


def scan():
    alphas = np.linspace(0, 1.2, 25)
    gaps = np.insert(np.linspace(0, 1, 21), 1, 0.01)
    rows = []
    squeezing = []
    fig, axes = plt.subplots(2, 4, figsize=(13, 6), layout="constrained")
    for gap in gaps:
        for alpha in alphas:
            vals, sx, _ = solve((*sb.ohmic(N, alpha), gap))
            rows.append([alpha, gap, *np.asarray(vals), float(sx.max())])
            if gap in (0.01, 0.1):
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
    for ax, a, title in zip(
        axes[0], data.transpose(2, 0, 1)[2:5], ("$E$", "$m_x$", r"$N_\perp$")
    ):
        fig.colorbar(ax.pcolormesh(alphas, gaps, a, shading="nearest"), ax=ax)
        ax.set(xlabel=r"$\alpha$", ylabel=r"$\Delta$", title=title)
    for gap in (0.01, 0.1, 1.0):
        axes[0, 3].semilogy(alphas, data[np.argmin(abs(gaps - gap)), :, 3], label=gap)
    axes[0, 3].set(xlabel=r"$\alpha$", title="$m_x$")
    axes[0, 3].legend(title=r"$\Delta$")
    for ax, a, gap in zip(axes[1], np.split(np.asarray(squeezing), 2), [0.01, 0.1]):
        fig.colorbar(ax.pcolormesh(alphas, np.arange(1, 21) / N, a.T[:20]), ax=ax)
        ax.set(xlabel=r"$\alpha$", ylabel="k", title=rf"$S_X$, $\Delta={gap}$")
    for i, params in enumerate(KONDO):
        model, _ = sb.kondo(N, *params)
        vals, _, d = solve(model)
        rho = sb.spin_density(d, model[0], RADIUS)
        print(
            params, "Delta, mx, rho(0):", float(model[2]), float(vals[1]), float(rho[0])
        )
        axes[1, 2 + (i == 2)].plot(RADIUS, rho, label=str(params))
    for ax in axes[1, 2:]:
        ax.set(xlabel="radius", title=r"$\rho^+_{\rm spin}$")
        ax.legend(fontsize=8)
    fig.savefig(OUT / "equilibrium.pdf")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["scan", "quench", "quick"])
    action = parser.parse_args().action
    if action == "scan":
        scan()
    else:
        dynamics(48 if action == "quick" else N)
