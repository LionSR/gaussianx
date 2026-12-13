"""LLP benchmarks, 1707.05902 Sec. III. Run with --help for options."""

import argparse
import csv
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize

from flowngs import bosons, plotting
from flowngs import polaron as llp

jax.config.update("jax_enable_x64", True)
objective = jax.jit(jax.value_and_grad(llp.stationary_energy))


@jax.jit
def diagnostics(params, k, g, ssh):
    d, G = llp.stationary_state(params, ssh)
    E, h, H = llp.fields(d, G, k, g, ssh)
    residual = jnp.maximum(
        jnp.max(abs(G @ h)), jnp.max(abs(bosons.imaginary_time_rhs(G, H)))
    )
    sigma = (
        jnp.roll(jnp.eye(d.size), d.size // 2, axis=1).at[d.size // 2 :].multiply(-1)
    )
    purity = jnp.max(abs(G @ sigma @ G - sigma))
    return (
        E,
        llp.residue(d, G),
        (G.trace() - d.size) / 4,
        residual,
        purity,
    ), llp.cloud(d, G)


def solve(n, k, g, ssh, previous=None):
    seeds = [np.zeros(n * (n + 3) // 2)]
    if previous is not None:
        seeds.append(previous)
    elif not ssh:
        atomic = seeds[0].copy()
        atomic[:n] = -4 * g / np.sqrt(n)
        seeds.append(atomic)
    results = [
        minimize(
            objective,
            seed,
            args=(k, g, ssh),
            jac=True,
            method="L-BFGS-B",
            options={"ftol": 1e-14, "gtol": 1e-8, "maxiter": 1000, "maxls": 80},
        )
        for seed in seeds
    ]
    result = min(results, key=lambda res: res.fun)
    values, cloud = diagnostics(result.x, k, g, ssh)
    E, Z, squeeze, residual, purity = map(float, values)
    if (
        not result.success
        or not abs(E - result.fun) < 1e-10
        or not residual < 5e-5
        or not purity < 1e-10
    ):
        raise RuntimeError(n, k, g, ssh, result.message, E, residual, purity)
    print(
        f"{n:2d} {'SSH' if ssh else 'Holstein':8} g={g:5.2f} k={k:6.3f} E={E:12.8f} Z={Z:10.7f} rhs={residual:.2g}",
        flush=True,
    )
    return (
        result.x,
        [E, Z, squeeze, residual, purity, max(r.fun for r in results) - E],
        tuple(map(np.asarray, cloud)),
    )


def scan(n, output, pilot):
    rows, clouds = [], []
    for ssh in (False, True):
        for g in [1.0] if pilot else [0.5, 1.0, 1.5, 2.0]:
            previous = None
            momenta = (
                [0.0, 0.88]
                if pilot or (ssh and g > 1)
                else [0.0, np.pi / 4, 0.88, np.pi / 2, 3 * np.pi / 4, np.pi]
            )
            for k in momenta:
                previous, values, (d, G) = solve(n, k, g, ssh, previous)
                key = ["SSH" if ssh else "Holstein", g, k]
                rows.append([*key, *values])
                if (ssh, g, k) in [
                    (False, 1.0, 0.0),
                    (False, 1.0, np.pi / 2),
                    (True, 0.5, 0.0),
                    (True, 1.0, 0.88),
                ]:
                    for i in range(-n // 2, n - n // 2):
                        j = i % n
                        clouds.append(
                            [
                                *key,
                                i,
                                d[j],
                                d[n + j],
                                G[n + j, n + j],
                                *np.roll(G[j, :n], n // 2),
                            ]
                        )
    if not pilot:
        for g in np.arange(1, 17) / 8:
            if g in (0.5, 1.0, 1.5, 2.0):
                continue
            _, values, _ = solve(n, 0.0, float(g), False)
            rows.append(["Holstein", g, 0.0, *values])
        output.mkdir(exist_ok=True, parents=True)
        for name, columns, data in [
            (
                "bands",
                ["E", "Z", "n_squeezed", "rhs_max", "purity_error", "seed_spread"],
                rows,
            ),
            (
                "clouds",
                [
                    "i",
                    "x",
                    "p",
                    "var_p",
                    *[f"xx_{j}" for j in range(-n // 2, n - n // 2)],
                ],
                clouds,
            ),
        ]:
            with (output / f"{name}.csv").open("w", newline="") as stream:
                writer = csv.writer(stream, lineterminator="\n")
                writer.writerow(["model", "g", "k", *columns])
                for model, *row in data:
                    writer.writerow([model, *[f"{x:.12g}" for x in row]])


@plotting.style()
def plot(directory):
    """Summary of the sampled sectors and the four spatial profiles."""
    from matplotlib.figure import Figure

    bands = np.genfromtxt(
        directory / "bands.csv", delimiter=",", names=True, dtype=None, encoding="utf8"
    )
    clouds = np.genfromtxt(
        directory / "clouds.csv", delimiter=",", skip_header=1, usecols=range(1, 57)
    )
    fig = Figure(figsize=(11, 9))
    axes = fig.subplots(4, 4)
    for col, model in enumerate(["Holstein", "SSH"]):
        data = bands[bands["model"] == model]
        energy, residue = axes[0, 2 * col : 2 * col + 2]
        for g, marker in zip([0.5, 1.0, 1.5, 2.0], "os^D"):
            b = data[data["g"] == g]
            k = b["k"] / np.pi
            (line,) = energy.plot(k, b["E"], marker=marker)
            residue.semilogy(k, b["Z"], marker=marker)
            energy.annotate(
                rf"$g={g:g}$",
                (k[-1], b["E"][-1]),
                xytext=(5, 0),
                textcoords="offset points",
                va="center",
                fontsize=8,
                color=line.get_color(),
            )
        energy.set(
            title=f"{model}   ·   $E$",
            xlabel=r"$k/\pi$",
            xlim=(-0.04, 1.31),
            xticks=[0, 0.5, 1],
        )
        residue.set(title=f"{model}   ·   $Z$", xlabel=r"$k/\pi$", xticks=[0, 0.5, 1])
        if model == "SSH":
            residue.minorticks_off()
            residue.set_yticks([0.05, 0.1, 0.2, 0.5])
            residue.yaxis.set_major_formatter("{x:g}")

    b = np.sort(bands[(bands["model"] == "Holstein") & (bands["k"] == 0)], order="g")
    for ax, y in zip(axes[1, :2], ["E", "Z"]):
        ax.plot(b["g"], b[y], "o-")
        ax.set(title=f"Holstein   ·   ${y}(0)$", xlabel="$g$", xticks=[0.5, 1, 1.5, 2])
    for ax in axes[1, 2:]:
        ax.axis("off")
    axes[1, 2].text(
        0,
        0.5,
        "LLP, pure Gaussian   ·   $N=50$, $\\omega=0.5$\n"
        "Markers show optimized sectors; lines guide the eye.\n\n"
        "Below: displacement and momentum profiles, then\n"
        "connected $xx$ covariance minus vacuum (individual scales).",
        va="center",
        linespacing=1.5,
        in_layout=False,
    )
    for col, profile in enumerate(np.split(clouds, 4)):
        g, k = profile[0, :2]
        ax = axes[2, col]
        ax.plot(profile[:, 2], profile[:, 3], label="$x$")
        ax.plot(profile[:, 2], profile[:, 4], label="$p$")
        model = "Holstein" if col < 2 else "SSH"
        ax.set(
            title=f"{model}   ·   $g={g:g},\\ k={k:.3g}$",
            xlim=(-10, 10),
            xlabel="Distance $i$",
        )
        if col == 0:
            ax.legend(loc="lower right")
        ax = axes[3, col]
        xx = profile[:, 6:] - np.eye(50)
        image = ax.imshow(
            xx[15:36, 15:36],
            extent=(-10.5, 10.5, -10.5, 10.5),
            origin="lower",
            **plotting.signed_colors(),
        )
        ax.set(
            xlabel="Distance $j$",
            ylabel="Distance $i$",
            xticks=[-10, 0, 10],
            yticks=[-10, 0, 10],
        )
        fig.colorbar(image, ax=ax, shrink=0.8)
    plotting.savepdf(fig, directory / "ground.pdf")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--target",
        type=Path,
        help="write N=50 scans to this directory (default: N=8 pilot only)",
    )
    parser.add_argument(
        "--plot",
        type=Path,
        help="plot existing CSVs from this directory instead of solving",
    )
    args = parser.parse_args()
    if args.plot:
        plot(args.plot)
    else:
        scan(50 if args.target else 8, args.target, not args.target)
