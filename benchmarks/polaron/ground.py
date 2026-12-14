"""LLP benchmarks, 1707.05902 Sec. III. Run with --help for options."""

import argparse
import csv
from pathlib import Path

import jax
import numpy as np
from scipy.optimize import minimize

from flowngs import operator, plotting
from flowngs.models import polaron as llp

GTOL = 1e-8
MAXITER = 1000


def scipy_solve(seed, k, g, ssh):
    return minimize(
        llp.stationary_value_and_grad,
        np.asarray(seed),
        args=(k, g, ssh),
        jac=True,
        method="L-BFGS-B",
        options={"ftol": 1e-14, "gtol": GTOL, "maxiter": MAXITER, "maxls": 80},
    )


def physical(d, value):
    """Independent of the optimizer's stopping criterion."""
    return (
        np.isfinite(d).all()
        and abs(d.energy - value) < 1e-10
        and 0 <= d.Z <= 1 + 1e-10
        and d.n_squeezed >= -1e-10
        and d.rhs_max < 5e-5
        and d.purity_error < 1e-10
    )


def status(success, valid):
    if success and valid:
        return "OK"
    return f"FAILED solver={bool(success)} physical={bool(valid)}"


def solve(n, k, g, ssh, previous=None, *, observe=None):
    H = operator.Polaron(k, g, ssh)
    seeds = {"vacuum": llp.stationary_seed(n)}
    if previous is not None:
        seeds["previous"] = previous
    elif not ssh:
        seeds["atomic"] = llp.stationary_seed(n, atomic_g=g)

    candidates = []
    for name, seed in seeds.items():
        r = scipy_solve(seed, k, g, ssh)
        d = jax.device_get(llp.stationary_diagnostics(r.x, H))
        grad = np.max(abs(r.jac))
        valid = np.isfinite(grad) and np.isfinite(r.x).all() and physical(d, r.fun)
        if observe is not None:
            observe(H, name, seed, r)
        else:
            print(
                f"{n} {'SSH' if ssh else 'Holstein'} g={g:g} k={k:.6g} {name} "
                f"{status(r.success, valid)} E={d.energy:.14g} Z={d.Z:.8g} "
                f"dE={d.energy - r.fun:.3g} grad={grad:.3g} rhs={d.rhs_max:.3g} "
                f"x={d.rhs_x:.3g} p={d.rhs_p:.3g} xp={d.rhs_xp:.3g} "
                f"purity={d.purity_error:.3g} nit={r.nit} nfev={r.nfev} {r.message}",
                flush=True,
            )
        if r.success and valid:
            candidates.append((r, d))
    if len(candidates) != len(seeds):
        raise RuntimeError(f"Not all seeds passed at {n=}, {H}")

    best, d = min(candidates, key=lambda pair: pair[0].fun)
    spread = max(r.fun for r, _ in candidates) - best.fun
    return best.x, [d.energy, d.Z, d.n_squeezed, d.rhs_max, d.purity_error, spread]


@jax.jit
def profile(params, ssh):
    return llp.cloud(*llp.stationary_state(params, ssh))


def scan(n, output, pilot, *, observe=None):
    """Only SciPy selects continuations. An observer sees each named input and result."""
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
                previous, values = solve(n, k, g, ssh, previous, observe=observe)
                key = ["SSH" if ssh else "Holstein", g, k]
                rows.append([*key, *values])
                if output is not None and (ssh, g, k) in [
                    (False, 1.0, 0.0),
                    (False, 1.0, np.pi / 2),
                    (True, 0.5, 0.0),
                    (True, 1.0, 0.88),
                ]:
                    d, G = jax.device_get(profile(previous, ssh))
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
            _, values = solve(n, 0.0, float(g), False, observe=observe)
            rows.append(["Holstein", g, 0.0, *values])
    if not pilot and output is not None:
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
        with jax.enable_x64():
            scan(50 if args.target else 8, args.target, not args.target)
