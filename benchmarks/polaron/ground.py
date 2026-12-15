"""LLP benchmarks, 1707.05902 Sec. III. Run with --help for options."""

from math import isqrt
from pathlib import Path

import jax
import numpy as np
import pandas as pd
import tyro
from scipy.linalg import cho_factor, cho_solve, eigvalsh
from scipy.optimize import minimize

from flowngs import operator, plotting
from flowngs.models import polaron as llp

GTOL = 1e-8
MAXITER = 1000
COLUMNS = ["E", "Z", "n_squeezed", "rhs_max", "purity_error", "hessian_min"]


def scipy_solve(seed, k, g, ssh):
    return minimize(
        llp.stationary_value_and_grad,
        np.asarray(seed),
        args=(k, g, ssh),
        jac=True,
        method="L-BFGS-B",
        options={"ftol": 1e-14, "gtol": GTOL, "maxiter": MAXITER, "maxls": 80},
    )


def polish(x, k, g, ssh, steps=6):
    """Cholesky Newton steps from a quasi-Newton end point.

    L-BFGS-B stops on its energy plateau with a gradient near 1e-7–1e-6, which
    leaves the state undetermined at that gradient over the curvature. Return
    the polished coordinates, the lowest Hessian eigenvalue and the largest
    coordinate shift. The factorization fails at anything but a chart minimum.
    """
    start = x = np.asarray(x)
    for _ in range(steps):
        _, grad = llp.stationary_value_and_grad(x, k, g, ssh)
        hessian = np.asarray(llp.stationary_hessian(x, k, g, ssh))
        step = cho_solve(cho_factor(hessian), np.asarray(grad))
        x = x - step
        if abs(step).max() < 1e-13:
            break
    return x, eigvalsh(hessian, subset_by_index=(0, 0))[0], abs(x - start).max()


def physical(d, value, rhs=5e-5):
    """Independent of the optimizer's stopping criterion."""
    return (
        np.isfinite(d).all()
        and abs(d.energy - value) < 1e-10
        and 0 <= d.Z <= 1 + 1e-10
        and d.n_squeezed >= -1e-10
        and d.rhs_max < rhs
        and d.purity_error < 1e-10
    )


def status(success, valid):
    if success and valid:
        return "OK"
    return f"FAILED solver={bool(success)} physical={bool(valid)}"


def solve(H, seeds, *, observe=None, newton=True):
    """Minimize from every named seed; all must pass before ranking.

    Return the winning chart coordinates, its row and one (name, energy) per
    start. With newton=False the L-BFGS-B end points are kept (large rings,
    where the dense Hessian is not affordable) and `hessian_min` is NaN.
    """
    k, g, ssh = H.k, H.g, H.ssh
    n = (isqrt(9 + 8 * next(iter(seeds.values())).size) - 3) // 2
    candidates = []
    for name, seed in seeds.items():
        r = scipy_solve(seed, k, g, ssh)
        if observe is not None:
            observe(H, name, seed, r)
        x, curvature, shift = r.x, np.nan, 0.0
        if newton:
            x, curvature, shift = polish(r.x, k, g, ssh)
        value, gradient = llp.stationary_value_and_grad(x, k, g, ssh)
        d = jax.device_get(llp.stationary_diagnostics(x, H))
        grad = np.max(abs(gradient))
        valid = (
            np.isfinite(grad)
            and np.isfinite(x).all()
            and physical(d, value, 1e-9 if newton else 5e-5)
        )
        if observe is None:
            print(
                f"{n} {'SSH' if ssh else 'Holstein'} g={g:g} k={k:.6g} {name} "
                f"{status(r.success, valid)} E={d.energy:.14g} Z={d.Z:.10g} "
                f"grad={grad:.3g} rhs={d.rhs_max:.3g} purity={d.purity_error:.3g} "
                f"hessian={curvature:.4g} shift={shift:.3g} "
                f"dE={value - r.fun:.3g} nit={r.nit} {r.message}",
                flush=True,
            )
        if not (r.success and valid):
            raise RuntimeError(f"Seed {name} failed at {n=}, {H}")
        row = [d.energy, d.Z, d.n_squeezed, d.rhs_max, d.purity_error, curvature]
        candidates.append((float(value), name, x, row))
    value, _, best, row = min(candidates, key=lambda c: c[0])
    spread = max(c[0] for c in candidates) - value
    return best, [*row, spread], [(name, e) for e, name, _, _ in candidates]


@jax.jit
def profile(params, ssh):
    return llp.cloud(*llp.stationary_state(params, ssh))


def cloud_rows(key, params, ssh):
    """Conditional moments by signed distance from the electron."""
    d, G = jax.device_get(profile(params, ssh))
    n = d.size // 2
    return [
        [*key, i, d[i % n], d[n + i % n], G[n + i % n, n + i % n]]
        + list(np.roll(G[i % n, :n], n // 2))
        for i in range(-n // 2, n - n // 2)
    ]


def write(output, name, columns, rows):
    # The diagnostics are 0-d arrays, which pandas would not format.
    table = pd.DataFrame(rows, columns=["model", "g", "k", *columns])
    table.set_index("model").astype(float).to_csv(
        output / f"{name}.csv", lineterminator="\n", float_format="%.12g"
    )


def cloud_columns(n):
    return ["i", "x", "p", "var_p", *[f"xx_{j}" for j in range(-n // 2, n - n // 2)]]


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
                seeds = {"vacuum": llp.stationary_seed(n)}
                if previous is not None:
                    seeds["previous"] = previous
                elif not ssh:
                    seeds["atomic"] = llp.stationary_seed(n, atomic_g=g)
                previous, values, _ = solve(
                    operator.Polaron(k, g, ssh), seeds, observe=observe
                )
                key = ["SSH" if ssh else "Holstein", g, k]
                rows.append([*key, *values])
                if output is not None and (ssh, g, k) in [
                    (False, 1.0, 0.0),
                    (False, 1.0, np.pi / 2),
                    (True, 0.5, 0.0),
                    (True, 1.0, 0.88),
                ]:
                    clouds += cloud_rows(key, previous, ssh)
    if not pilot:
        for g in np.arange(1, 17) / 8:
            if g in (0.5, 1.0, 1.5, 2.0):
                continue
            seeds = {
                "vacuum": llp.stationary_seed(n),
                "atomic": llp.stationary_seed(n, atomic_g=float(g)),
            }
            _, values, _ = solve(
                operator.Polaron(0.0, float(g)), seeds, observe=observe
            )
            rows.append(["Holstein", g, 0.0, *values])
    if not pilot and output is not None:
        output.mkdir(exist_ok=True, parents=True)
        write(output, "bands", [*COLUMNS, "seed_spread"], rows)
        write(output, "clouds", cloud_columns(n), clouds)


@plotting.style()
def figure(directory):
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


def main(target: Path | None = None, plot: Path | None = None):
    """Solve the N=8 pilot sectors.

    Args:
        target: Write N=50 scans to this directory instead of the pilot.
        plot: Plot existing CSVs from this directory instead of solving.
    """
    if plot:
        figure(plot)
    else:
        with jax.enable_x64():
            scan(50 if target else 8, target, not target)


if __name__ == "__main__":
    tyro.cli(main)
