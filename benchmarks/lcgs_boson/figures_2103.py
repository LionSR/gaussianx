"""Figures of `reproduce_2103_05530.py`, drawn from the files of `data_2103/`."""

import math
from collections.abc import Iterator
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import Ellipse

from gaussianx import plotting
from gaussianx.experiment import read_arrays
from gaussianx.plotting import BLUE, GOLD, RUST, TEAL

HBAR, HBAR_PI = r"units of $\sqrt{\hbar}$", r"units of $\sqrt{\hbar\pi}$"


def panels(rows: int, columns: int, width: float, height: float, **options) -> tuple[Figure, np.ndarray]:
    """Boxed axes, each about `width` times `height` inches large."""
    size = (width * columns, height * rows)
    fig, axes = plt.subplots(rows, columns, figsize=size, squeeze=False, layout="constrained", **options)
    for ax in axes.flat:
        plotting.box_spines(ax)
    return fig, axes


def draw_wigner(ax, q, p, W, limits: tuple[float, float], cmap: str = "RdBu", **options):
    extent = (q[0], q[-1], p[0], p[-1])
    low, high = limits
    return ax.imshow(
        W, origin="lower", extent=extent, cmap=cmap, vmin=low, vmax=high, interpolation="bilinear", **options
    )


def wigner_row(u, states: dict[str, np.ndarray], limit: float, unit: str) -> Figure:
    """Wigner functions with the given titles side by side."""
    fig, [axes] = panels(1, len(states), 3.3, 3.4, sharey=True)
    for ax, (title, W) in zip(axes, states.items()):
        image = draw_wigner(ax, u, u, W, (-limit, limit))
        ax.set(title=title, xlabel=f"$q$ ({unit})")
    axes[0].set_ylabel(f"$p$ ({unit})")
    fig.colorbar(image, ax=axes, label="Wigner function", pad=0.01)
    return fig


def number_states(data: dict) -> Figure:
    fig, [[ax]] = panels(1, 1, 5.2, 4.2)
    for n, marker, color in ((1, "+", BLUE), (2, "x", RUST), (3, ".", TEAL)):
        ax.loglog(data["rs"], data[f"n{n}"], marker, color=color, ms=7, label=f"$n = {n}$")
    ax.set(xlabel="Squeezing parameter $r$", ylabel="Infidelity $1 - F$")
    ax.legend()
    return fig


def cat_interference(data: dict) -> Figure:
    fig, axes = panels(2, 3, 3.6, 3.0, sharey=True)
    for i, alpha in enumerate((2, 4, 6)):
        for ax, method in zip(axes[:, i], ("fock", "lcg")):
            image = draw_wigner(
                ax, data[f"q_{i}"], data["p_grid"], data[f"W_{method}_{i}"], (0.0, 0.3), "Blues", aspect="auto"
            )
        axes[0, i].set_title(rf"$\alpha = {alpha}$")
        axes[1, i].set_xlabel(f"$q$ ({HBAR})")
    for row, label in zip(axes, ("Fock space, up to 49 photons", "Sum of Gaussians")):
        row[0].set_ylabel(f"$p$ ({HBAR})")
        fig.colorbar(image, ax=row, label=f"Wigner function\n{label}", pad=0.01)
    return fig


def teleportation(data: dict) -> Figure:
    fig, axes = panels(2, 1, 5.4, 4.3, sharex=True)
    limit, u = np.abs(data["W_lcg"]).max(), data["grid_u"]
    methods = {"W_fock": "Fock space, up to 49 photons", "W_lcg": "Sum of Gaussians"}
    for ax, (name, label) in zip(axes[:, 0], methods.items()):
        image = draw_wigner(ax, u, u, data[name], (-limit, limit))
        ax.set_ylabel(f"$p$ ({HBAR_PI})")
        fig.colorbar(image, ax=ax, label=rf"$\pi\hbar\,W$, {label}")
    axes[0, 0].set_title(r"$\epsilon = 0.01$ (20 dB)")
    axes[1, 0].set_xlabel(f"$q$ ({HBAR_PI})")
    return fig


def example_states(data: dict) -> Figure:
    states = {
        r"(a) $|0^\epsilon\rangle_\mathrm{GKP}$, $\epsilon = 0.1$ (10 dB)": data["W_gkp"],
        r"(b) $|0^\alpha\rangle_\mathrm{cat}$, $\alpha = 2$": data["W_cat"],
        "(c) One photon": data["W_fock"],
    }
    return wigner_row(data["grid"], states, 1.0 / math.pi, HBAR)


def homodyne_samples(data: dict) -> Figure:
    fig, axes = panels(2, 2, 4.6, 3.3)
    titles = {
        "cat": r"$|0^\alpha\rangle_\mathrm{cat}$, $\alpha = 2$",
        "gkp": r"$|0^\epsilon\rangle_\mathrm{GKP}$, $\epsilon = 0.1$ (10 dB)",
    }
    for row, (state, title), unit in zip(axes, titles.items(), (HBAR, HBAR_PI)):
        for ax, x in zip(row, "qp"):
            samples = data[f"{state}_{x}_samp"]
            ax.hist(samples, bins=120, range=(-6, 6), density=True, color=BLUE, alpha=0.5, label="Samples")
            ax.plot(data["xs"], data[f"{state}_{x}_pdf"], color=RUST, lw=1.2, label="Exact")
            ax.set(title=title, xlabel=f"${x}$ ({unit})", ylabel="Probability density")
    axes[0, 1].legend()
    return fig


def inline_squeezing(data: dict) -> Figure:
    fig, [axes] = panels(1, 3, 3.7, 4.1)
    for i, (ax, target, limit) in enumerate(zip(axes, data["r_targets"], (1.7, 5.5, 11.3))):
        for name, center, color, style, marker, label in (
            ("ss", data[f"mu_ss_{i}"], BLUE, "-", "^", "Single shot"),
            ("avg", (0.0, 0.0), TEAL, "--", "*", "Average map"),
            ("id", (0.0, 0.0), RUST, ":", ".", "Ideal"),
        ):
            width, height = 2.0 * np.sqrt(2.0 * np.diag(data[f"S_{name}_{i}"]))  # contour at 1/e of the maximum
            ax.add_patch(Ellipse(center, width, height, fill=False, color=color, ls=style, lw=1.6, label=label))
            ax.plot(*center, marker, color=color)
        ax.set(xlim=(-limit, limit), ylim=(-limit, limit), aspect="equal", xlabel=f"$q$ ({HBAR})")
        ax.set_title(rf"$r_\mathrm{{target}} = {target:g}$")
    axes[0].set_ylabel(f"$p$ ({HBAR})")
    fig.legend(handles=axes[0].patches, loc="outside lower center", ncols=3)
    return fig


GATES = {
    "a": r"$|{+}i^\epsilon\rangle_\mathrm{GKP}$, $\epsilon = 0.1$ (10 dB)",
    "b": r"$r_\mathrm{anc} = 14$ dB, $\eta = 1$",
    "c": r"$r_\mathrm{anc} = 10$ dB, $\eta = 0.98$",
    "d": r"$r_\mathrm{anc} = 6$ dB, $\eta = 0.95$",
}


def phase_gate(data: dict) -> Figure:
    states = {f"({panel}) {title}": data[f"W_{panel}"] for panel, title in GATES.items()}
    return wigner_row(data["grid_u"], states, 1.0 / math.pi, HBAR_PI)


def phase_gate_marginals(data: dict) -> Figure:
    fig, axes = panels(2, 1, 6.2, 3.8)
    for ax, name, x in zip(axes[:, 0], ("qm", "qp"), ("q - p", "q + p")):
        for panel, color, style in (("a", BLUE, "-"), ("b", RUST, "-"), ("d", TEAL, "--")):
            ax.plot(data["u_marg"], data[f"pdf_{name}_{panel}"], color=color, ls=style, label=GATES[panel])
        ax.set(xlabel=f"${x}$ ({HBAR_PI})", ylabel="Probability density")
    axes[0, 0].legend()
    return fig


def cluster_teleportation(data: dict) -> Figure:
    fig, axes = panels(3, 1, 6.2, 3.9, sharex=True)
    quantities = (
        (data["mean_x"], np.linspace(0.72, 1.0, 8), "Mean probability\nof $X = +1$"),
        (np.log10(data["std_x"]), np.linspace(-10.4, -3.2, 10), "Its standard deviation, $\\log_{10}$"),
        (np.log10(data["std_z"]), np.linspace(-2.85, -1.05, 7), "The same for $Z = +1$, $\\log_{10}$"),
    )
    for ax, (values, levels, label) in zip(axes[:, 0], quantities):
        image = ax.contourf(data["losses"], data["sq_dbs"], values, levels=levels, cmap="YlGn", extend="both")
        fig.colorbar(image, ax=ax, ticks=levels, label=label)
        ax.set_ylabel("Squeezing of the ancilla (dB)")
    axes[-1, 0].set_xlabel(r"Loss per optical element $1 - \eta$")
    return fig


def magic_states(data: dict) -> Figure:
    plus = r"$|{+}^\epsilon\rangle_\mathrm{GKP}$"
    states = {
        r"(a) $|M^\epsilon\rangle_\mathrm{GKP}$, $\epsilon = 0.1$ (10 dB)": data["W_a"],
        f"(b) T gate on {plus},\nno phase gate": data["W_b"],
        f"(c) T gate on {plus},\nwith phase gate": data["W_c"],
    }
    return wigner_row(data["grid_u"], states, np.abs(data["W_a"]).max(), HBAR_PI)


def t_gate(data: dict) -> Figure:
    fig, [[ax]] = panels(1, 1, 6.4, 4.4)
    x, label = (data["dbs"], "Squeezing of the magic state (dB)") if "dbs" in data else (
        data["losses"], r"Loss per optical element $1 - \eta$"
    )
    aligned = math.cos(math.pi / 8.0) ** 2
    ideal = [
        ax.axhline(value, color=color, ls="--", lw=1.4, label=name)
        for value, color, name in (
            (aligned, RUST, r"$\cos^2\frac{\pi}{8}$"),
            (0.5, TEAL, r"$\frac{1}{2}$"),
            (1.0 - aligned, BLUE, r"$\sin^2\frac{\pi}{8}$"),
        )
    ]
    # The curves for Y have the opposite parity, so that they approach the lowest line as in the paper.
    readouts = [
        ax.errorbar(x, data[f"{key}_mean"], yerr=data[f"{key}_std"], fmt=marker, color=color, ms=6, label=name)
        for key, name, marker, color in (
            ("X", "$X$", "o", RUST),
            ("Z", "$Z$", "*", TEAL),
            ("Yp", "$Y(q + p)$", "s", BLUE),
            ("Ym", "$Y(q - p)$", "^", GOLD),
        )
    ]
    ax.set(xlabel=label, ylabel="Mean probability of the qubit state 0\n($Y$: of the state 1)")
    fig.legend(handles=[*readouts, *ideal], loc="outside lower center", ncols=4)
    return fig


FIGURES = {
    "fig5_fock_infidelity": (number_states, "fig5_fock_infidelity"),
    "fig7_cat_bs_fock50": (cat_interference, "fig7_cat_bs_fock50"),
    "fig8_gkp_teleport_fock50": (teleportation, "fig8_gkp_teleport_fock50"),
    "fig9_wigner_states": (example_states, "fig9_wigner_states"),
    "fig10_homodyne_sampling": (homodyne_samples, "fig10_homodyne_sampling"),
    "fig11_mb_squeezing": (inline_squeezing, "fig11_mb_squeezing"),
    "fig12_pgate_wigner": (phase_gate, "fig12_fig13_table1_pgate"),
    "fig13_pgate_marginals": (phase_gate_marginals, "fig12_fig13_table1_pgate"),
    "fig14_gkp_teleport_contours": (cluster_teleportation, "fig14_gkp_teleport_contours"),
    "fig15_tgate_wigner": (magic_states, "fig15_tgate_wigner"),
    "fig16_tgate_magic_sweep": (t_gate, "fig16_tgate_magic_sweep"),
    "fig17_tgate_loss": (t_gate, "fig17_tgate_loss"),
}


def draw(folder: Path) -> Iterator[tuple[str, Figure]]:
    """Name and picture of every figure."""
    for name, (figure, file) in FIGURES.items():
        yield name, figure(read_arrays(folder / f"{file}.nc", as_dict=True))
