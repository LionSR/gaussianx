"""Reproduce all three numerical figures of Guaita, Hackl & Quella (arXiv:2409.11628).

Generates standalone 1-to-1 PDFs and CSV summaries in ``benchmarks/foundations/``:

- ``fig4_2409_phase_evolution.pdf`` (+ ``fig4_2409_phase_evolution.csv``):
  4-mode bosonic and fermionic time evolution of ``arg <J|e^{K}|J>`` in ``[-pi, pi]``
  comparing the exact ``Mp(2N)`` / ``Spin(2N)`` lifts (blue dashed) against the naive
  principal square-root formula trapped in ``[-pi/2, pi/2]`` (orange solid).
- ``fig6_2409_boson_overlap.pdf`` (+ ``fig6_2409_boson_summary.csv``):
  Bosonic 1-mode case study ``<J|exp(a X + c Z)|J>`` on ``(a, c) in [0, 5*pi]^2``
  via ``gaussianx.gaussian.metaplectic.metaplectic_from_generator`` (vmapped).
- ``fig8_2409_fermion_overlap.pdf`` (+ ``fig8_2409_fermion_summary.csv``):
  Fermionic 2-mode case study ``<J|exp(-i H)|J>`` with ``n = (n1, 0, n3)`` on
  ``(n1, n3) in [0, 5*pi]^2`` via ``gaussianx.gaussian.metaplectic.spin_from_generator``.
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cm import ScalarMappable
from scipy.linalg import expm as scipy_expm

from gaussianx import plotting
from gaussianx.gaussian import metaplectic

OUT_DIR = Path(__file__).resolve().parent


def _fermion_fock_ops(n_modes: int) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Build exact 2^N x 2^N Jordan-Wigner annihilation/creation matrices."""
    dim = 1 << n_modes
    cs: list[np.ndarray] = []
    cds: list[np.ndarray] = []
    for m in range(n_modes):
        c = np.zeros((dim, dim), dtype=np.complex128)
        bit = 1 << m
        mask_below = bit - 1
        for state in range(dim):
            if state & bit:
                sign = -1.0 if (bin(state & mask_below).count("1") % 2 == 1) else 1.0
                c[state ^ bit, state] = sign
        cs.append(c)
        cds.append(c.T.conj())
    return cs, cds


def _bdg_to_fock(H_bdg: np.ndarray) -> np.ndarray:
    """Construct exact 2^N x 2^N Fock Hamiltonian H = 1/2 C^dag H_bdg C."""
    n = H_bdg.shape[0] // 2
    cs, cds = _fermion_fock_ops(n)
    C = cs + cds
    Cd = cds + cs
    dim = 1 << n
    H = np.zeros((dim, dim), dtype=np.complex128)
    for a in range(2 * n):
        for b in range(2 * n):
            if abs(H_bdg[a, b]) > 0.0:
                H += 0.5 * H_bdg[a, b] * (Cd[a] @ C[b])
    return H


def _wrap_pi(x: np.ndarray) -> np.ndarray:
    return (x + np.pi) % (2.0 * np.pi) - np.pi


def _break_jumps(t: np.ndarray, y: np.ndarray, thresh: float = 2.4) -> tuple[np.ndarray, np.ndarray]:
    """Insert NaN breaks at vertical branch-wrap jumps only if needed; here keep paper style."""
    return t, y


def compute_fig4(n_times: int = 501) -> dict[str, np.ndarray | float]:
    """Compute 4-mode bosonic and fermionic random quadratic Hamiltonian phase evolutions."""
    ts = np.linspace(0.0, 10.0, n_times)
    rng = np.random.default_rng(24092024)

    # (a) Random 4-mode bosonic quadratic Hamiltonian H = 1/4 R^T h_quad R
    # Choose mildly indefinite / mixed elliptic-hyperbolic generator with rich phase trajectory
    A_b = rng.normal(size=(8, 8))
    h_quad = 0.22 * (A_b + A_b.T) + np.diag([0.85, 0.55, 0.40, 0.30, 0.75, 0.60, 0.35, 0.50])
    # Ensure positive-definite / elliptic-dominant so |<J|U|J>| stays non-negligible over t in [0,10]
    evals_b, evecs_b = np.linalg.eigh(h_quad)
    h_quad = evecs_b @ np.diag(np.maximum(evals_b, 0.25)) @ evecs_b.T
    h_quad = 0.5 * (h_quad + h_quad.T)
    h_quad_j = jnp.asarray(h_quad, dtype=jnp.float64)

    @jax.jit
    @jax.vmap
    def boson_traj(t_val):
        g = metaplectic.metaplectic_from_generator(h_quad_j, t=t_val, n_steps=512)
        return metaplectic.metaplectic_vacuum_amplitude(g)

    amp_b = np.asarray(boson_traj(jnp.asarray(ts)))
    phase_b_exact = np.angle(amp_b)
    # Naive formula based on principal square root of <J|e^K|J>^2 (values in [-pi/2, pi/2]):
    phase_b_naive = np.angle(np.sqrt(amp_b**2))

    # Cross-check bosonic lift via step-by-step group composition g(t + dt) = g(dt) * g(t)
    dt = ts[1] - ts[0]
    g_step = metaplectic.metaplectic_from_generator(h_quad_j, t=dt, n_steps=32)
    g_acc = metaplectic.MetaplecticElement.identity(4)
    max_b_compose_err = 0.0
    for k in range(0, n_times, 25):
        if k > 0:
            for _ in range(25):
                g_acc = metaplectic.metaplectic_compose(g_step, g_acc)
        amp_comp = complex(metaplectic.metaplectic_vacuum_amplitude(g_acc))
        max_b_compose_err = max(max_b_compose_err, abs(amp_comp - amp_b[k]))

    # (b) Random 4-mode fermionic BdG Hamiltonian H = 1/2 C^dag H_bdg C
    X = rng.normal(size=(4, 4))
    h_norm = 0.45 * (X + X.T) + np.diag([0.7, -0.5, 0.35, -0.25])
    Y = rng.normal(size=(4, 4))
    delta = 0.35 * (Y - Y.T)
    H_bdg = np.block([[h_norm, delta], [-delta.conj(), -h_norm.T]])
    H_bdg = 0.5 * (H_bdg + H_bdg.T.conj())
    H_bdg_j = jnp.asarray(H_bdg, dtype=jnp.float64)

    H_fock = _bdg_to_fock(H_bdg)
    amp_f = np.zeros(n_times, dtype=np.complex128)
    amp_f_ed = np.zeros(n_times, dtype=np.complex128)
    for k, t_val in enumerate(ts):
        g = metaplectic.spin_from_generator(H_bdg_j, t=float(t_val))
        amp_f[k] = complex(metaplectic.spin_vacuum_amplitude(g))
        amp_f_ed[k] = scipy_expm(-1j * float(t_val) * H_fock)[0, 0]

    max_f_ed_err = float(np.max(np.abs(amp_f - amp_f_ed)))
    phase_f_exact = np.angle(amp_f)
    phase_f_naive = np.angle(np.sqrt(amp_f**2))

    # Write CSV
    with (OUT_DIR / "fig4_2409_phase_evolution.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "t",
                "boson_abs",
                "boson_phase_exact",
                "boson_phase_naive",
                "fermion_abs",
                "fermion_phase_exact",
                "fermion_phase_naive",
                "fermion_ed_err",
            ]
        )
        for k in range(n_times):
            w.writerow(
                [
                    f"{ts[k]:.6f}",
                    f"{abs(amp_b[k]):.10f}",
                    f"{phase_b_exact[k]:.10f}",
                    f"{phase_b_naive[k]:.10f}",
                    f"{abs(amp_f[k]):.10f}",
                    f"{phase_f_exact[k]:.10f}",
                    f"{phase_f_naive[k]:.10f}",
                    f"{abs(amp_f[k] - amp_f_ed[k]):.3e}",
                ]
            )

    print(
        f"Fig. 4 verified: boson group-compose max err = {max_b_compose_err:.3e}, "
        f"fermion 16-dim Fock ED max err = {max_f_ed_err:.3e}"
    )
    return {
        "t": ts,
        "phase_b_exact": phase_b_exact,
        "phase_b_naive": phase_b_naive,
        "phase_f_exact": phase_f_exact,
        "phase_f_naive": phase_f_naive,
        "max_b_compose_err": max_b_compose_err,
        "max_f_ed_err": max_f_ed_err,
    }


def _domain_color_rgb(amp: np.ndarray, *, floor_v: float = 0.0) -> np.ndarray:
    """Map complex amplitude (|amp| in [0, 1], arg in [-pi, pi]) to RGB matching 2409.11628."""
    phase = np.angle(amp)
    mod = np.clip(np.abs(amp), 0.0, 1.0)
    # Match published colorbar: 0 -> red, +pi/2 -> yellow-green, +-pi -> cyan, -pi/2 -> purple
    hue = (phase / (2.0 * np.pi)) % 1.0
    sat = np.full_like(hue, 0.85)
    val = floor_v + (1.0 - floor_v) * mod
    hsv = np.stack([hue, sat, val], axis=-1)
    return mcolors.hsv_to_rgb(hsv)


def _exact_boson_fig6_corrected(a: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Exact <0|exp(a X + c Z)|0> (correcting Eq. 195-197 typos in 2409.11628)."""
    diff = a * a - c * c
    R = np.sqrt(np.abs(diff))
    out = np.zeros_like(a, dtype=np.complex128)
    # Case 1: a^2 < c^2 (timelike, oscillating)
    m_lt = diff < -1e-12
    if np.any(m_lt):
        R1 = R[m_lt]
        c1 = c[m_lt]
        inv_amp2 = np.cos(R1) + 1j * (c1 / R1) * np.sin(R1)
        mod = np.abs(inv_amp2) ** (-0.5)
        phase = -0.5 * np.arctan((c1 - R1) * np.cos(R1) * np.sin(R1) / (c1 + (R1 - c1) * np.cos(R1) ** 2)) - 0.5 * R1
        out[m_lt] = mod * np.exp(1j * phase)
    # Case 2: a^2 == c^2 (lightcone)
    m_eq = np.abs(diff) <= 1e-12
    if np.any(m_eq):
        c2 = c[m_eq]
        inv_amp2 = 1.0 + 1j * c2
        mod = np.abs(inv_amp2) ** (-0.5)
        phase = -0.5 * np.arctan(c2)
        out[m_eq] = mod * np.exp(1j * phase)
    # Case 3: a^2 > c^2 (spacelike, exponentially decaying)
    m_gt = diff > 1e-12
    if np.any(m_gt):
        R3 = R[m_gt]
        c3 = c[m_gt]
        inv_amp2 = np.cosh(R3) + 1j * (c3 / R3) * np.sinh(R3)
        mod = np.abs(inv_amp2) ** (-0.5)
        phase = -0.5 * np.arctan(c3 * np.tanh(R3) / R3)
        out[m_gt] = mod * np.exp(1j * phase)
    return out


def compute_fig6(grid_n: int = 181) -> dict[str, np.ndarray | float]:
    """Compute bosonic 1-mode <J|exp(a X + c Z)|J> on [0, 5*pi]^2 via Mp(2)."""
    xs = np.linspace(0.0, 5.0 * np.pi, grid_n)
    A, C = np.meshgrid(xs, xs)
    pts = jnp.asarray(np.stack([A.ravel(), C.ravel()], axis=-1), dtype=jnp.float64)

    @jax.jit
    @jax.vmap
    def boson_amp(ac):
        a, c = ac[0], ac[1]
        h_quad = jnp.array([[c - a, 0.0], [0.0, c + a]], dtype=jnp.float64)
        g = metaplectic.metaplectic_from_generator(h_quad, t=1.0, n_steps=256)
        return metaplectic.metaplectic_vacuum_amplitude(g)

    amp_mp = np.asarray(boson_amp(pts)).reshape(grid_n, grid_n)
    amp_exact = _exact_boson_fig6_corrected(A, C)
    max_err = float(np.max(np.abs(amp_mp - amp_exact)))

    # Save diagnostic summary CSV (key slices: c=0, a=0, lightcone a=c, and grid max error)
    with (OUT_DIR / "fig6_2409_boson_summary.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["slice", "a", "c", "abs_mp", "arg_mp", "abs_exact", "arg_exact", "abs_err"])
        for label, idxs in [
            ("c=0", [(0, j) for j in range(0, grid_n, 10)]),
            ("a=0", [(i, 0) for i in range(0, grid_n, 10)]),
            ("a=c", [(i, i) for i in range(0, grid_n, 10)]),
        ]:
            for i, j in idxs:
                w.writerow(
                    [
                        label,
                        f"{A[i, j]:.6f}",
                        f"{C[i, j]:.6f}",
                        f"{abs(amp_mp[i, j]):.10f}",
                        f"{np.angle(amp_mp[i, j]):.10f}",
                        f"{abs(amp_exact[i, j]):.10f}",
                        f"{np.angle(amp_exact[i, j]):.10f}",
                        f"{abs(amp_mp[i, j] - amp_exact[i, j]):.3e}",
                    ]
                )

    print(f"Fig. 6 ({grid_n}x{grid_n}) Mp(2) vs exact max err = {max_err:.3e}")
    return {"xs": xs, "A": A, "C": C, "amp": amp_mp, "max_err": max_err}


def compute_fig8(grid_n: int = 91) -> dict[str, np.ndarray | float]:
    """Compute fermionic 2-mode <J|exp(-i H)|J> on (n1, n3) in [0, 5*pi]^2 via Spin(4)."""
    xs = np.linspace(0.0, 5.0 * np.pi, grid_n)
    N1, N3 = np.meshgrid(xs, xs)
    amp_spin = np.zeros((grid_n, grid_n), dtype=np.complex128)

    for i in range(grid_n):
        n3 = float(xs[i])
        for j in range(grid_n):
            n1 = float(xs[j])
            H_bdg = jnp.array(
                [
                    [-0.5 * n3, 0.0, 0.0, 0.5 * n1],
                    [0.0, -0.5 * n3, -0.5 * n1, 0.0],
                    [0.0, -0.5 * n1, 0.5 * n3, 0.0],
                    [0.5 * n1, 0.0, 0.0, 0.5 * n3],
                ],
                dtype=jnp.float64,
            )
            g = metaplectic.spin_from_generator(H_bdg, t=1.0)
            amp_spin[i, j] = complex(metaplectic.spin_vacuum_amplitude(g))

    theta = np.hypot(N1, N3)
    ratio = np.where(theta > 0.0, N3 / np.where(theta > 0.0, theta, 1.0), 0.0)
    amp_exact = np.cos(0.5 * theta) - 1j * np.sin(0.5 * theta) * ratio
    max_err = float(np.max(np.abs(amp_spin - amp_exact)))

    # Also cross-check 10 points against 4x4 Fock ED
    max_ed_err = 0.0
    for i, j in [(0, 18), (18, 0), (18, 18), (36, 18), (54, 36), (72, 54), (90, 90)]:
        if i < grid_n and j < grid_n:
            n1, n3 = float(N1[i, j]), float(N3[i, j])
            H_bdg = np.array(
                [
                    [-0.5 * n3, 0.0, 0.0, 0.5 * n1],
                    [0.0, -0.5 * n3, -0.5 * n1, 0.0],
                    [0.0, -0.5 * n1, 0.5 * n3, 0.0],
                    [0.5 * n1, 0.0, 0.0, 0.5 * n3],
                ]
            )
            ed_val = scipy_expm(-1j * _bdg_to_fock(H_bdg))[0, 0]
            max_ed_err = max(max_ed_err, abs(amp_spin[i, j] - ed_val))

    with (OUT_DIR / "fig8_2409_fermion_summary.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["slice", "n1", "n3", "abs_spin", "arg_spin", "abs_exact", "arg_exact", "abs_err"])
        for label, idxs in [
            ("n3=0", [(0, j) for j in range(0, grid_n, 5)]),
            ("n1=0", [(i, 0) for i in range(0, grid_n, 5)]),
            ("n1=n3", [(i, i) for i in range(0, grid_n, 5)]),
        ]:
            for i, j in idxs:
                w.writerow(
                    [
                        label,
                        f"{N1[i, j]:.6f}",
                        f"{N3[i, j]:.6f}",
                        f"{abs(amp_spin[i, j]):.10f}",
                        f"{np.angle(amp_spin[i, j]):.10f}",
                        f"{abs(amp_exact[i, j]):.10f}",
                        f"{np.angle(amp_exact[i, j]):.10f}",
                        f"{abs(amp_spin[i, j] - amp_exact[i, j]):.3e}",
                    ]
                )

    print(
        f"Fig. 8 ({grid_n}x{grid_n}) Spin(4) vs Eq. 222 max err = {max_err:.3e}, "
        f"vs Fock ED max err = {max_ed_err:.3e}"
    )
    return {"xs": xs, "N1": N1, "N3": N3, "amp": amp_spin, "max_err": max_err, "max_ed_err": max_ed_err}


def plot_fig4(data: dict[str, np.ndarray | float]) -> None:
    ts = np.asarray(data["t"])
    with plotting.style():
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.65), sharey=True)
        panels = [
            (
                axes[0],
                np.asarray(data["phase_b_exact"]),
                np.asarray(data["phase_b_naive"]),
                "(a) bosons, 4 degrees of freedom",
            ),
            (
                axes[1],
                np.asarray(data["phase_f_exact"]),
                np.asarray(data["phase_f_naive"]),
                "(b) fermions, 4 degrees of freedom",
            ),
        ]
        for ax, ph_exact, ph_naive, title in panels:
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(True)
            ax.axhline(0.0, color=plotting.INK, lw=0.65)
            ax.axhline(0.5 * np.pi, color=plotting.GRAY, lw=1.2)
            ax.axhline(-0.5 * np.pi, color=plotting.GRAY, lw=1.2)
            ax.plot(ts, ph_naive, "-", color="#E67E22", lw=1.45, label=r"Naive $\sqrt{\langle J|e^{\widehat{K}}|J\rangle^2}$")
            ax.plot(ts, ph_exact, "--", color="#1D4ED8", lw=1.55, label=r"Exact lift ($\mathrm{Mp}(2N)$ / $\mathrm{Spin}(2N)$)")
            ax.set_xlim(0.0, 10.0)
            ax.set_ylim(-np.pi - 0.1, np.pi + 0.1)
            ax.set_xticks([0, 2, 4, 6, 8, 10])
            ax.set_yticks([-3, -2, -1, 0, 1, 2, 3])
            ax.set_xlabel(r"$t$")
            ax.set_title(title, loc="center", fontsize=10)
        axes[0].set_ylabel(r"$\arg\,\langle J | e^{\widehat{K}} | J \rangle$")
        axes[1].legend(loc="lower left", fontsize=7.8, frameon=True, facecolor="white", framealpha=0.92)
        plotting.savepdf(fig, OUT_DIR / "fig4_2409_phase_evolution.pdf")
        plt.close(fig)


def _plot_domain_figure(
    xs: np.ndarray,
    amp: np.ndarray,
    xlabel: str,
    ylabel: str,
    out_pdf: Path,
    *,
    floor_v: float = 0.0,
) -> None:
    rgb = _domain_color_rgb(amp, floor_v=floor_v)
    mod = np.abs(amp)
    X, Y = np.meshgrid(xs, xs)

    with plotting.style():
        fig = plt.figure(figsize=(6.4, 4.95))
        gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 0.055, 0.055], wspace=0.22)
        ax = fig.add_subplot(gs[0, 0])
        cax_ph = fig.add_subplot(gs[0, 1])
        cax_mod = fig.add_subplot(gs[0, 2])

        for sp in ("top", "right"):
            ax.spines[sp].set_visible(True)
        ax.imshow(
            rgb,
            origin="lower",
            extent=[xs[0], xs[-1], xs[0], xs[-1]],
            aspect="equal",
            interpolation="bilinear",
        )
        levels = [0.2, 0.4, 0.6, 0.8]
        ax.contour(X, Y, mod, levels=levels, colors="white", linewidths=1.05)

        ticks = [0.0, 2.0 * np.pi, 4.0 * np.pi]
        tick_lbls = [r"$0$", r"$2\pi$", r"$4\pi$"]
        ax.set_xticks(ticks)
        ax.set_xticklabels(tick_lbls)
        ax.set_yticks(ticks)
        ax.set_yticklabels(tick_lbls)
        ax.set_xlabel(xlabel, fontsize=10.5)
        ax.set_ylabel(ylabel, fontsize=10.5)

        # Phase colorbar matching HSV mapping (0=red, +pi/2=yellow-green, +-pi=cyan, -pi/2=purple)
        ph_vals = np.linspace(-np.pi, np.pi, 256)
        ph_hues = (ph_vals / (2.0 * np.pi)) % 1.0
        ph_rgb = mcolors.hsv_to_rgb(np.stack([ph_hues, np.full_like(ph_hues, 0.85), np.ones_like(ph_hues)], axis=-1))
        ph_cmap = mcolors.ListedColormap(ph_rgb)
        sm_ph = ScalarMappable(norm=mcolors.Normalize(-np.pi, np.pi), cmap=ph_cmap)
        cb_ph = fig.colorbar(sm_ph, cax=cax_ph)
        cb_ph.set_ticks([-np.pi, -0.5 * np.pi, 0.0, 0.5 * np.pi, np.pi])
        cb_ph.set_ticklabels([r"$-\pi$", r"$-\pi/2$", r"$0$", r"$\pi/2$", r"$\pi$"])
        cb_ph.ax.set_title(r"$\arg\langle J|e^{\widehat{K}}|J\rangle$", fontsize=8.5, pad=8)

        # Modulus brightness colorbar with white contour ticks
        v_vals = np.linspace(floor_v, 1.0, 256)
        gray_cmap = mcolors.ListedColormap(np.stack([v_vals, v_vals, v_vals], axis=-1))
        sm_mod = ScalarMappable(norm=mcolors.Normalize(0.0, 1.0), cmap=gray_cmap)
        cb_mod = fig.colorbar(sm_mod, cax=cax_mod)
        cb_mod.set_ticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        for lv in levels:
            cb_mod.ax.axhline(lv, color="white", lw=1.1)
        cb_mod.ax.set_xlabel(r"$|\langle J|e^{\widehat{K}}|J\rangle|$", fontsize=8.5, labelpad=8)

        plotting.savepdf(fig, out_pdf)
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fig6-grid", type=int, default=181)
    parser.add_argument("--fig8-grid", type=int, default=91)
    args = parser.parse_args()
    with jax.enable_x64():
        t0 = time.perf_counter()
        d4 = compute_fig4()
        plot_fig4(d4)
        d6 = compute_fig6(grid_n=args.fig6_grid)
        _plot_domain_figure(
            np.asarray(d6["xs"]),
            np.asarray(d6["amp"]),
            r"$a$",
            r"$c$",
            OUT_DIR / "fig6_2409_boson_overlap.pdf",
            floor_v=0.14,
        )
        d8 = compute_fig8(grid_n=args.fig8_grid)
        _plot_domain_figure(
            np.asarray(d8["xs"]),
            np.asarray(d8["amp"]),
            r"$n_1$",
            r"$n_3$",
            OUT_DIR / "fig8_2409_fermion_overlap.pdf",
            floor_v=0.0,
        )
        print(f"All 2409.11628 Figs. 4, 6, 8 complete in {time.perf_counter() - t0:.1f}s.")


if __name__ == "__main__":
    main()
