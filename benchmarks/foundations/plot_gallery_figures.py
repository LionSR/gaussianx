"""Render individual 1-to-1 and standalone gallery WebP figures for foundations_u3.md.

Generates spacious, uncrowded WebP figures under
``docs/assets/benchmarks/foundations_u3/``:
  1. ``repro_2409_fig4a_boson_phase.webp`` (1-to-1 with arXiv:2409.11628 Fig. 4a,
     bosonic Mp(2N) complex-phase time evolution vs naive Eq. (124) square root & Fock ED)
  2. ``repro_2409_fig4b_fermion_phase.webp`` (1-to-1 with arXiv:2409.11628 Fig. 4b,
     fermionic Spin(2N) complex-phase time evolution vs naive Eq. (124) square root & Fock ED)
  3. ``repro_metaplectic_sign_and_fringe.webp`` (1x2 standalone diagnostic:
     Mp(2)/Spin(4) 2pi sign flip & full-size two-path interference fringe vs Fock ED)
  4. ``repro_kahler_bipartition.webp`` (1x2 standalone validation of arXiv:2010.15518:
     unequal |A|=3, |B|=5 entropies S1/S2 & Schmidt spectrum duality)
  5. ``repro_u3_parity_filter.webp`` (1-panel standalone validation of arXiv:1707.05902 U_3)
  6. ``repro_fig2_two_impurity_kondo_joint.webp`` (polished 1x3 extension with clean inset)
"""

from __future__ import annotations

import csv
import tempfile
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib
import numpy as np
from matplotlib.figure import Figure

matplotlib.use("Agg")

from docs.scripts.render_figure import render_figure_to_webp
from gaussianx import fock, plotting
from gaussianx.gaussian import metaplectic as mp

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
ASSET_DIR = REPO / "docs" / "assets" / "benchmarks" / "foundations_u3"


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _save_fig_to_webp(fig: Figure, dst_name: str, *, dpi: int = 220, max_width: int = 1400) -> Path:
    with tempfile.TemporaryDirectory() as tmpdir:
        pdf_path = Path(tmpdir) / "fig.pdf"
        plotting.savepdf(fig, pdf_path)
        return render_figure_to_webp(
            pdf_path, ASSET_DIR / dst_name, dpi=dpi, max_width=max_width
        )


def _dense_boson_2mode_U(h_q: np.ndarray, dim1: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return eigendecomposition (evals, evecs, vac) of 2-mode bosonic H = 1/4 R^T h_q R."""
    a1 = np.diag(np.sqrt(np.arange(1, dim1)), 1).astype(np.complex128)
    ad1 = a1.conj().T
    x1 = a1 + ad1
    p1 = 1j * (ad1 - a1)
    eye = np.eye(dim1, dtype=np.complex128)
    R_ops = [
        np.kron(x1, eye),
        np.kron(eye, x1),
        np.kron(p1, eye),
        np.kron(eye, p1),
    ]
    dim = dim1 * dim1
    H = np.zeros((dim, dim), dtype=np.complex128)
    for i in range(4):
        for j in range(4):
            if abs(h_q[i, j]) > 1e-15:
                H += 0.25 * h_q[i, j] * (R_ops[i] @ R_ops[j])
    w, V = np.linalg.eigh(H)
    vac = np.zeros(dim, dtype=np.complex128)
    vac[0] = 1.0
    return w, V, vac


def _break_2pi_wraps(t: np.ndarray, phase: np.ndarray, thresh: float = 4.2) -> tuple[np.ndarray, np.ndarray]:
    """Insert NaN breaks at genuine +/-pi branch wraps so plotted curves stay clean."""
    out_t: list[float] = []
    out_p: list[float] = []
    for i in range(len(t)):
        if i > 0 and abs(phase[i] - phase[i - 1]) > thresh:
            out_t.append(float("nan"))
            out_p.append(float("nan"))
        out_t.append(float(t[i]))
        out_p.append(float(phase[i]))
    return np.array(out_t), np.array(out_p)


def compute_fig4ab_phases() -> tuple[list[dict[str, object]], list[dict[str, object]], dict[str, float]]:
    """Compute bosonic Mp(4) and fermionic Spin(8) complex-phase time evolutions vs Fock ED."""
    # 1) Bosonic 2-mode random positive-definite quadratic Hamiltonian (arXiv:2409.11628 Fig. 4a)
    rng_b = np.random.default_rng(2409)
    A_b = rng_b.normal(size=(4, 4))
    h_quad = 0.22 * (A_b.T @ A_b) + np.diag([1.15, 0.85, 1.05, 0.90])
    h_quad = 0.5 * (h_quad + h_quad.T)

    dim1 = 26
    w_b, V_b, vac_b = _dense_boson_2mode_U(h_quad, dim1)
    c0_b_sq = np.abs(V_b[0, :]) ** 2  # |<0|E_n>|^2 -> <0|e^{-itH}|0> = sum_n |<0|E_n>|^2 e^{-it E_n}

    t_grid = np.linspace(0.0, 10.0, 401)
    rows_b: list[dict[str, object]] = []
    max_err_b = 0.0
    for t in t_grid:
        g = mp.metaplectic_from_generator(jnp.asarray(h_quad), t=float(t))
        amp = complex(mp.metaplectic_vacuum_amplitude(g))
        phi_c, _ = mp.boson_circle_function(g.M)
        # Naive Eq. (124) principal square root of conj(phi(M)) lies in [-pi/2, pi/2]
        naive_phase = float(np.angle(np.sqrt(complex(jnp.conj(phi_c)))))
        exact_phase = float(np.angle(amp))
        amp_ed = complex(np.sum(c0_b_sq * np.exp(-1j * float(t) * w_b)))
        ed_phase = float(np.angle(amp_ed))
        amp_err = abs(amp - amp_ed)
        max_err_b = max(max_err_b, amp_err)
        rows_b.append(
            {
                "t": f"{t:.6f}",
                "phase_exact": f"{exact_phase:.12f}",
                "phase_naive": f"{naive_phase:.12f}",
                "phase_ed": f"{ed_phase:.12f}",
                "abs_amp": f"{abs(amp):.12f}",
                "amp_err_ed": f"{amp_err:.3e}",
            }
        )

    # 2) Fermionic 4-mode random paired BdG Hamiltonian (arXiv:2409.11628 Fig. 4b)
    n_f = 4
    rng_f = np.random.default_rng(11628)
    H_raw = rng_f.normal(size=(n_f, n_f))
    h_hop = 0.48 * (H_raw + H_raw.T) + np.diag([0.55, -0.35, 0.70, -0.25])
    D_raw = rng_f.normal(size=(n_f, n_f))
    Delta = 0.42 * (D_raw - D_raw.T)
    H_bdg = np.block([[h_hop, Delta], [Delta.T, -h_hop.T]]).astype(np.complex128)

    c_ops, cd_ops = (
        [np.asarray(x) for x in lst]
        for lst in fock.FermionFock(n_f).fermion_ops(bit_order="msb")
    )
    C_vec = c_ops + cd_ops
    dim_f = 1 << n_f
    H_fock = np.zeros((dim_f, dim_f), dtype=np.complex128)
    for i in range(2 * n_f):
        for j in range(2 * n_f):
            if abs(H_bdg[i, j]) > 1e-15:
                H_fock += 0.5 * H_bdg[i, j] * (C_vec[i].conj().T @ C_vec[j])
    w_f, V_f = np.linalg.eigh(H_fock)
    c0_f_sq = np.abs(V_f[0, :]) ** 2

    rows_f: list[dict[str, object]] = []
    max_err_f = 0.0
    for t in t_grid:
        g = mp.spin_from_generator(jnp.asarray(H_bdg), t=float(t))
        amp = complex(mp.spin_vacuum_amplitude(g))
        phi_c, _ = mp.fermion_circle_function(g.M)
        naive_phase = float(np.angle(np.sqrt(complex(phi_c))))
        exact_phase = float(np.angle(amp))
        amp_ed = complex(np.sum(c0_f_sq * np.exp(-1j * float(t) * w_f)))
        ed_phase = float(np.angle(amp_ed))
        amp_err = abs(amp - amp_ed)
        max_err_f = max(max_err_f, amp_err)
        rows_f.append(
            {
                "t": f"{t:.6f}",
                "phase_exact": f"{exact_phase:.12f}",
                "phase_naive": f"{naive_phase:.12f}",
                "phase_ed": f"{ed_phase:.12f}",
                "abs_amp": f"{abs(amp):.12f}",
                "amp_err_ed": f"{amp_err:.3e}",
            }
        )

    _write_csv(HERE / "fig4a_boson_phase.csv", rows_b)
    _write_csv(HERE / "fig4b_fermion_phase.csv", rows_f)
    summary = {"max_err_b": max_err_b, "max_err_f": max_err_f}
    print(
        f"[2409.11628 Fig. 4a/4b] Boson Mp(4) max |amp - ED| = {max_err_b:.2e} | "
        f"Fermion Spin(8) max |amp - ED| = {max_err_f:.2e}",
        flush=True,
    )
    return rows_b, rows_f, summary


@plotting.style()
def render_2409_fig4_panel(
    rows: list[dict[str, str]] | list[dict[str, object]],
    *,
    title: str,
    closed_label: str,
    dst_name: str,
) -> Path:
    t = np.array([float(r["t"]) for r in rows])
    ph_ex = np.array([float(r["phase_exact"]) for r in rows])
    ph_nv = np.array([float(r["phase_naive"]) for r in rows])
    ph_ed = np.array([float(r["phase_ed"]) for r in rows])

    t_ex, p_ex = _break_2pi_wraps(t, ph_ex)

    fig = Figure(figsize=(6.2, 4.05))
    ax = fig.subplots(1, 1)

    ax.axhline(0.0, color=plotting.INK, lw=0.55, alpha=0.55, zorder=0)
    ax.axhline(0.5 * np.pi, color=plotting.GRAY, lw=1.1, ls="-", alpha=0.65, zorder=1)
    ax.axhline(-0.5 * np.pi, color=plotting.GRAY, lw=1.1, ls="-", alpha=0.65, zorder=1)
    ax.text(0.15, 0.5 * np.pi + 0.14, r"$+\pi/2$", ha="left", va="bottom", fontsize=7.6, color=plotting.GRAY)
    ax.text(0.15, -0.5 * np.pi - 0.14, r"$-\pi/2$", ha="left", va="top", fontsize=7.6, color=plotting.GRAY)

    ax.plot(t, ph_nv, "-", color=plotting.RUST, lw=1.45, alpha=0.92, label="Naive square root Eq. (124)", zorder=2)
    ax.plot(t_ex, p_ex, "--", color=plotting.BLUE, lw=1.75, label=closed_label, zorder=3)
    stride = 16
    ax.plot(
        t[::stride],
        ph_ed[::stride],
        "o",
        mfc="none",
        mec=plotting.INK,
        ms=3.8,
        mew=0.85,
        label="Exact Fock ED",
        zorder=4,
    )

    ax.set_xlim(0.0, 10.0)
    ax.set_ylim(-np.pi - 0.18, np.pi + 0.18)
    ax.set_yticks([-np.pi, -0.5 * np.pi, 0.0, 0.5 * np.pi, np.pi])
    ax.set_yticklabels([r"$-\pi$", r"$-\frac{\pi}{2}$", r"$0$", r"$\frac{\pi}{2}$", r"$\pi$"])
    ax.set_xlabel(r"Time $t$")
    ax.set_ylabel(r"Complex phase $\arg\langle 0 | e^{-it\hat{H}} | 0 \rangle$")
    ax.set_title(title, fontsize=9.6)

    handles, labels = ax.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="outside upper center",
        ncol=3,
        fontsize=7.3,
        columnspacing=1.0,
        handlelength=1.55,
    )

    return _save_fig_to_webp(fig, dst_name)


@plotting.style()
def render_metaplectic_sign_and_fringe() -> Path:
    r_rows = _read_csv(HERE / "fig1_metaplectic_rotation.csv")
    f_rows = _read_csv(HERE / "fig1_metaplectic_fringe.csv")

    fig = Figure(figsize=(9.2, 3.95))
    ax_a, ax_b = fig.subplots(1, 2)

    # Panel (a): 0..4pi Mp(2) & Spin(4) double-cover sign flip
    th = np.array([float(r["theta_over_pi"]) for r in r_rows])
    re_b = np.array([float(r["re_ov_boson"]) for r in r_rows])
    re_b_ed = np.array([float(r["re_ov_boson_ed"]) for r in r_rows])
    re_f = np.array([float(r["re_ov_fermion"]) for r in r_rows])
    re_f_ed = np.array([float(r["re_ov_fermion_ed"]) for r in r_rows])
    cov_b = np.array([float(r["cov_dist_boson"]) for r in r_rows])
    cov_b_norm = cov_b / max(float(np.max(cov_b)), 1.0)

    ax_a.axhline(0.0, color=plotting.GRAY, ls=":", lw=0.75, zorder=0)
    ax_a.axvline(2.0, color=plotting.GRAY, ls="--", lw=0.85, zorder=0)
    ax_a.plot(th, re_b, "-", color=plotting.BLUE, lw=1.45, label=r"Boson $\mathrm{Re}\langle\psi_0|\psi_\theta\rangle$")
    ax_a.plot(th[::5], re_b_ed[::5], "o", mfc="none", mec=plotting.BLUE, ms=4.0, label="Boson ED")
    ax_a.plot(th, re_f, "-", color=plotting.RUST, lw=1.35, label=r"Fermion $\mathrm{Re}\langle\psi_0|\psi_\theta\rangle$")
    ax_a.plot(th[::5], re_f_ed[::5], "x", color=plotting.RUST, ms=4.2, label="Fermion ED")
    ax_a.plot(th, cov_b_norm, ":", color=plotting.INK, lw=1.25, label=r"$\|\Delta\Gamma_b\|/\max$")
    ax_a.annotate(
        r"$\theta=2\pi$: $\Delta\Gamma=0$, ket $=-1$",
        xy=(2.02, -1.0),
        xytext=(2.32, -1.10),
        fontsize=7.5,
        color=plotting.INK,
        arrowprops={"arrowstyle": "->", "color": plotting.INK, "lw": 0.8},
    )
    ax_a.set_xlabel(r"Rotation angle $\theta / \pi$")
    ax_a.set_ylabel(r"Overlap / normalized $\Delta\Gamma$")
    ax_a.set_title(r"(a) $\mathrm{Mp}(2)$ & $\mathrm{Spin}(4)$ $2\pi$ sign flip")
    ax_a.set_xlim(0.0, 4.0)
    ax_a.set_ylim(-1.24, 1.56)
    ax_a.legend(
        loc="upper center",
        ncol=2,
        fontsize=7.2,
        columnspacing=0.9,
        handlelength=1.45,
        frameon=True,
        facecolor="white",
        framealpha=0.92,
        edgecolor="none",
    )

    # Panel (b): Full-size two-path Gaussian interference fringe
    phi = np.array([float(r["phi_over_pi"]) for r in f_rows])
    n_2pi = np.array([float(r["norm_2pi_pair"]) for r in f_rows])
    n_2pi_ed = np.array([float(r["norm_2pi_pair_ed"]) for r in f_rows])
    n_dst = np.array([float(r["norm_distinct"]) for r in f_rows])
    n_dst_ed = np.array([float(r["norm_distinct_ed"]) for r in f_rows])

    ax_b.plot(phi, n_2pi, "-", color=plotting.BLUE, lw=1.5, label=r"$2\pi$ pair: $\|U_1 + e^{i\phi}U(2\pi)U_1\|^2$")
    ax_b.plot(phi[::4], n_2pi_ed[::4], "o", mfc="none", mec=plotting.BLUE, ms=4.0, label=r"$2\pi$ pair (Fock ED)")
    ax_b.plot(phi, n_dst, "-", color=plotting.RUST, lw=1.5, label=r"Distinct paths: $\|U_1 + e^{i\phi}U_2\|^2$")
    ax_b.plot(phi[::4], n_dst_ed[::4], "x", color=plotting.RUST, ms=4.2, label="Distinct paths (Fock ED)")
    ax_b.set_xlabel(r"Relative phase $\phi / \pi$")
    ax_b.set_ylabel(r"Superposition norm squared $\|\Psi(\phi)\|^2$")
    ax_b.set_title(r"(b) Two-path $\mathrm{Mp}(2)$ interference fringes vs ED")
    ax_b.set_xlim(0.0, 2.0)
    ax_b.set_ylim(-0.12, 2.75)
    ax_b.legend(loc="upper center", ncol=1, fontsize=7.4, handlelength=1.5)

    return _save_fig_to_webp(fig, "repro_metaplectic_sign_and_fringe.webp")


@plotting.style()
def render_kahler_bipartition() -> Path:
    k_rows = _read_csv(HERE / "fig1_kahler_bipartition.csv")

    fig = Figure(figsize=(9.2, 3.95))
    ax_a, ax_b = fig.subplots(1, 2)

    # Panel (a): Entanglement entropies S1 and S2 over time
    t = np.array([float(r["t"]) for r in k_rows])
    s1a_b = np.array([float(r["S1_A_boson"]) for r in k_rows])
    s1b_b = np.array([float(r["S1_B_boson"]) for r in k_rows])
    s2a_b = np.array([float(r["S2_A_boson"]) for r in k_rows])
    s2b_b = np.array([float(r["S2_B_boson"]) for r in k_rows])
    s1a_f = np.array([float(r["S1_A_fermion"]) for r in k_rows])
    s1b_f = np.array([float(r["S1_B_fermion"]) for r in k_rows])
    s2a_f = np.array([float(r["S2_A_fermion"]) for r in k_rows])
    s2b_f = np.array([float(r["S2_B_fermion"]) for r in k_rows])

    stride = 3
    ax_a.plot(t, s1a_b, "-", color=plotting.BLUE, lw=1.45, label=r"Boson $S_1(A)$")
    ax_a.plot(t[::stride], s1b_b[::stride], "o", mfc="none", mec=plotting.BLUE, ms=4.2, label=r"Boson $S_1(B)$")
    ax_a.plot(t, s2a_b, "--", color=plotting.BLUE, lw=1.1, alpha=0.85, label=r"Boson $S_2(A/B)$")
    ax_a.plot(t[::stride], s2b_b[::stride], "s", mfc="none", mec=plotting.BLUE, ms=3.4, alpha=0.85)

    ax_a.plot(t, s1a_f, "-", color=plotting.RUST, lw=1.45, label=r"Fermion $S_1(A)$")
    ax_a.plot(t[::stride], s1b_f[::stride], "o", mfc="none", mec=plotting.RUST, ms=4.2, label=r"Fermion $S_1(B)$")
    ax_a.plot(t, s2a_f, "--", color=plotting.RUST, lw=1.1, alpha=0.85, label=r"Fermion $S_2(A/B)$")
    ax_a.plot(t[::stride], s2b_f[::stride], "s", mfc="none", mec=plotting.RUST, ms=3.4, alpha=0.85)

    ax_a.set_xlabel(r"Time $t$")
    ax_a.set_ylabel(r"Entanglement entropy (nats)")
    ax_a.set_title(r"(a) Unequal bipartition entropies ($|A|=3,\; |B|=5$)")
    ax_a.set_xlim(0.0, 5.05)
    ax_a.set_ylim(-0.06, 2.02)
    ax_a.legend(loc="upper center", ncol=2, fontsize=7.3, columnspacing=1.0, handlelength=1.5)

    # Panel (b): Exact A vs B Schmidt spectrum weights at t = 5 + time-resolved max|A - B| inset
    last = k_rows[-1]
    k_idx = np.array([1, 2, 3])
    qA = np.array([float(last[f"q{i}_A_boson"]) for i in range(3)])
    qB = np.array([float(last[f"q{i}_B_boson"]) for i in range(3)])
    pA = np.array([float(last[f"p{i}_A_fermion"]) for i in range(3)])
    pB = np.array([float(last[f"p{i}_B_fermion"]) for i in range(3)])
    max_ab_b = max(float(r["max_ab_err_boson"]) for r in k_rows)
    max_ab_f = max(float(r["max_ab_err_fermion"]) for r in k_rows)

    ax_b.plot(k_idx, pA, "^-", color=plotting.RUST, ms=5.5, lw=1.4, label=r"Fermion $p_k(A)$")
    ax_b.plot(k_idx, pB, "o", mfc="none", mec=plotting.INK, ms=8.0, mew=1.0, label=r"Complement $B$ ($|B|=5$)")
    ax_b.plot(k_idx, qA, "s-", color=plotting.BLUE, ms=5.2, lw=1.4, label=r"Boson $q_k(A)$")
    ax_b.plot(k_idx, qB, "o", mfc="none", mec=plotting.INK, ms=8.0, mew=1.0)
    ax_b.set_xticks([1, 2, 3])
    ax_b.set_xlim(0.8, 3.2)
    ax_b.set_ylim(-0.015, 0.275)
    ax_b.set_xlabel(r"Schmidt mode $k$")
    ax_b.set_ylabel(r"Schmidt weight $q_k,\; p_k$ ($t = 5$)")
    ax_b.set_title(r"(b) Exact $A \leftrightarrow B$ Schmidt spectrum duality")
    ax_b.legend(loc="upper right", fontsize=7.6, handlelength=1.5)
    ax_b.text(
        0.96,
        0.54,
        rf"$\max_t |A - B|_{{\mathrm{{boson}}}} = {max_ab_b:.1e}$"
        + "\n"
        + rf"$\max_t |A - B|_{{\mathrm{{fermion}}}} = {max_ab_f:.1e}$",
        transform=ax_b.transAxes,
        ha="right",
        va="center",
        fontsize=7.6,
        color=plotting.INK,
        bbox={
            "boxstyle": "round,pad=0.32",
            "fc": "white",
            "ec": plotting.GRAY,
            "lw": 0.5,
            "alpha": 0.94,
        },
    )

    return _save_fig_to_webp(fig, "repro_kahler_bipartition.webp")


@plotting.style()
def render_u3_parity_filter() -> Path:
    u_rows = _read_csv(HERE / "fig1_u3_parity_filter.csv")
    al = np.array([float(r["alpha"]) for r in u_rows])
    nr = np.array([float(r["norm_ratio"]) for r in u_rows])
    nr_ed = np.array([float(r["norm_ratio_ed"]) for r in u_rows])
    nu3 = np.array([float(r["n_u3"]) for r in u_rows])
    ned = np.array([float(r["n_ed"]) for r in u_rows])
    x2u = np.array([float(r["x2_u3"]) for r in u_rows])
    x2e = np.array([float(r["x2_ed"]) for r in u_rows])
    xu3 = np.array([float(r["x_u3"]) for r in u_rows])
    xed = np.array([float(r["x_ed"]) for r in u_rows])
    max_err = max(float(r["max_err"]) for r in u_rows)

    fig = Figure(figsize=(6.2, 4.15))
    ax = fig.subplots(1, 1)

    ax.axvline(0.0, color=plotting.GRAY, ls=":", lw=0.8)
    ax.plot(al, nr, "-", color=plotting.INK, lw=1.45, label=r"$\mathcal{N}^2/\cosh(2\alpha)$")
    ax.plot(al[::4], nr_ed[::4], "o", mfc="none", mec=plotting.INK, ms=4.0)
    ax.plot(al, nu3, "-", color=plotting.BLUE, lw=1.5, label=r"$\langle \hat{n}\rangle_{U_3}$")
    ax.plot(al[::4], ned[::4], "o", mfc="none", mec=plotting.BLUE, ms=4.2)
    ax.plot(al, x2u, "-", color=plotting.RUST, lw=1.45, label=r"$\langle x^2\rangle_{U_3}$")
    ax.plot(al[::4], x2e[::4], "s", mfc="none", mec=plotting.RUST, ms=3.9)
    ax.plot(al, xu3, "--", color=plotting.TEAL, lw=1.45, label=r"$\langle x\rangle_{U_3}$ (odd)")
    ax.plot(al[::4], xed[::4], "^", mfc="none", mec=plotting.TEAL, ms=4.0)
    ax.plot([], [], "o", mfc="none", mec=plotting.GRAY, ms=4.0, label=rf"Markers: Fock ED ($\leq {max_err:.1e}$)")

    ax.text(0.03, 0.05, r"odd cat ($\alpha \to -\infty$)", transform=ax.transAxes, fontsize=7.6, color=plotting.GRAY)
    ax.text(0.97, 0.05, r"even cat ($\alpha \to +\infty$)", transform=ax.transAxes, ha="right", fontsize=7.6, color=plotting.GRAY)
    ax.set_xlabel(r"Filter parameter $\alpha$")
    ax.set_ylabel(r"Normalized expectation / norm ratio")
    ax.set_title(r"$U_3(\alpha) = \cosh\alpha + \sinh\alpha\,P$ parity-filter verification vs Fock ED")
    ax.set_xlim(-2.55, 2.55)
    ax.set_ylim(-1.05, 3.62)
    ax.legend(loc="upper right", fontsize=7.6, handlelength=1.55)

    return _save_fig_to_webp(fig, "repro_u3_parity_filter.webp")


@plotting.style()
def render_two_impurity_kondo_polished() -> Path:
    s_rows = _read_csv(HERE / "fig2_two_impurity_kondo_R.csv")
    p_rows = _read_csv(HERE / "fig2_two_impurity_kondo_profiles.csv")
    L_val = int(s_rows[0]["L"])

    def _get(tag: str):
        sub = sorted([r for r in s_rows if r["regime"] == tag], key=lambda r: int(r["R"]))
        R = np.array([int(r["R"]) for r in sub])
        s12 = np.array([float(r["S1S2"]) for r in sub])
        chi = np.array([float(r["sum_chi1"]) for r in sub])
        tot = np.array([float(r["total_sum"]) for r in sub])
        err = np.array([float(r["sum_err"]) for r in sub])
        return R, s12, chi, tot, err

    fig = Figure(figsize=(11.4, 3.8))
    axes = fig.subplots(1, 3)

    # Panel (a): Normal 1D Metal Bath (U = 0)
    ax = axes[0]
    ax.axhline(-0.75, color=plotting.GRAY, ls="--", lw=0.85, label=r"Singlet sum $-3/4$")
    ax.axhline(0.0, color=plotting.GRAY, ls=":", lw=0.6)
    R_n1, s12_n1, chi_n1, _, _ = _get("normal_J1.4")
    R_n2, s12_n2, chi_n2, tot_n2, err_n2 = _get("normal_J2.0")
    ax.plot(R_n1, s12_n1, "--o", color=plotting.BLUE, mfc="none", ms=3.8, lw=1.0, label=r"$\langle\mathbf{S}_1\!\cdot\!\mathbf{S}_2\rangle$ ($J=1.4$)")
    ax.plot(R_n1, chi_n1, "--s", color=plotting.RUST, mfc="none", ms=3.5, lw=1.0, label=r"$\sum_j\langle\mathbf{S}_1\!\cdot\!\mathbf{s}_j\rangle$ ($J=1.4$)")
    ax.plot(R_n2, s12_n2, "-o", color=plotting.BLUE, ms=4.0, lw=1.35, label=r"$\langle\mathbf{S}_1\!\cdot\!\mathbf{S}_2\rangle$ ($J=2.0$)")
    ax.plot(R_n2, chi_n2, "-s", color=plotting.RUST, ms=3.8, lw=1.35, label=r"$\sum_j\langle\mathbf{S}_1\!\cdot\!\mathbf{s}_j\rangle$ ($J=2.0$)")
    ax.plot(R_n2, tot_n2, "-", color=plotting.INK, lw=1.25, label=r"Sum ($J=2.0$)")
    ax.set_xlabel(r"Impurity separation $R$")
    ax.set_ylabel(r"Spin correlation")
    ax.set_title(rf"(a) Normal 1D bath ($U=0,\; L={L_val}$)")
    ax.set_xlim(0.6, float(np.max(R_n2)) + 0.4)
    ax.set_ylim(-0.84, 0.36)
    ax.legend(
        loc="upper center",
        ncol=2,
        fontsize=6.1,
        columnspacing=0.65,
        handlelength=1.35,
        frameon=True,
        facecolor="white",
        framealpha=0.92,
        edgecolor="none",
    )

    # Panel (b): Attractive SC Bath (U = 2.0)
    ax = axes[1]
    ax.axhline(-0.75, color=plotting.GRAY, ls="--", lw=0.85, label=r"Singlet sum $-3/4$")
    ax.axhline(0.0, color=plotting.GRAY, ls=":", lw=0.6)
    R_s1, s12_s1, chi_s1, _, err_s1 = _get("sc_J1.4")
    R_s2, s12_s2, chi_s2, tot_s2, err_s2 = _get("sc_J2.6")
    ax.plot(R_s1, s12_s1, "--o", color=plotting.BLUE, mfc="none", ms=3.8, lw=1.05, label=r"$\langle\mathbf{S}_1\!\cdot\!\mathbf{S}_2\rangle$ ($J=1.4 < J_c$)")
    ax.plot(R_s1, chi_s1, "--s", color=plotting.RUST, mfc="none", ms=3.5, lw=1.05, label=r"$\sum_j\langle\mathbf{S}_1\!\cdot\!\mathbf{s}_j\rangle$ ($J=1.4$)")
    ax.plot(R_s2, s12_s2, "-o", color=plotting.BLUE, ms=4.0, lw=1.35, label=r"$\langle\mathbf{S}_1\!\cdot\!\mathbf{S}_2\rangle$ ($J=2.6 > J_c$)")
    ax.plot(R_s2, chi_s2, "-s", color=plotting.RUST, ms=3.8, lw=1.35, label=r"$\sum_j\langle\mathbf{S}_1\!\cdot\!\mathbf{s}_j\rangle$ ($J=2.6$)")
    ax.plot(R_s2, tot_s2, "-", color=plotting.INK, lw=1.25, label=r"Sum ($J=2.6$)")
    ax.set_xlabel(r"Impurity separation $R$")
    ax.set_ylabel(r"Spin correlation")
    ax.set_title(rf"(b) Attractive SC bath ($U=2.0,\; L={L_val}$)")
    ax.set_xlim(0.6, float(np.max(R_s2)) + 0.4)
    ax.set_ylim(-0.84, 0.08)
    ax.legend(loc="center right", fontsize=6.5, handlelength=1.4)

    # Panel (c): Screening cloud + SC pairing + clean inset
    ax = axes[2]
    ax.axhline(0.0, color=plotting.GRAY, ls=":", lw=0.6, zorder=0)
    R_prof = int(p_rows[0]["R"])
    ax.axvline(0, color=plotting.GRAY, ls="--", lw=0.75, zorder=0)
    ax.axvline(R_prof, color=plotting.GRAY, ls="--", lw=0.75, zorder=0)
    for tag, col, mk, lbl in [
        ("normal_J2.0", plotting.BLUE, "o", r"Normal $\chi_{1,j}$ ($J=2.0$)"),
        ("sc_J1.4", plotting.TEAL, "^", r"SC $\chi_{1,j}$ ($J=1.4 < J_c$)"),
        ("sc_J2.6", plotting.RUST, "s", r"SC $\chi_{1,j}$ ($J=2.6 > J_c$)"),
    ]:
        sub = sorted([r for r in p_rows if r["regime"] == tag], key=lambda r: int(r["rel_site"]))
        x_rel = np.array([int(r["rel_site"]) for r in sub])
        chi1 = np.array([float(r["chi1"]) for r in sub])
        ax.plot(x_rel, chi1, f"-{mk}", color=col, mfc="none" if mk == "^" else col, ms=3.3, lw=1.15, label=lbl)

    sub_sc2 = sorted([r for r in p_rows if r["regime"] == "sc_J2.6"], key=lambda r: int(r["rel_site"]))
    x_sc2 = np.array([int(r["rel_site"]) for r in sub_sc2])
    d_sc2 = np.array([float(r["Delta_j"]) for r in sub_sc2])
    ax.plot(x_sc2, d_sc2, ":", color=plotting.INK, lw=1.25, label=r"SC $\Delta_j$ ($J=2.6$, $\pi$-domain)")
    ax.set_xlabel(r"Relative site $j - j_1$ ($j_2 - j_1 = " + str(R_prof) + r"$)")
    ax.set_ylabel(r"$\langle\mathbf{S}_1\!\cdot\!\mathbf{s}_j\rangle,\;\Delta_j$")
    ax.set_title(rf"(c) Screening cloud & pairing ($R={R_prof}$)")
    ax.set_xlim(-6.5, R_prof + 6.5)
    ax.set_ylim(-0.52, 0.80)
    ax.legend(loc="lower right", fontsize=6.2, handlelength=1.35)

    # Inset: sum-rule residual cleanly positioned in upper-right with non-overlapping legend
    ax_in = ax.inset_axes([0.55, 0.54, 0.42, 0.41])
    ax_in.set_facecolor("white")
    ax_in.set_zorder(6)
    ax_in.semilogy(R_n2, err_n2, "-o", color=plotting.BLUE, ms=2.4, lw=0.9, label="Norm")
    ax_in.semilogy(R_s1, err_s1, "-^", color=plotting.TEAL, ms=2.4, lw=0.9, label=r"SC$<$")
    ax_in.semilogy(R_s2, err_s2, "-s", color=plotting.RUST, ms=2.4, lw=0.9, label=r"SC$>$")
    ax_in.set_ylim(2.5e-5, 4.5e-2)
    ax_in.set_xlabel(r"$R$", fontsize=6.4, labelpad=1)
    ax_in.set_ylabel(r"$|\Sigma_1 + \frac{3}{4}|$", fontsize=6.4, labelpad=1)
    ax_in.tick_params(labelsize=5.8)
    ax_in.legend(loc="upper right", ncol=3, fontsize=4.8, columnspacing=0.45, handlelength=0.85, borderpad=0.15)

    return _save_fig_to_webp(fig, "repro_fig2_two_impurity_kondo_joint.webp")


def main() -> None:
    with jax.enable_x64():
        rows_b, rows_f, _ = compute_fig4ab_phases()
    outs = [
        render_2409_fig4_panel(
            rows_b,
            title=r"Bosonic $\mathrm{Mp}(4)$ complex phase (2-mode random $\hat{H}$)",
            closed_label=r"gaussianx $\mathrm{Mp}(4)$ Eq. (155)",
            dst_name="repro_2409_fig4a_boson_phase.webp",
        ),
        render_2409_fig4_panel(
            rows_f,
            title=r"Fermionic $\mathrm{Spin}(8)$ complex phase (4-mode random $\hat{H}$)",
            closed_label=r"gaussianx $\mathrm{Spin}(8)$ Eq. (162)",
            dst_name="repro_2409_fig4b_fermion_phase.webp",
        ),
        render_metaplectic_sign_and_fringe(),
        render_kahler_bipartition(),
        render_u3_parity_filter(),
        render_two_impurity_kondo_polished(),
    ]
    for p in outs:
        print(f"Wrote {p.relative_to(REPO)} ({p.stat().st_size:,} B)")


if __name__ == "__main__":
    main()
