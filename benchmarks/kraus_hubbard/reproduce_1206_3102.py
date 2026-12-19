"""Reproduce Kraus & Osborne (arXiv:1206.3102, PRA 86, 062115, 2012): dissipative FGS TDVP.

Theorem 1 and Fig. 2(a-d) (Fig. 1 is a schematic):
  1. Tests Theorem 1 on L=2: the Lindblad derivative is projected onto the tangent vectors
     of a random mixed Gaussian state (differentiated in Fock space) with the alpha-metric
     (alpha in {0, 0.25, 0.5}); the projected covariance derivative equals Gaussification
     to ~1e-14, and a non-Gaussian control state gives an O(0.1) residual.
  2. Reproduces Sec. V / Fig. 2(a-d) on the L=4 PBC 1D repulsive Hubbard model
     (J=1, u=4, mu=-2, kappa=1, j_x = a^dag_{x,up} a_{x,dn}, t in [0, 400]):
     - Exact 2^8-dim Lindblad evolution rho(t) from interacting ground state rho_0
       vs Gaussified FGS TDVP rho_G(t) from the maximally mixed half-filled Gaussian
       state Gamma_G(0) = 0 (matching all four published panels simultaneously:
       dGamma(0) = 2.300, drho(0) = 0.998, p_G(0) = 0.004 -> 0.961).
     - Only the inferred Gamma_G(0) = 0 start is run. Trajectories from the canonical
       Gaussification G(rho_0) or the pure gHFT AF ground state are not computed here.

Usage:
  python -B benchmarks/kraus_hubbard/reproduce_1206_3102.py              # compute & plot Fig. 2
  python -B benchmarks/kraus_hubbard/reproduce_1206_3102.py --plot-only  # instant re-plot from cache
"""

from __future__ import annotations

import argparse
import csv
import io
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib
import numpy as np
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from gaussianx import fock, plotting
from gaussianx.models import kraus_hubbard as kh
from gaussianx.operator.hubbard import Hubbard

OUT_DIR = Path(__file__).resolve().parent
WEB_DIR = OUT_DIR.parents[1] / "docs" / "assets" / "benchmarks" / "kraus_hubbard"
CACHE_NPZ = OUT_DIR / "1206_3102_fig2_data.npz"
CSV_PATH = OUT_DIR / "1206_3102_dissipative_tdvp.csv"


def compute_all() -> dict[str, np.ndarray]:
    t0 = time.perf_counter()
    # 1) Theorem 1: alpha-metric independence on L=2 interacting Hubbard + spin-flip Lindblad
    alpha_errs = kh.verify_alpha_metric_independence(L=2, alphas=(0.0, 0.25, 0.5), seed=7)
    control_errs = kh.verify_alpha_metric_independence(L=2, alphas=(0.0, 0.25, 0.5), seed=7, non_gaussian=0.5)
    print(
        "[1206.3102 Thm 1] max |dGamma_TDVP(alpha) - dGamma_Gauss|:",
        {k: f"{v:.2e}" for k, v in alpha_errs.items()},
        "| non-Gaussian control (quartic 0.5):",
        {k: f"{v:.2e}" for k, v in control_errs.items()},
    )

    # 2) Exact L=4 PBC Hubbard Lindblad master equation over t in [0, 400] (dim = 256)
    L = 4
    J, u, mu, kappa = 1.0, 4.0, -2.0, 1.0
    c_jax, cd_jax = fock.FermionFock(2 * L).fermion_ops()
    a_ops = [np.asarray(op, dtype=np.complex128) for op in c_jax]
    ad_ops = [np.asarray(op, dtype=np.complex128) for op in cd_jax]
    n_ops = [ad_ops[k] @ a_ops[k] for k in range(2 * L)]
    dim = 1 << (2 * L)
    H_fock = np.zeros((dim, dim), dtype=np.complex128)
    for x in range(L):
        y = (x + 1) % L
        for s in (0, L):
            H_fock += J * (ad_ops[s + x] @ a_ops[s + y] + ad_ops[s + y] @ a_ops[s + x])
        H_fock += u * (n_ops[L + x] @ n_ops[x]) + mu * (n_ops[x] + n_ops[L + x])

    _, evecs = np.linalg.eigh(H_fock)
    psi0 = evecs[:, 0]
    rho0_exact = np.outer(psi0, psi0.conj())

    j_arr = jnp.asarray(np.stack([ad_ops[L + x] @ a_ops[x] for x in range(L)]), dtype=jnp.complex128)
    jdj_sum = jnp.sum(jnp.einsum("xji,xjk->xik", j_arr.conj(), j_arr), axis=0)
    H_eff_j = -1j * jnp.asarray(H_fock) - 0.5 * kappa * jdj_sum
    H_eff_dag_j = H_eff_j.conj().T
    N_dn_j = jnp.asarray(sum(n_ops[:L]), dtype=jnp.complex128)
    N_up_j = jnp.asarray(sum(n_ops[L:]), dtype=jnp.complex128)

    def _run_exact_segment(rho_init: jax.Array, dt: float, n_seg: int, stride: int):
        dt_j = jnp.asarray(dt, dtype=jnp.float64)

        def _rhs(rho):
            out = H_eff_j @ rho + rho @ H_eff_dag_j
            return out + kappa * jnp.einsum("xab,bc,xdc->ad", j_arr, rho, j_arr.conj())

        def _one_block(rho, _):
            def _sub(r, _):
                k1 = _rhs(r)
                k2 = _rhs(r + 0.5 * dt_j * k1)
                k3 = _rhs(r + 0.5 * dt_j * k2)
                k4 = _rhs(r + dt_j * k3)
                r = r + (dt_j / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
                return 0.5 * (r + r.conj().T), None

            r_fin, _ = jax.lax.scan(_sub, rho, None, length=stride)
            return r_fin, r_fin

        return jax.jit(lambda r0: jax.lax.scan(_one_block, r0, None, length=n_seg // stride))(rho_init)

    # Dense [0, 20] (dt=0.05, 400 steps, stride 4 -> 100 pts) + [20, 400] (dt=0.1, 3800 steps, stride 76 -> 50 pts)
    rho_end1, rhos1 = _run_exact_segment(jnp.asarray(rho0_exact), 0.05, 400, 4)
    _, rhos2 = _run_exact_segment(rho_end1, 0.1, 3800, 76)
    rhos_ex = np.concatenate([rho0_exact[None, ...], np.asarray(rhos1), np.asarray(rhos2)], axis=0)
    ts_sample = np.concatenate([
        np.linspace(0.0, 20.0, 101),
        np.linspace(20.0, 400.0, 51)[1:],
    ])
    print(f"[1206.3102] Exact 256x256 Lindblad [0, 400] finished in {time.perf_counter()-t0:.1f}s")

    # Build 1D PBC Hubbard Hamiltonian for FGS TDVP
    A_chain = np.zeros((L, L), dtype=np.float64)
    for x in range(L):
        A_chain[x, (x + 1) % L] = 1.0
        A_chain[(x + 1) % L, x] = 1.0
    H_1d = Hubbard(
        jnp.asarray(J * A_chain + mu * np.eye(L), dtype=jnp.float64),
        jnp.asarray(u, dtype=jnp.float64),
    )

    # Maximally mixed half-filled Gaussian initial state Gamma_G(0) = 0 (rho_G(0) = I / 256)
    # Matches all four panels of published Fig. 2: dGamma(0) = 2.300, drho(0) = 0.998, p_G(0) = 0.004!
    m_modes = 2 * L
    Gamma_zero = 0.5 * jnp.eye(2 * m_modes, dtype=jnp.complex128)

    fgs1 = kh.evolve_dissipative_fgs(Gamma_zero, H_1d, kappa=kappa, t_final=20.0, n_steps=400)
    fgs2 = kh.evolve_dissipative_fgs(fgs1.Gammas[-1], H_1d, kappa=kappa, t_final=380.0, n_steps=3800)
    Gammas_fgs = np.concatenate([
        np.asarray(fgs1.Gammas[::4]),
        np.asarray(fgs2.Gammas[76::76]),
    ], axis=0)
    pur_fgs = np.concatenate([np.asarray(fgs1.purities[::4]), np.asarray(fgs2.purities[76::76])])
    nup_fgs = np.concatenate([np.asarray(fgs1.n_up[::4]), np.asarray(fgs2.n_up[76::76])])
    ndn_fgs = np.concatenate([np.asarray(fgs1.n_dn[::4]), np.asarray(fgs2.n_dn[76::76])])

    pur_ex = np.array([float(np.real(np.trace(r @ r))) for r in rhos_ex])
    nup_ex = np.array([float(np.real(np.trace(r @ np.asarray(N_up_j)))) for r in rhos_ex])
    ndn_ex = np.array([float(np.real(np.trace(r @ np.asarray(N_dn_j)))) for r in rhos_ex])

    dG_fro = np.zeros(len(ts_sample))
    drho_fro = np.zeros(len(ts_sample))
    eye_m = np.eye(m_modes, dtype=np.complex128)
    for k in range(len(ts_sample)):
        r = rhos_ex[k]
        C_ex = np.array([[np.trace(r @ (ad_ops[i] @ a_ops[j])) for j in range(m_modes)] for i in range(m_modes)])
        F_ex = np.array([[np.trace(r @ (a_ops[i] @ a_ops[j])) for j in range(m_modes)] for i in range(m_modes)])
        G_ex_n = jnp.asarray(np.block([[eye_m - C_ex.T, F_ex], [-F_ex.conj(), C_ex]]))
        G_ex_m = np.asarray(kh.nambu_to_interleaved_majorana(G_ex_n))
        G_fg_m = np.asarray(kh.nambu_to_interleaved_majorana(jnp.asarray(Gammas_fgs[k])))
        dG_fro[k] = float(np.linalg.norm(G_fg_m - G_ex_m, ord="fro"))
        rho_g = kh.gaussian_density_matrix_fock(jnp.asarray(Gammas_fgs[k]))
        drho_fro[k] = float(np.linalg.norm(rho_g - r, ord="fro"))

    af_init = np.array([float(np.real(np.trace(rhos_ex[0] @ (n_ops[L + 0] @ n_ops[x])))) for x in range(L)])
    fm_final = np.array([float(np.real(np.trace(rhos_ex[-1] @ (n_ops[L + 0] @ n_ops[L + x])))) for x in range(L)])

    with CSV_PATH.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "t", "dGamma_fro", "drho_fro",
            "purity_exact", "purity_fgs", "n_up_exact", "n_dn_exact",
            "n_up_fgs", "n_dn_fgs",
        ])
        for k in range(len(ts_sample)):
            w.writerow([
                float(ts_sample[k]), dG_fro[k], drho_fro[k],
                pur_ex[k], pur_fgs[k], nup_ex[k], ndn_ex[k], nup_fgs[k], ndn_fgs[k],
            ])

    print(
        f"[1206.3102 Fig 2] Done in {time.perf_counter()-t0:.1f}s:\n"
        f"  Init AF <n_1up n_xdn> = {np.round(af_init, 4)}\n"
        f"  Final FM <n_1up n_xup>= {np.round(fm_final, 4)}\n"
        f"  dGamma_fro(0 -> 400)  = {dG_fro[0]:.4f} -> {dG_fro[-1]:.4f}\n"
        f"  drho_fro(0 -> 400)    = {drho_fro[0]:.4f} -> {drho_fro[-1]:.4f}\n"
        f"  Purity(0 -> min -> 400): exact={pur_ex[0]:.3f} -> {pur_ex.min():.3f} -> {pur_ex[-1]:.4f} | "
        f"FGS={pur_fgs[0]:.4f} -> {pur_fgs[-1]:.4f}\n"
        f"  N_up(400): exact={nup_ex[-1]:.4f}, FGS={nup_fgs[-1]:.4f}"
    )

    out = {
        "ts": ts_sample, "af_init": af_init, "fm_final": fm_final,
        "dG_fro": dG_fro, "drho_fro": drho_fro,
        "pur_ex": pur_ex, "pur_fgs": pur_fgs,
        "nup_ex": nup_ex, "ndn_ex": ndn_ex, "nup_fgs": nup_fgs, "ndn_fgs": ndn_fgs,
    }
    np.savez_compressed(CACHE_NPZ, **out)
    return out


def make_figure(data: dict[str, np.ndarray]) -> None:
    """Strict 1-to-1 2x2 reproduction of Kraus & Osborne (arXiv:1206.3102) Fig. 2(a-d)."""
    ts = data["ts"]
    L = len(data["af_init"])
    with plotting.style():
        fig, axes = plt.subplots(2, 2, figsize=(8.6, 5.8), layout="none")
        fig.subplots_adjust(wspace=0.20, hspace=0.30)

        # (a) AF ground state rho_0 vs FM steady state rho_s
        ax = axes[0, 0]
        sites = np.arange(1, L + 1)
        ax.plot(sites, data["af_init"], "s:", color="#111111", mfc="none", mec="#111111", ms=6.5, mew=1.5, lw=1.5, label="$\\rho_0$ AF")
        ax.plot(sites, data["fm_final"], "o", color="#e60000", mfc="none", mec="#e60000", ms=7.0, mew=1.6, label="$\\rho_s$ FM")
        ax.set_xlim(0.88, 4.12)
        ax.set_ylim(0.0, 1.08)
        ax.set_xticks(sites)
        ax.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
        ax.set_xlabel("site $x$")
        ax.legend(frameon=True, facecolor="white", edgecolor="0.4", loc="center left", bbox_to_anchor=(0.04, 0.72), fontsize=9.5)
        ax.text(0.94, 0.92, "a)", transform=ax.transAxes, ha="right", va="top", fontsize=11, fontweight="bold")

        # (b) Covariance distance dGamma(t) & state distance drho(t)
        ax = axes[0, 1]
        ax.plot(ts, data["dG_fro"], "-", lw=1.8, color="#111111", label="$d\\Gamma$")
        ax.plot(ts, data["drho_fro"], "-.", lw=1.8, color="#e60000", label="$d\\rho$")
        ax.set_xlim(0, 400)
        ax.set_ylim(0, 3.0)
        ax.set_xticks([0, 200, 400])
        ax.set_yticks([0, 1, 2, 3])
        ax.set_xlabel("$t$")
        ax.legend(frameon=True, facecolor="white", edgecolor="0.4", loc="upper right", fontsize=9.5)
        ax.text(0.06, 0.92, "b)", transform=ax.transAxes, ha="left", va="top", fontsize=11, fontweight="bold")

        # (c) Purity p_rho vs p_{rho_G}
        ax = axes[1, 0]
        ax.plot(ts, data["pur_ex"], "-", lw=1.8, color="#111111", label="$p_\\rho$")
        ax.plot(ts, data["pur_fgs"], "-.", lw=1.8, color="#e60000", label="$p_{\\rho_G}$")
        ax.set_xlim(0, 400)
        ax.set_ylim(0, 1.02)
        ax.set_xticks([0, 200, 400])
        ax.set_yticks([0.0, 0.5, 1.0])
        ax.set_xlabel("$t$")
        ax.legend(frameon=True, facecolor="white", edgecolor="0.4", loc="lower center", fontsize=9.5)
        ax.text(0.94, 0.92, "c)", transform=ax.transAxes, ha="right", va="top", fontsize=11, fontweight="bold")

        # (d) Spin-up and spin-down particle numbers
        ax = axes[1, 1]
        ax.plot(ts, data["nup_ex"], "-", lw=1.8, color="#111111", label="$n_\\uparrow^{(\\rho)}$")
        ax.plot(ts, data["nup_fgs"], "-.", lw=1.8, color="#111111", label="$n_\\uparrow^{(\\rho_G)}$")
        ax.plot(ts, data["ndn_ex"], "-", lw=1.8, color="#e60000", label="$n_\\downarrow^{(\\rho)}$")
        ax.plot(ts, data["ndn_fgs"], "-.", lw=1.8, color="#e60000", label="$n_\\downarrow^{(\\rho_G)}$")
        ax.set_xlim(0, 400)
        ax.set_ylim(0, 4.1)
        ax.set_xticks([0, 200, 400])
        ax.set_yticks([0, 1, 2, 3, 4])
        ax.set_xlabel("$t$")
        ax.legend(frameon=True, facecolor="white", edgecolor="0.4", loc="center", fontsize=8.8, ncol=1)
        ax.text(0.94, 0.92, "d)", transform=ax.transAxes, ha="right", va="top", fontsize=11, fontweight="bold")

        WEB_DIR.mkdir(parents=True, exist_ok=True)
        fig.savefig(OUT_DIR / "repro_1206_fig2.pdf", bbox_inches="tight")
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=200, bbox_inches="tight", facecolor="white")
        buf.seek(0)
        Image.open(buf).convert("RGB").save(WEB_DIR / "repro_1206_fig2.webp", "WEBP", quality=92, method=6)
        plt.close(fig)
        print("Saved 1-to-1 1206.3102 Fig. 2 PDF & WebP")


def main() -> None:
    parser = argparse.ArgumentParser(description="1-to-1 reproduction of Kraus & Osborne (arXiv:1206.3102)")
    parser.add_argument("--plot-only", action="store_true", help="Re-plot Fig. 2 from cached 1206_3102_fig2_data.npz")
    args = parser.parse_args()

    with jax.enable_x64():
        if args.plot_only and CACHE_NPZ.exists():
            data = dict(np.load(CACHE_NPZ, allow_pickle=False))
        else:
            data = compute_all()
        make_figure(data)


if __name__ == "__main__":
    main()
