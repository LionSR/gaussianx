"""Reproduce 1+1D SU(2) LGT Table I (vacuum), Fig. 4 (static properties) & Fig. 5 (correlations) of arXiv:1805.05190.

Usage:
    JAX_PLATFORMS=cpu .venv/bin/python -B benchmarks/lgt/reproduce_su2_static.py
    JAX_PLATFORMS=cpu .venv/bin/python -B benchmarks/lgt/reproduce_su2_static.py --plot-only
"""

from __future__ import annotations

import argparse
import csv
import pathlib
import time

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

from gaussianx import plotting
from gaussianx.models import lgt
from gaussianx.operator import SU2Gauge1D
from gaussianx.vqs import FermionGaussian

OUT_DIR = pathlib.Path(__file__).resolve().parent

# Paper Table I reference values (1805.05190 Table I, N=40, eps=1)
TABLE1_REF = [
    (1.0, 1.0, -64.2559, -64.2760),
    (0.5, 1.0, -51.9578, -52.0270),
    (0.75, 1.5, -54.6641, -54.7920),
    (0.5, 1.5, -48.2457, -48.4827),
    (0.5, 2.0, -43.9929, -44.4673),
    (0.5, 3.0, -36.1139, -36.8746),
]


def _make_string_seed(vac_state: FermionGaussian, N: int, seed: int = 0) -> FermionGaussian:
    """Slightly color-perturbed interacting vacuum at half-filling N_tot = N."""
    rng = np.random.default_rng(seed)
    C0 = np.asarray(vac_state.density_matrix, dtype=np.complex128)
    P = rng.normal(scale=0.04, size=(2 * N, 2 * N)) + 1j * rng.normal(scale=0.01, size=(2 * N, 2 * N))
    P = 0.5 * (P + P.conj().T)
    # Use -C0 + P as effective single-particle Hamiltonian to preserve N occupied orbitals smoothly
    return FermionGaussian.fermi_sea(jnp.asarray(-C0 + P, dtype=jnp.complex128), N)


def _make_even_L_sector_m1m1_broken_seed(
    N: int, n1: int, n2: int, *, s1: float = -1.0, s2: float = -1.0
) -> FermionGaussian:
    """Broken-string seed constrained to N_tot = N for even L (both n1, n2 even 1-based).

    Starts from `su2_broken_string_seed` (which has N_tot = N + 2) and empties one
    adjacent odd 1-based site (removing 2 fermions) so N_tot = N matches the (-1, -1) sector.
    """
    st = lgt.su2_broken_string_seed(N, n1, n2, s1=s1, s2=s2, dtype=jnp.complex128)
    C = np.array(st.density_matrix, copy=True)
    # Choose an occupied odd 1-based site (0-based even) adjacent to n2 (or n1)
    cand = n2 - 1 if (n2 - 1) % 2 == 0 and (n2 - 1) != n1 else n2 + 1
    C[cand, cand] = 0.0
    C[N + cand, N + cand] = 0.0
    return FermionGaussian.from_density(jnp.asarray(C, dtype=jnp.complex128))


def compute_table1() -> dict[tuple[float, float], tuple[float, FermionGaussian]]:
    """Compute all 6 rows of Table I (N=40, eps=1) and return {(m, g): (E_vac, state)}."""
    N = 40
    rows = []
    vac_map: dict[tuple[float, float], tuple[float, FermionGaussian]] = {}
    print("=== Table I: SU(2) Interacting Vacuum Energies (N=40, eps=1) ===", flush=True)
    for m_val, g_val, paper_g, paper_mps in TABLE1_REF:
        t0 = time.perf_counter()
        H = SU2Gauge1D(
            N, jnp.asarray(1.0), jnp.asarray(m_val), jnp.asarray(g_val), kernel="obc", normal_only=True
        )
        res = lgt.solve_su2_ground(H, tol=1.0e-10, max_steps=600)
        e_flow = res.energy
        delta_mps_pct = 100.0 * (e_flow - paper_mps) / abs(paper_mps)
        diff_paper_g = e_flow - paper_g
        vac_map[(m_val, g_val)] = (e_flow, res.state)
        rows.append(
            {
                "N": N,
                "m": m_val,
                "g": g_val,
                "E_gaussianx": f"{e_flow:.6f}",
                "E_paper_gauss": f"{paper_g:.4f}",
                "diff_vs_paper_gauss": f"{diff_paper_g:+.6f}",
                "E_paper_mps": f"{paper_mps:.4f}",
                "Delta_vs_mps_pct": f"{delta_mps_pct:.3f}",
                "steps": res.steps,
                "residual": f"{res.residual:.2e}",
            }
        )
        print(
            f"  m={m_val:4.2f}, g={g_val:3.1f} | gaussianx={e_flow:.6f} | PaperG={paper_g:.4f} "
            f"(diff={diff_paper_g:+.6f}) | MPS={paper_mps:.4f} (Delta={delta_mps_pct:.2f}%) "
            f"| steps={res.steps} ({time.perf_counter()-t0:.2f}s)",
            flush=True,
        )

    csv_path = OUT_DIR / "table1_su2_vacuum.csv"
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return vac_map


def compute_fig4_5(vac_map: dict[tuple[float, float], tuple[float, FermionGaussian]]) -> None:
    """Compute Fig. 4 (4x3 static properties) and Fig. 5 (static-dynamical correlations)."""
    N = 40
    n1 = 7  # 1-based site 8 (even 1-based)
    cols = [
        ("m1_g1", 1.0, 1.0, 5, 23),
        ("m0.5_g1", 0.5, 1.0, 5, 23),
        ("m0.75_g1.5", 0.75, 1.5, 3, 23),
    ]

    pot_rows: list[dict] = []
    flux_rows: list[dict] = []
    cdyn_rows: list[dict] = []

    for col_tag, m_val, g_val, L_str, L_brk in cols:
        t_col = time.perf_counter()
        E_vac, vac_st = vac_map[(m_val, g_val)]
        print(f"\n=== Fig. 4 column {col_tag} (m={m_val}, g={g_val}, E_vac={E_vac:.6f}) ===", flush=True)

        prev_m1m1 = None
        prev_p1m1 = None

        for L in range(1, 25):
            n2 = n1 + L
            # 1. Sector (s1=-1, s2=-1): half-filled N_tot = 40
            H_m1 = SU2Gauge1D(
                N,
                jnp.asarray(1.0),
                jnp.asarray(m_val),
                jnp.asarray(g_val),
                n1=jnp.asarray(n1, dtype=jnp.int32),
                n2=jnp.asarray(n2, dtype=jnp.int32),
                s1=jnp.asarray(-1.0),
                s2=jnp.asarray(-1.0),
                kernel="obc",
                normal_only=True,
            )
            seeds_m1 = [_make_string_seed(vac_st, N, seed=100 + L)]
            if prev_m1m1 is not None:
                seeds_m1.append(prev_m1m1)
            if L % 2 == 1:
                seeds_m1.append(lgt.su2_broken_string_seed(N, n1, n2, s1=-1.0, s2=-1.0))
            else:
                seeds_m1.append(_make_even_L_sector_m1m1_broken_seed(N, n1, n2, s1=-1.0, s2=-1.0))

            best_m1 = None
            for sd in seeds_m1:
                res = lgt.solve_su2_ground(H_m1, init=sd, tol=1.0e-8, max_steps=600)
                if best_m1 is None or res.energy < best_m1.energy:
                    best_m1 = res
            assert best_m1 is not None
            prev_m1m1 = best_m1.state
            V_m1 = best_m1.energy - E_vac
            C2_m1 = float(H_m1.static_correlation(best_m1.state))

            # 2. Sector (s1=+1, s2=-1): relevant for EVEN L (N_tot = N + 2 = 42)
            V_p1 = np.nan
            C2_p1 = np.nan
            best_p1 = None
            H_p1 = None
            if L % 2 == 0:
                H_p1 = SU2Gauge1D(
                    N,
                    jnp.asarray(1.0),
                    jnp.asarray(m_val),
                    jnp.asarray(g_val),
                    n1=jnp.asarray(n1, dtype=jnp.int32),
                    n2=jnp.asarray(n2, dtype=jnp.int32),
                    s1=jnp.asarray(1.0),
                    s2=jnp.asarray(-1.0),
                    kernel="obc",
                    normal_only=True,
                )
                seeds_p1 = [lgt.su2_broken_string_seed(N, n1, n2, s1=1.0, s2=-1.0)]
                if prev_p1m1 is not None:
                    seeds_p1.append(prev_p1m1)
                for sd in seeds_p1:
                    res = lgt.solve_su2_ground(H_p1, init=sd, tol=1.0e-8, max_steps=600)
                    if best_p1 is None or res.energy < best_p1.energy:
                        best_p1 = res
                assert best_p1 is not None
                prev_p1m1 = best_p1.state
                V_p1 = best_p1.energy - E_vac
                C2_p1 = float(H_p1.static_correlation(best_p1.state))

            # Global ground state across parity sectors
            if best_p1 is not None and V_p1 < V_m1:
                gs_state, gs_H = best_p1.state, H_p1
                V_gs, C2_gs = V_p1, C2_p1
                s1_gs, s2_gs = 1.0, -1.0
                res_gs = best_p1.residual
            else:
                gs_state, gs_H = best_m1.state, H_m1
                V_gs, C2_gs = V_m1, C2_m1
                s1_gs, s2_gs = -1.0, -1.0
                res_gs = best_m1.residual

            pot_rows.append(
                {
                    "col": col_tag,
                    "m": m_val,
                    "g": g_val,
                    "L": L,
                    "V_m1m1": f"{V_m1:.6f}",
                    "V_p1m1": "" if np.isnan(V_p1) else f"{V_p1:.6f}",
                    "V_gs": f"{V_gs:.6f}",
                    "C2_gs": f"{C2_gs:.6f}",
                    "s1_gs": f"{s1_gs:+.0f}",
                    "s2_gs": f"{s2_gs:+.0f}",
                    "residual": f"{res_gs:.2e}",
                }
            )

            # Save flux profiles for Fig. 4 rows 2 & 3
            if L in (L_str, L_brk):
                regime_kind = "string" if L == L_str else "broken"
                flux = np.asarray(gs_H.color_flux_sq(gs_state))
                for link in range(N - 1):
                    flux_rows.append(
                        {
                            "col": col_tag,
                            "m": m_val,
                            "g": g_val,
                            "regime": regime_kind,
                            "L": L,
                            "link": link + 1,
                            "L2_sq": f"{flux[link]:.6f}",
                        }
                    )
                # Save Fig. 5 static-dynamical correlations for col 0 (m=1, g=1)
                if col_tag == "m1_g1":
                    cdyn = np.asarray(gs_H.static_dynamical_correlation(gs_state, charge=1))
                    iso_err = float(
                        max(
                            np.max(np.abs(cdyn[0] - cdyn[1])),
                            np.max(np.abs(cdyn[0] - cdyn[2])),
                        )
                    )
                    total_sum = float(np.sum(cdyn))
                    print(
                        f"  [Fig 5] L={L:2d} ({regime_kind}): peak C_dyn(n1,n1)={cdyn[0, n1]:+.6f}, "
                        f"sum_n,a C_dyn = {total_sum:+.6f}, isotropy max|diff| = {iso_err:.2e}",
                        flush=True,
                    )
                    for site in range(N):
                        cdyn_rows.append(
                            {
                                "L": L,
                                "regime": regime_kind,
                                "site": site + 1,
                                "C_dyn_x": f"{cdyn[0, site]:.8f}",
                                "C_dyn_y": f"{cdyn[1, site]:.8f}",
                                "C_dyn_z": f"{cdyn[2, site]:.8f}",
                            }
                        )

            if L in (1, 3, 5, 6, 7, 8, 9, 10, 23, 24):
                p1_str = f" V(+1,-1)={V_p1:.4f}" if not np.isnan(V_p1) else ""
                print(
                    f"  L={L:2d} | V(-1,-1)={V_m1:.4f}{p1_str} | V_gs={V_gs:.4f} | "
                    f"C2={C2_gs:+.5f} | s1={s1_gs:+.0f} | res={res_gs:.1e}",
                    flush=True,
                )
        print(f"  Column {col_tag} done in {time.perf_counter() - t_col:.1f}s.", flush=True)

    with (OUT_DIR / "fig4_su2_static.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(pot_rows[0].keys()))
        w.writeheader()
        w.writerows(pot_rows)

    with (OUT_DIR / "fig4_su2_flux.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(flux_rows[0].keys()))
        w.writeheader()
        w.writerows(flux_rows)

    with (OUT_DIR / "fig5_su2_correlations.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(cdyn_rows[0].keys()))
        w.writeheader()
        w.writerows(cdyn_rows)


def plot_fig4() -> None:
    with (OUT_DIR / "fig4_su2_static.csv").open("r", newline="") as f:
        pot_rows = list(csv.DictReader(f))
    with (OUT_DIR / "fig4_su2_flux.csv").open("r", newline="") as f:
        flux_rows = list(csv.DictReader(f))

    cols = [
        ("m1_g1", r"$m=1,\; g=1$", 5, 23),
        ("m0.5_g1", r"$m=0.5,\; g=1$", 5, 23),
        ("m0.75_g1.5", r"$m=0.75,\; g=1.5$", 3, 23),
    ]
    panel_labels = [
        ["(a)", "(b)", "(c)"],
        ["(d)", "(e)", "(f)"],
        ["(g)", "(h)", "(i)"],
        ["(j)", "(k)", "(l)"],
    ]

    with plotting.style():
        fig, axes = plt.subplots(4, 3, figsize=(10.8, 10.6))
        for ci, (tag, title, L_str, L_brk) in enumerate(cols):
            sub = [r for r in pot_rows if r["col"] == tag]
            Ls = np.array([int(r["L"]) for r in sub])
            V_gs = np.array([float(r["V_gs"]) for r in sub])
            V_m1 = np.array([float(r["V_m1m1"]) for r in sub])
            C2_gs = np.array([float(r["C2_gs"]) for r in sub])
            s1_gs = np.array([float(r["s1_gs"]) for r in sub])
            s2_gs = np.array([float(r["s2_gs"]) for r in sub])

            # Row 0: V_Q(L)/eps
            ax = axes[0, ci]
            if ci == 0:
                ax.plot(Ls, V_m1, "*", color=plotting.BLUE, ms=4.5, label=r"$(s_1,s_2)=(-1,-1)$")
                even_mask = np.array([r["V_p1m1"] != "" for r in sub])
                L_ev = Ls[even_mask]
                V_p1 = np.array([float(r["V_p1m1"]) for r in sub if r["V_p1m1"] != ""])
                ax.plot(L_ev, V_p1, "^", color=plotting.RUST, ms=4.0, label=r"$(s_1,s_2)=(+1,-1)$")
                ax.plot(Ls, V_gs, "o", mfc="none", mec=plotting.INK, ms=5.0, lw=0.8, label="Global GS")
                ax2 = ax.twinx()
                ax2.spines["right"].set_visible(True)
                ax2.spines["right"].set_color(plotting.GRAY)
                ax2.plot(Ls, s1_gs, "s", mfc="none", mec="#2E7D32", ms=3.5, label=r"$s_1$ (GS)")
                ax2.plot(Ls, s2_gs, "x", color="#9C27B0", ms=3.5, label=r"$s_2$ (GS)")
                ax2.set_ylim(-1.15, 1.15)
                ax2.set_yticks([-1, 0, 1])
                ax2.set_ylabel(r"$s_1,\; s_2$", fontsize=8)
                ax.set_ylim(0.0, 3.15)
                h1, l1 = ax.get_legend_handles_labels()
                h2, l2 = ax2.get_legend_handles_labels()
                ax.legend(h1 + h2, l1 + l2, loc="center right", fontsize=6.5)
            else:
                ax.plot(Ls, V_gs, "*", color=plotting.BLUE, ms=4.8, label="Non-Gaussian GS")
                ax.set_ylim(0.5 if ci == 1 else 0.5, 2.05 if ci == 1 else 2.65)
                ax.legend(loc="lower right", fontsize=7.5)
            ax.set_xlim(0.5, 24.5)
            ax.set_xlabel(r"$L/a$")
            if ci == 0:
                ax.set_ylabel(r"$V_Q(L)/\varepsilon$")
            ax.set_title(f"{panel_labels[0][ci]} {title}")

            # Row 1: string color-electric flux
            ax = axes[1, ci]
            f_str = [r for r in flux_rows if r["col"] == tag and r["regime"] == "string"]
            n_s = np.array([int(r["link"]) for r in f_str])
            l2_s = np.array([float(r["L2_sq"]) for r in f_str])
            ax.plot(n_s, l2_s, color=plotting.RUST, lw=1.35)
            ax.set_xlim(1, 39)
            ax.set_xlabel(r"link $n$")
            if ci == 0:
                ax.set_ylabel(r"$\langle \mathbf{L}_n^2 \rangle$")
            ax.set_title(f"{panel_labels[1][ci]} String ($L/a={L_str}$)")

            # Row 2: broken-string color-electric flux
            ax = axes[2, ci]
            f_brk = [r for r in flux_rows if r["col"] == tag and r["regime"] == "broken"]
            n_b = np.array([int(r["link"]) for r in f_brk])
            l2_b = np.array([float(r["L2_sq"]) for r in f_brk])
            ax.plot(n_b, l2_b, color=plotting.RUST, lw=1.35)
            ax.set_xlim(1, 39)
            ax.set_xlabel(r"link $n$")
            if ci == 0:
                ax.set_ylabel(r"$\langle \mathbf{L}_n^2 \rangle$")
            ax.set_title(f"{panel_labels[2][ci]} Broken string ($L/a={L_brk}$)")

            # Row 3: C_2(L)
            ax = axes[3, ci]
            ax.axhline(0.0, color=plotting.GRAY, ls=":", lw=0.7)
            ax.axhline(-0.75, color=plotting.GRAY, ls=":", lw=0.7)
            ax.plot(Ls, C2_gs, "*", color=plotting.BLUE, ms=4.8)
            ax.set_xlim(0.5, 24.5)
            ax.set_ylim(-0.78, 0.05)
            ax.set_xlabel(r"$L/a$")
            if ci == 0:
                ax.set_ylabel(r"$C_2(L)$")
            ax.set_title(f"{panel_labels[3][ci]} Static correlation")

        plotting.savepdf(fig, OUT_DIR / "fig4_su2_static.pdf")
        plt.close(fig)


def plot_fig5() -> None:
    with (OUT_DIR / "fig5_su2_correlations.csv").open("r", newline="") as f:
        rows = list(csv.DictReader(f))

    with plotting.style():
        fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.4))
        for idx, (L_val, title) in enumerate(
            [(5, r"(a) String regime ($L/a=5,\; n_1=8$)"), (23, r"(b) Broken string ($L/a=23,\; n_1=8$)")]
        ):
            sub = [r for r in rows if int(r["L"]) == L_val]
            sites = np.array([int(r["site"]) for r in sub])
            cx = np.array([float(r["C_dyn_x"]) for r in sub])
            cy = np.array([float(r["C_dyn_y"]) for r in sub])
            cz = np.array([float(r["C_dyn_z"]) for r in sub])
            ax = axes[idx]
            ax.axhline(0.0, color=plotting.GRAY, ls=":", lw=0.7)
            ax.plot(sites, cx, "--", color=plotting.RUST, lw=1.35, label=r"$C_{\mathrm{dyn}}^x$")
            ax.plot(sites, cy, "o", mfc="none", mec=plotting.BLUE, ms=4.5, label=r"$C_{\mathrm{dyn}}^y$")
            ax.plot(sites, cz, "x", color=plotting.INK, ms=4.0, label=r"$C_{\mathrm{dyn}}^z$")
            ax.set_xlim(0.5, 40.5)
            ax.set_xlabel(r"site $n$")
            ax.set_ylabel(r"$C_{\mathrm{dyn}}^\alpha(n_1, n)$")
            ax.set_title(title)
            ax.legend(loc="lower right", fontsize=8)
        plotting.savepdf(fig, OUT_DIR / "fig5_su2_correlations.pdf")
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()
    with jax.enable_x64():
        t_all = time.perf_counter()
        if not args.plot_only:
            vac_map = compute_table1()
            compute_fig4_5(vac_map)
        plot_fig4()
        plot_fig5()
        print(f"All SU(2) static outputs complete in {time.perf_counter() - t_all:.1f}s.")


if __name__ == "__main__":
    main()
