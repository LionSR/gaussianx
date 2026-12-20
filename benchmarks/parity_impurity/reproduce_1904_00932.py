r"""Complete 1-to-1 numerical reproduction of Shi, Cirac & Demler (arXiv:1904.00932).

Reproduces ALL 10 numerical figures of:
  T. Shi, J. I. Cirac & E. Demler,
  "Ultrafast molecular dynamics in terahertz-STM experiments:
   Theoretical analysis using Anderson-Holstein model",
  arXiv:1904.00932 (2019).
  (Figs. 1 and 2 are conceptual schematics; no tables appear in the paper.)

Figures reproduced 1-to-1:
  - Fig. 3  (fig_1904_3_corr_g0.pdf):      Pure Anderson (g=0) spin correlations C_{x,y,z}(j), 2x2.
  - Fig. 4  (fig_1904_4_sf_g0.pdf):        Pure Anderson (g=0) spectral function A(omega), 1x2.
  - Fig. 5  (fig_1904_5_eq_phonon.pdf):    Anderson-Holstein equilibrium n_d(g), x_0(g), C_alpha(j), 2x2.
  - Fig. 6  (fig_1904_6_sf_phonon.pdf):    Anderson-Holstein spectral function A(omega) at g=0.3, 0.8, 2x2.
  - Fig. 7  (fig_1904_7_dc_g0.pdf):        Pure Anderson (g=0) DC conductance sigma_c and n_d vs V_e, 1x2.
  - Fig. 8  (fig_1904_8_pulse_g0.pdf):     Pure Anderson (g=0) THz-pulse I(t) and n_d(t), 2x2.
  - Fig. 9  (fig_1904_9_ntr_g0.pdf):       Pure Anderson (g=0) net transported charge N_tran vs V_{e,0}, 1x2.
  - Fig. 10 (fig_1904_10_pulse_phonon.pdf): Anderson-Holstein (g=0.2) THz-pulse n_d, x_0, p_0, I(t), 2x3.
  - Fig. 11 (fig_1904_11_ntr_phonon.pdf):  Anderson-Holstein (g=0.2) N_tran(t) & avg N_tran vs V_{e,0}, 2x2.
  - Fig. 12 (fig_1904_12_rlm_tb.pdf):      Appendix E non-interacting tight-binding RLM pulse dynamics, 2x2.

Key numerical techniques (implemented in `gaussianx.models.anderson_holstein`):
  1. Exact equilibrium even-channel -> two-lead orthogonal unfolding for even L_lead:
     produces exact m_z = 0 Kondo singlets (|im_rhs| ~ 1e-6) in 1/8 the time.
  2. Exact Appendix D operator-variance particle-number penalty
     H_Lambda = Lambda * (<(N_up - N_up0)^2> + <(N_dn - N_dn0)^2>) using the exact
     identity P_z - 2 P_z f^dag f = P_{zf} and zero-extra-Pfaffian trace contraction
     for <P_z N_{b,up}> (needed in the Kondo regime, where mean-only penalty fails).
  3. Phonon-dressed Anderson-Holstein spectral function A(omega) (Eqs. 31-33 & App. C)
     convolving G^>(omega - n omega_re) and G^<(omega + n omega_re) with Poisson weights.
  4. One compiled real-time kernel per DC-bias scan; each THz-pulse amplitude is its own cached,
     checkpointed run, so a cluster array runs one amplitude per task and a killed task resumes.

CLI usage:
  PYTHONPATH=src python benchmarks/parity_impurity/reproduce_1904_00932.py --figs 3,4,5,6,12 --compute-only
  PYTHONPATH=src python benchmarks/parity_impurity/reproduce_1904_00932.py --figs 10,11 --profile full --pulse-task 3   # one amplitude
  PYTHONPATH=src python benchmarks/parity_impurity/reproduce_1904_00932.py --figs 10,11 --profile full --compute-only   # all, cached
  PYTHONPATH=src python benchmarks/parity_impurity/reproduce_1904_00932.py --plot-only   # needs pdftoppm for WebP
  PYTHONPATH=src python benchmarks/parity_impurity/reproduce_1904_00932.py --profile full --compute-only
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import matplotlib.gridspec as gridspec
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import cumulative_trapezoid

from gaussianx import driver, plotting
from gaussianx.experiment import Config, Run, cache_or_run, read_arrays, read_rows, write_arrays
from gaussianx.models import anderson_holstein as ah
from gaussianx.models import kondo_parity as kp

DEFAULT_OUT_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = DEFAULT_OUT_DIR / "data_1904"
DEFAULT_WEB_DIR = DEFAULT_OUT_DIR.parents[1] / "docs" / "assets" / "benchmarks" / "shi_2019_anderson_holstein"
DEFAULT_RUNS_DIR = DEFAULT_OUT_DIR / "runs" / "1904"  # cached pulse runs, one per amplitude (not committed)

# Paper color & style sequence for V_{e,0} = [0.5, 1, 1.5, 2]
PULSE_V0_TRACES = [0.5, 1.0, 1.5, 2.0]
# All nonzero amplitudes of the N_tran scans (Figs. 9, 11); the traces are a subset of them
PULSE_V0_SCAN = np.array([0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0])
V0_ALL = np.concatenate([[0.0], PULSE_V0_SCAN])
TRACE_ROWS = np.searchsorted(PULSE_V0_SCAN, PULSE_V0_TRACES)
PULSE_COLORS = ["#0072BD", "#D95319", "#EDB120", "#7E2F8E"]
PULSE_STYLES = [
    {"ls": "-", "marker": None, "lw": 1.3},
    {"ls": ":", "marker": None, "lw": 1.45},
    {"ls": "-", "marker": "o", "lw": 0.95, "ms": 2.6, "mfc": "none", "mew": 0.75},
    {"ls": "--", "marker": "+", "lw": 0.9, "ms": 3.2, "mew": 0.8},
]


# ============================================================================
# Shared drivers (penalized equilibrium, two-lead unfolding, pulse batches)
# ============================================================================


def solve_two_lead_equilibrium(
    L_lead: int,
    *,
    eps_d: float,
    U: float,
    Gamma: float,
    g: float = 0.0,
    omega_b: float = 1.0,
    is_kondo: bool = False,
    static_frame: bool = False,
    op_pen: float = 0.0,
    tol: float = 1e-8,
    max_steps: int = 600,
) -> tuple[ah.AndersonHolsteinHamiltonian, ah.AndersonHolsteinState]:
    """Solve equilibrium on the folded L_lead chain and unfold exactly to two leads."""
    V = math.sqrt(Gamma)
    gam_e = 1.0
    H_e = ah.anderson_holstein_chain(
        L_lead,
        eps_d=eps_d,
        U=U,
        V=V,
        omega_b=omega_b,
        g=g,
        n_0=2.0,
        gamma=gam_e,
        two_leads_folded=True,
        static_frame=static_frame,
    )
    if is_kondo:
        # Adiabatic continuation if Gamma is small so large L_lead stays strictly on m_z=0 singlet
        if Gamma < 0.08:
            H_hi = ah.anderson_holstein_chain(
                L_lead,
                eps_d=eps_d,
                U=U,
                V=math.sqrt(0.16),
                omega_b=omega_b,
                g=g,
                n_0=2.0,
                gamma=gam_e,
                two_leads_folded=True,
                static_frame=static_frame,
            )
            Gf0 = ah.even_channel_kondo_seed(L_lead, gamma=gam_e, mix_eps=0.04)
            lp0 = 0.0 if static_frame else 0.5 * g / omega_b
            sd = ah.AndersonHolsteinState(
                Delta_R=jnp.zeros(2, dtype=jnp.float64),
                Gamma_b=jnp.eye(2, dtype=jnp.float64),
                Gamma_f=Gf0,
                lam=jnp.array([0.0, lp0], dtype=jnp.float64),
            )
            cur = ah.solve_anderson_holstein_ground(H_hi, sd, tol=tol, max_steps=max_steps).checked().value
            for g_mid in (0.10, 0.065):
                H_m = ah.anderson_holstein_chain(
                    L_lead,
                    eps_d=eps_d,
                    U=U,
                    V=math.sqrt(g_mid),
                    omega_b=omega_b,
                    g=g,
                    n_0=2.0,
                    gamma=gam_e,
                    two_leads_folded=True,
                    static_frame=static_frame,
                )
                cur = ah.solve_anderson_holstein_ground(H_m, cur, tol=tol, max_steps=max_steps).checked().value
            res_e = ah.solve_anderson_holstein_ground(H_e, cur, tol=tol, max_steps=max_steps).checked()
        else:
            Gf0 = ah.even_channel_kondo_seed(L_lead, gamma=gam_e, mix_eps=0.04)
            lp0 = 0.0 if static_frame else 0.5 * g / omega_b
            sd = ah.AndersonHolsteinState(
                Delta_R=jnp.zeros(2, dtype=jnp.float64),
                Gamma_b=jnp.eye(2, dtype=jnp.float64),
                Gamma_f=Gf0,
                lam=jnp.array([0.0, lp0], dtype=jnp.float64),
            )
            res_e = ah.solve_anderson_holstein_ground(H_e, sd, tol=tol, max_steps=max_steps).checked()
    else:
        res_e = ah.solve_anderson_holstein_best_ground(H_e, branch="occ", tol=tol, max_steps=max_steps).checked()

    st_e = res_e.value
    if op_pen > 0.0:
        # Relax under H_e + H_Lambda with exact integer spin targets, so t = 0 is stationary under the penalised flow.
        tu0, td0 = H_e.spin_numbers(st_e)
        H_pen = H_e.with_number_penalty(st_e, op_pen, target_n_up=float(round(float(tu0))), target_n_dn=float(round(float(td0))))
        st_e = ah.solve_anderson_holstein_ground(
            H_pen, st_e, tol=tol, max_steps=max_steps, real_equilibrium=True, auto_static=False
        ).checked().value

    st_2L, gam_2L = ah.unfold_even_to_two_leads(st_e, L_lead, gamma_even=gam_e)
    H_2L = ah.anderson_holstein_two_leads(
        L_lead,
        eps_d=eps_d,
        U=U,
        V_L=V,
        omega_b=omega_b,
        g=g,
        n_0=2.0,
        gamma=gam_2L,
        static_frame=static_frame,
    )
    return H_2L, st_2L


PULSE_CHUNK = 240  # real-time steps between checkpoints, a multiple of every stride
PULSE_COLUMNS = ("n_d", "x", "p", "I_L", "I_R", "N_tot", "N_L", "E")


def run_pulse(
    run: Run,
    H_2L: ah.AndersonHolsteinHamiltonian,
    st_2L: ah.AndersonHolsteinState,
    V0: float,
    *,
    dt: float,
    t_max: float,
    stride: int,
    op_pen: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Evolve one THz-pulse amplitude `V0` from the two-lead equilibrium.

    Returns (t_grid, series) with series of shape (n_samples + 1, len(PULSE_COLUMNS)): n_d, x, p, I_L, I_R,
    N_tot, N_L and the physical energy E (paper current I_paper = -I_L; net charge L->R is int I_L dt).
    The state and the samples so far are saved in `run` every `PULSE_CHUNK` steps, so a killed job resumes.
    """
    H_rt = H_2L.with_real_equilibrium(False)
    st = st_2L.evolution_state(H_rt, real_time=True)
    if op_pen > 0.0:
        # Exact integer spin targets matching the H_Lambda equilibrium relaxation
        tu, td = H_rt.spin_numbers(st)
        H_rt = H_rt.with_number_penalty(
            st, op_pen, target_n_up=float(round(float(tu))), target_n_dn=float(round(float(td)))
        )
    n_steps = (int(round(t_max / dt)) // stride) * stride
    t_grid = np.arange(n_steps // stride + 1, dtype=np.float64) * (dt * stride)

    def biased(H_b, t):
        return H_b.with_bias(0.0, ah.thz_voltage_pulse(t, V0=V0, t_c=5.0, alpha=1.0, omega_d=1.0))

    def rhs_t(s, t, H_b):
        return s.real_time_rhs(biased(H_b, t))

    def obs_t(s, t, H_b, _):
        o = biased(H_b, t).observables(s)
        return jnp.array([o.n_d, o.x, o.p, o.I_L, o.I_R, o.N_tot, o.N_L, o.energy])

    chunk = jax.jit(
        lambda s, H_b, t0, k: driver.sample_path_t(rhs_t, s, H_b, dt, k, obs_t, stride=stride, t0=t0), static_argnums=3
    )
    samples, done, name = jnp.zeros((t_grid.size, len(PULSE_COLUMNS))), 0, "pulse.eqx"
    if run.state_path(name).is_file():
        st, samples, done = run.load_state((st, samples, jnp.zeros((), jnp.int32)), name)
        done = int(done)
    t_wall = time.perf_counter()
    while done < n_steps:
        k = min(PULSE_CHUNK, n_steps - done)
        st, obs = jax.block_until_ready(chunk(st, H_rt, done * dt, k))
        samples = samples.at[done // stride : (done + k) // stride + 1].set(obs)
        done += k
        if done < n_steps:
            run.save_state((st, samples, jnp.asarray(done, jnp.int32)), name)
        print(f"    t = {done * dt:.2f} / {t_max:g} ({time.perf_counter() - t_wall:.0f} s)", flush=True)
    run.state_path(name).unlink(missing_ok=True)
    return t_grid, np.asarray(samples)


# ============================================================================
# Figure 3 & Figure 4 — Pure Anderson (g = 0) Correlations & Spectral Function
# ============================================================================


def chain_tol(n_sites: int) -> float:
    """Stationarity tolerance of the equilibrium chain solves (Figs. 3-6), just above the float64 floor.

    The energy is about 2.5 per site, float64 resolves energy changes of about 5.5e-16 n_sites, and a step
    at residual r changes the energy by about r**2, so no line search reaches a residual below about
    2.4e-8 sqrt(n_sites) on every machine; a fixed 1e-8 converges or not depending on the CPU's rounding.
    The same bound sets the lead tolerance of bench_fig7_anderson_holstein.py.
    """
    return 4e-8 * math.sqrt(n_sites)


CONTROL_HZ = 0.05  # impurity field of the C_y = C_z control (m_z != 0)


def compute_fig3_and_fig4(data_dir: Path, *, N_bath: int = 101) -> tuple[dict, dict]:
    """Compute Fig. 3 (spin correlations, 2x2) and Fig. 4 (spectral functions, 1x2) at N_bath=101."""
    print(f"=== Computing Figs. 3 & 4 (Pure Anderson g=0, N_bath={N_bath}) ===")
    t0 = time.perf_counter()
    gamma = 1.0 if ((N_bath - 1) // 2) % 2 == 0 else -1.0
    eps_d = -0.5

    cases = [
        ("a", 1.00, 0.16, 0.0, False),
        ("b", 1.00, 0.04, 0.0, True),
        ("c", 0.25, 0.04, 1.0, False),
        ("d", 0.05, 0.04, 1.0, True),
    ]
    omega_grid = np.linspace(-4.0, 4.0, 1601)
    d3: dict[str, np.ndarray] = {"N_bath": np.array(N_bath, dtype=np.int32), "sites": np.arange(1, N_bath + 1)}
    d4: dict[str, np.ndarray] = {"N_bath": np.array(N_bath, dtype=np.int32), "omega": omega_grid}

    state_a = None
    for tag, U, Gamma, f_occ, do_spec in cases:
        tc = time.perf_counter()
        V = math.sqrt(Gamma)
        H = kp.anderson_chain(N_bath, eps_d=eps_d, U=U, V=V, t_0=1.0, gamma=gamma, two_leads=True)
        if tag == "b" and state_a is not None:
            cur = state_a
            for g_mid in (0.12, 0.09, 0.065, 0.05):
                H_m = kp.anderson_chain(
                    N_bath, eps_d=eps_d, U=U, V=math.sqrt(g_mid), t_0=1.0, gamma=gamma, two_leads=True
                )
                cur = kp.solve_parity_ground(H_m, cur, dt=0.05, tol=chain_tol(N_bath), max_steps=4000).checked().value
            res = kp.solve_parity_ground(H, cur, dt=0.05, tol=chain_tol(N_bath), max_steps=4000).checked()
        else:
            sd = kp.anderson_seed(H.h_bath, f_occ=f_occ, gamma=gamma, mix_eps=0.03)
            res = kp.solve_parity_ground(H, sd, dt=0.05, tol=chain_tol(N_bath), max_steps=4000).checked()
            if tag == "a":
                state_a = res.value
        nd = float(H.impurity_occupancy(res.value))
        mz = float(H.impurity_mz(res.value))
        sc = H.spin_correlations(res.value)
        cx, cy, cz = 0.5 * np.asarray(sc.chi_x), 0.5 * np.asarray(sc.chi_y), 0.5 * np.asarray(sc.chi_z)
        d3[f"{tag}_cx"] = cx
        d3[f"{tag}_cy"] = cy
        d3[f"{tag}_cz"] = cz
        d3[f"{tag}_meta"] = np.array([U, Gamma, nd, mz], dtype=np.float64)
        d3[f"{tag}_residual"], d3[f"{tag}_steps"] = res.residual, res.steps
        print(
            f"  [Fig3({tag})] ({time.perf_counter()-tc:.1f}s) U={U}, G={Gamma}: "
            f"nd={nd:.4f}, mz={mz:+.1e}, C(1)=({cx[0]:+.5f},{cy[0]:+.5f},{cz[0]:+.5f}), "
            f"max|Cx-Cy|={float(np.max(np.abs(cx-cy))):.2e}"
        )
        if do_spec:
            ts = time.perf_counter()
            Aw = np.asarray(H.spectral_function(res.value, omega_grid, delta=0.01, t_max=300.0, n_t=3000))
            sp_tag = "a" if tag == "b" else "b"
            d4[f"{sp_tag}_Aw"] = Aw
            d4[f"{sp_tag}_meta"] = np.array([U, Gamma, nd, float(np.trapezoid(Aw, omega_grid))], dtype=np.float64)
            print(
                f"  [Fig4({sp_tag})] ({time.perf_counter()-ts:.1f}s) int A dw={float(np.trapezoid(Aw, omega_grid)):.4f}, "
                f"max A={Aw.max():.3f} at w={omega_grid[int(np.argmax(Aw))]:+.3f}"
            )

    # Control for C_y = C_z: the chain of panel (a) in a field h_z, where m_z != 0 and the identity must fail
    H_h = kp.anderson_chain(N_bath, eps_d=eps_d, U=1.0, V=math.sqrt(0.16), t_0=1.0, gamma=gamma, two_leads=True, hz=CONTROL_HZ)
    sd = kp.anderson_seed(H_h.h_bath, f_occ=0.0, gamma=gamma, mix_eps=0.03)
    res = kp.solve_parity_ground(H_h, sd, dt=0.05, tol=chain_tol(N_bath), max_steps=4000).checked()
    sc = H_h.spin_correlations(res.value)
    d3["control_cy"], d3["control_cz"] = 0.5 * np.asarray(sc.chi_y), 0.5 * np.asarray(sc.chi_z)
    d3["control_hz"], d3["control_mz"] = CONTROL_HZ, float(H_h.impurity_mz(res.value))
    d3["control_residual"], d3["control_steps"] = res.residual, res.steps
    print(f"  [Fig3 control h_z={CONTROL_HZ}] mz={d3['control_mz']:+.4f}, max|Cy-Cz|={np.max(np.abs(d3['control_cy'] - d3['control_cz'])):.2e}")

    meta = "U, Gamma, n_d, m_z"
    write_fig(data_dir, 3, d3, dict.fromkeys([k for k in d3 if k.endswith(("_cx", "_cy", "_cz"))] + ["sites"], ("site",)) | dict.fromkeys([k for k in d3 if k.endswith("_meta")], ("meta",)), meta=meta, residual="final stationarity residual and accepted steps of each solve (tolerance chain_tol: 4e-8 sqrt(N_bath))")
    write_fig(data_dir, 4, d4, {"omega": ("omega",), "a_Aw": ("omega",), "b_Aw": ("omega",), "a_meta": ("meta",), "b_meta": ("meta",)}, meta="U, Gamma, n_d, integral of A over omega")
    print(f"Saved fig3.nc & fig4.nc in {time.perf_counter()-t0:.1f}s")
    return d3, d4


def plot_fig3(d3: dict, pdf_path: Path, webp_path: Path | None = None) -> None:
    sites = np.asarray(d3["sites"])
    mask = sites <= 100
    specs = [
        (0, 0, "a", r"(a)", (-0.05, 0.002), 1.0, [-0.04, -0.02, 0.0]),
        (0, 1, "b", r"(b)", (-0.03, 0.0012), 1.0, [-0.03, -0.02, -0.01, 0.0]),
        (1, 0, "c", r"(c)", (-8.8, 0.35), 1e3, [-8, -4, 0]),
        (1, 1, "d", r"(d)", (-5.35, 0.25), 1e3, [-5, -4, -3, -2, -1, 0]),
    ]
    with plotting.style():
        fig, axes = plt.subplots(2, 2, figsize=(7.6, 6.6), layout="constrained")
        for r, c, tag, lbl, ylim, scale, yticks in specs:
            ax = axes[r, c]
            cx = np.asarray(d3[f"{tag}_cx"])[mask] * scale
            cy = np.asarray(d3[f"{tag}_cy"])[mask] * scale
            cz = np.asarray(d3[f"{tag}_cz"])[mask] * scale
            s = sites[mask]
            ax.plot(s, cx, "-", color="#0072BD", lw=1.25, label=r"$C_x$")
            ax.plot(s, cy, "o", color="black", ms=3.2, mfc="none", mew=0.85, label=r"$C_y$")
            ax.plot(s, cz, "+", color="#E31A1C", ms=3.5, mew=0.9, label=r"$C_z$")
            ax.set_xlim(0, 100)
            ax.set_xticks([0, 50, 100])
            ax.set_ylim(*ylim)
            ax.set_yticks(yticks)
            ax.set_xlabel("lattice site")
            if scale > 1.0:
                ax.text(0.01, 1.02, r"$\times 10^{-3}$", transform=ax.transAxes, fontsize=8.5)
            ax.text(0.84, 0.08, lbl, transform=ax.transAxes, fontsize=13, fontweight="bold")
            ax.legend(loc="center right", bbox_to_anchor=(0.94, 0.65), frameon=True, edgecolor="black", fontsize=8.5)
        plotting.savefig(fig, pdf_path, webp=webp_path)
        plt.close(fig)


def plot_fig4(d4: dict, pdf_path: Path, webp_path: Path | None = None) -> None:
    w = np.asarray(d4["omega"])
    with plotting.style():
        fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.4), layout="constrained")
        for idx, (tag, lbl, ymax, yticks) in enumerate([("a", "(a)", 4.2, [0, 1, 2, 3, 4]), ("b", "(b)", 7.0, [0, 2, 4, 6])]):
            ax = axes[idx]
            Aw = np.asarray(d4[f"{tag}_Aw"])
            ax.plot(w, Aw, "-", color="#0072BD", lw=1.25)
            ax.set_xlim(-4.0, 4.0)
            ax.set_xticks([-4, -2, 0, 2, 4])
            ax.set_ylim(0.0, ymax)
            ax.set_yticks(yticks)
            ax.set_xlabel(r"$\omega$")
            if idx == 0:
                ax.set_ylabel(r"$\mathcal{A}(\omega)$")
            ax.text(0.04, 0.86, lbl, transform=ax.transAxes, fontsize=13, fontweight="bold")
        plotting.savefig(fig, pdf_path, webp=webp_path)
        plt.close(fig)


# ============================================================================
# Figure 5 — Anderson-Holstein Equilibrium n_d, x_0, and C_alpha(j)
# ============================================================================


def compute_fig5(data_dir: Path) -> dict:
    """Compute Fig. 5 (2x2): Kondo (N_bath=101, U=1, Gamma=0.16) & DO (N_bath=100, U=0.05, Gamma=0.04)."""
    print("=== Computing Fig. 5 (Anderson-Holstein equilibrium, N_bath=101/100) ===")
    t0 = time.perf_counter()
    eps_d, omega_b = -0.5, 1.0

    g_kondo = np.linspace(0.0, 1.0, 31)
    g_do = np.unique(
        np.concatenate(
            [
                np.linspace(0.0, 0.44, 12),
                np.linspace(0.46, 0.56, 16),
                np.linspace(0.58, 1.0, 12),
            ]
        )
    )
    g_corr_list = [0.1, 0.5, 0.9]
    tol = chain_tol(101)

    # (a)-(b) Kondo regime: U=1, Gamma=0.16, N_bath=101 (exact odd-chain m_z=0 singlet)
    N_k = 101
    gam_k = 1.0 if ((N_k - 1) // 2) % 2 == 0 else -1.0
    V_k = math.sqrt(0.16)
    H_kp_k = kp.anderson_chain(N_k, eps_d=eps_d, U=1.0, V=V_k, gamma=gam_k, two_leads=True)
    nd_k, x_k, mz_k, res_k, steps_k = (np.zeros_like(g_kondo) for _ in range(5))
    cur_st = None
    for i, gv in enumerate(g_kondo):
        H = ah.anderson_holstein_chain(
            N_k, eps_d=eps_d, U=1.0, V=V_k, omega_b=omega_b, g=float(gv), n_0=2.0, gamma=gam_k, two_leads_folded=True
        )
        sd = ah.anderson_holstein_seed(H, f_occ=0.0) if cur_st is None else cur_st
        res = ah.solve_anderson_holstein_ground(H, sd, tol=tol, max_steps=600).checked()
        cur_st = res.value
        obs = H.observables(cur_st)
        nd_k[i], x_k[i], mz_k[i] = float(obs.n_d), float(obs.x), float(obs.m_z)
        res_k[i], steps_k[i] = res.residual, res.steps
    print(f"  [Fig5a Kondo sweep] ({time.perf_counter()-t0:.1f}s) nd: {nd_k[0]:.3f}->{nd_k[-1]:.3f}, x: {x_k[0]:+.3f}->{x_k[-1]:+.3f}")

    corr_k, solved_k = {}, []
    for gv in g_corr_list:
        H = ah.anderson_holstein_chain(
            N_k, eps_d=eps_d, U=1.0, V=V_k, omega_b=omega_b, g=gv, n_0=2.0, gamma=gam_k, two_leads_folded=True
        )
        sd = ah.anderson_holstein_empty_seed(H) if gv > 0.7 else ah.anderson_holstein_seed(H, f_occ=0.0)
        res = ah.solve_anderson_holstein_ground(H, sd, tol=tol, max_steps=600).checked()
        sc = H_kp_k.spin_correlations(res.value.fermions)
        cx = 0.5 * np.asarray(sc.chi_x)[:100]
        corr_k[gv] = cx
        solved_k.append((float(H.observables(res.value).m_z), res.residual, res.steps))
        print(f"  [Fig5b Kondo g={gv:.1f}] C(1)={cx[0]:+.5f}, nd={float(H.impurity_occupancy(res.value)):.4f}")

    # (c)-(d) Double-occ regime: U=0.05, Gamma=0.04, N_bath=100 (exact published size, sharp step at g ~ 0.505!)
    t1 = time.perf_counter()
    N_d = 100
    gam_d = 1.0
    V_d = math.sqrt(0.04)
    H_kp_d = kp.anderson_chain(N_d, eps_d=eps_d, U=0.05, V=V_d, gamma=gam_d, two_leads=True)
    nd_d, x_d, res_d, steps_d = (np.zeros_like(g_do) for _ in range(4))
    cur_st = None
    for i, gv in enumerate(g_do):
        H = ah.anderson_holstein_chain(
            N_d, eps_d=eps_d, U=0.05, V=V_d, omega_b=omega_b, g=float(gv), n_0=2.0, gamma=gam_d, two_leads_folded=True
        )
        if 0.46 <= gv <= 0.56:
            res = ah.solve_anderson_holstein_best_ground(H, branch="both", tol=tol, max_steps=600).checked()
        elif cur_st is not None:
            res = ah.solve_anderson_holstein_ground(H, cur_st, tol=tol, max_steps=600).checked()
        else:
            res = ah.solve_anderson_holstein_best_ground(H, branch="occ", tol=tol, max_steps=600).checked()
        cur_st = res.value
        obs = H.observables(cur_st)
        nd_d[i] = float(obs.n_d)
        x_d[i] = float(obs.x)
        res_d[i], steps_d[i] = res.residual, res.steps
    print(f"  [Fig5c DO sweep] ({time.perf_counter()-t1:.1f}s) nd: {nd_d[0]:.3f}->{nd_d[-1]:.3f}, x: {x_d[0]:+.3f}->{x_d[-1]:+.3f}")

    corr_d, solved_d = {}, []
    for gv in g_corr_list:
        H = ah.anderson_holstein_chain(
            N_d, eps_d=eps_d, U=0.05, V=V_d, omega_b=omega_b, g=gv, n_0=2.0, gamma=gam_d, two_leads_folded=True
        )
        branch = "both" if 0.45 <= gv <= 0.56 else ("empty" if gv > 0.56 else "occ")
        res = ah.solve_anderson_holstein_best_ground(H, branch=branch, tol=tol, max_steps=600).checked()
        sc = H_kp_d.spin_correlations(res.value.fermions)
        cx = 0.5 * np.asarray(sc.chi_x)[:100]
        corr_d[gv] = cx
        solved_d.append((float(H.observables(res.value).m_z), res.residual, res.steps))
        print(f"  [Fig5d DO g={gv:.1f}] C(1)={cx[0]:+.5f}, nd={float(H.impurity_occupancy(res.value)):.4f}")

    d5 = {
        "g_kondo": g_kondo,
        "nd_kondo": nd_k,
        "x_kondo": x_k,
        "g_do": g_do,
        "nd_do": nd_d,
        "x_do": x_d,
        "sites": np.arange(1, 101),
        "k_c_01": corr_k[0.1],
        "k_c_05": corr_k[0.5],
        "k_c_09": corr_k[0.9],
        "d_c_01": corr_d[0.1],
        "d_c_05": corr_d[0.5],
        "d_c_09": corr_d[0.9],
        "mz_kondo": mz_k,
        "residual_kondo": res_k,
        "steps_kondo": steps_k,
        "residual_do": res_d,
        "steps_do": steps_d,
        "g_corr": np.asarray(g_corr_list),
    }
    for key, solved in (("k", solved_k), ("d", solved_d)):
        d5[f"{key}_corr_mz"], d5[f"{key}_corr_residual"], d5[f"{key}_corr_steps"] = map(np.asarray, zip(*solved, strict=True))
    dims = dict.fromkeys(["g_kondo", "nd_kondo", "x_kondo", "mz_kondo", "residual_kondo", "steps_kondo"], ("g_kondo",))
    dims |= dict.fromkeys(["g_do", "nd_do", "x_do", "residual_do", "steps_do"], ("g_do",))
    dims |= dict.fromkeys(["sites", "k_c_01", "k_c_05", "k_c_09", "d_c_01", "d_c_05", "d_c_09"], ("site",))
    dims |= dict.fromkeys(["g_corr"] + [f"{k}_corr_{q}" for k in "kd" for q in ("mz", "residual", "steps")], ("g_corr",))
    write_fig(data_dir, 5, d5, dims, residual="final stationarity residual and accepted steps of each solve (tolerance chain_tol: 4e-8 sqrt(N_bath))")
    print(f"Saved fig5.nc in {time.perf_counter()-t0:.1f}s")
    return d5


def plot_fig5(d5: dict, pdf_path: Path, webp_path: Path | None = None) -> None:
    sites = np.asarray(d5["sites"])
    with plotting.style():
        fig, axes = plt.subplots(2, 2, figsize=(7.6, 6.8), layout="constrained")

        # (a) Kondo n_d, x_0
        ax = axes[0, 0]
        ax.plot(d5["g_kondo"], d5["nd_kondo"], "-", color="#0072BD", lw=1.4, label=r"$n_d$")
        ax.plot(d5["g_kondo"], d5["x_kondo"], "o", color="#D95319", ms=3.5, mfc="none", mew=0.95, label=r"$x_0$")
        ax.set_xlim(0.0, 1.0)
        ax.set_xticks([0, 0.5, 1])
        ax.set_ylim(-4.0, 2.0)
        ax.set_yticks([-4, -2, 0, 2])
        ax.set_xlabel(r"$g$")
        ax.text(0.05, 0.08, "(a)", transform=ax.transAxes, fontsize=13, fontweight="bold")
        ax.legend(loc="upper right", frameon=True, edgecolor="black", fontsize=8.5)

        # (b) Kondo C_alpha(j)
        ax = axes[0, 1]
        ax.plot(sites, d5["k_c_01"], "-", color="#0072BD", lw=1.25, label=r"$g=0.1$")
        ax.plot(sites, d5["k_c_05"], "o", color="#D95319", ms=3.2, mfc="none", mew=0.9, label=r"$g=0.5$")
        ax.plot(sites, d5["k_c_09"], "*", color="black", ms=3.4, mew=0.75, label=r"$g=0.9$")
        ax.set_xlim(0, 100)
        ax.set_xticks([0, 50, 100])
        ax.set_ylim(-0.05, 0.002)
        ax.set_yticks([-0.04, -0.02, 0.0])
        ax.set_xlabel("lattice site")
        ax.text(0.06, 0.08, "(b)", transform=ax.transAxes, fontsize=13, fontweight="bold")
        ax.legend(loc="upper right", bbox_to_anchor=(0.96, 0.88), frameon=True, edgecolor="black", fontsize=8.5)

        # (c) DO n_d, x_0
        ax = axes[1, 0]
        ax.plot(d5["g_do"], d5["nd_do"], "-", color="#0072BD", lw=1.4, label=r"$n_d$")
        ax.plot(d5["g_do"], d5["x_do"], "o", color="#E31A1C", ms=3.4, mfc="none", mew=0.9, label=r"$x_0$")
        ax.set_xlim(0.0, 1.0)
        ax.set_xticks([0, 0.5, 1])
        ax.set_ylim(-4.0, 2.0)
        ax.set_yticks([-4, -2, 0, 2])
        ax.set_xlabel(r"$g$")
        ax.text(0.05, 0.08, "(c)", transform=ax.transAxes, fontsize=13, fontweight="bold")
        ax.legend(loc="upper right", frameon=True, edgecolor="black", fontsize=8.5)

        # (d) DO C_alpha(j)
        ax = axes[1, 1]
        ax.plot(sites, d5["d_c_01"], "-", color="#0072BD", lw=1.25, label=r"$g=0.1$")
        ax.plot(sites, d5["d_c_05"], "o", color="#D95319", ms=3.2, mfc="none", mew=0.9, label=r"$g=0.5$")
        ax.plot(sites, d5["d_c_09"], "*", color="black", ms=3.4, mew=0.75, label=r"$g=0.9$")
        ax.set_xlim(0, 100)
        ax.set_xticks([0, 50, 100])
        ax.set_ylim(-0.01, 0.0004)
        ax.set_yticks([-0.01, -0.005, 0.0])
        ax.set_xlabel("lattice site")
        ax.text(0.06, 0.08, "(d)", transform=ax.transAxes, fontsize=13, fontweight="bold")
        ax.legend(loc="center right", bbox_to_anchor=(0.96, 0.56), frameon=True, edgecolor="black", fontsize=8.5)

        plotting.savefig(fig, pdf_path, webp=webp_path)
        plt.close(fig)


# ============================================================================
# Figure 6 — Anderson-Holstein Spectral Function A(omega) at g = 0.3, 0.8
# ============================================================================


def compute_fig6(data_dir: Path, *, N_bath: int = 101) -> dict:
    """Compute Fig. 6 (2x2): phonon-dressed spectral functions at published panel values g=0.3, 0.8."""
    print(f"=== Computing Fig. 6 (Anderson-Holstein spectra, N_bath={N_bath}) ===")
    t0 = time.perf_counter()
    gamma = 1.0 if ((N_bath - 1) // 2) % 2 == 0 else -1.0
    eps_d, Gamma, omega_b = -0.5, 0.04, 1.0
    V = math.sqrt(Gamma)
    w_grid = np.linspace(-4.0, 4.0, 1601)

    d6: dict[str, np.ndarray] = {"N_bath": np.array(N_bath, dtype=np.int32), "omega": w_grid}
    specs = [
        ("a", 1.00, 0.3),
        ("b", 0.05, 0.3),
        ("c", 1.00, 0.8),
        ("d", 0.05, 0.8),
    ]
    for tag, U, g_val in specs:
        tc = time.perf_counter()
        H = ah.anderson_holstein_chain(
            N_bath, eps_d=eps_d, U=U, V=V, omega_b=omega_b, g=g_val, n_0=2.0, gamma=gamma, two_leads_folded=True
        )
        if g_val > 0.6:
            res = ah.solve_anderson_holstein_ground(H, ah.anderson_holstein_empty_seed(H), tol=chain_tol(N_bath), max_steps=600).checked()
        elif U > 0.5:
            # Adiabatic continuation from Gamma=0.16 to 0.04 to guarantee pure Kondo singlet
            H_hi = ah.anderson_holstein_chain(
                N_bath, eps_d=eps_d, U=U, V=math.sqrt(0.16), omega_b=omega_b, g=g_val, n_0=2.0, gamma=gamma, two_leads_folded=True
            )
            cur = ah.solve_anderson_holstein_ground(H_hi, ah.anderson_holstein_seed(H_hi, f_occ=0.0), tol=chain_tol(N_bath), max_steps=600).checked().value
            for gm in (0.10, 0.065):
                H_m = ah.anderson_holstein_chain(
                    N_bath, eps_d=eps_d, U=U, V=math.sqrt(gm), omega_b=omega_b, g=g_val, n_0=2.0, gamma=gamma, two_leads_folded=True
                )
                cur = ah.solve_anderson_holstein_ground(H_m, cur, tol=chain_tol(N_bath), max_steps=600).checked().value
            res = ah.solve_anderson_holstein_ground(H, cur, tol=chain_tol(N_bath), max_steps=600).checked()
        else:
            res = ah.solve_anderson_holstein_best_ground(H, branch="occ", tol=chain_tol(N_bath), max_steps=600).checked()
        obs = H.observables(res.value)
        Aw, w_re, alpha = H.spectral_function(
            res.value, w_grid, delta=0.01, t_max=300.0, n_t=3000, return_phonon_params=True
        )
        Aw = np.asarray(Aw)
        norm = float(np.trapezoid(Aw, w_grid))
        # Control for the normalisation: Eq. (45) without the phonon sidebands (n = 0 only) must give e^{-alpha}
        A0 = np.asarray(H.spectral_function(res.value, w_grid, delta=0.01, t_max=300.0, n_t=3000, n_ph_max=1))
        d6[f"{tag}_norm_n0"] = float(np.trapezoid(A0, w_grid))
        d6[f"{tag}_residual"], d6[f"{tag}_steps"] = res.residual, res.steps
        d6[f"{tag}_Aw"] = Aw
        d6[f"{tag}_meta"] = np.array(
            [U, g_val, float(obs.n_d), float(obs.m_z), float(obs.x), w_re, alpha, norm], dtype=np.float64
        )
        print(
            f"  [Fig6({tag}) U={U}, g={g_val}] ({time.perf_counter()-tc:.1f}s) "
            f"nd={float(obs.n_d):.3f} mz={float(obs.m_z):+.1e} w_re={w_re:.3f} alpha={alpha:.4f} "
            f"norm={norm:.4f} maxA={Aw.max():.2f} at w={w_grid[int(np.argmax(Aw))]:+.2f}"
        )

    dims = {"omega": ("omega",)} | {f"{t}_Aw": ("omega",) for t in "abcd"} | {f"{t}_meta": ("meta",) for t in "abcd"}
    write_fig(
        data_dir, 6, d6, dims,
        meta="U, g, n_d, m_z, x_0, omega_re, alpha, integral of A over omega",
        control="*_norm_n0: integral of A with the n = 0 term of Eq. (45) only, which must equal exp(-alpha)",
        residual="final stationarity residual and accepted steps of each solve (tolerance chain_tol: 4e-8 sqrt(N_bath))",
    )
    print(f"Saved fig6.nc in {time.perf_counter()-t0:.1f}s")
    return d6


def plot_fig6(d6: dict, pdf_path: Path, webp_path: Path | None = None) -> None:
    w = np.asarray(d6["omega"])
    # The dotted boxes are the paper's annotation of the 1-phonon shake-off peaks, copied at its coordinates
    panel_cfg = [
        (0, 0, "a", "(a)", r"$g=0.3$", 5.7, [0, 2, 4], [(-1.30, 0.0, 0.50, 0.52), (0.85, 0.0, 0.50, 0.52)]),
        (0, 1, "b", "(b)", r"$g=0.3$", 6.9, [0, 2, 4, 6], [(-1.62, 0.0, 0.52, 0.72)]),
        (1, 0, "c", "(c)", r"$g=0.8$", 8.2, [0, 2, 4, 6, 8], [(2.54, 0.0, 0.52, 0.76)]),
        (1, 1, "d", "(d)", r"$g=0.8$", 8.2, [0, 2, 4, 6, 8], [(2.54, 0.0, 0.52, 0.76)]),
    ]
    with plotting.style():
        fig, axes = plt.subplots(2, 2, figsize=(8.2, 6.2), layout="constrained")
        for r, c, tag, lbl, glbl, ymax, yticks, boxes in panel_cfg:
            ax = axes[r, c]
            Aw = np.asarray(d6[f"{tag}_Aw"])
            ax.plot(w, Aw, "-", color="#0072BD", lw=1.2)
            for i, (bx, by, bw, bh) in enumerate(boxes):
                label = "boxes from the paper" if (tag, i) == ("a", 0) else None
                ax.add_patch(patches.Rectangle((bx, by), bw, bh, lw=1.0, ls=":", ec="black", fc="none", label=label))
            if tag == "a":
                ax.legend(loc="center right", frameon=False, fontsize=7.5, handlelength=1.6)
            ax.set_xlim(-4.0, 4.0)
            ax.set_xticks([-4, -2, 0, 2, 4])
            ax.set_ylim(0.0, ymax)
            ax.set_yticks(yticks)
            if c == 0:
                ax.set_ylabel(r"$\mathcal{A}(\omega)$")
            if r == 1:
                ax.set_xlabel(r"$\omega$")
            ax.text(0.03, 0.87, lbl, transform=ax.transAxes, fontsize=13, fontweight="bold")
            ax.text(0.76, 0.88, glbl, transform=ax.transAxes, fontsize=10.5, fontweight="bold")
        plotting.savefig(fig, pdf_path, webp=webp_path)
        plt.close(fig)


# ============================================================================
# Figure 7 — Pure Anderson (g = 0) DC Conductance sigma_c and n_d vs V_e
# ============================================================================


FIG7_DIMS = {f"{q}_{p}": (f"Ve_{p}",) for q in ("Ve", "I", "nd", "sigma") for p in "ab"}


def compute_fig7(data_dir: Path, *, L_lead: int = 48) -> dict:
    """Compute Fig. 7 (1x2): DC differential conductance sigma_c = 2pi dI/dV_e and steady-state n_d."""
    print(f"=== Computing Fig. 7 (Pure Anderson DC transport, L_lead={L_lead}) ===")
    t0 = time.perf_counter()
    dt = 0.08
    t_max = 0.85 * L_lead
    stride = 4
    n_steps = (int(round(t_max / dt)) // stride) * stride
    t_arr = np.arange(n_steps // stride + 1, dtype=np.float64) * (dt * stride)
    win = (t_arr >= 0.42 * L_lead) & (t_arr <= 0.82 * L_lead)

    def _run_dc_sweep(U: float, Gamma: float, is_kondo: bool, Ve_grid: np.ndarray):
        H_2L, st_2L = solve_two_lead_equilibrium(
            L_lead, eps_d=-0.5, U=U, Gamma=Gamma, g=0.0, is_kondo=is_kondo, static_frame=True
        )
        H_rt = H_2L.with_real_equilibrium(False)
        st_c = st_2L.evolution_state(H_rt, real_time=True)

        def _evolve_ve(ve_val):
            H_v = H_rt.with_bias(0.0, ve_val)

            def obs_fn(st, H, _):
                o = H.observables(st)
                return jnp.array([o.I_L, o.I_R, o.n_d])

            _, ser = driver.RealTime(H_v, st_c, dt=dt, integrator="rk4").trajectory(
                n_steps, obs_fn, stride=stride
            )
            return ser

        all_ser = np.asarray(jax.jit(jax.vmap(_evolve_ve))(jnp.asarray(Ve_grid, dtype=jnp.float64)))
        I_avg = 0.5 * (all_ser[:, :, 0] + all_ser[:, :, 1])
        I_bar = np.mean(I_avg[:, win], axis=1)
        nd_bar = np.mean(all_ser[:, win, 2], axis=1)
        # Differential conductance via central difference on non-uniform grid:
        sigma_c = 2.0 * math.pi * np.gradient(I_bar, Ve_grid, edge_order=2)
        return I_bar, nd_bar, sigma_c

    Ve_a = np.array([-0.50, -0.40, -0.30, -0.20, -0.10, -0.04, 0.00, 0.04, 0.10, 0.20, 0.30, 0.40, 0.50])
    ta = time.perf_counter()
    Ia, nda, siga = _run_dc_sweep(1.0, 0.16, True, Ve_a)
    print(f"  [Fig7a Kondo] ({time.perf_counter()-ta:.1f}s) sigma_c(0)={siga[6]:.3f}, nd=[{nda[0]:.3f}->{nda[-1]:.3f}]")

    Ve_b = np.array([-0.20, -0.05, 0.10, 0.22, 0.30, 0.36, 0.40, 0.44, 0.48, 0.52, 0.58, 0.68, 0.80])
    tb = time.perf_counter()
    Ib, ndb, sigb = _run_dc_sweep(0.05, 0.04, False, Ve_b)
    print(f"  [Fig7b DO] ({time.perf_counter()-tb:.1f}s) max sigma_c={sigb.max():.3f} at Ve={Ve_b[int(np.argmax(sigb))]:.2f}, nd=[{ndb[0]:.3f}->{ndb[-1]:.3f}]")

    d7 = {
        "L_lead": np.array(L_lead, dtype=np.int32),
        "Ve_a": Ve_a,
        "I_a": Ia,
        "nd_a": nda,
        "sigma_a": siga,
        "Ve_b": Ve_b,
        "I_b": Ib,
        "nd_b": ndb,
        "sigma_b": sigb,
    }
    write_fig(data_dir, 7, d7, FIG7_DIMS, units="sigma in e^2/h, I = (I_L + I_R) / 2 averaged over the window")
    print(f"Saved fig7.nc in {time.perf_counter()-t0:.1f}s")
    return d7


def plot_fig7(d7: dict, pdf_path: Path, webp_path: Path | None = None) -> None:
    with plotting.style():
        fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.6), layout="constrained")

        # (a) Kondo U=1, Gamma=0.16 — midpoint finite differences eliminate boundary overshoot
        ax = axes[0]
        Ve_a = np.asarray(d7["Ve_a"])
        I_a = np.asarray(d7["I_a"])
        mid_a = 0.5 * (Ve_a[:-1] + Ve_a[1:])
        sig_a = 2.0 * math.pi * np.diff(I_a) / np.diff(Ve_a)
        ax.plot(mid_a, sig_a, "-", color="#0072BD", lw=1.45, label=r"$\sigma_c$")
        ax.plot(Ve_a, d7["nd_a"], "o", color="#D95319", ms=3.8, mfc="none", mew=1.0, label=r"$n_d$")
        ax.set_xlim(-0.5, 0.5)
        ax.set_xticks([-0.5, 0.0, 0.5])
        ax.set_ylim(0.72, 2.12)
        ax.set_yticks([1.0, 1.5, 2.0])
        ax.set_xlabel(r"$V_e$")
        ax.text(0.05, 0.86, "(a)", transform=ax.transAxes, fontsize=13, fontweight="bold")
        ax.legend(loc="upper right", frameon=True, edgecolor="black", fontsize=8.5)

        # (b) Double-occ U=0.05, Gamma=0.04
        ax = axes[1]
        Ve_b = np.asarray(d7["Ve_b"])
        I_b = np.asarray(d7["I_b"])
        mid_b = 0.5 * (Ve_b[:-1] + Ve_b[1:])
        sig_b = 2.0 * math.pi * np.diff(I_b) / np.diff(Ve_b)
        ax.plot(mid_b, sig_b, "-", color="#0072BD", lw=1.45, label=r"$\sigma_c$")
        ax.plot(Ve_b, d7["nd_b"], "o", color="#E31A1C", ms=3.8, mfc="none", mew=1.0, label=r"$n_d$")
        ax.set_xlim(-0.2, 0.8)
        ax.set_xticks([-0.2, 0.3, 0.8])
        ax.set_ylim(0.0, 2.05)
        ax.set_yticks([0.0, 0.5, 1.0, 1.5, 2.0])
        ax.set_xlabel(r"$V_e$")
        ax.text(0.05, 0.14, "(b)", transform=ax.transAxes, fontsize=13, fontweight="bold")
        ax.legend(loc="upper right", frameon=True, edgecolor="black", fontsize=8.5)

        plotting.savefig(fig, pdf_path, webp=webp_path)
        plt.close(fig)


# ============================================================================
# Figure 8 & Figure 9 — Pure Anderson (g = 0) THz-Pulse Dynamics & N_tran
# ============================================================================


# Eq. (60) penalty strength for the Kondo rows of Figs. 8-11. The paper gives no value ("much larger than all the
# energy scales", "unimportant for all results"); one value serves every figure. At L_lead = 100, V_e0 = 2, changing
# Lambda from 3.0 to 5.0 moves the Kondo current by at most 0.9% of its peak (g = 0).
KONDO_PENALTY = 3.5


class PulseTask(Config):
    """One THz-pulse amplitude of one row of Figs. 8-11, evolved from its two-lead equilibrium."""

    row: str
    V0: float
    L_lead: int
    t_max: float


# row: (equilibrium parameters, dt, stride, number penalty Lambda). The DO rows need no penalty (dN ~ 1e-5).
PULSE_ROWS = {
    "do_g0": (dict(U=0.05, g=0.0, is_kondo=False, static_frame=True), 0.10, 2, 0.0),
    "kondo_g0": (dict(U=1.0, g=0.0, is_kondo=True, static_frame=True), 0.06, 4, KONDO_PENALTY),
    "do_g02": (dict(U=0.05, g=0.2, is_kondo=False, static_frame=False), 0.10, 2, 0.0),
    "kondo_g02": (dict(U=1.0, g=0.2, is_kondo=True, static_frame=False), 0.06, 4, KONDO_PENALTY),
}
FIG_ROWS = {(8, 9): ("do_g0", "kondo_g0"), (10, 11): ("do_g02", "kondo_g02")}
T_AFTER_PULSE = 12.0  # the bias pulse (t_c = 5, alpha = 1) has decayed below 1e-20, so H is constant afterwards


def row_tasks(row: str, L_lead: int, t_max: float) -> list[PulseTask]:
    """One task per amplitude of `PULSE_V0_SCAN` for one row."""
    return [PulseTask(row=row, V0=float(v), L_lead=L_lead, t_max=t_max) for v in PULSE_V0_SCAN]


def pulse_tasks(figs: list[int], L_lead: int, t_max: float) -> list[PulseTask]:
    """The pulse tasks of the selected figures, row by row and amplitude by amplitude."""
    rows = [row for members, pair in FIG_ROWS.items() if set(members) & set(figs) for row in pair]
    return [task for row in rows for task in row_tasks(row, L_lead, t_max)]


def pulse_task(task: PulseTask, runs_dir: Path) -> Run:
    """Run one pulse task, or reuse its cached run; the metrics are the quality numbers of the trajectory."""
    eq, dt, stride, op_pen = PULSE_ROWS[task.row]

    def body(run: Run):
        start = time.perf_counter()
        H_2L, st_2L = solve_two_lead_equilibrium(task.L_lead, eps_d=-0.5, Gamma=0.04, omega_b=1.0, op_pen=op_pen, **eq)
        t, ser = run_pulse(run, H_2L, st_2L, task.V0, dt=dt, t_max=task.t_max, stride=stride, op_pen=op_pen)
        after = t >= T_AFTER_PULSE
        metrics = {
            "dt": dt,
            "stride": stride,
            "Lambda": op_pen,
            "dN": float(np.max(np.abs(ser[:, 5] - ser[0, 5]))),
            "pre_pulse_I": float(np.max(np.abs(ser[t < 3.0, 3]))),
            "E_drift_after_pulse": float(np.ptp(ser[after, 7])) if after.any() else math.nan,
            "wall_s": time.perf_counter() - start,
        }
        print(f"{task} -> {metrics}", flush=True)
        return metrics, {"t": t, "series": ser}

    with jax.enable_x64():
        return cache_or_run(task, body, root=runs_dir)


def pulse_row(row: str, L_lead: int, t_max: float, runs_dir: Path) -> tuple[np.ndarray, np.ndarray, dict]:
    """All amplitudes of one row: times, series (n_V0, n_samples, n_columns) and the quality numbers per V0."""
    runs = [pulse_task(task, runs_dir) for task in row_tasks(row, L_lead, t_max)]
    _, dt, stride, op_pen = PULSE_ROWS[row]
    for r in runs:  # the cache key holds only (row, V0, L_lead, t_max): refuse runs made with other settings
        if (r.metrics["dt"], r.metrics["stride"], r.metrics["Lambda"]) != (dt, stride, op_pen):
            raise ValueError(f"{r.path}: cached with other dt, stride or Lambda than PULSE_ROWS[{row!r}]")
    arrays = [r.load_arrays() for r in runs]
    quality = {k: np.array([r.metrics[k] for r in runs], dtype=float) for k in ("dN", "pre_pulse_I", "E_drift_after_pulse")}
    return arrays[0]["t"], np.stack([a["series"] for a in arrays]), quality


def _pulse_dims(name: str, value: np.ndarray) -> tuple[str, ...]:
    """Named dimensions of a Figs. 8-11 variable: trace and time for traces, the amplitude axis for scans."""
    if value.ndim == 2:
        return ("trace", "t_do" if name.endswith(("_do", "_do_t")) else "t_k")
    if value.ndim == 0:
        return ()
    if name in ("t_do", "t_k"):
        return (name,)
    if name == "V0_traces":
        return ("trace",)
    # V0 and N_tran include V0 = 0; the scan amplitudes and the per-amplitude quality numbers do not
    return ("V0_all",) if name == "V0" or name.startswith("Ntr_") else ("V0_scan",)


def save_pulse_fig(data_dir: Path, fnum: int, data: dict) -> Path:
    """Write the Figs. 8-11 data as `fig<fnum>.nc` with named dimensions."""
    import xarray as xr

    attrs = {
        "source": f"arXiv:1904.00932 Fig. {fnum}, reproduce_1904_00932.py",
        "units": "hbar = 1, lead hopping = 1; charges in electrons; currents are the paper's I = -I_L",
    }
    if "V0_scan" in data:
        attrs["quality"] = (
            "dN_*, pre_pulse_I_*, E_drift_after_pulse_*: per amplitude V0_scan (number drift, max |I_L| for t < 3, "
            "peak-to-peak <H> for t >= 12; under H + H_Lambda this is not a conservation check)"
        )
    elif "dN_k" in data:
        attrs["quality"] = "dN_k: largest Kondo number drift over the amplitudes (earlier batched run)"
    if any(k.endswith("_avg_end") for k in data):
        attrs["averages"] = (
            "Ntr_*_avg: mean N_tran(t) over the three phonon periods ending at t = 44 (plotted); "
            "Ntr_*_avg_end: over the three periods ending at the last time"
        )
    dataset = xr.Dataset({k: (_pulse_dims(k, np.asarray(v)), np.asarray(v)) for k, v in data.items()}, attrs=attrs)
    return write_arrays(data_dir / f"fig{fnum}.nc", dataset)


def write_fig(data_dir: Path, fnum: int, data: dict, dims: dict[str, tuple[str, ...]], **attrs: str) -> Path:
    """Write the data of one figure as `fig<fnum>.nc`; `dims` names the axes of every non-scalar array."""
    import xarray as xr

    variables = {k: (dims.get(k, ()), np.asarray(v)) for k, v in data.items()}
    source = {"source": f"arXiv:1904.00932 Fig. {fnum}, reproduce_1904_00932.py"}
    return write_arrays(data_dir / f"fig{fnum}.nc", xr.Dataset(variables, attrs=source | attrs))


def load_fig(data_dir: Path, fnum: int) -> dict:
    """Saved data of one figure (NetCDF; NPZ only for data written before the conversion)."""
    nc = data_dir / f"fig{fnum}.nc"
    if nc.exists():
        return read_arrays(nc, as_dict=True)
    return dict(np.load(data_dir / f"fig{fnum}.npz"))


def _quality(key: str, quality: dict) -> dict:
    return {f"{name}_{key}": v for name, v in quality.items()}


def compute_fig8_and_fig9(
    data_dir: Path, *, L_lead: int = 60, t_max: float = 52.0, runs_dir: Path = DEFAULT_RUNS_DIR
) -> tuple[dict, dict]:
    """Compute Fig. 8 (2x2 transient I, n_d) and Fig. 9 (1x2 N_tran vs V_{e,0}) at g = 0."""
    print(f"=== Computing Figs. 8 & 9 (Pure Anderson g=0 pulse, L_lead={L_lead}, t_max={t_max}) ===")
    t0 = time.perf_counter()
    t_max_ntr = min(t_max, 42.0)
    d8 = {"L_lead": np.array(L_lead, dtype=np.int32), "V0_traces": np.asarray(PULSE_V0_TRACES, dtype=np.float64), "V0_scan": PULSE_V0_SCAN}
    d9 = {"L_lead": np.array(L_lead, dtype=np.int32), "V0": V0_ALL}
    # Double occupation (U = 0.05) and Kondo (U = 1, under H + H_Lambda), both at g = 0 in the static frame
    for key, row in zip(("do", "k"), FIG_ROWS[(8, 9)], strict=True):
        t, ser, quality = pulse_row(row, L_lead, t_max, runs_dir)
        pre = t <= t_max_ntr + 1e-6
        tr = ser[TRACE_ROWS]
        d8 |= {f"t_{key}": t, f"I_{key}": -tr[:, :, 3], f"nd_{key}": tr[:, :, 0]} | _quality(key, quality)
        d9[f"Ntr_{key}"] = np.concatenate([[0.0], np.trapezoid(ser[:, pre, 3], t[pre], axis=1)])
        print(f"  [Fig9 N_tran {row}]: {np.round(d9[f'Ntr_{key}'] * 1e3, 3)} x10^-3, max dN={quality['dN'].max():.2e}")
    save_pulse_fig(data_dir, 8, d8)
    save_pulse_fig(data_dir, 9, d9)
    print(f"Saved fig8.nc & fig9.nc in {time.perf_counter()-t0:.1f}s")
    return d8, d9


def _time_axis(L_lead: int, *times: np.ndarray) -> tuple[float, list[int]]:
    """Plot window and ticks: stop before the boundary reflection (t_ref ~ L_lead - 8) on short leads."""
    t_end = min(float(t[-1]) for t in times)
    t_end = float(round(min(t_end, 50.0) if L_lead < 80 else t_end))
    return t_end, [0, int(t_end) // 2, int(t_end)]


def plot_fig8(d8: dict, pdf_path: Path, webp_path: Path | None = None) -> None:
    L_lead = int(d8["L_lead"])
    t_do = np.asarray(d8["t_do"])
    t_k = np.asarray(d8["t_k"])
    t_end, xt = _time_axis(L_lead, t_do)
    V0s = np.asarray(d8["V0_traces"])

    m_do = t_do <= t_end + 1e-6
    m_k = t_k <= t_end + 1e-6
    with plotting.style():
        fig, axes = plt.subplots(2, 2, figsize=(7.8, 6.6), layout="constrained")
        panels = [
            (0, 0, t_do[m_do], np.asarray(d8["I_do"])[:, m_do] * 1e3, "Current", "(a)", True, (-4.9, 1.3), [-4, -2, 0]),
            (0, 1, t_do[m_do], np.asarray(d8["nd_do"])[:, m_do], r"$n_d$", "(b)", False, (1.85, 1.93), [1.86, 1.89, 1.92]),
            (1, 0, t_k[m_k], np.asarray(d8["I_k"])[:, m_k], "Current", "(c)", False, (-0.024, 0.015), [-0.02, -0.01, 0, 0.01]),
            (1, 1, t_k[m_k], np.asarray(d8["nd_k"])[:, m_k], r"$n_d$", "(d)", False, (0.93, 1.08), [0.95, 1.0, 1.05]),
        ]
        for r, c, tv, yarr, ylab, lbl, has_1e3, ylim, yticks in panels:
            ax = axes[r, c]
            markevery = max(1, len(tv) // 55)
            for k, v0 in enumerate(V0s):
                st = dict(PULSE_STYLES[k])
                if st["marker"] is not None:
                    st["markevery"] = markevery
                ax.plot(tv, yarr[k], color=PULSE_COLORS[k], label=rf"$V_{{e,0}}={v0:g}$", **st)
            ax.set_xlim(0.0, t_end)
            ax.set_xticks(xt)
            ax.set_ylim(*ylim)
            ax.set_yticks(yticks)
            ax.set_ylabel(ylab)
            if r == 1:
                ax.set_xlabel(r"$t$")
            if has_1e3:
                ax.text(0.01, 1.02, r"$\times 10^{-3}$", transform=ax.transAxes, fontsize=8.5)
            ax.text(0.84, 0.86, lbl, transform=ax.transAxes, fontsize=13, fontweight="bold")
            ax.legend(loc="lower right", bbox_to_anchor=(0.95, 0.14), frameon=True, edgecolor="black", fontsize=8.0)

        plotting.savefig(fig, pdf_path, webp=webp_path)
        plt.close(fig)


def plot_fig9(d9: dict, pdf_path: Path, webp_path: Path | None = None) -> None:
    V0 = np.asarray(d9["V0"])
    with plotting.style():
        fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.5), layout="constrained")
        # (a) DO
        ax = axes[0]
        y_do = np.asarray(d9["Ntr_do"]) * 1e3
        ax.plot(V0, y_do, "-o", color="#0072BD", lw=1.4, ms=3.5, mfc="white", mew=0.9)
        ax.set_xlim(0.0, 2.0)
        ax.set_xticks([0, 0.5, 1, 1.5, 2])
        ax.set_ylim(0.0, 20.0)
        ax.set_yticks([0, 10, 20])
        ax.set_xlabel(r"$V_{e,0}$")
        ax.set_ylabel(r"$N_{\mathrm{tran}}$")
        ax.text(0.01, 1.02, r"$\times 10^{-3}$", transform=ax.transAxes, fontsize=8.5)
        ax.text(0.04, 0.85, "(a)", transform=ax.transAxes, fontsize=13, fontweight="bold")

        # (b) Kondo
        ax = axes[1]
        y_k = np.asarray(d9["Ntr_k"]) * 1e3
        ymax_k = max(4.0, math.ceil(float(y_k.max()) * 1.12))
        ax.plot(V0, y_k, "-o", color="#0072BD", lw=1.4, ms=3.5, mfc="white", mew=0.9)
        ax.set_xlim(0.0, 2.0)
        ax.set_xticks([0, 0.5, 1, 1.5, 2])
        ax.set_ylim(0.0, ymax_k)
        ax.set_xlabel(r"$V_{e,0}$")
        ax.text(0.01, 1.02, r"$\times 10^{-3}$", transform=ax.transAxes, fontsize=8.5)
        ax.text(0.04, 0.85, "(b)", transform=ax.transAxes, fontsize=13, fontweight="bold")

        plotting.savefig(fig, pdf_path, webp=webp_path)
        plt.close(fig)


# ============================================================================
# Figure 10 & Figure 11 — Anderson-Holstein (g = 0.2) THz-Pulse Dynamics & N_tran
# ============================================================================


def compute_fig10_and_fig11(
    data_dir: Path, *, L_lead: int = 60, t_max: float = 52.0, runs_dir: Path = DEFAULT_RUNS_DIR
) -> tuple[dict, dict]:
    """Compute Fig. 10 (2x3) and Fig. 11 (2x2) at exact g = 0.2, omega_b = 1."""
    print(f"=== Computing Figs. 10 & 11 (Anderson-Holstein g=0.2, L_lead={L_lead}, t_max={t_max}) ===")
    t0 = time.perf_counter()
    t_max_ntr = min(t_max, 44.0)

    def _avg_over_osc(t_arr: np.ndarray, Q_arr: np.ndarray, t_end: float = t_max_ntr) -> np.ndarray:
        """Average N_tran(t) over the three phonon periods ending at t_end (the figure uses t_max_ntr)."""
        t_hi = min(float(t_arr[-1]), t_end)
        t_lo = max(20.0, t_hi - 3.0 * 2.0 * math.pi)
        m = (t_arr >= t_lo) & (t_arr <= t_hi)
        return np.mean(Q_arr[..., m], axis=-1)

    def _charge(t, ser):
        return cumulative_trapezoid(ser[:, :, 3], dx=float(t[1] - t[0]), initial=0.0, axis=1)

    d10 = {"L_lead": np.array(L_lead, dtype=np.int32), "V0_traces": np.asarray(PULSE_V0_TRACES, dtype=np.float64), "V0_scan": PULSE_V0_SCAN}
    d11 = {"L_lead": np.array(L_lead, dtype=np.int32), "V0_traces": np.asarray(PULSE_V0_TRACES, dtype=np.float64), "V0": V0_ALL}
    # Double occupation (U = 0.05) and Kondo (U = 1, under H + H_Lambda), both at g = 0.2 with a moving polaron
    for key, row in zip(("do", "k"), FIG_ROWS[(10, 11)], strict=True):
        t, ser, quality = pulse_row(row, L_lead, t_max, runs_dir)
        Q = _charge(t, ser)
        tr = ser[TRACE_ROWS]
        d10 |= {f"t_{key}": t, f"nd_{key}": tr[:, :, 0], f"x_{key}": tr[:, :, 1], f"p_{key}": tr[:, :, 2], f"I_{key}": -tr[:, :, 3]}
        d10 |= _quality(key, quality)
        d11 |= {f"t_{key}": t, f"Q_{key}_t": Q[TRACE_ROWS], f"Ntr_{key}_avg": np.concatenate([[0.0], _avg_over_osc(t, Q)])}
        # the same average over the last three periods of the run, for comparison only (not plotted)
        d11[f"Ntr_{key}_avg_end"] = np.concatenate([[0.0], _avg_over_osc(t, Q, t_end=float(t[-1]))])
        print(f"  [Fig11 avg N_tran {row}]: {np.round(d11[f'Ntr_{key}_avg'] * 1e3, 3)} x10^-3, max dN={quality['dN'].max():.2e}")
    save_pulse_fig(data_dir, 10, d10)
    save_pulse_fig(data_dir, 11, d11)
    print(f"Saved fig10.nc & fig11.nc in {time.perf_counter()-t0:.1f}s")
    return d10, d11


def plot_fig10(d10: dict, pdf_path: Path, webp_path: Path | None = None) -> None:
    L_lead = int(d10["L_lead"])
    t_do = np.asarray(d10["t_do"])
    t_k = np.asarray(d10["t_k"])
    t_end, xt = _time_axis(L_lead, t_do, t_k)
    V0s = np.asarray(d10["V0_traces"])
    m_do = t_do <= t_end + 1e-6
    m_k = t_k <= t_end + 1e-6

    with plotting.style():
        fig = plt.figure(figsize=(10.6, 6.6), layout="constrained")
        outer = gridspec.GridSpec(2, 3, figure=fig, hspace=0.18, wspace=0.14)

        def _plot_curves(ax, tv, yarr, mark_n=50):
            me = max(1, len(tv) // mark_n)
            for k, v0 in enumerate(V0s):
                st = dict(PULSE_STYLES[k])
                if st["marker"] is not None:
                    st["markevery"] = me
                ax.plot(tv, yarr[k], color=PULSE_COLORS[k], label=rf"$V_{{e,0}}={v0:g}$", **st)

        # Row 1: Double-occ (a) n_d, (b) x_0/p_0, (c) Current
        ax_a = fig.add_subplot(outer[0, 0])
        _plot_curves(ax_a, t_do[m_do], np.asarray(d10["nd_do"])[:, m_do])
        ax_a.set_xlim(0, t_end); ax_a.set_xticks(xt)
        ax_a.set_ylim(1.84, 1.924); ax_a.set_yticks([1.84, 1.88, 1.92])
        ax_a.set_xlabel(r"$t$"); ax_a.set_ylabel(r"$n_d$")
        ax_a.text(0.84, 0.86, "(a)", transform=ax_a.transAxes, fontsize=12.5, fontweight="bold")
        ax_a.legend(loc="lower right", bbox_to_anchor=(0.96, 0.12), frameon=True, edgecolor="black", fontsize=7.5)

        gs_b = outer[0, 1].subgridspec(2, 1, hspace=0.10)
        ax_b1 = fig.add_subplot(gs_b[0, 0])
        ax_b2 = fig.add_subplot(gs_b[1, 0], sharex=ax_b1)
        _plot_curves(ax_b1, t_do[m_do], np.asarray(d10["x_do"])[:, m_do], mark_n=45)
        ax_b1.set_ylim(-0.09, 0.042); ax_b1.set_yticks([-0.08, -0.04, 0.0])
        ax_b1.set_ylabel(r"$x_0$")
        ax_b1.tick_params(labelbottom=False)
        ax_b1.text(0.84, 0.74, "(b)", transform=ax_b1.transAxes, fontsize=12.5, fontweight="bold")
        ax_b1.legend(loc="upper left", ncol=2, frameon=True, edgecolor="black", fontsize=6.1, columnspacing=0.45, handlelength=1.2)
        _plot_curves(ax_b2, t_do[m_do], np.asarray(d10["p_do"])[:, m_do], mark_n=45)
        ax_b2.set_xlim(0, t_end); ax_b2.set_xticks(xt)
        ax_b2.set_ylim(-0.052, 0.052); ax_b2.set_yticks([-0.05, 0.0, 0.05])
        ax_b2.set_xlabel(r"$t$"); ax_b2.set_ylabel(r"$p_0$")

        ax_c = fig.add_subplot(outer[0, 2])
        _plot_curves(ax_c, t_do[m_do], np.asarray(d10["I_do"])[:, m_do] * 1e3)
        ax_c.set_xlim(0, t_end); ax_c.set_xticks(xt)
        ax_c.set_ylim(-5.0, 2.0); ax_c.set_yticks([-4, -2, 0, 2])
        ax_c.set_xlabel(r"$t$"); ax_c.set_ylabel("Current")
        ax_c.text(0.01, 1.02, r"$\times 10^{-3}$", transform=ax_c.transAxes, fontsize=8.0)
        ax_c.text(0.84, 0.86, "(c)", transform=ax_c.transAxes, fontsize=12.5, fontweight="bold")
        ax_c.legend(loc="lower right", bbox_to_anchor=(0.96, 0.06), frameon=True, edgecolor="black", fontsize=7.5)

        # Row 2: Kondo (d) n_d, (e) x_0/p_0, (f) Current
        ax_d = fig.add_subplot(outer[1, 0])
        _plot_curves(ax_d, t_k[m_k], np.asarray(d10["nd_k"])[:, m_k])
        ax_d.set_xlim(0, t_end); ax_d.set_xticks(xt)
        ax_d.set_ylim(0.88, 1.048); ax_d.set_yticks([0.9, 0.95, 1.0])
        ax_d.set_xlabel(r"$t$"); ax_d.set_ylabel(r"$n_d$")
        ax_d.text(0.84, 0.86, "(d)", transform=ax_d.transAxes, fontsize=12.5, fontweight="bold")
        ax_d.legend(loc="lower right", bbox_to_anchor=(0.96, 0.08), frameon=True, edgecolor="black", fontsize=7.5)

        gs_e = outer[1, 1].subgridspec(2, 1, hspace=0.10)
        ax_e1 = fig.add_subplot(gs_e[0, 0])
        ax_e2 = fig.add_subplot(gs_e[1, 0], sharex=ax_e1)
        _plot_curves(ax_e1, t_k[m_k], np.asarray(d10["x_k"])[:, m_k], mark_n=45)
        ax_e1.set_ylim(-0.50, -0.25); ax_e1.set_yticks([-0.5, -0.4, -0.3])
        ax_e1.set_ylabel(r"$x_0$")
        ax_e1.tick_params(labelbottom=False)
        ax_e1.text(0.84, 0.74, "(e)", transform=ax_e1.transAxes, fontsize=12.5, fontweight="bold")
        ax_e1.legend(loc="upper left", ncol=2, frameon=True, edgecolor="black", fontsize=6.1, columnspacing=0.45, handlelength=1.2)
        _plot_curves(ax_e2, t_k[m_k], np.asarray(d10["p_k"])[:, m_k], mark_n=45)
        ax_e2.set_xlim(0, t_end); ax_e2.set_xticks(xt)
        ax_e2.set_ylim(-0.10, 0.10); ax_e2.set_yticks([-0.1, 0.0, 0.1])
        ax_e2.set_xlabel(r"$t$"); ax_e2.set_ylabel(r"$p_0$")

        ax_f = fig.add_subplot(outer[1, 2])
        _plot_curves(ax_f, t_k[m_k], np.asarray(d10["I_k"])[:, m_k])
        ax_f.set_xlim(0, t_end); ax_f.set_xticks(xt)
        ax_f.set_ylim(-0.025, 0.012); ax_f.set_yticks([-0.02, -0.01, 0.0, 0.01])
        ax_f.set_xlabel(r"$t$"); ax_f.set_ylabel("Current")
        ax_f.text(0.84, 0.86, "(f)", transform=ax_f.transAxes, fontsize=12.5, fontweight="bold")
        ax_f.legend(loc="lower right", bbox_to_anchor=(0.96, 0.06), frameon=True, edgecolor="black", fontsize=7.5)

        plotting.savefig(fig, pdf_path, webp=webp_path)
        plt.close(fig)


def plot_fig11(d11: dict, pdf_path: Path, webp_path: Path | None = None) -> None:
    L_lead = int(d11["L_lead"])
    t_do = np.asarray(d11["t_do"])
    t_k = np.asarray(d11["t_k"])
    t_end, xt = _time_axis(L_lead, t_do, t_k)
    V0s = np.asarray(d11["V0_traces"])
    V0_all = np.asarray(d11["V0"])
    m_do = t_do <= t_end + 1e-6
    m_k = t_k <= t_end + 1e-6

    with plotting.style():
        fig, axes = plt.subplots(2, 2, figsize=(7.8, 6.8), layout="constrained")

        # (a) DO N_tran(t)
        ax = axes[0, 0]
        me = max(1, int(np.sum(m_do)) // 55)
        Q_do = np.asarray(d11["Q_do_t"])[:, m_do] * 1e3
        for k, v0 in enumerate(V0s):
            st = dict(PULSE_STYLES[k])
            if st["marker"] is not None:
                st["markevery"] = me
            ax.plot(t_do[m_do], Q_do[k], color=PULSE_COLORS[k], label=rf"$V_{{e,0}}={v0:g}$", **st)
        ax.set_xlim(0, t_end); ax.set_xticks(xt)
        ax.set_ylim(0.0, 21.5); ax.set_yticks([0, 10, 20])
        ax.set_ylabel(r"$N_{\mathrm{tran}}$")
        ax.text(0.01, 1.02, r"$\times 10^{-3}$", transform=ax.transAxes, fontsize=8.5)
        ax.text(0.04, 0.86, "(a)", transform=ax.transAxes, fontsize=13, fontweight="bold")
        ax.legend(loc="upper right", ncol=2, frameon=True, edgecolor="black", fontsize=6.9, columnspacing=0.5, handlelength=1.3)

        # (b) DO avg N_tran vs V_{e,0}
        ax = axes[0, 1]
        ax.plot(V0_all, d11["Ntr_do_avg"], "-o", color="#0072BD", lw=1.4, ms=3.4, mfc="white", mew=0.9)
        ax.set_xlim(0.0, 2.0); ax.set_xticks([0, 0.5, 1, 1.5, 2])
        ax.set_ylim(0.0, 0.0205); ax.set_yticks([0.0, 0.01, 0.02])
        ax.set_ylabel(r"$\overline{N}_{\mathrm{tran}}$")
        ax.text(0.04, 0.86, "(b)", transform=ax.transAxes, fontsize=13, fontweight="bold")

        # (c) Kondo N_tran(t)
        ax = axes[1, 0]
        me_k = max(1, int(np.sum(m_k)) // 55)
        Q_k = np.asarray(d11["Q_k_t"])[:, m_k]
        for k, v0 in enumerate(V0s):
            st = dict(PULSE_STYLES[k])
            if st["marker"] is not None:
                st["markevery"] = me_k
            ax.plot(t_k[m_k], Q_k[k], color=PULSE_COLORS[k], label=rf"$V_{{e,0}}={v0:g}$", **st)
        ax.set_xlim(0, t_end); ax.set_xticks(xt)
        ax.set_ylim(0.0, 0.06); ax.set_yticks([0.0, 0.03, 0.06])
        ax.set_xlabel(r"$t$"); ax.set_ylabel(r"$N_{\mathrm{tran}}$")
        ax.text(0.04, 0.86, "(c)", transform=ax.transAxes, fontsize=13, fontweight="bold")
        ax.legend(loc="upper right", frameon=True, edgecolor="black", fontsize=7.8)

        # (d) Kondo avg N_tran vs V_{e,0}
        ax = axes[1, 1]
        yk = np.asarray(d11["Ntr_k_avg"]) * 1e3
        ymax_k = max(4.0, math.ceil(float(yk.max()) * 1.15))
        ax.plot(V0_all, yk, "-o", color="#0072BD", lw=1.4, ms=3.4, mfc="white", mew=0.9)
        ax.set_xlim(0.0, 2.0); ax.set_xticks([0, 0.5, 1, 1.5, 2])
        ax.set_ylim(0.0, ymax_k)
        ax.set_xlabel(r"$V_{e,0}$"); ax.set_ylabel(r"$\overline{N}_{\mathrm{tran}}$")
        ax.text(0.01, 1.02, r"$\times 10^{-3}$", transform=ax.transAxes, fontsize=8.5)
        ax.text(0.04, 0.86, "(d)", transform=ax.transAxes, fontsize=13, fontweight="bold")

        plotting.savefig(fig, pdf_path, webp=webp_path)
        plt.close(fig)


# ============================================================================
# Figure 12 — Appendix E Non-Interacting Tight-Binding RLM (Exact L_lead = 100)
# ============================================================================


def _rlm_tb_pulse(
    L_lead: int,
    eps_d: float,
    Gamma: float,
    V0: float,
    *,
    t_max: float = 100.0,
    dt: float = 0.025,
    stride: int = 4,
    t_c: float = 5.0,
    alpha: float = 1.0,
    omega_d: float = 1.0,
    fill_zero_mode: bool = True,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Exact non-interacting spinless tight-binding RLM under pulse Eq. (54).

    At eps_d = 0 the chain has a single-particle level at zero energy. Filling it reproduces the
    published Fig. 12(d), which is how it was chosen; `fill_zero_mode=False` leaves it empty.
    """
    V = math.sqrt(Gamma)
    N = 2 * L_lead + 1
    H0 = np.zeros((N, N), dtype=np.complex128)
    for j in range(L_lead - 1):
        H0[j, j + 1] = H0[j + 1, j] = -1.0
    for j in range(L_lead + 1, 2 * L_lead):
        H0[j, j + 1] = H0[j + 1, j] = -1.0
    H0[L_lead, L_lead] = eps_d
    H0[L_lead - 1, L_lead] = H0[L_lead, L_lead - 1] = V
    H0[L_lead + 1, L_lead] = H0[L_lead, L_lead + 1] = V

    evals, evecs = np.linalg.eigh(H0)
    occ = evals <= 1e-12 if fill_zero_mode else evals < -1e-12
    U_occ = evecs[:, occ].astype(np.complex128)

    n_steps = (int(round(t_max / dt)) // stride) * stride
    n_samples = n_steps // stride
    t_arr = np.arange(n_samples + 1, dtype=np.float64) * (dt * stride)
    I_paper = np.zeros(n_samples + 1, dtype=np.float64)

    def _ve(tv: float) -> float:
        return -V0 * math.exp(-alpha * alpha * (tv - t_c) ** 2) * math.sin(omega_d * (tv - t_c))

    def _rhs(U_m: np.ndarray, tv: float) -> np.ndarray:
        HU = H0 @ U_m
        HU[L_lead + 1 :] -= _ve(tv) * U_m[L_lead + 1 :]
        return -1j * HU

    def _cur(U_m: np.ndarray) -> float:
        return 2.0 * V * float(np.imag(np.vdot(U_m[L_lead - 1], U_m[L_lead])))

    U = U_occ.copy()
    I_paper[0] = _cur(U)
    for s in range(n_samples):
        for k in range(stride):
            tv = (s * stride + k) * dt
            k1 = _rhs(U, tv)
            k2 = _rhs(U + 0.5 * dt * k1, tv + 0.5 * dt)
            k3 = _rhs(U + 0.5 * dt * k2, tv + 0.5 * dt)
            k4 = _rhs(U + dt * k3, tv + dt)
            U = U + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        I_paper[s + 1] = _cur(U)

    N_tran = float(-np.trapezoid(I_paper, t_arr))
    return t_arr, I_paper, N_tran


def compute_fig12(data_dir: Path, *, L_lead: int = 100) -> dict:
    """Compute Fig. 12 (Appendix E, 2x2): exact tight-binding RLM at L_lead=100, t_max=100."""
    print(f"=== Computing Fig. 12 (Appendix E tight-binding RLM, L_lead={L_lead}) ===")
    t0 = time.perf_counter()
    V0_sweep = np.linspace(0.0, 2.0, 21)

    I_m05, I_0 = [], []
    t_arr = None
    for v0 in PULSE_V0_TRACES:
        t_arr, ia, _ = _rlm_tb_pulse(L_lead, -0.5, 0.25, v0, t_max=100.0, dt=0.04, stride=5)
        _, ib, _ = _rlm_tb_pulse(L_lead, 0.0, 0.25, v0, t_max=100.0, dt=0.04, stride=5)
        I_m05.append(ia)
        I_0.append(ib)
    I_m05 = np.stack(I_m05, axis=0)
    I_0 = np.stack(I_0, axis=0)

    Ntr_m05, Ntr_0, Ntr_0_empty = (np.zeros_like(V0_sweep) for _ in range(3))
    for idx, v0 in enumerate(V0_sweep):
        if v0 == 0.0:
            continue
        def n_tran(eps_d, **kw):
            return _rlm_tb_pulse(L_lead, eps_d, 0.25, float(v0), t_max=100.0, dt=0.04, stride=5, **kw)[2]

        Ntr_m05[idx], Ntr_0[idx], Ntr_0_empty[idx] = n_tran(-0.5), n_tran(0.0), n_tran(0.0, fill_zero_mode=False)

    print(
        f"  [Fig12 done in {time.perf_counter()-t0:.1f}s] "
        f"eps=-0.5: I=[{I_m05[-1].min():+.4f},{I_m05[-1].max():+.4f}], Ntr(2)={Ntr_m05[-1]:.5f} | "
        f"eps=0.0: I=[{I_0[-1].min():+.4f},{I_0[-1].max():+.4f}], Ntr(2)={Ntr_0[-1]:.5f}"
    )
    d12 = {
        "L_lead": np.array(L_lead, dtype=np.int32),
        "t": t_arr,
        "V0_traces": np.asarray(PULSE_V0_TRACES, dtype=np.float64),
        "I_m05": I_m05,
        "I_0": I_0,
        "V0_sweep": V0_sweep,
        "Ntr_m05": Ntr_m05,
        "Ntr_0": Ntr_0,
        "Ntr_0_empty": Ntr_0_empty,
    }
    import xarray as xr

    dims = {"L_lead": (), "t": ("t",), "V0_traces": ("trace",), "I_m05": ("trace", "t"), "I_0": ("trace", "t")}
    dims |= dict.fromkeys(("V0_sweep", "Ntr_m05", "Ntr_0", "Ntr_0_empty"), ("V0",))
    dataset = xr.Dataset(
        {k: (dims[k], v) for k, v in d12.items()},
        attrs={
            "source": "arXiv:1904.00932 Fig. 12, reproduce_1904_00932.py",
            "units": "lead hopping = 1; currents are the paper's I = -I_L; N_tran in electrons",
            "zero_mode": "Ntr_0 fills the zero-energy level at eps_d = 0, chosen to match the published curve; "
            "Ntr_0_empty leaves it empty; an equal mixture gives their mean",
        },
    )
    write_arrays(data_dir / "fig12.nc", dataset)
    return d12


def published(figure: str, panel: str, quantity: str, V0: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """A published curve from `data_1904/published_1904_00932.csv` (see digitize_1904_00932.py), sorted by x."""
    table = read_rows(DEFAULT_DATA_DIR / "published_1904_00932.csv", types={"x": float, "value": float})
    rows = [
        (r["x"], r["value"])
        for r in table
        if (r["figure"], r["panel"], r["quantity"]) == (figure, panel, quantity) and (V0 is None or float(r["V0"]) == V0)
    ]
    if not rows:
        raise KeyError(f"no published curve {figure}({panel}) {quantity}")
    x, value = np.array(sorted(rows)).T
    return x, value


def plot_fig12(d12: dict, pdf_path: Path, webp_path: Path | None = None) -> None:
    t = np.asarray(d12["t"])
    V0s = np.asarray(d12["V0_traces"])
    V0_sw = np.asarray(d12["V0_sweep"])
    with plotting.style():
        fig, axes = plt.subplots(2, 2, figsize=(7.8, 6.6), layout="constrained")
        me = max(1, len(t) // 65)

        # (a) eps_d = -0.5 Current
        ax = axes[0, 0]
        for k, v0 in enumerate(V0s):
            st = dict(PULSE_STYLES[k])
            if st["marker"] is not None:
                st["markevery"] = me
            ax.plot(t, d12["I_m05"][k], color=PULSE_COLORS[k], label=rf"$V_0={v0:g}$", **st)
        ax.set_xlim(0, 100); ax.set_xticks([0, 50, 100])
        ax.set_ylim(-0.049, 0.030); ax.set_yticks([-0.04, -0.02, 0.0, 0.02])
        ax.set_xlabel(r"$t$"); ax.set_ylabel("Current")
        ax.text(0.84, 0.86, "(a)", transform=ax.transAxes, fontsize=13, fontweight="bold")
        ax.legend(loc="lower right", bbox_to_anchor=(0.95, 0.14), frameon=True, edgecolor="black", fontsize=8.0)

        # (b) eps_d = 0 Current
        ax = axes[0, 1]
        for k, v0 in enumerate(V0s):
            st = dict(PULSE_STYLES[k])
            if st["marker"] is not None:
                st["markevery"] = me
            ax.plot(t, d12["I_0"][k], color=PULSE_COLORS[k], label=rf"$V_0={v0:g}$", **st)
        ax.set_xlim(0, 100); ax.set_xticks([0, 50, 100])
        ax.set_ylim(-0.054, 0.042); ax.set_yticks([-0.04, 0.0, 0.04])
        ax.set_xlabel(r"$t$")
        ax.text(0.84, 0.86, "(b)", transform=ax.transAxes, fontsize=13, fontweight="bold")
        ax.legend(loc="lower right", bbox_to_anchor=(0.95, 0.14), frameon=True, edgecolor="black", fontsize=8.0)

        # (c, d) N_tran against V_0; the published curves are plotted against the grid index
        # 1..101 of V_0 in [0, 2] (see the note in the record), so V_0 = (index - 1) / 50
        pub = {}
        for key in "cd":
            index, value = published("12", key, "N_tran")
            pub[key] = ((index - 1) / 50, value)
        ax = axes[1, 0]
        ax.plot(V0_sw, d12["Ntr_m05"], "-", color="#0072BD", lw=1.45, label="gaussianx")
        ax.plot(*pub["c"], ":", color="0.35", lw=1.3, label="published")
        ax.set_xlim(0.0, 2.0); ax.set_xticks([0, 0.5, 1, 1.5, 2])
        ax.set_ylim(0.0, 0.035); ax.set_yticks([0.0, 0.01, 0.02, 0.03])
        ax.set_xlabel(r"$V_0$"); ax.set_ylabel(r"$N_{\mathrm{tran}}$")
        ax.text(0.04, 0.86, "(c)", transform=ax.transAxes, fontsize=13, fontweight="bold")
        ax.legend(loc="lower right", frameon=True, edgecolor="black", fontsize=8.0)

        ax = axes[1, 1]
        curves = (
            (V0_sw, np.asarray(d12["Ntr_0"]), "-", "#0072BD", "zero mode filled"),
            (V0_sw, np.asarray(d12["Ntr_0_empty"]), "--", "#D95319", "zero mode empty"),
            (*pub["d"], ":", "0.35", "published"),
        )
        for x, y, ls, color, label in curves:
            ax.plot(x, y * 1e3, ls, color=color, lw=1.4, label=label)
        ax.axhline(0.0, color="0.6", lw=0.6)
        ax.set_xlim(0.0, 2.0); ax.set_xticks([0, 0.5, 1, 1.5, 2])
        ax.set_ylim(-0.25, 4.0); ax.set_yticks([0, 2, 4])  # keeps the negative values at small V_0 in view
        ax.set_xlabel(r"$V_0$")
        ax.text(0.01, 1.02, r"$\times 10^{-3}$", transform=ax.transAxes, fontsize=8.5)
        ax.text(0.58, 0.86, "(d)", transform=ax.transAxes, fontsize=13, fontweight="bold")
        ax.legend(loc="upper left", frameon=True, edgecolor="black", fontsize=8.0)
        inset = ax.inset_axes([0.13, 0.33, 0.36, 0.3])
        for x, y, ls, color, _ in curves:
            m = x <= 1.0 + 1e-9
            inset.plot(x[m], y[m] * 1e3, ls, color=color, lw=1.1)
        inset.axhline(0.0, color="0.6", lw=0.6)
        inset.set_xlim(0.0, 1.0); inset.set_xticks([0, 0.5, 1]); inset.tick_params(labelsize=7)

        plotting.savefig(fig, pdf_path, webp=webp_path)
        plt.close(fig)


# ============================================================================
# CLI Main Entry Point
# ============================================================================


FIG_PDF_NAMES = {
    3: "fig_1904_3_corr_g0.pdf",
    4: "fig_1904_4_sf_g0.pdf",
    5: "fig_1904_5_eq_phonon.pdf",
    6: "fig_1904_6_sf_phonon.pdf",
    7: "fig_1904_7_dc_g0.pdf",
    8: "fig_1904_8_pulse_g0.pdf",
    9: "fig_1904_9_ntr_g0.pdf",
    10: "fig_1904_10_pulse_phonon.pdf",
    11: "fig_1904_11_ntr_phonon.pdf",
    12: "fig_1904_12_rlm_tb.pdf",
}

PLOT_FUNCS = {
    3: plot_fig3,
    4: plot_fig4,
    5: plot_fig5,
    6: plot_fig6,
    7: plot_fig7,
    8: plot_fig8,
    9: plot_fig9,
    10: plot_fig10,
    11: plot_fig11,
    12: plot_fig12,
}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Complete 1-to-1 reproduction of all 10 numerical figures in arXiv:1904.00932."
    )
    parser.add_argument(
        "--figs",
        type=str,
        default="3,4,5,6,7,8,9,10,11,12",
        help="Comma-separated figure numbers to compute/plot (default: 3,4,5,6,7,8,9,10,11,12).",
    )
    parser.add_argument(
        "--profile",
        choices=("local", "full"),
        default="local",
        help="local: N=101/100 eq & RLM, L_lead=48 (Fig 7), L_lead=60 t=52 (Figs 8-11); full: L_lead=100 t=100.",
    )
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory for PDFs.")
    parser.add_argument("--datadir", type=Path, default=DEFAULT_DATA_DIR, help="Directory of the saved figure data.")
    parser.add_argument("--runsdir", type=Path, default=DEFAULT_RUNS_DIR, help="Cache of the per-amplitude pulse runs.")
    parser.add_argument("--webdir", type=Path, default=DEFAULT_WEB_DIR, help="Directory for the WebP web assets.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plot-only", action="store_true", help="Plot PDFs from the saved data without computing.")
    mode.add_argument("--compute-only", action="store_true", help="Write the data without drawing (no pdftoppm needed).")
    mode.add_argument("--pulse-task", type=int, help="Run only this pulse task of Figs. 8-11 (row-major over rows and V0).")
    args = parser.parse_args()

    figs = sorted({int(tok.strip()) for tok in args.figs.split(",") if tok.strip()})
    for fnum in figs:
        if fnum not in FIG_PDF_NAMES:
            raise ValueError(f"Invalid figure number {fnum}; expected subset of {sorted(FIG_PDF_NAMES)}.")

    args.outdir.mkdir(parents=True, exist_ok=True)
    args.datadir.mkdir(parents=True, exist_ok=True)

    L_pulse = 60 if args.profile == "local" else 100
    t_pulse = 52.0 if args.profile == "local" else 100.0
    if args.pulse_task is not None:
        tasks = pulse_tasks(figs, L_pulse, t_pulse)
        if not 0 <= args.pulse_task < len(tasks):
            parser.error(f"--pulse-task must be in [0, {len(tasks) - 1}] for --figs {args.figs}")
        pulse_task(tasks[args.pulse_task], args.runsdir)
        return
    if not args.plot_only:
        L_dc = 48 if args.profile == "local" else 100
        stages = {
            (3, 4): lambda: compute_fig3_and_fig4(args.datadir, N_bath=101),
            (5,): lambda: compute_fig5(args.datadir),
            (6,): lambda: compute_fig6(args.datadir, N_bath=101),
            (7,): lambda: compute_fig7(args.datadir, L_lead=L_dc),
            (8, 9): lambda: compute_fig8_and_fig9(args.datadir, L_lead=L_pulse, t_max=t_pulse, runs_dir=args.runsdir),
            (10, 11): lambda: compute_fig10_and_fig11(args.datadir, L_lead=L_pulse, t_max=t_pulse, runs_dir=args.runsdir),
            (12,): lambda: compute_fig12(args.datadir, L_lead=100),
        }
        with jax.enable_x64():
            for members, compute in stages.items():
                if set(members) & set(figs):
                    compute()
    if args.compute_only:
        return

    for fnum in figs:
        data = load_fig(args.datadir, fnum)
        pdf_path = args.outdir / FIG_PDF_NAMES[fnum]
        webp_path = args.webdir / pdf_path.with_suffix(".webp").name.replace("fig_1904_", "repro_1904_fig")
        PLOT_FUNCS[fnum](data, pdf_path, webp_path)
        print(f"Plotted Fig. {fnum} -> {pdf_path}")


if __name__ == "__main__":
    main()
