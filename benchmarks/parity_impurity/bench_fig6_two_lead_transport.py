"""Benchmark Fig. 6: Two-lead finite-bias Kondo & SC-Josephson transport (1802.03861 & 2501.05562).

Reproduces and cross-compares:
  1. Ashida, Shi, Banuls, Cirac & Demler (`arXiv:1802.03861`, Figs. 7, 8, 10):
     Two-lead normal Kondo quench from `|up>_imp |FS>_L |FS>_R` -> suddenly turn on
     exchange `J` and bias `+/- V/2`; track exact particle current `I(t) = -dN_L/dt`,
     impurity magnetization `<sigma^z_imp(t)>`, ballistic density fronts `delta_n(j, t)`,
     spreading spin cloud `chi^z(j, t)`, and boundary-reflection reversal at `t_ref ~ L_lead / t_h`.
  2. `paper_coverage.md` Sec. 3 Cross-Paper 2x2 Joint Experiment:
     Crosses lead Hamiltonian (`Normal U=0` vs `Attractive SC U=2.0`) with junction
     preparation (`Prep A: disconnected-then-contact` vs `Prep B: equilibrium-coupled-then-biased`),
     holding geometry, bias convention (`+V/2` Left, `-V/2` Right), current sign (`I = -dN_L/dt > 0`),
     and pre-reflection plateau window fixed, and compares chord conductance `I_bar / V`
     against differential conductance `dI_bar / dV` from the same current traces.
  3. Wei, Shi, Cirac & Demler (`arXiv:2501.05562`, Figs. 4c, 6a, 9):
     AC/DC Josephson current oscillations in the attractive SC bath across doublet Regime I
     (`J = 0.25`, pure AC at `omega = 2 V`), doublet Regime III (`J = 0.65`, coexisting AC + DC),
     and singlet Regime IV (`J = 2.0`, strong DC Kondo transport with suppressed AC).

Usage:
  - Fast local CPU smoke run (`--L-lead 24`):
      JAX_PLATFORMS=cpu .venv/bin/python -u benchmarks/parity_impurity/bench_fig6_two_lead_transport.py --L-lead 24
  - Full-scale cluster production (`--L-lead 100`, matching 1802.03861 Figs. 7-10):
      .venv/bin/python -u benchmarks/parity_impurity/bench_fig6_two_lead_transport.py --L-lead 100 --dt 0.05
  - Re-render PDF from saved CSV/NPZ without recomputing:
      .venv/bin/python benchmarks/parity_impurity/bench_fig6_two_lead_transport.py --plot-only

Outputs (in `--outdir`, default `benchmarks/parity_impurity/`):
  - `fig6_two_lead_transport.csv`
  - `fig6_two_lead_transport_data.npz`
  - `fig6_two_lead_transport.pdf`
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import math
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np

from flowngs import plotting
from flowngs.models import kondo_parity as kp

DEFAULT_OUT_DIR = Path(__file__).resolve().parent
DEFAULT_V_GRID = [0.20, 0.35, 0.50, 0.60, 0.80, 1.05, 1.35]


def _parse_float_list(raw: list[str] | None, default: list[float]) -> list[float]:
    if not raw:
        return list(default)
    vals: list[float] = []
    for tok in raw:
        for part in tok.split(","):
            s = part.strip()
            if s:
                vals.append(float(s))
    return sorted(set(vals))


def _harmonic_dc_ac(t: np.ndarray, curr: np.ndarray, V: float) -> tuple[float, float]:
    """Fit I(t) ~ I_dc + a cos(2 V t) + b sin(2 V t) on the steady-state window."""
    if len(t) < 4 or V <= 1e-12:
        return float(np.mean(curr)), float(np.std(curr))
    omega = 2.0 * V
    X = np.column_stack([np.ones_like(t), np.cos(omega * t), np.sin(omega * t)])
    coef, *_ = np.linalg.lstsq(X, curr, rcond=None)
    return float(coef[0]), float(math.hypot(float(coef[1]), float(coef[2])))


def _diff_conductance(V_arr: np.ndarray, I_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute chord G_chord = 2*pi*I/V, nodal dI/dV (anchor I(0)=0), and midpoint dI/dV in [e^2/h]."""
    two_pi = 2.0 * math.pi
    G_chord = two_pi * I_arr / V_arr
    V_ext = np.concatenate([[0.0], V_arr])
    I_ext = np.concatenate([[0.0], I_arr])
    G_diff_node = two_pi * np.gradient(I_ext, V_ext)[1:]
    V_mid = 0.5 * (V_arr[:-1] + V_arr[1:])
    G_diff_mid = two_pi * np.diff(I_arr) / np.diff(V_arr)
    return G_chord, G_diff_node, np.column_stack([V_mid, G_diff_mid])


def _run_bias_sweep(
    *,
    L_lead: int,
    J: float,
    U_attr: float,
    mode: str,
    state0,
    V_grid: list[float],
    dt: float,
    n_steps: int,
    stride: int,
    workers: int,
) -> np.ndarray:
    """Evolve `state0` across all biases in `V_grid`, reusing one compiled XLA executable."""

    def obs_fn(st, H, _):
        lp = kp.lead_profiles(st, L_lead)
        return jnp.array(
            [
                kp.junction_current(st, L_lead, H=H),
                H.impurity_mz(st),
                H.energy(st),
                lp.N_left,
                lp.N_right,
            ]
        )

    @jax.jit
    def _evolve_one(V_val, st_init):
        H_v = kp.two_lead_kondo_chain(
            L_lead,
            J,
            J,
            t_h=1.0,
            V_bias=V_val,
            U_attr=U_attr,
            t_link=1.0,
            mode=mode,
            sigma_x_imp=1.0,
        )
        _, ser = kp.evolve_parity_quench(H_v, st_init, dt, n_steps, obs_fn, stride=stride)
        return ser

    # Compile once cleanly on the first bias point, then fan out remaining points across CPU threads
    # (JAX releases the GIL inside XLA execution; GPU runs cleanly with workers=1).
    first = np.asarray(_evolve_one(jnp.asarray(V_grid[0], dtype=jnp.float64), state0))
    if len(V_grid) == 1:
        return first[None, ...]

    rest_V = V_grid[1:]
    if workers <= 1:
        rest = [np.asarray(_evolve_one(jnp.asarray(v, dtype=jnp.float64), state0)) for v in rest_V]
    else:
        def _worker(v_val: float) -> np.ndarray:
            with jax.enable_x64():
                return np.asarray(_evolve_one(jnp.asarray(v_val, dtype=jnp.float64), state0))

        with ThreadPoolExecutor(max_workers=min(workers, len(rest_V))) as ex:
            rest = list(ex.map(_worker, rest_V))
    return np.stack([first, *rest], axis=0)


def run_calculations(
    *,
    L_lead: int,
    t_max: float | None,
    t_front: float | None,
    dt: float,
    J: float,
    U_sc: float,
    V_grid: list[float],
    workers: int,
    parts: set[str] | None = None,
) -> tuple[list[dict[str, object]], dict[str, np.ndarray]]:
    all_parts = {"fronts", "normal_prepA", "normal_prepB", "sc_prepA", "sc_prepB", "josephson"}
    active = all_parts if parts is None else set(parts)
    t_start = time.perf_counter()
    N = 2 * L_lead
    stride = 2
    t_plateau_end = (0.85 * L_lead) if t_max is None else float(t_max)
    n_steps = max(stride, (int(round(t_plateau_end / dt)) // stride) * stride)
    t_plateau_actual = n_steps * dt
    t_grid = np.arange(n_steps // stride + 1, dtype=np.float64) * (dt * stride)

    # Pre-reflection steady-state averaging window (held identical across all 4 cells of 2x2):
    t_win_lo = max(3.5, 0.34 * L_lead)
    t_win_hi = min(t_plateau_actual - 0.5, 0.84 * L_lead)
    if t_win_hi <= t_win_lo + 1.0:
        t_win_lo = 0.4 * t_plateau_actual
        t_win_hi = 0.92 * t_plateau_actual
    win_mask = (t_grid >= t_win_lo) & (t_grid <= t_win_hi)

    t_front_target = (1.55 * L_lead) if t_front is None else float(t_front)
    stride_f = 4
    n_steps_f = max(stride_f, (int(round(t_front_target / dt)) // stride_f) * stride_f)
    t_front_grid = np.arange(n_steps_f // stride_f + 1, dtype=np.float64) * (dt * stride_f)

    if workers <= 0:
        workers = min(len(V_grid), 6) if jax.default_backend() == "cpu" else 1

    print(
        f"[Fig6 Two-Lead Transport] L_lead={L_lead} (N={N}), J={J:.2f}, U_sc={U_sc:.2f}, "
        f"dt={dt}, t_max={t_plateau_actual:.1f} (window=[{t_win_lo:.1f}, {t_win_hi:.1f}]), "
        f"t_front={n_steps_f*dt:.1f}, workers={workers}, backend={jax.default_backend()}"
    )

    rows: list[dict[str, object]] = []
    npz_data: dict[str, np.ndarray] = {
        "L_lead": np.array(L_lead, dtype=np.int32),
        "J": np.array(J, dtype=np.float64),
        "U_sc": np.array(U_sc, dtype=np.float64),
        "dt": np.array(dt, dtype=np.float64),
        "t_grid": t_grid,
        "t_win": np.array([t_win_lo, t_win_hi], dtype=np.float64),
        "V_grid": np.asarray(V_grid, dtype=np.float64),
    }

    # ------------------------------------------------------------------
    # Part 1: 1802.03861 two-lead quench spacetime fronts & reflection
    # ------------------------------------------------------------------
    V_front = 0.50 if 0.50 in V_grid else float(V_grid[len(V_grid) // 2])
    st_normal_A, sx_norm = kp.two_lead_fermi_sea_seed(L_lead, t_h=1.0, folded=False)
    if "fronts" in active:
        t0 = time.perf_counter()
        H_front = kp.two_lead_kondo_chain(
            L_lead, J, J, t_h=1.0, V_bias=V_front, U_attr=0.0, t_link=1.0, mode="spin_up", sigma_x_imp=sx_norm
        )
        assert abs(float(H_front.impurity_mz(st_normal_A)) - 1.0) < 1e-8

        def obs_front(st, H, _):
            lp = kp.lead_profiles(st, L_lead)
            sc = H.spin_correlations(st)
            return (
                kp.junction_current(st, L_lead, H=H),
                H.impurity_mz(st),
                H.energy(st),
                lp.n_site - 1.0,
                sc.chi_z,
            )

        _, (I_f_j, mz_f_j, E_f_j, dn_f_j, chiz_f_j) = kp.evolve_parity_quench(
            H_front, st_normal_A, dt, n_steps_f, obs_front, stride=stride_f
        )
        I_f = np.asarray(I_f_j)
        mz_f = np.asarray(mz_f_j)
        E_f = np.asarray(E_f_j)
        dn_f = np.asarray(dn_f_j)
        chiz_f = np.asarray(chiz_f_j)
        dE_f = float(np.max(np.abs(E_f - E_f[0])))
        f_win = (t_front_grid >= t_win_lo) & (t_front_grid <= t_win_hi)
        I_f_bar = float(np.mean(I_f[f_win]))
        print(
            f"  [Part 1: 1802 fronts V={V_front:.2f}] ({time.perf_counter()-t0:.1f}s) "
            f"I_bar={2*math.pi*I_f_bar:.4f} [et_h/h] (G={2*math.pi*I_f_bar/V_front:.3f} e2/h), "
            f"mz(0)={mz_f[0]:.3f}->mz(t_win)={float(np.mean(mz_f[f_win])):.3f}, "
            f"I_min(ref)={2*math.pi*float(np.min(I_f)):.3f}, max|dE|={dE_f:.2e}"
        )
        npz_data["V_front"] = np.array(V_front, dtype=np.float64)
        npz_data["t_front"] = t_front_grid
        npz_data["I_front"] = I_f
        npz_data["mz_front"] = mz_f
        npz_data["dn_front"] = dn_f
        npz_data["chiz_front"] = chiz_f
        for tv, iv, mzv, ev in zip(t_front_grid, I_f, mz_f, E_f):
            rows.append(
                {
                    "section": "fronts_1802",
                    "cell": "normal_prepA",
                    "U": 0.0,
                    "J": J,
                    "V": V_front,
                    "t": float(tv),
                    "I_nat": float(iv),
                    "I_eth_h": float(2.0 * math.pi * iv),
                    "mz": float(mzv),
                    "energy": float(ev),
                    "I_bar_nat": I_f_bar,
                    "I_dc_fit": math.nan,
                    "I_ac_fit": math.nan,
                    "G_chord": 2.0 * math.pi * I_f_bar / V_front,
                    "G_diff": math.nan,
                    "Delta_bulk": 0.0,
                }
            )

    # ------------------------------------------------------------------
    # Part 2: Prepare initial states only for active cells
    # ------------------------------------------------------------------
    t_prep = time.perf_counter()
    st_normal_B = None
    if "normal_prepB" in active:
        H_eq_norm = kp.two_lead_kondo_chain(
            L_lead, J, J, t_h=1.0, V_bias=0.0, U_attr=0.0, t_link=1.0, mode="global_sc", sigma_x_imp=1.0
        )
        _, s_sd_norm = kp.bcs_parity_seeds(
            H_eq_norm.h_bath + 0.05 * jnp.eye(N, dtype=jnp.float64),
            0.1,
            (L_lead - 1, L_lead),
            pi_shift_even=False,
            pi_shift_odd=False,
            split_index=L_lead,
        )
        res_norm_B = kp.solve_parity_ground(H_eq_norm, s_sd_norm, dt=0.05, tol=1e-6, max_steps=250)
        st_normal_B = res_norm_B.state

    need_sc = bool(active & {"sc_prepA", "sc_prepB", "josephson"})
    H_sc_disc = kp.two_lead_kondo_chain(
        L_lead, 0.0, 0.0, t_h=1.0, V_bias=0.0, U_attr=U_sc, t_link=1.0, mode="global_sc", sigma_x_imp=1.0
    )
    st_sc_A = None
    st_sc_B = None
    Delta_bulk = 0.0
    if need_sc:
        d_sd_sc0, s_sd_sc0 = kp.bcs_parity_seeds(
            H_sc_disc.h_bath,
            U_sc,
            (L_lead - 1, L_lead),
            pi_shift_even=False,
            pi_shift_odd=False,
            split_index=L_lead,
        )
        if "sc_prepA" in active or "josephson" in active:
            res_sc_A = kp.solve_parity_ground(H_sc_disc, d_sd_sc0, dt=0.05, tol=1e-7, max_steps=250)
            st_sc_A = res_sc_A.state
            Delta_sc_prof = np.asarray(H_sc_disc.pairing_profile(st_sc_A)).real
            q_mid = max(2, L_lead // 2)
            Delta_bulk = float(np.mean(np.abs(Delta_sc_prof[q_mid - 2 : q_mid + 3])))
            mz_sc_A = float(H_sc_disc.impurity_mz(st_sc_A))
            assert abs(mz_sc_A - 1.0) < 1e-8, f"Expected SC_A mz=+1, got {mz_sc_A}"
            npz_data["Delta_bulk"] = np.array(Delta_bulk, dtype=np.float64)
        if "sc_prepB" in active:
            H_eq_sc = kp.two_lead_kondo_chain(
                L_lead, J, J, t_h=1.0, V_bias=0.0, U_attr=U_sc, t_link=1.0, mode="global_sc", sigma_x_imp=1.0
            )
            res_sc_B = kp.solve_parity_ground(H_eq_sc, s_sd_sc0, dt=0.05, tol=1e-6, max_steps=250)
            st_sc_B = res_sc_B.state
            if Delta_bulk == 0.0:
                Delta_sc_prof = np.asarray(H_eq_sc.pairing_profile(st_sc_B)).real
                q_mid = max(2, L_lead // 2)
                Delta_bulk = float(np.mean(np.abs(Delta_sc_prof[q_mid - 2 : q_mid + 3])))
                npz_data["Delta_bulk"] = np.array(Delta_bulk, dtype=np.float64)

    print(f"  [Part 2: initial states ready in {time.perf_counter()-t_prep:.1f}s] active={sorted(active)}, Delta_bulk={Delta_bulk:.4f}")

    # Run active cells of the 2x2 sweep across identical V_grid and averaging window:
    cells = [
        spec
        for spec in [
            ("normal_prepA", 0.0, "spin_up", st_normal_A),
            ("normal_prepB", 0.0, "global_sc", st_normal_B),
            ("sc_prepA", U_sc, "global_sc", st_sc_A),
            ("sc_prepB", U_sc, "global_sc", st_sc_B),
        ]
        if spec[0] in active
    ]
    V_arr = np.asarray(V_grid, dtype=np.float64)
    cell_traces: dict[str, np.ndarray] = {}
    for cell_name, u_val, mode_str, st_init in cells:
        tc = time.perf_counter()
        ser = _run_bias_sweep(
            L_lead=L_lead,
            J=J,
            U_attr=u_val,
            mode=mode_str,
            state0=st_init,
            V_grid=V_grid,
            dt=dt,
            n_steps=n_steps,
            stride=stride,
            workers=workers,
        )
        cell_traces[cell_name] = ser
        I_bars = np.array([float(np.mean(ser[i, win_mask, 0])) for i in range(len(V_grid))])
        dc_ac = [_harmonic_dc_ac(t_grid[win_mask], ser[i, win_mask, 0], float(V_grid[i])) for i in range(len(V_grid))]
        I_dc = np.array([x[0] for x in dc_ac])
        I_ac = np.array([x[1] for x in dc_ac])
        # Use exact harmonic-projected DC for SC leads to avoid partial Josephson-period aliasing,
        # and raw time-average for normal leads (they agree to <1% when multiple periods fit):
        I_eff = I_dc if u_val > 0.0 else I_bars
        G_chord, G_diff, mid_pairs = _diff_conductance(V_arr, I_eff)
        max_dE = float(np.max(np.abs(ser[:, :, 2] - ser[:, 0:1, 2])))
        max_dN = float(np.max(np.abs((ser[:, :, 3] + ser[:, :, 4]) - (ser[:, 0:1, 3] + ser[:, 0:1, 4]))))
        assert np.all(np.isfinite(ser)), f"Non-finite values in {cell_name}!"
        print(
            f"  [2x2 {cell_name:12s}] ({time.perf_counter()-tc:5.1f}s) "
            f"G_chord={np.round(G_chord, 3)}, G_diff={np.round(G_diff, 3)}, "
            f"max|dE|={max_dE:.2e}, max|dN|={max_dN:.2e}"
        )

        npz_data[f"{cell_name}_I"] = ser[:, :, 0]
        npz_data[f"{cell_name}_mz"] = ser[:, :, 1]
        npz_data[f"{cell_name}_Ibar"] = I_bars
        npz_data[f"{cell_name}_Idc"] = I_dc
        npz_data[f"{cell_name}_Iac"] = I_ac
        npz_data[f"{cell_name}_Gchord"] = G_chord
        npz_data[f"{cell_name}_Gdiff"] = G_diff
        npz_data[f"{cell_name}_Gdiff_mid"] = mid_pairs

        for idx_v, v_val in enumerate(V_grid):
            rows.append(
                {
                    "section": "joint_2x2",
                    "cell": cell_name,
                    "U": u_val,
                    "J": J,
                    "V": float(v_val),
                    "t": float(t_win_hi),
                    "I_nat": float(I_eff[idx_v]),
                    "I_eth_h": float(2.0 * math.pi * I_eff[idx_v]),
                    "mz": float(np.mean(ser[idx_v, win_mask, 1])),
                    "energy": float(ser[idx_v, 0, 2]),
                    "I_bar_nat": float(I_bars[idx_v]),
                    "I_dc_fit": float(I_dc[idx_v]),
                    "I_ac_fit": float(I_ac[idx_v]),
                    "G_chord": float(G_chord[idx_v]),
                    "G_diff": float(G_diff[idx_v]),
                    "Delta_bulk": Delta_bulk if u_val > 0 else 0.0,
                }
            )

    # ------------------------------------------------------------------
    # Part 3: 2501.05562 SC Josephson regimes I, III (doublet pi-junction)
    #         vs IV (singlet 0-junction, reused from Part 2) at V_jos = 0.60
    # ------------------------------------------------------------------
    V_jos = 0.60 if 0.60 in V_grid else float(V_grid[len(V_grid) // 2])
    idx_vjos = min(range(len(V_grid)), key=lambda i: abs(V_grid[i] - V_jos))
    V_jos = float(V_grid[idx_vjos])
    npz_data["V_jos"] = np.array(V_jos, dtype=np.float64)
    if "josephson" in active:
        t_jos = time.perf_counter()
        # Build doublet pi-junction ground states for Regime I (J=0.25) and Regime III (J=0.65)
        d_pi_seed, _ = kp.bcs_parity_seeds(
            H_sc_disc.h_bath,
            U_sc,
            (L_lead - 1, L_lead),
            pi_shift_even=True,
            pi_shift_odd=False,
            split_index=L_lead,
        )
        jos_specs = [("regimeI_J025", 0.25), ("regimeIII_J065", 0.65)]
        jos_inits = []
        for tag, j_val in jos_specs:
            H_eq_j = kp.two_lead_kondo_chain(
                L_lead, j_val, j_val, t_h=1.0, V_bias=0.0, U_attr=U_sc, t_link=1.0, mode="global_sc"
            )
            rj = kp.solve_parity_ground(H_eq_j, d_pi_seed, dt=0.05, tol=1e-6, max_steps=250)
            jos_inits.append((tag, j_val, rj.state))

        def obs_jos(st, H, _):
            return jnp.array([kp.junction_current(st, L_lead, H=H), H.impurity_mz(st), H.energy(st)])

        @jax.jit
        def _evolve_jos(j_val, st_init):
            H_j = kp.two_lead_kondo_chain(
                L_lead, j_val, j_val, t_h=1.0, V_bias=V_jos, U_attr=U_sc, t_link=1.0, mode="global_sc"
            )
            _, ser = kp.evolve_parity_quench(H_j, st_init, dt, n_steps, obs_jos, stride=stride)
            return ser

        first_j = np.asarray(_evolve_jos(jnp.asarray(jos_inits[0][1], dtype=jnp.float64), jos_inits[0][2]))
        if workers > 1 and len(jos_inits) > 1:
            def _w_jos(spec):
                with jax.enable_x64():
                    return np.asarray(_evolve_jos(jnp.asarray(spec[1], dtype=jnp.float64), spec[2]))

            with ThreadPoolExecutor(max_workers=min(workers, len(jos_inits) - 1)) as ex:
                rest_j = list(ex.map(_w_jos, jos_inits[1:]))
        else:
            rest_j = [
                np.asarray(_evolve_jos(jnp.asarray(spec[1], dtype=jnp.float64), spec[2]))
                for spec in jos_inits[1:]
            ]
        jos_results = [first_j, *rest_j]

        for (tag, j_val, _), ser_j in zip(jos_inits, jos_results):
            I_j = ser_j[:, 0]
            I_dc_j, I_ac_j = _harmonic_dc_ac(t_grid[win_mask], I_j[win_mask], V_jos)
            dE_j = float(np.max(np.abs(ser_j[:, 2] - ser_j[0, 2])))
            f_mask = (t_grid >= 2.0) & (t_grid <= t_win_hi)
            sig = I_j[f_mask] - np.mean(I_j[f_mask])
            dt_s = float(t_grid[1] - t_grid[0])
            n_fft = 4096
            freqs = 2.0 * math.pi * np.fft.rfftfreq(n_fft, d=dt_s)
            spec = np.abs(np.fft.rfft(sig * np.hanning(len(sig)), n=n_fft))
            w_peak = float(freqs[int(np.argmax(spec))])
            print(
                f"  [Part 3: SC Josephson {tag:14s} V={V_jos:.2f}] "
                f"I_dc={I_dc_j:+.5f}, I_ac={I_ac_j:.5f}, omega_peak={w_peak:.3f} (2V={2*V_jos:.3f}), max|dE|={dE_j:.2e}"
            )
            npz_data[f"jos_{tag}_I"] = I_j
            npz_data[f"jos_{tag}_meta"] = np.array([j_val, I_dc_j, I_ac_j, w_peak], dtype=np.float64)
            for tv, iv, mzv, ev in zip(t_grid, I_j, ser_j[:, 1], ser_j[:, 2]):
                rows.append(
                    {
                        "section": "josephson_sc",
                        "cell": tag,
                        "U": U_sc,
                        "J": j_val,
                        "V": V_jos,
                        "t": float(tv),
                        "I_nat": float(iv),
                        "I_eth_h": float(2.0 * math.pi * iv),
                        "mz": float(mzv),
                        "energy": float(ev),
                        "I_bar_nat": I_dc_j,
                        "I_dc_fit": I_dc_j,
                        "I_ac_fit": I_ac_j,
                        "G_chord": 2.0 * math.pi * I_dc_j / V_jos,
                        "G_diff": math.nan,
                        "Delta_bulk": Delta_bulk,
                    }
                )
        print(f"  [Part 3 done in {time.perf_counter()-t_jos:.1f}s]")

    # Also store Regime IV (SC Prep B & Prep A) and Normal Prep B traces at V_jos for Panel (d)
    if "sc_prepB" in cell_traces:
        npz_data["jos_regimeIV_scB_I"] = cell_traces["sc_prepB"][idx_vjos, :, 0]
    if "sc_prepA" in cell_traces:
        npz_data["jos_regimeIV_scA_I"] = cell_traces["sc_prepA"][idx_vjos, :, 0]
    if "normal_prepB" in cell_traces:
        npz_data["jos_normalB_I"] = cell_traces["normal_prepB"][idx_vjos, :, 0]
    print(f"Total Fig. 6 compute time: {time.perf_counter() - t_start:.1f}s")
    return rows, npz_data


FIELDNAMES = [
    "section",
    "cell",
    "U",
    "J",
    "V",
    "t",
    "I_nat",
    "I_eth_h",
    "mz",
    "energy",
    "I_bar_nat",
    "I_dc_fit",
    "I_ac_fit",
    "G_chord",
    "G_diff",
    "Delta_bulk",
]


def save_csv(rows: list[dict[str, object]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)


def load_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="") as f:
        return list(csv.DictReader(f))


def plot_figure(npz_data: dict[str, np.ndarray], pdf_path: Path) -> None:
    L_lead = int(npz_data["L_lead"])
    J = float(npz_data["J"])
    U_sc = float(npz_data["U_sc"])
    Delta_bulk = float(npz_data["Delta_bulk"])
    V_grid = np.asarray(npz_data["V_grid"])
    t_grid = np.asarray(npz_data["t_grid"])
    t_win = np.asarray(npz_data["t_win"])

    V_front = float(npz_data["V_front"])
    t_front = np.asarray(npz_data["t_front"])
    I_front = np.asarray(npz_data["I_front"])
    mz_front = np.asarray(npz_data["mz_front"])
    dn_front = np.asarray(npz_data["dn_front"])
    chiz_front = np.asarray(npz_data["chiz_front"])

    V_jos = float(npz_data["V_jos"])
    I_reg1 = np.asarray(npz_data["jos_regimeI_J025_I"])
    I_reg3 = np.asarray(npz_data["jos_regimeIII_J065_I"])
    I_reg4_B = np.asarray(npz_data["jos_regimeIV_scB_I"])
    I_reg4_A = np.asarray(npz_data["jos_regimeIV_scA_I"])
    I_norm_B = np.asarray(npz_data["jos_normalB_I"])
    meta_reg1 = np.asarray(npz_data["jos_regimeI_J025_meta"])
    meta_reg3 = np.asarray(npz_data["jos_regimeIII_J065_meta"])

    with plotting.style():
        fig = plt.figure(figsize=(11.6, 7.15))
        outer = gridspec.GridSpec(2, 2, figure=fig, height_ratios=[1.0, 1.05], wspace=0.18, hspace=0.22)

        # --------------------------------------------------------------
        # Panel (a): 1802.03861 two-lead quench I(t) & <sigma^z_imp(t)>
        # --------------------------------------------------------------
        ax_a = fig.add_subplot(outer[0, 0])
        ax_a2 = ax_a.twinx()
        ax_a2.spines["top"].set_visible(False)
        ax_a2.spines["right"].set_visible(True)
        ax_a2.spines["right"].set_color(plotting.RUST)
        ax_a2.spines["right"].set_linewidth(0.55)

        ax_a.axvspan(t_win[0], t_win[1], color=plotting.BLUE, alpha=0.08, label="plateau window")
        ax_a.axhline(0.0, color=plotting.GRAY, ls=":", lw=0.6)
        ax_a.axhline(2.0 * V_front, color=plotting.GRAY, ls="--", lw=0.75, label=r"$2e^2 V/h$")
        ax_a.axvline(float(L_lead), color=plotting.GRAY, ls="-.", lw=0.75)

        I_f_eth = 2.0 * math.pi * I_front
        l1 = ax_a.plot(t_front, I_f_eth, color=plotting.INK, lw=1.25, label=r"$I(t)$")
        l2 = ax_a2.plot(t_front, mz_front, "--", color=plotting.RUST, lw=1.15, label=r"$\langle\sigma_{\mathrm{imp}}^z(t)\rangle$")

        ax_a.set_xlabel(r"time $t\;[1/t_{\mathrm{h}}]$")
        ax_a.set_ylabel(r"current $I(t)\;[e t_{\mathrm{h}} / h]$", color=plotting.INK)
        ax_a2.set_ylabel(r"$\langle \sigma_{\mathrm{imp}}^z(t)\rangle$", color=plotting.RUST)
        ax_a2.tick_params(axis="y", labelcolor=plotting.RUST, color=plotting.RUST)
        ax_a.set_xlim(0.0, float(t_front[-1]))
        y_lim = max(1.15 * 2.0 * V_front, float(np.max(np.abs(I_f_eth))) * 1.12)
        ax_a.set_ylim(-y_lim, y_lim)
        ax_a2.set_ylim(-0.35, 1.08)
        ax_a.set_title(
            rf"(a) Normal quench & reflection ($L_{{\mathrm{{lead}}}}={L_lead},\,V={V_front:.2f}$)"
        )
        ax_a.text(
            float(L_lead) + 0.6,
            0.78 * y_lim,
            r"$t_{\mathrm{ref}}\!\approx\!L_{\mathrm{lead}}$",
            fontsize=7.3,
            color=plotting.GRAY,
        )
        handles_a = l1 + l2
        labels_a = [h.get_label() for h in handles_a]
        ax_a.legend(handles_a, labels_a, loc="lower left", fontsize=7.5)

        # --------------------------------------------------------------
        # Panel (b): 1802.03861 spacetime density fronts & spin cloud
        # --------------------------------------------------------------
        gs_b = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0, 1], wspace=0.22)
        signed_kw = plotting.signed_colors()
        site_extent = [-L_lead - 0.5, L_lead + 0.5, float(t_front[0]), float(t_front[-1])]

        ax_b1 = fig.add_subplot(gs_b[0, 0])
        dn_max = max(float(np.percentile(np.abs(dn_front), 99.5)), 0.05)
        im_dn = ax_b1.imshow(
            dn_front,
            origin="lower",
            aspect="auto",
            extent=site_extent,
            cmap=signed_kw["cmap"],
            vmin=-dn_max,
            vmax=dn_max,
        )
        ax_b1.axvline(0.0, color=plotting.INK, ls=":", lw=0.6)
        ax_b1.axhline(float(L_lead), color=plotting.INK, ls="--", lw=0.6, alpha=0.6)
        ax_b1.set_xlabel(r"site ($L < 0 < R$)")
        ax_b1.set_ylabel(r"time $t\;[1/t_{\mathrm{h}}]$")
        ax_b1.set_title(r"(b) Density fronts $\delta n_j(t)$", fontsize=9.0)
        cb_dn = fig.colorbar(im_dn, ax=ax_b1, fraction=0.052, pad=0.04)
        cb_dn.ax.tick_params(labelsize=6.8)

        ax_b2 = fig.add_subplot(gs_b[0, 1], sharey=ax_b1)
        cz_scale = max(float(np.percentile(np.abs(chiz_front), 93.0)), 0.005)
        im_cz = ax_b2.imshow(
            chiz_front,
            origin="lower",
            aspect="auto",
            extent=site_extent,
            cmap=signed_kw["cmap"],
            vmin=-cz_scale,
            vmax=cz_scale,
        )
        ax_b2.axvline(0.0, color=plotting.INK, ls=":", lw=0.6)
        ax_b2.axhline(float(L_lead), color=plotting.INK, ls="--", lw=0.6, alpha=0.6)
        ax_b2.set_xlabel(r"site ($L < 0 < R$)")
        ax_b2.set_title(r"Spin cloud $\chi_j^z(t)$", fontsize=9.0)
        plt.setp(ax_b2.get_yticklabels(), visible=False)
        cb_cz = fig.colorbar(im_cz, ax=ax_b2, fraction=0.052, pad=0.04)
        cb_cz.ax.tick_params(labelsize=6.8)

        # --------------------------------------------------------------
        # Panel (c): Sec. 3 2x2 Joint Experiment (I_bar/V vs dI_bar/dV)
        # --------------------------------------------------------------
        gs_c = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1, 0], wspace=0.12)
        ax_c1 = fig.add_subplot(gs_c[0, 0])
        ax_c2 = fig.add_subplot(gs_c[0, 1], sharey=ax_c1)

        all_G = np.concatenate(
            [
                npz_data[f"{c}_Gchord"]
                for c in ("normal_prepA", "normal_prepB", "sc_prepA", "sc_prepB")
            ]
            + [
                npz_data[f"{c}_Gdiff"]
                for c in ("normal_prepA", "normal_prepB", "sc_prepA", "sc_prepB")
            ]
        )
        g_lo = max(0.0, float(np.min(all_G)) - 0.22)
        g_hi = min(4.2, max(float(np.max(all_G)) + 0.42, 2.75))

        for ax_sub, title_s, pair_specs, show_gap in [
            (
                ax_c1,
                r"(c) Normal leads ($U=0$)",
                [
                    ("normal_prepA", "Prep A (disc.)", plotting.BLUE),
                    ("normal_prepB", "Prep B (eq.)", plotting.RUST),
                ],
                False,
            ),
            (
                ax_c2,
                rf"SC leads ($U={U_sc:g}$)",
                [
                    ("sc_prepA", "Prep A (disc.)", plotting.BLUE),
                    ("sc_prepB", "Prep B (eq.)", plotting.RUST),
                ],
                True,
            ),
        ]:
            ax_sub.axhline(2.0, color=plotting.GRAY, ls=":", lw=0.8)
            if show_gap and Delta_bulk > 0.0:
                ax_sub.axvline(2.0 * Delta_bulk, color=plotting.GRAY, ls="--", lw=0.75)
                ax_sub.text(
                    2.0 * Delta_bulk + 0.03,
                    g_lo + 0.08 * (g_hi - g_lo),
                    r"$2\Delta$",
                    fontsize=7.5,
                    color=plotting.GRAY,
                )
            for key, lbl, col in pair_specs:
                gc = np.asarray(npz_data[f"{key}_Gchord"])
                gd = np.asarray(npz_data[f"{key}_Gdiff"])
                ax_sub.plot(
                    V_grid, gc, "-o", color=col, ms=3.4, lw=1.25, label=rf"{lbl} $\bar{{I}}/V$"
                )
                ax_sub.plot(
                    V_grid,
                    gd,
                    "--^",
                    color=col,
                    ms=3.3,
                    mfc="white",
                    lw=1.05,
                    label=rf"{lbl} $d\bar{{I}}/dV$",
                )
            ax_sub.set_xlabel(r"bias $V\;[t_{\mathrm{h}}]$")
            ax_sub.set_xlim(0.08, float(V_grid[-1]) + 0.08)
            ax_sub.set_ylim(g_lo, g_hi)
            ax_sub.set_title(title_s, fontsize=9.0)
            ax_sub.legend(loc="upper right", fontsize=6.4, handlelength=1.45, labelspacing=0.25)

        ax_c1.set_ylabel(r"conductance $[e^2 / h]$")
        plt.setp(ax_c2.get_yticklabels(), visible=False)

        # --------------------------------------------------------------
        # Panel (d): 2501.05562 SC AC/DC Josephson current oscillations
        # --------------------------------------------------------------
        gs_d = gridspec.GridSpecFromSubplotSpec(1, 1, subplot_spec=outer[1, 1])
        ax_d = fig.add_subplot(gs_d[0, 0])
        ax_d.axhline(0.0, color=plotting.GRAY, ls=":", lw=0.6)
        ax_d.axvspan(t_win[0], t_win[1], color=plotting.GRAY, alpha=0.08)

        ax_d.plot(
            t_grid,
            I_norm_B,
            ":",
            color=plotting.GRAY,
            lw=1.15,
            label=rf"Normal eq. ($U=0,\,J={J:g}$)",
        )
        ax_d.plot(
            t_grid,
            I_reg4_B,
            "-",
            color="#6A3D9A",
            lw=1.25,
            label=rf"SC IV eq. ($J={J:g}$, $0$-junc)",
        )
        ax_d.plot(
            t_grid,
            I_reg4_A,
            "--",
            color=plotting.INK,
            lw=1.05,
            label=rf"SC IV disc. ($J={J:g}$)",
        )
        ax_d.plot(
            t_grid,
            I_reg3,
            "-",
            color=plotting.RUST,
            lw=1.15,
            label=r"SC III ($J=0.65$, AC+DC)",
        )
        ax_d.plot(
            t_grid,
            10.0 * I_reg1,
            "-",
            color=plotting.BLUE,
            lw=1.1,
            label=r"SC I ($J=0.25$, $\times 10$)",
        )

        ax_d.set_xlabel(r"time $t\;[1/t_{\mathrm{h}}]$")
        ax_d.set_ylabel(r"current $I(t)\;[e t_{\mathrm{h}} / \hbar]$")
        ax_d.set_xlim(0.0, float(t_grid[-1]))
        y_d_lo = min(-0.10, float(np.min(10.0 * I_reg1)) - 0.03)
        y_d_hi = max(0.64, float(np.max(I_reg4_A)) * 1.55)
        ax_d.set_ylim(y_d_lo, y_d_hi)
        ax_d.set_title(
            rf"(d) SC Josephson regimes ($U={U_sc:g},\,V={V_jos:.2f},\,\omega_J=2V={2*V_jos:.2f}$)",
            fontsize=9.0,
        )
        ax_d.legend(loc="upper left", fontsize=6.4, ncol=1, labelspacing=0.22, handlelength=1.45)

        # Clean inset: FFT spectrum of Regime I & III confirming omega = 2 V
        ax_din = ax_d.inset_axes([0.60, 0.63, 0.37, 0.33])
        ax_din.set_facecolor("white")
        f_mask = (t_grid >= 2.0) & (t_grid <= t_win[1])
        dt_s = float(t_grid[1] - t_grid[0])
        n_fft = 2048
        w_axis = 2.0 * math.pi * np.fft.rfftfreq(n_fft, d=dt_s) / (2.0 * V_jos)
        for sig_raw, col, lbl in [(I_reg1, plotting.BLUE, "I"), (I_reg3, plotting.RUST, "III")]:
            s = sig_raw[f_mask] - np.mean(sig_raw[f_mask])
            sp = np.abs(np.fft.rfft(s * np.hanning(len(s)), n=n_fft))
            if float(np.max(sp)) > 0:
                sp = sp / float(np.max(sp))
            ax_din.plot(w_axis, sp, color=col, lw=1.0, label=lbl)
        ax_din.axvline(1.0, color=plotting.GRAY, ls="--", lw=0.7)
        ax_din.set_xlim(0.0, 2.5)
        ax_din.set_ylim(0.0, 1.15)
        ax_din.set_xlabel(r"$\omega / (2V)$", fontsize=6.6, labelpad=1)
        ax_din.set_ylabel(r"$|\hat{I}|$", fontsize=6.6, labelpad=1)
        ax_din.tick_params(labelsize=6.1)
        ax_din.text(
            1.10,
            0.70,
            rf"$\omega_{{\mathrm{{I}}}}={meta_reg1[3]:.2f}$"
            + "\n"
            + rf"$\omega_{{\mathrm{{III}}}}={meta_reg3[3]:.2f}$",
            fontsize=6.1,
            color=plotting.INK,
        )

        pdf_path.parent.mkdir(parents=True, exist_ok=True)
        plotting.savepdf(fig, pdf_path)
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Two-lead finite-bias Kondo & SC-Josephson transport benchmark (1802.03861 & 2501.05562)."
    )
    parser.add_argument("--L-lead", type=int, default=30, help="Sites per lead (24 smoke; 100 cluster).")
    parser.add_argument("--t-max", type=float, default=None, help="Steady-state sweep horizon (default 0.85*L_lead).")
    parser.add_argument("--t-front", type=float, default=None, help="Front/reflection horizon (default 1.55*L_lead).")
    parser.add_argument("--dt", type=float, default=0.08, help="RK4 time step.")
    parser.add_argument("--J", type=float, default=2.0, help="Kondo coupling J for singlet transport.")
    parser.add_argument("--U-sc", type=float, default=2.0, help="Attractive Hubbard U for SC leads.")
    parser.add_argument("--V-list", nargs="+", default=None, help="Bias voltages V (space- or comma-separated).")
    parser.add_argument("--workers", type=int, default=0, help="CPU worker threads (0=auto, 1 on GPU).")
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory.")
    parser.add_argument("--plot-only", action="store_true", help="Re-plot from saved CSV/NPZ without computing.")
    parser.add_argument(
        "--parts",
        type=str,
        default=None,
        help="Comma-separated subset of parts (fronts,normal_prepA,normal_prepB,sc_prepA,sc_prepB,josephson) for multi-GPU runs.",
    )
    parser.add_argument("--shard-tag", type=str, default=None, help="Save partial CSV/NPZ under shard_<tag>.* without plotting.")
    parser.add_argument("--merge-shards", action="store_true", help="Merge shard_*.csv and shard_*.npz in --outdir and plot.")
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    csv_path = outdir / "fig6_two_lead_transport.csv"
    npz_path = outdir / "fig6_two_lead_transport_data.npz"
    pdf_path = outdir / "fig6_two_lead_transport.pdf"

    if args.merge_shards:
        merged_npz: dict[str, np.ndarray] = {}
        merged_rows: list[dict[str, object]] = []
        for p in sorted(outdir.glob("shard_*.npz")):
            with np.load(p) as d:
                for k in d.files:
                    merged_npz[k] = d[k]
        for p in sorted(outdir.glob("shard_*.csv")):
            with p.open() as f:
                merged_rows.extend(list(csv.DictReader(f)))
        save_csv(merged_rows, csv_path)
        np.savez(npz_path, **merged_npz)
        plot_figure(merged_npz, pdf_path)
        print(f"Merged shards -> {csv_path}, {npz_path}, and {pdf_path}")
        return

    if args.plot_only:
        npz_data = dict(np.load(npz_path))
    else:
        # Enable x64 globally so ThreadPoolExecutor workers inherit float64/complex128!
        jax.config.update("jax_enable_x64", True)
        V_grid = _parse_float_list(args.V_list, DEFAULT_V_GRID)
        parts_set = None if not args.parts else {p.strip() for p in args.parts.split(",") if p.strip()}
        rows, npz_data = run_calculations(
            L_lead=args.L_lead,
            t_max=args.t_max,
            t_front=args.t_front,
            dt=args.dt,
            J=args.J,
            U_sc=args.U_sc,
            V_grid=V_grid,
            workers=args.workers,
            parts=parts_set,
        )
        if args.shard_tag:
            s_csv = outdir / f"shard_{args.shard_tag}.csv"
            s_npz = outdir / f"shard_{args.shard_tag}.npz"
            save_csv(rows, s_csv)
            np.savez(s_npz, **npz_data)
            print(f"Saved shard {s_csv} and {s_npz}")
            return
        save_csv(rows, csv_path)
        np.savez(npz_path, **npz_data)

    plot_figure(npz_data, pdf_path)
    print(f"Saved {csv_path}, {npz_path}, and {pdf_path}")


if __name__ == "__main__":
    main()
