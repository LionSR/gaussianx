"""Reproducible Bosonic Multi-Gaussian AD-TDVP benchmark using `vargaussx.experiment`.

Sweeps branch count M across:
  1. Kerr oscillator cat-state collapse & full revival (`Bourassa 2103.05530`, `Tosca-Ciuti 2507.14076`)
     against exact 1-mode Fock ED (`n_max = 30`).
  2. Bose-Hubbard dimer double-well tunneling (`Tosca-Ciuti 2507.14076`)
     against exact 2-mode Fock ED (`n_max = 12` per site), comparing coherent and squeezed branches.

Uses `vargaussx.experiment` (`Config`, `Choice`, `Resources`, `Run`, `cache_or_run`,
`records`, `run_cli`) for content-addressed hash caching and typed CLI dispatch
with zero `argparse`.

Usage
-----
    .venv/bin/python benchmarks/lcgs_boson/run_boson_tdvp.py
    .venv/bin/python benchmarks/lcgs_boson/run_boson_tdvp.py --force
    .venv/bin/python -m vargaussx.experiment table --root benchmarks/lcgs_boson/runs
"""

from __future__ import annotations

import csv
import math
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np

import vargaussx as ng
from vargaussx.experiment import (
    Choice,
    Config,
    Resources,
    Run,
    cache_or_run,
    records,
    run_cli,
)
from vargaussx.operator import BoseHubbard, boson_linear_word, boson_quadratic_word
from vargaussx.vqs import BosonGaussian, BosonKet, Coherent, GaussianSum

HERE = Path(__file__).resolve().parent


# ---------------------------------------------------------------------------
# Declarative experiment configurations (`vargaussx.experiment`)
# ---------------------------------------------------------------------------


class BenchmarkModel(Choice):
    """Tagged union base for bosonic multi-Gaussian TDVP benchmark models."""


class KerrRevival(BenchmarkModel):
    r"""Single-mode Kerr oscillator $H = \omega \hat{n} + \frac{K}{2} \hat{n}(\hat{n}-1)$."""

    omega: float = 1.0
    K: float = 0.5
    alpha0: float = 1.2
    t_final: float = 4.0 * math.pi
    n_max: int = 30
    ring_radius: float = 0.50


class BoseHubbardDimer(BenchmarkModel):
    r"""Two-mode Bose–Hubbard dimer $H = -J(b_0^\dagger b_1 + \mathrm{h.c.}) + \frac{U}{2}\sum_i \hat{n}_i(\hat{n}_i-1)$."""

    J: float = 1.0
    U: float = 0.8
    alpha0: float = 1.2
    t_final: float = 10.0
    n_max: int = 12
    r0: float = 0.42
    r1: float = 0.34
    phase_offset: float = 0.35


type AnyModel = KerrRevival | BoseHubbardDimer


class SingleRunConfig(Config):
    """Content-addressed specification for one bosonic multi-Gaussian AD-TDVP trajectory."""

    model: AnyModel
    n_branches: int
    squeezed: bool = False
    dt: float = 0.002
    stride: int = 25
    reg: float = 1.0e-6
    integrator: str = "gl4"
    resources: Resources = Resources()

    @property
    def slug(self) -> str:
        kind = "sq" if self.squeezed else "coh"
        return f"{type(self.model).__name__}-M{self.n_branches}-{kind}"


class SweepConfig(Config):
    """Top-level sweep configuration parsed via `vargaussx.experiment.run_cli`."""

    kerr_branches: tuple[int, ...] = (1, 4, 6, 8)
    bh_branches: tuple[int, ...] = (1, 4, 8)
    include_squeezed_bh: bool = True
    kerr_dt: float = 0.0008
    bh_dt: float = 0.005
    reg: float = 1.0e-6
    integrator: str = "gl4"
    force: bool = False
    plot: bool = True
    runs_dir: str = str(HERE / "runs")
    resources: Resources = Resources()


# ---------------------------------------------------------------------------
# Pure-NumPy exact Fock ED references & state conversion
# ---------------------------------------------------------------------------


def _coherent_fock_1mode(alpha: complex, n_max: int) -> np.ndarray:
    n = np.arange(n_max, dtype=np.float64)
    lsf = 0.5 * np.array([math.lgamma(k + 1.0) for k in range(n_max)])
    return np.exp(-0.5 * abs(alpha) ** 2 - lsf) * (alpha**n)


def _coherent_fock_2mode(alpha: np.ndarray, n_max: int) -> np.ndarray:
    return np.kron(_coherent_fock_1mode(alpha[0], n_max), _coherent_fock_1mode(alpha[1], n_max))


def _gsum_coherent_to_fock_1mode(state: GaussianSum, n_max: int) -> np.ndarray:
    st = state.branches.state if isinstance(state.branches, BosonKet) else state.branches
    coeffs = np.asarray(state.coeffs, dtype=np.complex128)
    dR = np.asarray(st.Delta_R, dtype=np.float64)
    psi = np.zeros(n_max, dtype=np.complex128)
    for a in range(state.n_branches):
        al = 0.5 * (dR[a, 0] + 1j * dR[a, 1])
        psi = psi + coeffs[a] * _coherent_fock_1mode(al, n_max)
    return psi / np.linalg.norm(psi)


def _gsum_coherent_to_fock_2mode(state: GaussianSum, n_max: int) -> np.ndarray:
    st = state.branches.state if isinstance(state.branches, BosonKet) else state.branches
    coeffs = np.asarray(state.coeffs, dtype=np.complex128)
    dR = np.asarray(st.Delta_R, dtype=np.float64)
    psi = np.zeros(n_max * n_max, dtype=np.complex128)
    for a in range(state.n_branches):
        al = 0.5 * (dR[a, :2] + 1j * dR[a, 2:])
        psi = psi + coeffs[a] * _coherent_fock_2mode(al, n_max)
    return psi / np.linalg.norm(psi)


def _boson_squeezed_fock_2mode(
    Delta_R: np.ndarray, Gamma_b: np.ndarray, n_max: int
) -> np.ndarray:
    q, p = np.split(np.asarray(Delta_R, dtype=np.float64), 2)
    X = 0.5 * (Gamma_b[:2, :2] + Gamma_b[:2, :2].T)
    Y = Gamma_b[:2, 2:]
    X_inv = np.linalg.inv(X)
    K = 0.5 * (X_inv @ Y + (X_inv @ Y).T)
    width = X_inv - 1j * K

    y, w = np.polynomial.hermite.hermgauss(64)
    x = np.sqrt(2.0) * y
    phi = np.zeros((n_max, len(y)), dtype=np.float64)
    phi[0] = (2.0 * np.pi) ** (-0.25) * np.exp(-0.5 * y**2)
    if n_max > 1:
        phi[1] = x * phi[0]
    for n in range(1, n_max - 1):
        phi[n + 1] = (x * phi[n] - np.sqrt(n) * phi[n - 1]) / np.sqrt(n + 1)

    grid = np.stack(np.meshgrid(x, x, indexing="ij"), axis=-1)
    z = grid - q
    exponent = -0.25 * np.einsum("abi,ij,abj->ab", z, width, z) + 0.5j * np.einsum(
        "abi,i->ab", grid - 0.5 * q, p
    )
    psi_x = np.linalg.det(2.0 * np.pi * X) ** (-0.25) * np.exp(exponent)
    w_x = np.sqrt(2.0) * w * np.exp(y**2)
    phi_w = phi * w_x[None, :]
    return (phi_w @ psi_x @ phi_w.T).reshape(-1)


def _gsum_squeezed_to_fock_2mode(state: GaussianSum, n_max: int) -> np.ndarray:
    st = state.branches.state if isinstance(state.branches, BosonKet) else state.branches
    coeffs = np.asarray(state.coeffs, dtype=np.complex128)
    dR = np.asarray(st.Delta_R, dtype=np.float64)
    Gb = np.asarray(st.Gamma_b, dtype=np.float64)
    psi = np.zeros(n_max * n_max, dtype=np.complex128)
    for a in range(state.n_branches):
        psi = psi + coeffs[a] * _boson_squeezed_fock_2mode(dR[a], Gb[a], n_max)
    return psi / np.linalg.norm(psi)


def _kerr_ed(model: KerrRevival, times: np.ndarray):
    n = np.arange(model.n_max, dtype=np.float64)
    E_n = model.omega * n + 0.5 * model.K * n * (n - 1.0)
    psi0 = _coherent_fock_1mode(complex(model.alpha0), model.n_max)
    psi_t = psi0[None, :] * np.exp(-1j * times[:, None] * E_n[None, :])
    b = np.diag(np.sqrt(np.arange(1, model.n_max, dtype=np.float64)), 1).astype(np.complex128)
    x_op = b + b.conj().T
    n_op = np.diag(n).astype(np.complex128)
    x_t = np.real(np.einsum("ti,ij,tj->t", psi_t.conj(), x_op, psi_t))
    n_t = np.real(np.einsum("ti,ij,tj->t", psi_t.conj(), n_op, psi_t))
    return psi_t, x_t, n_t


def _bh_dimer_ed(model: BoseHubbardDimer, times: np.ndarray):
    n_max = model.n_max
    b1 = np.diag(np.sqrt(np.arange(1, n_max, dtype=np.float64)), 1).astype(np.complex128)
    bd1 = b1.conj().T
    I1 = np.eye(n_max, dtype=np.complex128)
    b0, b1_op = np.kron(b1, I1), np.kron(I1, b1)
    bd0, bd1_op = np.kron(bd1, I1), np.kron(I1, bd1)
    n0_ed, n1_ed = bd0 @ b0, bd1_op @ b1_op
    H_ed = -model.J * (bd0 @ b1_op + bd1_op @ b0) + 0.5 * model.U * (
        bd0 @ bd0 @ b0 @ b0 + bd1_op @ bd1_op @ b1_op @ b1_op
    )
    evals, evecs = np.linalg.eigh(H_ed)
    psi0 = _coherent_fock_2mode(np.array([complex(model.alpha0), 0.0j]), n_max)
    c0 = evecs.conj().T @ psi0
    psi_t = (evecs @ (c0[:, None] * np.exp(-1j * evals[:, None] * times[None, :]))).T
    z_t = np.real(np.einsum("ti,ij,tj->t", psi_t.conj(), n0_ed - n1_ed, psi_t))
    ntot_t = np.real(np.einsum("ti,ij,tj->t", psi_t.conj(), n0_ed + n1_ed, psi_t))
    return psi_t, z_t, ntot_t


# ---------------------------------------------------------------------------
# Initial multi-Gaussian state builders
# ---------------------------------------------------------------------------


def _seed_kerr(model: KerrRevival, M: int) -> GaussianSum:
    alpha0 = complex(model.alpha0)
    if M == 1:
        alphas = np.array([alpha0], dtype=np.complex128)
        coeffs = np.array([1.0 + 0.0j], dtype=np.complex128)
    else:
        angles = np.linspace(0.0, 2.0 * np.pi, M, endpoint=False)
        da = model.ring_radius * np.exp(1j * angles)
        alphas = alpha0 + da
        coeffs = np.exp(-1j * np.imag(np.conj(alpha0) * da)) / M
    dR = jnp.asarray(np.stack((2.0 * alphas.real, 2.0 * alphas.imag), axis=-1))
    return GaussianSum(jnp.asarray(coeffs, dtype=jnp.complex128), Coherent(dR)).normalize()


def _seed_bh_dimer(model: BoseHubbardDimer, M: int, *, squeezed: bool) -> GaussianSum:
    al0 = np.array([complex(model.alpha0), 0.0j], dtype=np.complex128)
    if M == 1:
        alphas = al0[None, :]
        coeffs = np.array([1.0 + 0.0j], dtype=np.complex128)
    else:
        angles = np.linspace(0.0, 2.0 * np.pi, M, endpoint=False)
        da0 = model.r0 * np.exp(1j * angles)
        da1 = model.r1 * np.exp(1j * (2.0 * angles + model.phase_offset))
        alphas = np.stack((al0[0] + da0, al0[1] + da1), axis=-1)
        dR_tmp = np.concatenate((2.0 * alphas.real, 2.0 * alphas.imag), axis=-1)
        tmp = GaussianSum(jnp.ones((M,), dtype=jnp.complex128), Coherent(jnp.asarray(dR_tmp)))
        S = np.asarray(tmp.gram_matrix())
        target = Coherent(jnp.array([2.0 * al0[0].real, 0.0, 0.0, 0.0]))
        b = np.asarray(tmp.row_overlap(target))
        coeffs = np.linalg.solve(S + 1.0e-10 * np.eye(M), b)
    dR = jnp.asarray(np.concatenate((2.0 * alphas.real, 2.0 * alphas.imag), axis=-1))
    if squeezed:
        G0 = jnp.broadcast_to(jnp.eye(4, dtype=dR.dtype), (M, 4, 4))
        return GaussianSum(jnp.asarray(coeffs, dtype=jnp.complex128), BosonGaussian(dR, G0)).normalize()
    return GaussianSum(jnp.asarray(coeffs, dtype=jnp.complex128), Coherent(dR)).normalize()


# ---------------------------------------------------------------------------
# Single-run cached computation
# ---------------------------------------------------------------------------


def _run_single(cfg: SingleRunConfig, run_dir: Run):
    with jax.enable_x64():
        model = cfg.model
        n_intervals = int(round(model.t_final / (cfg.dt * cfg.stride)))
        n_steps = n_intervals * cfg.stride
        times = np.arange(n_intervals + 1, dtype=np.float64) * (cfg.dt * cfg.stride)

        if isinstance(model, KerrRevival):
            H = BoseHubbard(jnp.array([[model.omega]]), jnp.array([model.K]))
            X_op = boson_linear_word(jnp.array([1.0, 0.0]), kind="boson_quadrature_linear")
            N_op = boson_quadratic_word(jnp.array([[1.0]]), kind="boson_hopping")
            init = _seed_kerr(model, cfg.n_branches)

            def obs(s, H_arg, _):
                return (s.expect(H_arg), s.expect(X_op), s.expect(N_op), s.norm_squared(), s)

            t0 = time.perf_counter()
            final_state, (Es, obs_tdvp, n_tdvp, n2s, states) = ng.driver.RealTime(
                H, init, dt=cfg.dt, integrator=cfg.integrator
            ).trajectory(n_steps, obs, stride=cfg.stride)
            Es.block_until_ready()
            wall = time.perf_counter() - t0

            psi_ed, obs_ed, n_ed = _kerr_ed(model, times)
            fids = np.array(
                [
                    abs(
                        np.vdot(
                            psi_ed[i],
                            _gsum_coherent_to_fock_1mode(
                                jax.tree.map(lambda a, k=i: a[k], states), model.n_max
                            ),
                        )
                    )
                    ** 2
                    for i in range(len(times))
                ],
                dtype=np.float64,
            )
            pur_arr = np.zeros_like(times)
        else:
            t_mat = jnp.array([[0.0, -model.J], [-model.J, 0.0]])
            H = BoseHubbard(t_mat, jnp.array([model.U, model.U]))
            N0_op = boson_quadratic_word(jnp.array([[1.0, 0.0], [0.0, 0.0]]), kind="boson_hopping")
            N1_op = boson_quadratic_word(jnp.array([[0.0, 0.0], [0.0, 1.0]]), kind="boson_hopping")
            init = _seed_bh_dimer(model, cfg.n_branches, squeezed=cfg.squeezed)

            def obs(s, H_arg, _):
                pur = (
                    jnp.max(ng.bosons.purity_defect(s.branches.Gamma_b))
                    if cfg.squeezed
                    else jnp.asarray(0.0, dtype=jnp.float64)
                )
                return (
                    s.expect(H_arg),
                    s.expect(N0_op) - s.expect(N1_op),
                    s.expect(N0_op) + s.expect(N1_op),
                    s.norm_squared(),
                    pur,
                    s,
                )

            t0 = time.perf_counter()
            final_state, (Es, obs_tdvp, n_tdvp, n2s, purs, states) = ng.driver.RealTime(
                H, init, dt=cfg.dt, integrator=cfg.integrator
            ).trajectory(n_steps, obs, stride=cfg.stride)
            Es.block_until_ready()
            wall = time.perf_counter() - t0

            psi_ed, obs_ed, n_ed = _bh_dimer_ed(model, times)
            to_fock = _gsum_squeezed_to_fock_2mode if cfg.squeezed else _gsum_coherent_to_fock_2mode
            fids = np.array(
                [
                    abs(
                        np.vdot(
                            psi_ed[i],
                            to_fock(jax.tree.map(lambda a, k=i: a[k], states), model.n_max),
                        )
                    )
                    ** 2
                    for i in range(len(times))
                ],
                dtype=np.float64,
            )
            pur_arr = np.asarray(purs, dtype=np.float64)

        Es_np = np.asarray(Es, dtype=np.float64)
        obs_np = np.asarray(obs_tdvp, dtype=np.float64)
        n_np = np.asarray(n_tdvp, dtype=np.float64)
        n2_np = np.asarray(n2s, dtype=np.float64)
        e_err = np.abs(Es_np - Es_np[0])
        n2_err = np.abs(n2_np - 1.0)

        metrics = {
            "model_name": type(model).__name__,
            "ansatz": "squeezed" if cfg.squeezed else "coherent",
            "energy_0": float(Es_np[0]),
            "energy_drift": float(np.max(e_err)),
            "norm_drift": float(np.max(n2_err)),
            "max_purity_defect": float(np.max(pur_arr)),
            "max_obs_error": float(np.max(np.abs(obs_np - obs_ed))),
            "max_n_error": float(np.max(np.abs(n_np - n_ed))),
            "init_fidelity": float(fids[0]),
            "min_fidelity": float(np.min(fids)),
            "mean_fidelity": float(np.mean(fids)),
            "final_fidelity": float(fids[-1]),
            "n_steps": int(n_steps),
            "wall_seconds": float(wall),
        }
        arrays = {
            "times": times,
            "obs_tdvp": obs_np,
            "obs_ed": obs_ed,
            "n_tdvp": n_np,
            "n_ed": n_ed,
            "fidelity": fids,
            "energy_err": e_err,
            "norm_err": n2_err,
            "purity_defect": pur_arr,
        }
        return metrics, arrays, final_state


# ---------------------------------------------------------------------------
# CSV export & publication figure
# ---------------------------------------------------------------------------


def _export_csvs(kerr_runs: list[tuple[SingleRunConfig, Run]], bh_runs: list[tuple[SingleRunConfig, Run]]):
    all_runs = [r for _, r in kerr_runs] + [r for _, r in bh_runs]
    rows = records(all_runs)
    summary_cols = [
        "run",
        "model_name",
        "n_branches",
        "ansatz",
        "integrator",
        "dt",
        "reg",
        "energy_0",
        "energy_drift",
        "norm_drift",
        "max_purity_defect",
        "max_obs_error",
        "max_n_error",
        "init_fidelity",
        "min_fidelity",
        "final_fidelity",
        "wall_seconds",
    ]
    with (HERE / "summary.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=summary_cols)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in summary_cols})

    def _write_traj(path: Path, run_list: list[tuple[SingleRunConfig, Run]], obs_label: str):
        first_arr = run_list[0][1].load_arrays()
        times = first_arr["times"]
        cols = ["t", f"{obs_label}_ed"]
        data: dict[str, np.ndarray] = {"t": times, f"{obs_label}_ed": first_arr["obs_ed"]}
        for cfg_i, r_i in run_list:
            arr = r_i.load_arrays()
            tag = f"M{cfg_i.n_branches}_{'sq' if cfg_i.squeezed else 'coh'}"
            cols.extend([f"{obs_label}_{tag}", f"fid_{tag}", f"dE_{tag}"])
            data[f"{obs_label}_{tag}"] = arr["obs_tdvp"]
            data[f"fid_{tag}"] = arr["fidelity"]
            data[f"dE_{tag}"] = arr["energy_err"]
        with path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(cols)
            for i in range(len(times)):
                writer.writerow([f"{float(data[c][i]):.10g}" for c in cols])

    _write_traj(HERE / "kerr_trajectories.csv", kerr_runs, "x")
    _write_traj(HERE / "bose_hubbard_trajectories.csv", bh_runs, "imbalance")


def _plot_figure(
    kerr_runs: list[tuple[SingleRunConfig, Run]],
    bh_runs: list[tuple[SingleRunConfig, Run]],
    out_pdf: Path,
):
    import matplotlib.pyplot as plt
    from vargaussx import plotting

    color_map = {
        (1, False): plotting.GRAY,
        (4, False): plotting.GOLD,
        (6, False): plotting.RUST,
        (8, False): plotting.BLUE,
        (4, True): plotting.TEAL,
    }
    ls_map = {
        (1, False): "--",
        (4, False): "-",
        (6, False): "-",
        (8, False): "-",
        (4, True): "-.",
    }

    with plotting.style():
        fig, axes = plt.subplots(2, 2, figsize=(8.4, 5.5))
        fig.get_layout_engine().set(w_pad=0.12, h_pad=0.10, wspace=0.06, hspace=0.08)
        ax_kx, ax_kf, ax_bz, ax_bf = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

        # --- Panel (a): Kerr <x(t)> collapse & revival ---
        k0 = kerr_runs[0][1].load_arrays()
        t_k = k0["times"]
        T_rev = 4.0 * math.pi
        tau_k = t_k / T_rev
        ax_kx.axvline(0.5, color=plotting.GRAY, ls=":", lw=0.7, alpha=0.65)
        ax_kx.axvline(1.0, color=plotting.GRAY, ls=":", lw=0.7, alpha=0.65)
        ax_kx.plot(tau_k, k0["obs_ed"], color=plotting.INK, lw=1.65, label="Fock ED", zorder=5)
        for cfg_i, r_i in kerr_runs:
            arr = r_i.load_arrays()
            key = (cfg_i.n_branches, cfg_i.squeezed)
            ax_kx.plot(
                tau_k,
                arr["obs_tdvp"],
                color=color_map.get(key, plotting.PLUM),
                ls=ls_map.get(key, "-"),
                lw=1.0 if cfg_i.n_branches == 1 else 1.25,
                alpha=0.80 if cfg_i.n_branches == 1 else 0.95,
                label=f"$M={cfg_i.n_branches}$",
                zorder=4 if cfg_i.n_branches >= 6 else 3,
            )
        ax_kx.text(0.515, 2.74, "2-cat", fontsize=7.5, color=plotting.GRAY, va="center")
        ax_kx.text(0.985, 2.74, "revival", fontsize=7.5, color=plotting.GRAY, ha="right", va="center")
        ax_kx.set_xlim(0.0, 1.03)
        ax_kx.set_ylim(-3.25, 3.05)
        ax_kx.set_xlabel(r"$t / T_{\mathrm{rev}}$  ($T_{\mathrm{rev}} = 2\pi / K$)")
        ax_kx.set_ylabel(r"$\langle \hat{x}(t) \rangle$")
        ax_kx.set_title(r"(a) Kerr collapse & revival ($\alpha_0=1.2,\,K=0.5$)")
        ax_kx.legend(
            loc="lower center",
            ncol=5,
            fontsize=7.3,
            columnspacing=0.75,
            handlelength=1.25,
            handletextpad=0.35,
        )

        # --- Panel (b): Kerr infidelity 1 - F(t) & GL4 energy drift ---
        for cfg_i, r_i in kerr_runs:
            arr = r_i.load_arrays()
            m = r_i.metrics
            key = (cfg_i.n_branches, cfg_i.squeezed)
            infid = np.maximum(1.0 - arr["fidelity"], 1.0e-15)
            dE_max = m["energy_drift"]
            exp_e = int(math.floor(math.log10(max(dE_max, 1e-16))))
            mant_e = dE_max / (10.0**exp_e)
            lbl = rf"$M={cfg_i.n_branches}$ ($|\Delta E|\!\leq\!{mant_e:.1f}\!\times\!10^{{{exp_e}}}$)"
            ax_kf.semilogy(
                tau_k,
                infid,
                color=color_map.get(key, plotting.PLUM),
                ls=ls_map.get(key, "-"),
                lw=1.25,
                label=lbl,
            )
        ax_kf.axvline(0.5, color=plotting.GRAY, ls=":", lw=0.7, alpha=0.65)
        ax_kf.set_xlim(0.0, 1.03)
        ax_kf.set_ylim(2.0e-7, 3.0)
        ax_kf.set_xlabel(r"$t / T_{\mathrm{rev}}$")
        ax_kf.set_ylabel(r"Infidelity  $1 - |\langle \Psi_{\mathrm{ED}} | \Psi \rangle|^2$")
        ax_kf.set_title(r"(b) Kerr state infidelity & GL4 energy bound")
        ax_kf.legend(loc="lower right", fontsize=7.3, handlelength=1.45)

        # --- Panel (c): Bose-Hubbard dimer imbalance <n0 - n1> ---
        b0 = bh_runs[0][1].load_arrays()
        t_b = b0["times"]
        ax_bz.axhline(0.0, color=plotting.GRAY, ls=":", lw=0.6, alpha=0.6)
        ax_bz.plot(t_b, b0["obs_ed"], color=plotting.INK, lw=1.65, label="Fock ED", zorder=5)
        for cfg_i, r_i in bh_runs:
            arr = r_i.load_arrays()
            key = (cfg_i.n_branches, cfg_i.squeezed)
            tag = f"$M={cfg_i.n_branches}$ sq." if cfg_i.squeezed else f"$M={cfg_i.n_branches}$"
            ax_bz.plot(
                t_b,
                arr["obs_tdvp"],
                color=color_map.get(key, plotting.PLUM),
                ls=ls_map.get(key, "-"),
                lw=1.0 if cfg_i.n_branches == 1 else 1.25,
                alpha=0.80 if cfg_i.n_branches == 1 else 0.95,
                label=tag,
                zorder=4 if (cfg_i.n_branches >= 8 or cfg_i.squeezed) else 3,
            )
        ax_bz.set_xlim(0.0, float(t_b[-1]))
        ax_bz.set_ylim(-2.10, 1.72)
        ax_bz.set_xlabel(r"Time $J t$")
        ax_bz.set_ylabel(r"Imbalance $\langle \hat{n}_0 - \hat{n}_1 \rangle$")
        ax_bz.set_title(r"(c) Bose–Hubbard dimer ($J=1,\,U=0.8$)")
        ax_bz.legend(
            loc="lower center",
            ncol=5,
            fontsize=7.2,
            columnspacing=0.65,
            handlelength=1.25,
            handletextpad=0.32,
        )

        # --- Panel (d): Bose-Hubbard dimer fidelity F(t) ---
        for cfg_i, r_i in bh_runs:
            arr = r_i.load_arrays()
            m = r_i.metrics
            key = (cfg_i.n_branches, cfg_i.squeezed)
            tag = f"$M={cfg_i.n_branches}$ sq." if cfg_i.squeezed else f"$M={cfg_i.n_branches}$"
            dE_max = m["energy_drift"]
            exp_e = int(math.floor(math.log10(max(dE_max, 1e-16))))
            mant_e = dE_max / (10.0**exp_e)
            lbl = rf"{tag} ($|\Delta E|\!\leq\!{mant_e:.1f}\!\times\!10^{{{exp_e}}}$)"
            ax_bf.plot(
                t_b,
                arr["fidelity"],
                color=color_map.get(key, plotting.PLUM),
                ls=ls_map.get(key, "-"),
                lw=1.25,
                label=lbl,
            )
        ax_bf.set_xlim(0.0, float(t_b[-1]))
        ax_bf.set_ylim(0.0, 1.06)
        ax_bf.set_xlabel(r"Time $J t$")
        ax_bf.set_ylabel(r"Fidelity $|\langle \Psi_{\mathrm{ED}}(t) | \Psi(t) \rangle|^2$")
        ax_bf.set_title(r"(d) Bose–Hubbard fidelity vs Fock ED ($n_{\max}=12$)")
        ax_bf.legend(
            loc="center right",
            bbox_to_anchor=(0.92, 0.42),
            fontsize=7.2,
            handlelength=1.45,
        )

        plotting.savepdf(fig, out_pdf)
        plt.close(fig)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main(cfg: SweepConfig) -> None:
    runs_root = Path(cfg.runs_dir)
    bh_model = BoseHubbardDimer()

    kerr_stride = max(1, int(round(0.05 / cfg.kerr_dt)))
    bh_stride = max(1, int(round(0.05 / cfg.bh_dt)))

    kerr_runs: list[tuple[SingleRunConfig, Run]] = []
    for M in cfg.kerr_branches:
        k_model = KerrRevival(ring_radius=0.72 if M >= 8 else 0.50)
        rcfg = SingleRunConfig(
            model=k_model,
            n_branches=M,
            squeezed=False,
            dt=cfg.kerr_dt,
            stride=kerr_stride,
            reg=cfg.reg,
            integrator=cfg.integrator,
            resources=cfg.resources,
        )
        r = cache_or_run(
            rcfg,
            lambda run_h, c=rcfg: _run_single(c, run_h),
            root=runs_root,
            force=cfg.force,
        )
        m = r.metrics
        print(
            f"[Kerr M={M:2d} coh | {r.id}] "
            f"dE={m['energy_drift']:.2e}  dn2={m['norm_drift']:.2e}  "
            f"max|dx|={m['max_obs_error']:.3e}  minF={m['min_fidelity']:.6f}  "
            f"finF={m['final_fidelity']:.6f}  ({m['wall_seconds']:.1f}s)"
        )
        kerr_runs.append((rcfg, r))

    bh_specs = [(M, False) for M in cfg.bh_branches]
    if cfg.include_squeezed_bh:
        bh_specs.append((4, True))

    bh_runs: list[tuple[SingleRunConfig, Run]] = []
    for M, sq in bh_specs:
        b_model = (
            BoseHubbardDimer(r0=0.50, r1=0.45, phase_offset=0.70)
            if (M >= 8 and not sq)
            else bh_model
        )
        rcfg = SingleRunConfig(
            model=b_model,
            n_branches=M,
            squeezed=sq,
            dt=cfg.bh_dt,
            stride=bh_stride,
            reg=cfg.reg,
            integrator=cfg.integrator,
            resources=cfg.resources,
        )
        r = cache_or_run(
            rcfg,
            lambda run_h, c=rcfg: _run_single(c, run_h),
            root=runs_root,
            force=cfg.force,
        )
        m = r.metrics
        tag = "sq " if sq else "coh"
        print(
            f"[BH   M={M:2d} {tag} | {r.id}] "
            f"dE={m['energy_drift']:.2e}  dn2={m['norm_drift']:.2e}  "
            f"pur={m['max_purity_defect']:.2e}  max|dz|={m['max_obs_error']:.3e}  "
            f"minF={m['min_fidelity']:.6f}  finF={m['final_fidelity']:.6f}  ({m['wall_seconds']:.1f}s)"
        )
        bh_runs.append((rcfg, r))

    _export_csvs(kerr_runs, bh_runs)
    if cfg.plot:
        out_pdf = HERE / "fig1_boson_multi_gaussian_tdvp.pdf"
        _plot_figure(kerr_runs, bh_runs, out_pdf)
        print(f"Saved figure -> {out_pdf}")


if __name__ == "__main__":
    run_cli(SweepConfig, main)
