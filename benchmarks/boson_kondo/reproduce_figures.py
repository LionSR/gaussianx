"""Strict 1-to-1 figure reproductions of arXiv:1905.08523 (Figs. 2-5) and
arXiv:1905.09615 (Figs. 1-5 & App. Fig. 1) using gaussianx.

Figs. 2, 3, 5(a) and 1905.09615 Fig. 2 and App. Fig. 1 read the `N_b = 80` CSV tables of
`reproduce_boson_kondo.py`. The remaining real-time trajectories run in three stages:

- `points`: integrate one shard of `trajectory_points()` for a basis (`--n-modes`, `--n-grid`)
  and time-step scale; each trajectory is saved under `--points-dir`.
- `merge`: write `boson_kondo_extra.nc` from the target basis (default `N_b = 160`, 4,800 grid points,
  the converged basis; the papers used `N_b = 80`), the
  static m -> inf Monte Carlo, `convergence.csv` across all complete bases and `metrics.json`.
- `plot`: render the 10 PDFs and WebPs from the saved files.
"""

import argparse
import copy
import json
import math
import re
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from gaussianx import plotting
from gaussianx.models import boson_kondo as bk
from gaussianx.experiment import read_arrays, read_rows, write_arrays, write_rows

OUT_DIR = Path(__file__).resolve().parent
REPO_ROOT = OUT_DIR.parents[1]
ASSET_DIR = REPO_ROOT / "docs/assets/benchmarks/ashida_2019_boson_kondo"
CACHE_PATH = OUT_DIR / "boson_kondo_extra.nc"

INK = plotting.INK
BLUE = plotting.BLUE
RUST = plotting.RUST
GRAY = plotting.GRAY
TEAL = "#1F8A70"
AMBER = "#C97A16"
GREEN = "#1B7837"
CYAN = "#00A6D6"
MAGENTA = "#C51B7D"


XXZ_RHOS = (6.0e11, 1.2e12, 3.0e12)
ISO_RHOS = (0.6e12, 1.2e12, 1.8e12, 3.0e12, 4.5e12, 6.0e12)
ISO_HZ = (-120.0, -90.0, -60.0, -30.0, 0.0, 30.0, 60.0, 90.0, 120.0)
XXZ_HZ = (-62.0, -41.0, -21.0, 0.0, 21.0, 41.0, 62.0)
CONVERGENCE_POINTS = ("xxz_6.0e+11", "xxz_1.2e+12", "iso_wf_2")  # trajectories kept for every basis


# The papers give no penalty strength. This schedule is our choice. It scales lambda with g_perp * sqrt(rho), the
# variable against which omega_mag is tested, and omega_mag grows with lambda, so the sqrt(rho) law and the
# XXZ/SU(2) ratio measured with it are not independent of the schedule (compare the `lam_fixed` runs).
def _penalty_schedule(rho_cm3: float, anisotropy: float, *, lam0: float = 400.0, rho0: float = 6.0e11) -> float:
    return float(lam0 * anisotropy * math.sqrt(rho_cm3 / rho0))


def _safe_dt(lam: float, *, cap: float) -> float:
    """RK4 step that keeps the App. C penalty stable (lam * dt <= 0.113)."""
    return float(min(cap, 0.113 / max(lam, 1e-6)))


# The precession peaks are read from the first ANALYSIS_T_MAX of m_z(t), before the m_z revivals split the
# line into a comb whose highest member switches from point to point; every drawn spectrum uses the same window.
ANALYSIS_T_MAX = 0.20  # ms


def _spectrum(t: np.ndarray, mz: np.ndarray, om: np.ndarray, *, subtract_mean: bool = True) -> np.ndarray:
    r"""Hann-windowed $\tilde m_z(\omega)$ of the first `ANALYSIS_T_MAX` of a trajectory."""
    m = t <= ANALYSIS_T_MAX + 1e-9
    return np.asarray(bk.magnetization_spectrum(jnp.asarray(t[m]), jnp.asarray(mz[m]), jnp.asarray(om), subtract_mean=subtract_mean, hann=True))


def _peak_freq(t: np.ndarray, mz: np.ndarray, f_lo: float, f_hi: float) -> float:
    r"""Position of the maximum of $\tilde m_z(\omega)$ in [`f_lo`, `f_hi`], refined by a parabola through it and its neighbours.

    NaN when the maximum sits on the window edge, i.e. there is no peak inside the window.
    """
    om = np.linspace(f_lo, f_hi, 1641)
    sp = _spectrum(t, mz, om)
    i = int(np.argmax(sp))
    if i in (0, len(om) - 1):
        return float("nan")
    a, b, c = sp[i - 1 : i + 2]
    return float(om[i] + 0.5 * (om[1] - om[0]) * (a - c) / (a - 2.0 * b + c))


def _revivals(t: np.ndarray, S: np.ndarray, t_min: float = 0.1, half_width: float = 0.06) -> tuple[np.ndarray, np.ndarray]:
    r"""Times and heights of the Ramsey revivals: maxima of $|S(t)|$ within $\pm$`half_width` ms, after `t_min`."""
    a = np.abs(S)
    w = int(round(half_width / (t[1] - t[0])))
    envelope = np.lib.stride_tricks.sliding_window_view(np.pad(a, w, constant_values=-1.0), 2 * w + 1).max(axis=1)
    i = np.flatnonzero((a == envelope) & (t > t_min) & (t < t[-1] - half_width))
    return t[i], a[i]


def trajectory_points(dt_scale: float = 1.0, lam_scale: float = 1.0, lam_fixed: float = 0.0) -> list[dict]:
    """All real-time trajectories of the gallery, in a fixed order (one Slurm array task each).

    `dt_scale` divides every step (time-step check); `lam_scale` multiplies the unreported App. C
    penalty strength (sensitivity check), with the step shortened to keep RK4 stable. A nonzero
    `lam_fixed` (kHz) replaces the density-dependent schedule by one penalty for every trajectory.
    """
    xxz = math.sqrt(2.0)

    def point(name, rho, aniso, hz, lam, cap, n_steps, stride, ket):
        dt0 = _safe_dt(lam, cap=cap)
        lam = (lam_fixed or lam) * lam_scale
        dt = _safe_dt(lam, cap=cap) / dt_scale
        if n_steps is None:  # integrate to T = 1.01 ms
            n_steps = int(math.ceil(1.01 / dt / stride)) * stride
        else:  # keep the time window of the unscaled run
            n_steps = int(round(n_steps * dt0 / dt / stride)) * stride
        return dict(name=name, rho=rho, anisotropy=aniso, hz=float(hz), lam=lam, dt=dt, n_steps=n_steps, stride=stride, ket=ket)

    pts = []
    # 1905.09615 Figs. 1 and 3: XXZ Ramsey S(t) and m_z(t) to T = 1.0 ms.
    for rho in XXZ_RHOS:
        pts.append(point(f"xxz_{rho:.1e}", rho, xxz, 0.0, _penalty_schedule(rho, xxz), 2.0e-4, None, 8, True))
    # 1905.08523 Fig. 4(a): isotropic density scan, h_z = 0.
    for i, rho in enumerate(ISO_RHOS):
        pts.append(point(f"iso_wf_{i}", rho, 1.0, 0.0, _penalty_schedule(rho, 1.0), 1.8e-4, 2800, 4, False))
    # 1905.08523 Fig. 4(b): isotropic Zeeman scan at rho = 1.8e12.
    lam = _penalty_schedule(1.8e12, 1.0)
    for i, hz in enumerate(ISO_HZ):
        pts.append(point(f"iso_hz_{i}", 1.8e12, 1.0, hz, lam, 1.6e-4, 2800, 4, False))
    # 1905.09615 Fig. 4 and 1905.08523 Fig. 5(b): XXZ Zeeman scan at rho = 6e11, scheduled and low penalty.
    lam = _penalty_schedule(6.0e11, xxz)
    for i, hz in enumerate(XXZ_HZ):
        pts.append(point(f"xxz_hz_{i}", 6.0e11, xxz, hz, lam, 1.9e-4, 2800, 4, False))
        pts.append(point(f"xxz_hz_lo_{i}", 6.0e11, xxz, hz, 120.0, 1.9e-4, 2800, 4, False))
    return pts


CONFIG_RE = re.compile(r"nb(\d+)_grid(\d+)_dt([\d.]+)_lam([\d.]+)(?:_lamfixed([\d.]+))?(?:_pert([\de.+-]+))?")


def _config_dir(points_dir: Path, n_modes: int, n_grid: int, dt_scale: float, lam_scale: float, lam_fixed: float, perturb: float) -> Path:
    name = f"nb{n_modes}_grid{n_grid}_dt{dt_scale:g}_lam{lam_scale:g}"
    name += f"_lamfixed{lam_fixed:g}" if lam_fixed else ""
    return points_dir / (f"{name}_pert{perturb:g}" if perturb else name)


def run_points(
    points_dir: Path, *, n_modes: int, n_grid: int, dt_scale: float, lam_scale: float, lam_fixed: float, perturb: float, shard: int, shards: int
) -> None:
    """Integrate this shard's trajectories and save each one.

    `perturb` adds a fixed random displacement of that relative size to the initial state (sensitivity check).
    """
    out = _config_dir(points_dir, n_modes, n_grid, dt_scale, lam_scale, lam_fixed, perturb)
    out.mkdir(parents=True, exist_ok=True)
    todo = [p for i, p in enumerate(trajectory_points(dt_scale, lam_scale, lam_fixed)) if i % shards == shard]
    with jax.enable_x64():
        bath = bk.build_rydberg_bath(n_modes=n_modes, n_grid=n_grid)
        for p in todo:
            t0 = time.perf_counter()
            H = bk.BosonicKondoHamiltonian.from_bath(bath, anisotropy=p["anisotropy"], hz=p["hz"], lam=p["lam"])
            st0 = bk.initial_state(bath, p["rho"], ket=p["ket"])
            if perturb:
                g = st0.state if p["ket"] else st0
                noise = np.random.default_rng(0).standard_normal(g.Delta_R.shape)
                g = copy.replace(g, Delta_R=g.Delta_R + perturb * float(jnp.max(jnp.abs(g.Delta_R))) * noise)
                st0 = copy.replace(st0, state=g) if p["ket"] else g
            tr = bk.evolve_bosonic_kondo(H, st0, dt=p["dt"], n_steps=p["n_steps"], stride=p["stride"], track_overlap=p["ket"])
            data = dict(t=np.asarray(tr.t), mz=np.asarray(tr.mz), drift=np.max(np.abs(np.asarray(tr.S_tot_z) - 1.0)))
            if p["ket"]:
                data.update(S=np.asarray(tr.S), dmf=np.asarray(float(bk.mean_field_ramsey(bath, p["rho"], tr.t[:2])[1])))
            write_arrays(path := out / f"{p['name']}.nc", data, {"t": ("t",), "mz": ("t",), "S": ("t",)})
            print(f"{path}: T={data['t'][-1]:.3f} ms, drift={float(data['drift']):.3g}, {time.perf_counter() - t0:.1f}s", flush=True)


def _trajectory_dims(data: dict) -> dict[str, tuple[str, ...]]:
    """Each trajectory `<name>_mz`, `<name>_S` lies along its own times `<name>_t`; other arrays are scalars."""
    return {name: (re.sub(r"_(mz|S)$", "_t", name),) for name in data if name.endswith(("_t", "_mz", "_S"))}


def _static_mc() -> dict:
    """Exact m -> inf central-spin MC for 1905.09615 Fig. 5 (XXZ, rho = 6e12, 10^4 samples)."""
    with jax.enable_x64():
        bath = bk.build_rydberg_bath(n_modes=32, n_grid=1600)  # MC uses only the radial potentials
        mc = bk.static_central_spin_mc(
            jax.random.PRNGKey(9615), bath.r_grid, bath.V_0, bath.g_r, math.sqrt(2.0) * bath.g_r,
            rho_cm3=6.0e12, r_min=2200.0, r_max=18000.0, n_samples=10000,
            t_grid=jnp.linspace(0.0, 0.50, 501), omega_grid=jnp.linspace(-800.0, 10.0, 811), gamma=8.0, n_traces=6,
        )
        return dict(
            mc_xxz6_om=np.asarray(mc.omega), mc_xxz6_A=np.asarray(mc.A_omega), mc_xxz6_t=np.asarray(mc.t),
            mc_xxz6_mz=np.asarray(mc.mz_mean), mc_xxz6_traces=np.asarray(mc.mz_samples),
            mc_xxz6_mean_om=np.asarray(float(mc.mean_omega)),
        )


# Frequency window (kHz) of the precession peak for each scan
PEAK_WINDOWS = {"xxz": (150.0, 850.0), "iso_wf": (100.0, 900.0), "iso_hz": (100.0, 900.0), "xxz_hz": (150.0, 850.0), "xxz_hz_lo": (80.0, 420.0)}


def _summary(pts: dict[str, dict]) -> dict:
    """Peak frequency, minimum of m_z and spin drift of each trajectory, and the Ramsey revivals."""
    s = {}
    for name, p in pts.items():
        s[name] = dict(om=_peak_freq(p["t"], p["mz"], *PEAK_WINDOWS[name.rsplit("_", 1)[0]]),
                       mz_min=float(p["mz"][p["t"] <= 0.505].min()), drift=float(p["drift"]))
        if "S" in p:
            tr, hr = _revivals(p["t"], p["S"])
            s[name] |= dict(revival_t=[round(float(x), 4) for x in tr[:4]], revival_abs=[float(x) for x in hr[:4]],
                            first_moment=float(-np.angle(p["S"][1]) / p["t"][1]))
    return s


def _slopes(summary: dict) -> dict:
    """Least-squares sqrt(rho) prefactors, power-law exponents of omega(rho) and field slopes d(omega)/d(h_z) of the complete scans."""
    def om(names):
        w = np.array([summary[n]["om"] for n in names]) if all(n in summary for n in names) else None
        return w if w is not None and np.all(np.isfinite(w)) else None

    out = {}
    for key, rhos, names in [("a_iso", ISO_RHOS, [f"iso_wf_{i}" for i in range(len(ISO_RHOS))]),
                             ("a_xxz", XXZ_RHOS, [f"xxz_{r:.1e}" for r in XXZ_RHOS])]:
        if (w := om(names)) is not None:
            rho = np.asarray(rhos) / 1e12
            out[key] = float(np.sum(np.sqrt(rho) * w) / np.sum(rho))
            out[f"exponent_{key[2:]}"] = float(np.polyfit(np.log(rho), np.log(w), 1)[0])
    for key, family, hz in [("slope_iso", "iso_hz", ISO_HZ), ("slope_xxz", "xxz_hz", XXZ_HZ), ("slope_xxz_lo", "xxz_hz_lo", XXZ_HZ)]:
        if (w := om([f"{family}_{i}" for i in range(len(hz))])) is not None:
            out[key] = float(np.polyfit(hz, w, 1)[0])
    return out


def _bath_summary(n_modes: int, n_grid: int) -> dict:
    """Highest bath mode, bound states of V_mean and exact mean-field (quadratic) Ramsey overlap of one radial basis.

    Eq. (55) of 1905.09615 is the expectation in the full initial wavefunction: keep the two inner states dropped
    from the dynamics basis (App. B, `drop_inner = 2`), otherwise the shift is 25% too small. The mean-field
    overlap has no penalty and no flip-flop term, so its revivals isolate the bath input.
    """
    t_mf = np.linspace(0.0, 1.0, 2001)
    out = dict(mean_field={})
    with jax.enable_x64():
        for drop in (2, 0):
            bath = bk.build_rydberg_bath(n_modes=n_modes, n_grid=n_grid, drop_inner=drop)
            for rho in XXZ_RHOS:
                S_mf, dmf = bk.mean_field_ramsey(bath, rho, jnp.asarray(t_mf))
                tr, hr = _revivals(t_mf, np.asarray(S_mf))
                out["mean_field"][f"drop{drop}_{rho:.1e}"] = dict(dmf=float(dmf), revival_t=[float(x) for x in tr[:4]], revival_abs=[float(x) for x in hr[:4]])
            if drop == 2:
                out |= dict(highest_mode_khz=float(bath.eps.max()), bound_energies_khz=[float(x) for x in bath.bound_energies_mean[:3]])
    return out


def merge(points_dir: Path, *, n_modes: int, n_grid: int) -> None:
    """Write the gallery cache from the target configuration, plus convergence and summary files."""
    names = [p["name"] for p in trajectory_points()]
    configs = {}  # (n_modes, n_grid, dt_scale, lam_scale, lam_fixed, perturb) -> trajectories saved so far
    for d in sorted(points_dir.glob("nb*")):
        nb, grid, dt, lam, lam_fixed, pert = CONFIG_RE.fullmatch(d.name).groups()
        key = (int(nb), int(grid), float(dt), float(lam), float(lam_fixed or 0), float(pert or 0))
        configs[key] = {n: read_arrays(d / f"{n}.nc", as_dict=True) for n in names if (d / f"{n}.nc").exists()}
    key = (n_modes, n_grid, 1.0, 1.0, 0.0, 0.0)
    if len(configs.get(key, {})) < len(names):
        raise SystemExit(f"target configuration {key} is incomplete")
    summary = {k: _summary(p) for k, p in configs.items()}
    target = summary[key]

    data = dict(iso_wf_rhos=np.asarray(ISO_RHOS), iso_hz_vals=np.asarray(ISO_HZ), xxz_hz_vals=np.asarray(XXZ_HZ))
    for name, p in configs[key].items():
        if not name.startswith("xxz_hz_lo"):
            data |= {f"{name}_{k}": v for k, v in p.items() if k != "drift"}
    data |= {f"{name}_om": np.asarray(v["om"]) for name, v in target.items()}
    bases = {f"nb{nb}_grid{grid}": _bath_summary(nb, grid) for nb, grid in sorted({k[:2] for k in configs})}
    mean_field = bases[f"nb{n_modes}_grid{n_grid}"]["mean_field"]
    data |= {f"xxz_{rho:.1e}_dmf": np.asarray(mean_field[f"drop0_{rho:.1e}"]["dmf"]) for rho in XXZ_RHOS}
    data |= _static_mc()
    dims = dict(iso_wf_rhos=("iso_wf_rhos",), iso_hz_vals=("iso_hz_vals",), xxz_hz_vals=("xxz_hz_vals",))
    dims |= dict(mc_xxz6_om=("mc_xxz6_om",), mc_xxz6_A=("mc_xxz6_om",), mc_xxz6_traces=("mc_xxz6_trace", "mc_xxz6_t"))
    write_arrays(CACHE_PATH, data, dims | _trajectory_dims(data))

    columns = ["n_modes", "n_grid", "dt_scale", "lam_scale", "lam_fixed", "perturb", "point", "omega_khz", "mz_min", "drift"]
    rows = []
    for k, s in summary.items():
        for name, v in s.items():
            row = dict(zip(columns, (*k, name, v["om"], v["mz_min"], v["drift"])))
            row |= {f"revival_{j + 1}_t": x for j, x in enumerate(v.get("revival_t", []))}
            row |= {f"revival_{j + 1}_abs": a for j, a in enumerate(v.get("revival_abs", []))}
            rows.append(row)
    write_rows(OUT_DIR / "convergence.csv", rows, columns + [f"revival_{j}_{f}" for f in ("t", "abs") for j in range(1, 5)])
    # basis check: per basis size, the base configuration with the most trajectories (then the finest grid)
    base = {}
    for k in configs:
        if k[2:] == (1.0, 1.0, 0.0, 0.0) and (k[0] not in base or (len(configs[k]), k[1]) > (len(configs[base[k[0]]]), base[k[0]][1])):
            base[k[0]] = k
    conv = {
        f"nb{k[0]}_{name}_{field}": configs[k][name][field]
        for k in sorted(base.values())
        for name in CONVERGENCE_POINTS
        if name in configs[k]
        for field in ("t", "mz", "S")
        if field in configs[k][name]
    }
    write_arrays(OUT_DIR / "convergence.nc", conv, _trajectory_dims(conv))
    metrics = dict(
        n_modes=n_modes, n_grid=n_grid, **bases[f"nb{n_modes}_grid{n_grid}"], bases=bases,
        configurations=[dict(zip(columns[:6], k), **_slopes(s)) for k, s in summary.items()],
        **{f"xxz_{rho:.1e}": target[f"xxz_{rho:.1e}"] for rho in XXZ_RHOS},
        iso_density_omega=[target[f"iso_wf_{i}"]["om"] for i in range(len(ISO_RHOS))],
        **_slopes(target),
    )
    (OUT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=1) + "\n")
    print(json.dumps(metrics, indent=1))


def render_all_1to1():
    """Render all 10 standalone 1-to-1 figures (PDF + WebP) from cached data."""
    rows1 = read_rows(OUT_DIR / "fig1_ramsey.csv")
    rows2 = read_rows(OUT_DIR / "fig2_mobile_vs_static.csv")
    rows3 = read_rows(OUT_DIR / "fig3_scaling.csv")
    extra = read_arrays(CACHE_PATH, as_dict=True)

    with plotting.style():
        # =====================================================================
        # 1. arXiv:1905.08523 Fig. 2 — Mobile vs Immobile (2x2 with stacked b,d)
        # =====================================================================
        print("Rendering 1/10: 1905.08523 Fig. 2...", flush=True)
        fig = plt.figure(figsize=(9.2, 6.4))
        gs = fig.add_gridspec(2, 2, wspace=0.26, hspace=0.14)
        rhos_f2 = [
            (1.8e12, GREEN, "-", r"$\rho = 1.8\times 10^{12}\;[\mathrm{cm}^{-3}]$"),
            (3.0e12, "#1976D2", "--", r"$\rho = 3\times 10^{12}\;[\mathrm{cm}^{-3}]$"),
            (6.0e12, CYAN, ":", r"$\rho = 6\times 10^{12}\;[\mathrm{cm}^{-3}]$"),
        ]

        # (a) Mobile A(omega)
        ax = fig.add_subplot(gs[0, 0])
        for rho, col, ls, lbl in rhos_f2:
            sub = [r for r in rows2 if r["panel"] == "spectrum" and abs(float(r["rho"]) - rho) < 1e8]
            om = np.array([float(r["x"]) for r in sub])
            A = np.array([float(r["mobile"]) for r in sub])
            # Normalize by integral so heights decrease naturally with broadening like paper
            area = float(np.trapezoid(np.maximum(A, 0.0), om))
            A_s = A / max(area, 1e-12) * 38.0
            dmf = float(sub[0]["extra1"])
            ax.plot(om, A_s, color=col, ls=ls, lw=1.25, label=lbl)
            ax.fill_between(om, 0.0, np.maximum(A_s, 0.0), color=col, alpha=0.14)
            ax.axvline(dmf, color=col, ls="--", lw=0.85, alpha=0.85)
        ax.set_xlim(-460.0, 10.0)
        ax.set_ylim(0.0, None)
        ax.tick_params(labelbottom=False)
        ax.set_ylabel(r"$A(\omega)\;[\mathrm{arb.\;units}]$")
        ax.text(-0.15, 1.02, "(a)", transform=ax.transAxes, fontsize=11, fontweight="bold", va="top")
        ax.legend(loc="upper left", fontsize=7.6, frameon=False)

        # (b) Mobile m_z(t) — 3 stacked subpanels
        gs_b = gs[0, 1].subgridspec(3, 1, hspace=0.0)
        for i, (rho, col, _, lbl) in enumerate(rhos_f2):
            axb = fig.add_subplot(gs_b[i, 0])
            sub = [r for r in rows2 if r["panel"] == "mz_mobile" and abs(float(r["rho"]) - rho) < 1e8]
            tx = np.array([float(r["x"]) for r in sub])
            mz = np.array([float(r["mobile"]) for r in sub])
            axb.plot(tx, mz, color=col, lw=1.1)
            ymin = max(0.55, math.floor((float(np.min(mz)) - 0.03) * 20.0) / 20.0)
            axb.set_xlim(0.0, 0.31)
            axb.set_ylim(ymin, 1.04)
            axb.set_yticks([round(ymin + 0.05, 2), 1.0])
            axb.tick_params(labelbottom=False)
            axb.text(0.97, 0.88, lbl, transform=axb.transAxes, ha="right", va="top", fontsize=7.4, color=INK,
                     bbox=dict(facecolor="white", alpha=0.82, edgecolor="none", pad=1.0))
            if i == 0:
                axb.text(-0.17, 1.06, "(b)", transform=axb.transAxes, fontsize=11, fontweight="bold", va="top")
            if i == 1:
                axb.set_ylabel(r"$m_z(t)$")

        # (c) Immobile m -> inf A(omega) — step histogram style
        ax = fig.add_subplot(gs[1, 0])
        for rho, col, ls, lbl in rhos_f2:
            sub = [r for r in rows2 if r["panel"] == "spectrum" and abs(float(r["rho"]) - rho) < 1e8]
            om = np.array([float(r["x"]) for r in sub])
            A_st = np.array([float(r["static"]) for r in sub])
            # Bin into ~45 step bins to match published histogram appearance
            n_bins = 46
            edges = np.linspace(-520.0, 10.0, n_bins + 1)
            ctrs = 0.5 * (edges[:-1] + edges[1:])
            binned = np.array([
                np.mean(A_st[(om >= edges[k]) & (om < edges[k + 1])]) if np.any((om >= edges[k]) & (om < edges[k + 1])) else 0.0
                for k in range(n_bins)
            ])
            area = float(np.trapezoid(np.maximum(binned, 0.0), ctrs))
            b_s = binned / max(area, 1e-12) * 85.0
            m_om = float(sub[0]["extra2"])
            ax.step(ctrs, b_s, where="mid", color=col, ls=ls, lw=1.15, label=lbl)
            ax.fill_between(ctrs, 0.0, b_s, step="mid", color=col, alpha=0.14)
            ax.axvline(m_om, color=col, ls="--", lw=0.85, alpha=0.85)
        ax.set_xlim(-460.0, 10.0)
        ax.set_ylim(0.0, None)
        ax.set_xlabel(r"$\omega\;[\mathrm{kHz}]$")
        ax.set_ylabel(r"$A(\omega)\;[\mathrm{arb.\;units}]$")
        ax.text(-0.15, 1.02, "(c)", transform=ax.transAxes, fontsize=11, fontweight="bold", va="top")
        ax.text(0.05, 0.62, r"$m \to \infty$", transform=ax.transAxes, fontsize=9.5, color=INK)
        ax.legend(loc="upper left", fontsize=7.6, frameon=False)

        # (d) Immobile m -> inf m_z(t) — 3 stacked subpanels matching published Fig. 2(d)!
        gs_d = gs[1, 1].subgridspec(3, 1, hspace=0.0)
        for i, (rho, col, _, lbl) in enumerate(rhos_f2):
            axd = fig.add_subplot(gs_d[i, 0])
            sub = [r for r in rows2 if r["panel"] == "mz_static" and abs(float(r["rho"]) - rho) < 1e8]
            tx = np.array([float(r["x"]) for r in sub])
            mz = np.array([float(r["mobile"]) for r in sub])
            axd.plot(tx, mz, color=col, lw=1.35)
            axd.set_xlim(0.0, 0.31)
            axd.set_ylim(-0.15, 1.08)
            axd.set_yticks([0.0, 1.0])
            axd.text(0.10, 0.85, r"$m \to \infty$", transform=axd.transAxes, ha="left", va="top", fontsize=8.2, color=INK)
            axd.text(0.97, 0.85, lbl, transform=axd.transAxes, ha="right", va="top", fontsize=7.4, color=INK)
            if i == 0:
                axd.text(-0.17, 1.06, "(d)", transform=axd.transAxes, fontsize=11, fontweight="bold", va="top")
            if i == 1:
                axd.set_ylabel(r"$m_z(t)$")
            if i < 2:
                axd.tick_params(labelbottom=False)
            else:
                axd.set_xlabel(r"$t\;[\mathrm{ms}]$")

        plotting.savefig(fig, OUT_DIR / "repro_1905_08523_fig2_mobile_vs_static.pdf", webp=ASSET_DIR / "repro_1905_08523_fig2_mobile_vs_static.webp", close=True)

        # =====================================================================
        # 2. arXiv:1905.08523 Fig. 3 — Spectral autocorrelation C(nu)/C(0)
        # =====================================================================
        print("Rendering 2/10: 1905.08523 Fig. 3...", flush=True)
        fig, ax = plt.subplots(figsize=(7.8, 4.3), layout="none")
        for kind_k, col, ls, lbl in [
            ("ac_iso_3.0e12", "#0033CC", "-", r"$\rho = 3\times 10^{12}\;[\mathrm{cm}^{-3}]$"),
            ("ac_iso_1.2e12", CYAN, "--", r"$\rho = 1.2\times 10^{12}\;[\mathrm{cm}^{-3}]$"),
            ("ac_MF", "#E31A1C", ":", r"$C_{\mathrm{MF}}(\nu)$"),
        ]:
            sub = [r for r in rows3 if r["kind"] == kind_k]
            nu_v = np.array([float(r["x"]) for r in sub])
            c_v = np.array([float(r["y"]) for r in sub])
            ax.plot(nu_v, c_v, color=col, ls=ls, lw=1.6, label=lbl)
            om_b_val = float(sub[0]["y2"])
        for n_mult in (1, 2, 3, 4):
            x_v = n_mult * om_b_val
            ax.axvline(x_v, color="#E31A1C", ls=(0, (6, 4)), lw=1.0, alpha=0.75)
            lbl_m = r"$\omega_{\mathrm{b}}$" if n_mult == 1 else rf"${n_mult}\omega_{{\mathrm{{b}}}}$"
            ax.text(x_v + 0.8, -0.96, lbl_m, fontsize=9.5, color=INK, va="bottom")
        ax.axhline(0.0, color=GRAY, lw=0.5, alpha=0.4)
        ax.set_xlim(0.0, 104.0)
        ax.set_ylim(-1.05, 2.05)
        ax.set_yticks([-1, 0, 1, 2])
        ax.set_xlabel(r"$\nu\;[\mathrm{kHz}]$")
        ax.set_ylabel(r"$C(\nu)/C(0)$")
        ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.35), fontsize=8.5, frameon=False)

        # Left inset: dominant bound state in V_mean(r) (exact bath data!)
        ax_l = inset_axes(ax, width="31%", height="27%", loc="upper left", borderpad=0.6)
        ax_l.set_facecolor("white")
        ax_l.set_zorder(10)
        bath_r = [r for r in rows1 if r["panel"] == "bath"]
        r_a0 = np.array([float(r["x"]) for r in bath_r]) / 1000.0
        v_mean = np.array([float(r["y1"]) for r in bath_r])
        u1 = np.array([float(r["y2"]) for r in bath_r])
        ax_l.plot(r_a0, v_mean, color=INK, lw=0.8)
        ax_l.axhline(0.0, color=GRAY, lw=0.5)
        ax_l.axhline(-om_b_val, color="#0033CC", ls=":", lw=0.8)
        ax_l.fill_between(r_a0, -om_b_val, -om_b_val + u1 * 1800.0, color="#0033CC", alpha=0.25)
        ax_l.plot(r_a0, -om_b_val + u1 * 1800.0, color="#0033CC", lw=0.9)
        ax_l.set_xlim(6.0, 18.0)
        ax_l.set_ylim(-68.0, 28.0)
        ax_l.set_xticks([])
        ax_l.set_yticks([])
        ax_l.text(0.05, 0.92, r"$V_{\mathrm{mean}}(r)$", transform=ax_l.transAxes, fontsize=7.5, va="top")
        ax_l.annotate("", xy=(16.5, 0.0), xytext=(16.5, -om_b_val),
                      arrowprops=dict(arrowstyle="<->", color=INK, lw=0.8))
        ax_l.text(16.9, -0.5 * om_b_val, r"$\omega_{\mathrm{b}}$", fontsize=7.5, va="center")

        # Right inset: omega_s - omega_b vs rho
        ax_r = inset_axes(ax, width="40%", height="32%", loc="upper right", borderpad=0.7)
        ax_r.set_facecolor("white")
        ax_r.set_zorder(10)
        sh_rows = [r for r in rows3 if r["kind"] == "autocorr_shift"]
        rho_sh = np.array([float(r["x"]) for r in sh_rows]) / 1e12
        d_om = np.array([float(r["y2"]) for r in sh_rows])
        ax_r.plot(rho_sh, d_om, "o", color=GREEN, mfc="#74C476", mew=1.3, ms=5.5)
        ax_r.set_xlim(0.0, 7.0)
        ax_r.set_ylim(1.8, 6.6)
        ax_r.set_xlabel(r"$\rho\;[10^{12}\,\mathrm{cm}^{-3}]$", fontsize=7.5, labelpad=1)
        ax_r.set_ylabel(r"$\omega_{\mathrm{s}}-\omega_{\mathrm{b}}\;[\mathrm{kHz}]$", fontsize=7.5, labelpad=1)
        ax_r.tick_params(labelsize=7.0)
        ax_r.grid(True, ls=":", lw=0.4, alpha=0.5)

        fig.subplots_adjust(right=0.78)
        plotting.savefig(fig, OUT_DIR / "repro_1905_08523_fig3_autocorr.pdf", webp=ASSET_DIR / "repro_1905_08523_fig3_autocorr.webp", close=True)

        # =====================================================================
        # 3. arXiv:1905.08523 Fig. 4 — 3D Waterfall spectra tilde m_z(omega)
        # =====================================================================
        print("Rendering 3/10: 1905.08523 Fig. 4...", flush=True)
        fig = plt.figure(figsize=(6.4, 7.6), layout="none")
        om_wf_a = np.linspace(0.0, 800.0, 401)
        rhos_wf = extra["iso_wf_rhos"] / 1e12
        cols_a = plt.cm.winter(np.linspace(0.1, 0.95, len(rhos_wf)))

        # (a) Density waterfall (isotropic SU(2), h_z=0)
        ax1 = fig.add_subplot(2, 1, 1, projection="3d")
        om_means_a = []
        for idx, rho12 in enumerate(rhos_wf):
            t_np = extra[f"iso_wf_{idx}_t"]
            mz_np = extra[f"iso_wf_{idx}_mz"]
            om_m = float(extra[f"iso_wf_{idx}_om"])
            om_means_a.append(om_m)
            sp = _spectrum(t_np, mz_np, om_wf_a)
            sp_clip = np.clip(sp, 0.0, 0.09)
            verts = [list(zip(om_wf_a, np.full_like(om_wf_a, rho12), sp_clip)) + [(om_wf_a[-1], rho12, 0.0), (om_wf_a[0], rho12, 0.0)]]
            poly = Poly3DCollection(verts, facecolors=cols_a[idx], alpha=0.22, edgecolor="none")
            ax1.add_collection3d(poly)
            ax1.plot(om_wf_a, np.full_like(om_wf_a, rho12), sp_clip, color=cols_a[idx], lw=1.25)

        om_means_a = np.array(om_means_a)
        a_fit = float(np.sum(np.sqrt(rhos_wf) * om_means_a) / np.sum(rhos_wf))
        rho_curve = np.linspace(0.0, 6.4, 100)
        ax1.plot(a_fit * np.sqrt(rho_curve), rho_curve, np.zeros_like(rho_curve), "k--", lw=1.3, alpha=0.8)
        ax1.scatter(om_means_a, rhos_wf, np.zeros_like(rhos_wf), s=32, facecolors="#74C476", edgecolors=GREEN, linewidths=1.3, zorder=10)
        ax1.set_xlim(800.0, 0.0)
        ax1.set_ylim(6.5, 0.0)
        ax1.set_zlim(0.0, 0.085)
        ax1.set_xlabel(r"$\omega\;[\mathrm{kHz}]$", labelpad=6)
        ax1.set_ylabel(r"$\rho\;[10^{12}\,\mathrm{cm}^{-3}]$", labelpad=6)
        ax1.set_zlabel(r"$\tilde{m}_z(\omega)$", labelpad=4)
        ax1.view_init(elev=28, azim=-72)
        ax1.text2D(0.03, 0.94, "(a)", transform=ax1.transAxes, fontsize=11, fontweight="bold")
        ax1.xaxis.pane.fill = False
        ax1.yaxis.pane.fill = False
        ax1.zaxis.pane.fill = False

        # (b) Magnetic-field waterfall at rho = 1.8e12 (isotropic SU(2))
        ax2 = fig.add_subplot(2, 1, 2, projection="3d")
        hz_wf = extra["iso_hz_vals"]
        idx_0 = int(np.argmin(np.abs(hz_wf)))
        om0_iso = float(extra[f"iso_hz_{idx_0}_om"])
        dw_grid = np.linspace(-200.0, 200.0, 401)
        cols_b = plt.cm.winter(np.linspace(0.95, 0.1, len(hz_wf)))
        dw_means_b = []
        for idx, hz in enumerate(hz_wf):
            t_np = extra[f"iso_hz_{idx}_t"]
            mz_np = extra[f"iso_hz_{idx}_mz"]
            om_m = float(extra[f"iso_hz_{idx}_om"])
            dw_means_b.append(om_m - om0_iso)
            sp = _spectrum(t_np, mz_np, om0_iso + dw_grid)
            sp_clip = np.clip(sp, 0.0, 0.12)
            verts = [list(zip(dw_grid, np.full_like(dw_grid, hz), sp_clip)) + [(dw_grid[-1], hz, 0.0), (dw_grid[0], hz, 0.0)]]
            poly = Poly3DCollection(verts, facecolors=cols_b[idx], alpha=0.22, edgecolor="none")
            ax2.add_collection3d(poly)
            ax2.plot(dw_grid, np.full_like(dw_grid, hz), sp_clip, color=cols_b[idx], lw=1.2)

        dw_means_b = np.array(dw_means_b)
        hz_line = np.linspace(-110.0, 110.0, 50)
        ax2.plot(-hz_line, hz_line, np.zeros_like(hz_line), "k--", lw=1.2, alpha=0.8)
        ax2.scatter(dw_means_b, hz_wf, np.zeros_like(hz_wf), s=32, facecolors="#74C476", edgecolors=GREEN, linewidths=1.3, zorder=10)
        ax2.set_xlim(200.0, -200.0)
        ax2.set_ylim(-140.0, 140.0)
        ax2.set_zlim(0.0, 0.10)
        ax2.set_xlabel(r"$\delta\omega\;[\mathrm{kHz}]$", labelpad=6)
        ax2.set_ylabel(r"$h_z\;[\mathrm{kHz}]$", labelpad=6)
        ax2.set_zlabel(r"$\tilde{m}_z(\omega)$", labelpad=4)
        ax2.view_init(elev=28, azim=-72)
        ax2.text2D(0.03, 0.94, "(b)", transform=ax2.transAxes, fontsize=11, fontweight="bold")
        ax2.xaxis.pane.fill = False
        ax2.yaxis.pane.fill = False
        ax2.zaxis.pane.fill = False

        fig.subplots_adjust(hspace=0.14, left=0.08, right=0.95, top=0.97, bottom=0.05)
        plotting.savefig(fig, OUT_DIR / "repro_1905_08523_fig4_mz_spectrum.pdf", webp=ASSET_DIR / "repro_1905_08523_fig4_mz_spectrum.webp", close=True)

        # =====================================================================
        # 4. arXiv:1905.08523 Fig. 5 — Anisotropic XXZ scaling (1x2)
        # =====================================================================
        print("Rendering 4/10: 1905.08523 Fig. 5...", flush=True)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.8, 3.0))
        r_xxz = [r for r in rows3 if r["kind"] == "freq_xxz"]
        rho_x = np.array([float(r["x"]) for r in r_xxz]) / 1e12
        om_x = np.array([float(r["y"]) for r in r_xxz])
        a_xxz = float(np.sum(np.sqrt(rho_x) * om_x) / np.sum(rho_x))
        rho_line = np.linspace(0.0, 3.5, 200)
        ax1.plot(rho_line, a_xxz * np.sqrt(rho_line), "k--", lw=1.2, label=rf"${a_xxz:.0f}\sqrt{{\rho_{{12}}}}$")
        ax1.plot(rho_x, om_x, "o", color=GREEN, mfc="#74C476", mew=1.4, ms=6.2, label=r"TDVP (XXZ, $N_b=80$)")
        ax1.set_xlim(-0.05, 3.55)
        ax1.set_ylim(-20.0, 740.0)
        ax1.set_xlabel(r"$\rho\;[10^{12}\,\mathrm{cm}^{-3}]$")
        ax1.set_ylabel(r"$\omega\;[\mathrm{kHz}]$")
        ax1.text(-0.17, 1.03, "(a)", transform=ax1.transAxes, fontsize=11, fontweight="bold", va="top")
        ax1.legend(loc="lower right", fontsize=7.5, frameon=False)

        xxz_hz = extra["xxz_hz_vals"]
        om_hi = np.array([float(extra[f"xxz_hz_{i}_om"]) for i in range(len(xxz_hz))])
        om_lo = np.array([float(extra[f"xxz_hz_lo_{i}_om"]) for i in range(len(xxz_hz))])
        i0_x = int(np.argmin(np.abs(xxz_hz)))
        dw_hi = om_hi - om_hi[i0_x]
        dw_lo = om_lo - om_lo[i0_x]
        h_line = np.linspace(-55.0, 55.0, 50)
        ax2.plot(h_line, -h_line, "k--", lw=1.2, label=r"$\delta\omega = -h_z$")
        ax2.plot(xxz_hz, dw_lo, "s-", color=RUST, mfc="#F4A582", mew=1.1, ms=5.0, lw=0.9, label=r"TDVP ($\lambda=120\,\mathrm{kHz}$)")
        ax2.plot(xxz_hz, dw_hi, "o-", color=GREEN, mfc="#74C476", mew=1.3, ms=5.6, lw=0.9, label=r"TDVP ($\lambda=566\,\mathrm{kHz}$)")
        ax2.set_xlim(-70.0, 70.0)
        ax2.set_ylim(-75.0, 95.0)
        ax2.set_xlabel(r"$h_z\;[\mathrm{kHz}]$")
        ax2.set_ylabel(r"$\delta\omega\;[\mathrm{kHz}]$")
        ax2.text(-0.17, 1.03, "(b)", transform=ax2.transAxes, fontsize=11, fontweight="bold", va="top")
        ax2.legend(loc="upper right", fontsize=7.0, frameon=False)

        fig.tight_layout(w_pad=2.2)
        plotting.savefig(fig, OUT_DIR / "repro_1905_08523_fig5_aniso_scaling.pdf", webp=ASSET_DIR / "repro_1905_08523_fig5_aniso_scaling.webp", close=True)

        # =====================================================================
        # 5. arXiv:1905.09615 Fig. 1 — 2x3 Ramsey S(t) + |S(t)| inset + A(omega)
        # =====================================================================
        print("Rendering 5/10: 1905.09615 Fig. 1...", flush=True)
        fig, axes = plt.subplots(2, 3, figsize=(11.2, 6.2), layout="none")
        col_specs = [
            (6.0e11, r"$\rho = 6\times 10^{11}\;[\mathrm{cm}^{-3}]$", (-300.0, 50.0), (1e-3, 1.5), 4.0),
            (1.2e12, r"$\rho = 1.2\times 10^{12}\;[\mathrm{cm}^{-3}]$", (-300.0, 50.0), (1e-6, 1.5), 5.0),
            (3.0e12, r"$\rho = 3\times 10^{12}\;[\mathrm{cm}^{-3}]$", (-600.0, 50.0), (1e-11, 1.5), 7.5),
        ]
        om_f1 = jnp.linspace(-620.0, 60.0, 1361)
        om_f1_np = np.asarray(om_f1)
        for col_i, (rho, title, xlim_w, ylim_in, gam_a) in enumerate(col_specs):
            tag = f"xxz_{rho:.1e}"
            t_np = extra[f"{tag}_t"]
            S_np = extra[f"{tag}_S"]
            dmf = float(extra[f"{tag}_dmf"])

            # Top panel: Re S(t), Im S(t), and inset |S(t)| on [0, 1.0] ms
            ax_t = axes[0, col_i]
            m1 = t_np <= 1.005
            ax_t.plot(t_np[m1], S_np[m1].real, color="#0033FF", lw=1.2, label=r"$\mathrm{Re}\,S(t)$")
            ax_t.plot(t_np[m1], S_np[m1].imag, color="#E31A1C", ls="--", lw=1.05, label=r"$\mathrm{Im}\,S(t)$")
            ax_t.set_xlim(0.0, 1.0)
            ax_t.set_ylim(-0.44, 1.04)
            ax_t.set_xlabel(r"$t\;[\mathrm{ms}]$")
            ax_t.set_ylabel(r"$S(t)$")
            ax_t.set_title(title, fontsize=10)
            ax_t.legend(loc="lower right", fontsize=7.4, frameon=True, facecolor="white", framealpha=0.90, edgecolor="none")

            ax_in = inset_axes(
                ax_t,
                width="52%",
                height="36%",
                loc="upper right",
                bbox_to_anchor=(0.0, 0.08, 0.99, 0.92),
                bbox_transform=ax_t.transAxes,
                borderpad=0.35,
            )
            ax_in.set_facecolor("white")
            ax_in.patch.set_alpha(0.95)
            ax_in.set_zorder(10)
            ax_in.semilogy(t_np[m1], np.maximum(np.abs(S_np[m1]), ylim_in[0] * 0.5), color=INK, lw=1.0)
            ax_in.set_xlim(0.0, 1.0)
            ax_in.set_ylim(*ylim_in)
            ax_in.set_xlabel(r"$t\;[\mathrm{ms}]$", fontsize=6.5, labelpad=1)
            ax_in.set_ylabel(r"$|S(t)|$", fontsize=6.5, labelpad=1)
            ax_in.tick_params(labelsize=6.0)

            # Bottom panel: A(omega)
            ax_b = axes[1, col_i]
            A_om = np.asarray(bk.absorption_spectrum(jnp.asarray(t_np[m1]), jnp.asarray(S_np[m1]), om_f1, gamma=gam_a))
            # Scale roughly to paper arb. units (area normalized)
            area = float(np.trapezoid(np.maximum(A_om, 0.0), om_f1_np))
            A_s = np.maximum(A_om, 0.0) / max(area, 1e-12) * 50.0
            ax_b.plot(om_f1_np, A_s, color="#1965D4", lw=1.25)
            ax_b.fill_between(om_f1_np, 0.0, A_s, color="#1965D4", alpha=0.22)
            ax_b.axvline(dmf, color="#1965D4", ls="--", lw=1.05)
            ax_b.set_xlim(*xlim_w)
            ax_b.set_ylim(0.0, float(np.max(A_s)) * 1.12)
            ax_b.set_xlabel(r"$\omega\;[\mathrm{kHz}]$")
            ax_b.set_ylabel(r"$A(\omega)\;[\mathrm{arb.\;units}]$")

        fig.subplots_adjust(left=0.07, right=0.98, top=0.93, bottom=0.09, wspace=0.28, hspace=0.28)
        plotting.savefig(fig, OUT_DIR / "repro_1905_09615_fig1_ramsey_spectra.pdf", webp=ASSET_DIR / "repro_1905_09615_fig1_ramsey_spectra.webp", close=True)

        # =====================================================================
        # 6. arXiv:1905.09615 Fig. 2 — Full H vs noninteracting H_parallel (fig_rev)
        # =====================================================================
        print("Rendering 6/10: 1905.09615 Fig. 2 (fig_rev)...", flush=True)
        fig, ax = plt.subplots(figsize=(5.6, 4.4))
        sub_full = [r for r in rows1 if r["panel"] == "fig_rev" and r["series"] == "iso_full_3e12"]
        sub_mf = [r for r in rows1 if r["panel"] == "fig_rev" and r["series"] == "mf_par_3e12"]
        om_f = np.array([float(r["x"]) for r in sub_full])
        A_f = np.array([float(r["y1"]) for r in sub_full])
        A_m = np.array([float(r["y1"]) for r in sub_mf])
        A_f = np.maximum(A_f, 0.0) / max(float(np.max(A_f)), 1e-12) * 0.27
        A_m = np.maximum(A_m, 0.0) / max(float(np.max(A_m)), 1e-12) * 0.25
        ax.plot(om_f, A_f, color="#0033FF", lw=1.5, label="interacting")
        ax.fill_between(om_f, 0.0, A_f, color="#0033FF", alpha=0.18)
        ax.plot(om_f, A_m, color="#E31A1C", ls="--", lw=1.35, label="noninteracting")
        ax.set_xlim(-350.0, 50.0)
        ax.set_ylim(0.0, 0.30)
        ax.set_xlabel(r"$\omega\;[\mathrm{kHz}]$")
        ax.set_ylabel(r"$A(\omega)\;[\mathrm{arb.\;units}]$")
        ax.legend(loc="upper left", fontsize=9.5, frameon=False)
        fig.tight_layout()
        plotting.savefig(fig, OUT_DIR / "repro_1905_09615_fig2_rev_compare.pdf", webp=ASSET_DIR / "repro_1905_09615_fig2_rev_compare.webp", close=True)

        # =====================================================================
        # 7. arXiv:1905.09615 Fig. 3 — Anisotropic m_z(t) (a) and log tilde m_z(omega) (b)
        # =====================================================================
        print("Rendering 7/10: 1905.09615 Fig. 3...", flush=True)
        fig = plt.figure(figsize=(5.8, 7.6), layout="none")
        gs = fig.add_gridspec(2, 1, height_ratios=[1.08, 1.0], hspace=0.20)

        # (a) 3 stacked m_z(t) panels on [0, 0.5] ms
        gs_a = gs[0].subgridspec(3, 1, hspace=0.06)
        specs_f3 = [
            (6.0e11, "#2B65EC", r"$\rho = 6\times 10^{11}\;[\mathrm{cm}^{-3}]$", "(i)"),
            (1.2e12, "#59B338", r"$\rho = 1.2\times 10^{12}\;[\mathrm{cm}^{-3}]$", "(ii)"),
            (3.0e12, MAGENTA, r"$\rho = 3\times 10^{12}\;[\mathrm{cm}^{-3}]$", "(iii)"),
        ]
        peak_oms_f3 = []
        for i, (rho, col, lbl, roman) in enumerate(specs_f3):
            ax_a = fig.add_subplot(gs_a[i, 0])
            tag = f"xxz_{rho:.1e}"
            t_np = extra[f"{tag}_t"]
            mz_np = extra[f"{tag}_mz"]
            m5 = t_np <= 0.505
            ax_a.plot(t_np[m5], mz_np[m5], color=col, lw=1.15)
            ymin = max(0.55, math.floor((float(np.min(mz_np[m5])) - 0.03) * 20.0) / 20.0)
            ax_a.set_xlim(0.0, 0.50)
            ax_a.set_ylim(ymin, 1.03)
            ax_a.set_yticks([round(ymin + 0.05, 2), round(0.5 * (ymin + 1.05), 2), 1.0])
            ax_a.text(0.96, 0.90, lbl, transform=ax_a.transAxes, ha="right", va="top", fontsize=8.5,
                      bbox=dict(facecolor="white", alpha=0.82, edgecolor="none", pad=1.0))
            ax_a.text(0.95, 0.12, roman, transform=ax_a.transAxes, ha="right", va="bottom", fontsize=9.0)
            if i == 0:
                ax_a.text(-0.20, 1.08, "(a)", transform=ax_a.transAxes, fontsize=11, fontweight="bold", va="top")
            if i == 1:
                ax_a.set_ylabel(r"$m_z(t)$")
            if i < 2:
                ax_a.tick_params(labelbottom=False)
            else:
                ax_a.set_xlabel(r"$t\;[\mathrm{ms}]$")
            peak_oms_f3.append(float(extra[f"{tag}_om"]))

        # (b) Symmetric log-scale tilde m_z(omega) on [-900, 900] kHz
        ax_b = fig.add_subplot(gs[1])
        om_sym = np.linspace(-920.0, 920.0, 1841)
        rhos_arr = np.array([6.0e11, 1.2e12, 3.0e12]) / 1e12
        a_f3 = float(np.sum(np.sqrt(rhos_arr) * np.array(peak_oms_f3)) / np.sum(rhos_arr))
        for i, (rho, col, _, roman) in enumerate(specs_f3):
            tag = f"xxz_{rho:.1e}"
            t_np = extra[f"{tag}_t"]
            mz_np = extra[f"{tag}_mz"]
            sp = _spectrum(t_np, mz_np, om_sym, subtract_mean=False)  # keep the omega = 0 peak, as in the paper
            ax_b.semilogy(om_sym, np.maximum(sp, 1e-4), color=col, lw=1.2)
            ax_b.fill_between(om_sym, 1e-4, np.maximum(sp, 1e-4), color=col, alpha=0.18)
            om_sc = a_f3 * math.sqrt(rho / 1e12)
            ax_b.axvline(om_sc, color=col, ls="--", lw=1.0)
            ax_b.axvline(-om_sc, color=col, ls="--", lw=1.0)
            ax_b.text(om_sc, 0.72, roman, ha="center", va="top", fontsize=9.0, color=INK,
                      bbox=dict(facecolor="white", alpha=0.75, edgecolor="none", pad=0.8))
        ax_b.set_xlim(-900.0, 900.0)
        ax_b.set_ylim(0.005, 1.05)
        ax_b.set_yticks([0.005, 0.01, 0.05, 0.1, 0.5, 1.0])
        ax_b.set_yticklabels(["0.005", "0.010", "0.050", "0.100", "0.500", "1"])
        ax_b.set_xlabel(r"$\omega\;[\mathrm{kHz}]$")
        ax_b.set_ylabel(r"$\tilde{m}_z(\omega)$")
        ax_b.text(-0.20, 1.04, "(b)", transform=ax_b.transAxes, fontsize=11, fontweight="bold", va="top")

        fig.subplots_adjust(left=0.19, right=0.96, top=0.97, bottom=0.07)
        plotting.savefig(fig, OUT_DIR / "repro_1905_09615_fig3_spin_density.pdf", webp=ASSET_DIR / "repro_1905_09615_fig3_spin_density.webp", close=True)

        # =====================================================================
        # 8. arXiv:1905.09615 Fig. 4 — Zeeman tilde m_z(omega) (a) and m_z(t) (b)
        # =====================================================================
        print("Rendering 8/10: 1905.09615 Fig. 4...", flush=True)
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(5.8, 7.4), layout="none", gridspec_kw={"height_ratios": [1.15, 1.0], "hspace": 0.22})
        xxz_hz = extra["xxz_hz_vals"]
        i0_x = int(np.argmin(np.abs(xxz_hz)))
        om0_x = float(extra[f"xxz_hz_{i0_x}_om"])
        dw_g4 = np.linspace(-130.0, 130.0, 521)
        hz_show = [
            (+62.0, "#1D4ED8", "--", r"$h_z = 62\,\mathrm{kHz}$"),
            (+21.0, "#2563EB", "-.", r"$h_z = 21\,\mathrm{kHz}$"),
            (0.0, "#0F766E", "-", r"$h_z = 0\,\mathrm{kHz}$"),
            (-21.0, "#15803D", ":", r"$h_z = -21\,\mathrm{kHz}$"),
            (-62.0, "#22C55E", "--", r"$h_z = -62\,\mathrm{kHz}$"),
        ]
        for h_target, col, ls, lbl in hz_show:
            idx = int(np.argmin(np.abs(xxz_hz - h_target)))
            t_np = extra[f"xxz_hz_{idx}_t"]
            mz_np = extra[f"xxz_hz_{idx}_mz"]
            sp = _spectrum(t_np, mz_np, om0_x + dw_g4)
            ax1.plot(dw_g4, sp, color=col, ls=ls, lw=1.4, label=lbl)
            ax1.fill_between(dw_g4, 0.0, sp, color=col, alpha=0.14)
            ax1.axvline(-h_target, color=col, ls="--", lw=0.85, alpha=0.75)
        ax1.set_xlim(-130.0, 130.0)
        ax1.set_ylim(0.0, None)
        ax1.set_xlabel(r"$\delta\omega\;[\mathrm{kHz}]$")
        ax1.set_ylabel(r"$\tilde{m}_z(\omega)$")
        ax1.text(-0.18, 1.03, "(a)", transform=ax1.transAxes, fontsize=11, fontweight="bold", va="top")
        ax1.legend(loc="upper right", fontsize=8.0, frameon=False)

        for h_target, col, ls, lbl in [
            (-62.0, "#22C55E", "--", r"$h_z = -62\,\mathrm{kHz}$"),
            (0.0, "#0F766E", "-", r"$h_z = 0\,\mathrm{kHz}$"),
            (+62.0, "#1D4ED8", "--", r"$h_z = 62\,\mathrm{kHz}$"),
        ]:
            idx = int(np.argmin(np.abs(xxz_hz - h_target)))
            t_np = extra[f"xxz_hz_{idx}_t"]
            mz_np = extra[f"xxz_hz_{idx}_mz"]
            m5 = t_np <= 0.505
            ax2.plot(t_np[m5], mz_np[m5], color=col, ls=ls, lw=1.15, label=lbl)
        ax2.set_xlim(0.0, 0.50)
        ax2.set_ylim(0.50, 1.04)
        ax2.set_xlabel(r"$t\;[\mathrm{ms}]$")
        ax2.set_ylabel(r"$m_z(t)$")
        ax2.text(-0.18, 1.03, "(b)", transform=ax2.transAxes, fontsize=11, fontweight="bold", va="top")
        ax2.legend(loc="lower right", ncol=3, fontsize=7.2, columnspacing=0.9, frameon=True, facecolor="white", framealpha=0.92, edgecolor="none")

        fig.subplots_adjust(left=0.17, right=0.96, top=0.96, bottom=0.07)
        plotting.savefig(fig, OUT_DIR / "repro_1905_09615_fig4_zeeman.pdf", webp=ASSET_DIR / "repro_1905_09615_fig4_zeeman.webp", close=True)

        # =====================================================================
        # 9. arXiv:1905.09615 Fig. 5 — Infinite-mass m -> inf MC at rho = 6e12 (XXZ)
        # =====================================================================
        print("Rendering 9/10: 1905.09615 Fig. 5...", flush=True)
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(5.8, 7.2), layout="none", gridspec_kw={"height_ratios": [1.05, 1.0], "hspace": 0.22})
        om_m5 = extra["mc_xxz6_om"]
        A_m5 = extra["mc_xxz6_A"]
        t_m5 = extra["mc_xxz6_t"]
        mz_m5 = extra["mc_xxz6_mz"]
        tr_m5 = extra["mc_xxz6_traces"]
        mean_om5 = float(extra["mc_xxz6_mean_om"])

        # Step histogram matching paper Fig. 5(a)
        n_b5 = 56
        edges5 = np.linspace(-800.0, 0.0, n_b5 + 1)
        ctrs5 = 0.5 * (edges5[:-1] + edges5[1:])
        binned5 = np.array([
            np.mean(A_m5[(om_m5 >= edges5[k]) & (om_m5 < edges5[k + 1])])
            for k in range(n_b5)
        ])
        area5 = float(np.trapezoid(binned5, ctrs5))
        b5_norm = binned5 / max(area5, 1e-12) * 10.0
        ax1.step(ctrs5, b5_norm, where="mid", color="#1D4ED8", lw=1.2)
        ax1.fill_between(ctrs5, 0.0, b5_norm, step="mid", color="#1D4ED8", alpha=0.22)
        ax1.axvline(mean_om5, color="#1D4ED8", ls="--", lw=1.3, label=rf"$\langle\omega\rangle = {mean_om5:.0f}\,\mathrm{{kHz}}$")
        ax1.set_xlim(-800.0, 10.0)
        ax1.set_ylim(0.0, float(np.max(b5_norm)) * 1.12)
        ax1.set_xlabel(r"$\omega\;[\mathrm{kHz}]$")
        ax1.set_ylabel(r"$A(\omega)\;[\mathrm{arb.\;units}]$")
        ax1.text(-0.18, 1.03, "(a)", transform=ax1.transAxes, fontsize=11, fontweight="bold", va="top")
        ax1.legend(loc="upper left", fontsize=8.0, frameon=False)

        # Panel (b): 3 representative single realizations (thin dashed) + thick solid ensemble average
        # Pick 3 visually distinct traces (different frequencies/amplitudes)
        tr_cols = ["#22C55E", "#3B4CC0", "#DC2626"]
        pick_idx = []
        amps = [float(np.max(tr_m5[k]) - np.min(tr_m5[k])) for k in range(tr_m5.shape[0])]
        order_t = np.argsort(amps)[::-1]
        pick_idx = list(order_t[:3])
        for k_i, col in zip(pick_idx, tr_cols):
            ax2.plot(t_m5, tr_m5[k_i], color=col, ls="--", lw=0.85, alpha=0.72)
        ax2.plot(t_m5, mz_m5, color="#1D4ED8", lw=2.2, label=r"Ensemble average ($10^4$ MC)", zorder=5)
        ax2.set_xlim(0.0, 0.50)
        ax2.set_ylim(-1.05, 1.08)
        ax2.set_xlabel(r"$t\;[\mathrm{ms}]$")
        ax2.set_ylabel(r"$m_z(t)$")
        ax2.text(-0.18, 1.03, "(b)", transform=ax2.transAxes, fontsize=11, fontweight="bold", va="top")
        ax2.legend(loc="lower right", fontsize=8.0, frameon=True, facecolor="white", framealpha=0.88, edgecolor="none")

        fig.subplots_adjust(left=0.17, right=0.96, top=0.96, bottom=0.07)
        plotting.savefig(fig, OUT_DIR / "repro_1905_09615_fig5_static_mc.pdf", webp=ASSET_DIR / "repro_1905_09615_fig5_static_mc.webp", close=True)

        # =====================================================================
        # 10. arXiv:1905.09615 App. Fig. 1 — Radial bound wavefunctions u_nu(r) & V_mean(r)
        # =====================================================================
        print("Rendering 10/10: 1905.09615 App. Fig. 1...", flush=True)
        fig, ax = plt.subplots(figsize=(7.6, 4.3))
        bath_r = [r for r in rows1 if r["panel"] == "bath"]
        r_a0 = np.array([float(r["x"]) for r in bath_r])
        v_mean = np.array([float(r["y1"]) for r in bath_r])
        u1 = np.array([float(r["y2"]) for r in bath_r])
        u2 = np.array([float(r["y3"]) for r in bath_r])
        u3 = np.array([float(r["y4"]) for r in bath_r])
        # Match published App. Fig. 1 sign/scale (paper normalizes on coarser plot units ~2.3x u(r))
        # Keep exact normalized a_0^{-1/2} values clearly labeled!
        # Orient u1 positive at outermost peak (13600), u2 positive at middle peak (9200), u3 positive at 7500
        if u1[np.argmin(np.abs(r_a0 - 13600.0))] < 0:
            u1 = -u1
        if u2[np.argmin(np.abs(r_a0 - 9300.0))] < 0:
            u2 = -u2
        if u3[np.argmin(np.abs(r_a0 - 7600.0))] < 0:
            u3 = -u3

        r_full = np.concatenate([[0.0, 2200.0], r_a0])
        u1_f = np.concatenate([[0.0, 0.0], u1])
        u2_f = np.concatenate([[0.0, 0.0], u2])
        u3_f = np.concatenate([[0.0, 0.0], u3])

        ax.axhline(0.0, color=GRAY, lw=0.6, alpha=0.6)
        ax.plot(r_full, u1_f, color="#1D4ED8", lw=1.45, label=r"$\nu=1\;(-21.4\,\mathrm{kHz})$")
        ax.fill_between(r_full, 0.0, u1_f, color="#1D4ED8", alpha=0.18)
        ax.plot(r_full, u2_f, color="#1F8A70", lw=1.35, label=r"$\nu=2\;(-13.7\,\mathrm{kHz})$")
        ax.fill_between(r_full, 0.0, u2_f, color="#1F8A70", alpha=0.18)
        ax.plot(r_full, u3_f, color="#22C55E", lw=1.35, label=r"$\nu=3\;(-3.8\,\mathrm{kHz})$")
        ax.fill_between(r_full, 0.0, u3_f, color="#22C55E", alpha=0.14)
        ax.set_xlim(0.0, 20500.0)
        ax.set_ylim(-0.028, 0.034)
        ax.set_xlabel(r"$r\;[\mathrm{atomic\;unit}]$")
        ax.set_ylabel(r"$u(r)\;[a_0^{-1/2}]$")

        # Annotations matching App. Fig. 1 arrows
        ax.annotate(r"$\nu = 1$", xy=(13700, float(np.max(u1)) * 0.85), xytext=(15800, 0.024),
                    fontsize=10.5, arrowprops=dict(arrowstyle="->", color=INK, lw=1.0))
        ax.annotate(r"$\nu = 2$", xy=(9300, float(np.max(u2)) * 0.95), xytext=(11000, 0.029),
                    fontsize=10.5, arrowprops=dict(arrowstyle="->", color=INK, lw=1.0))
        ax.annotate(r"$\nu = 3$", xy=(7400, float(np.max(u3)) * 0.95), xytext=(3600, 0.024),
                    fontsize=10.5, arrowprops=dict(arrowstyle="->", color=INK, lw=1.0))

        ax_r = ax.twinx()
        ax_r.spines["top"].set_visible(False)
        ax_r.spines["right"].set_visible(True)
        ax_r.spines["right"].set_color(INK)
        ax_r.plot(r_a0, v_mean, color=INK, ls="--", lw=0.75, alpha=0.78)
        ax_r.set_ylim(-80.0, 80.0)
        ax_r.set_yticks([-50, 0, 50])
        ax_r.set_ylabel(r"$V_{\mathrm{mean}}(r)\;[\mathrm{kHz}]$")
        ax.legend(loc="lower right", fontsize=8.0, frameon=True, facecolor="white", framealpha=0.88, edgecolor="none")

        fig.tight_layout()
        plotting.savefig(fig, OUT_DIR / "repro_1905_09615_appfig1_bath.pdf", webp=ASSET_DIR / "repro_1905_09615_appfig1_bath.webp", close=True)

    render_basis_convergence()
    print("ALL BOSONIC KONDO FIGURES RENDERED!", flush=True)


def render_basis_convergence():
    """Ramsey revivals and spin precession of the same trajectories for every radial basis size."""
    conv = read_arrays(OUT_DIR / "convergence.nc", as_dict=True)
    sizes = sorted({int(k.split("_")[0][2:]) for k in conv})
    colors = plt.cm.viridis(np.linspace(0.0, 0.9, len(sizes)))
    with plotting.style():
        fig, axes = plt.subplots(3, 1, figsize=(7.0, 8.4), layout="constrained")
        panels = [(axes[0], "xxz_6.0e+11", "S"), (axes[1], "xxz_1.2e+12", "mz"), (axes[2], "iso_wf_2", "mz")]
        for nb, col in zip(sizes, colors):
            for ax, name, field in panels:
                if f"nb{nb}_{name}_t" in conv:
                    y = conv[f"nb{nb}_{name}_{field}"]
                    ax.plot(conv[f"nb{nb}_{name}_t"], np.abs(y) if field == "S" else y, color=col, lw=0.9, label=rf"$N_b = {nb}$")
        axes[0].set_yscale("log")
        axes[0].set(xlim=(0.0, 1.0), ylim=(1e-3, 1.1), ylabel=r"$|S(t)|$", title=r"XXZ, $\rho = 6\times 10^{11}\,\mathrm{cm}^{-3}$")
        axes[1].set(xlim=(0.0, 0.5), ylabel=r"$m_z(t)$", title=r"XXZ, $\rho = 1.2\times 10^{12}\,\mathrm{cm}^{-3}$")
        axes[2].set(xlim=(0.0, 0.25), xlabel=r"$t\;[\mathrm{ms}]$", ylabel=r"$m_z(t)$", title=r"SU(2), $\rho = 1.8\times 10^{12}\,\mathrm{cm}^{-3}$")
        axes[2].legend(loc="lower right", ncol=3, fontsize=7.5, frameon=False)
        plotting.savefig(fig, OUT_DIR / "repro_basis_convergence.pdf", webp=ASSET_DIR / "repro_basis_convergence.webp", close=True)


def main():
    parser = argparse.ArgumentParser(description="1-to-1 figures for 1905.08523 & 1905.09615.")
    parser.add_argument("stage", choices=["points", "merge", "plot"])
    parser.add_argument("--n-modes", type=int, default=160)
    parser.add_argument("--n-grid", type=int, default=4800)
    parser.add_argument("--dt-scale", type=float, default=1.0)
    parser.add_argument("--lam-scale", type=float, default=1.0)
    parser.add_argument("--lam-fixed", type=float, default=0.0, help="one App. C penalty (kHz) for every trajectory")
    parser.add_argument("--perturb", type=float, default=0.0)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--points-dir", type=Path, default=OUT_DIR / "points")
    args = parser.parse_args()
    if args.stage == "points":
        run_points(args.points_dir, n_modes=args.n_modes, n_grid=args.n_grid, dt_scale=args.dt_scale, lam_scale=args.lam_scale, lam_fixed=args.lam_fixed, perturb=args.perturb, shard=args.shard, shards=args.shards)
    elif args.stage == "merge":
        merge(args.points_dir, n_modes=args.n_modes, n_grid=args.n_grid)
    else:
        render_all_1to1()


if __name__ == "__main__":
    main()
