r"""Compare `gaussianx.models.cavity_ferroelectric` with Ashida et al., arXiv:2003.13695.

*Quantum Electrodynamic Control of Matter: Cavity-Enhanced Ferroelectric Phase
Transition*, Phys. Rev. X 10, 041027 (2020). Figure numbers follow arXiv v3.

- `dispersion`: the quadratic theory. Bulk polaritons (Fig. 4), cavity bands
  (Fig. 6), the lossy RTM0 mode (Fig. 7), eigenfrequencies of the modes drawn in
  Figs. 9-11 and the roton minimum (Fig. 12).
- `variational`: phase boundaries (Figs. 3(c) and 8(b)), free-energy landscapes
  (Fig. 8(a)) and the softened RTM0 mode (Fig. 14) from the standing-wave
  estimate of the slab fluctuations. These differ from the published values;
  see the benchmark page.
- `plot`: draw the ten figures from the saved tables. Mode profiles are
  evaluated in closed form from the saved eigenfrequencies.

Run from the repository root::

    python benchmarks/cavity_ferroelectric/reproduce_2003_13695.py --suite all
"""

from __future__ import annotations

import copy
import csv
import json
from pathlib import Path
import sys
import time
from typing import Any, Literal

import jax
import jax.numpy as jnp
import numpy as np

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parents[1]
ASSETS_DIR = REPO_ROOT / "docs" / "assets" / "benchmarks" / "ashida_2020_cavity_ferroelectric"
RUNS_ROOT = BENCH_DIR / "runs"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from gaussianx import plotting, solvers
from gaussianx.experiment import Choice, Config, Resources, cache_or_run, run_cli
from gaussianx.models import cavity_ferroelectric as cf

# The paper gives neither the unit-cell volume nor the value of r_eff at which a
# boundary is drawn. These two inputs are chosen so that the bulk boundary at
# U = 1 falls at the published r = -164.9; they are not independent results.
UNIT_CELL_VOLUME = 2.021589e-4
R_EFF_THRESHOLD = 0.17

# Published labels with the parity used by the solver (Table I of the paper).
TM_MODES = {"TM2": 1, "TM1": -1, "SS": 1, "AS2": -1, "AS1": -1,
            "RTM5": -1, "RTM4": 1, "RTM3": -1, "RTM2": 1, "RTM1": -1, "RTM0": 1}  # fmt: skip
TE_MODES = {"TE1": -1, "TE0": 1, "RTE5": -1, "RTE4": 1, "RTE3": -1, "RTE2": 1, "RTE1": -1, "RTE0": 1}


class CavityFerroTask(Choice):
    """One cached stage of the comparison."""


class BulkDispersionTask(CavityFerroTask):
    """Fig. 4: bulk phonon polaritons."""

    g: float = 3.5
    k_max: float = 7.0
    n_k: int = 141

    @property
    def slug(self) -> str:
        return f"fig4-bulk-g{self.g:.2f}-nk{self.n_k}"


class CavityBandsTask(CavityFerroTask):
    """Fig. 6: cavity bands in every sector."""

    d: float = 1.0
    g: float = 3.5
    omega_p: float = 5.0
    q_max: float = 7.0
    n_q: int = 141
    n_res_per_parity: int = 3

    @property
    def slug(self) -> str:
        return f"fig6-bands-d{self.d:.1f}-g{self.g:.2f}-wp{self.omega_p:.1f}-nq{self.n_q}"


class CavityLossTask(CavityFerroTask):
    """Fig. 7: complex RTM0 frequency at q = 0 against the Drude loss rate."""

    d: float = 1.0
    g: float = 3.5
    omega_p: float = 5.0
    omegas: tuple[float, ...] = (1.0, 0.5, 0.1, 0.01)
    n_gamma: int = 51

    @property
    def slug(self) -> str:
        return f"fig7-loss-d{self.d:.1f}-wp{self.omega_p:.1f}-ng{self.n_gamma}"


class ModeFrequenciesTask(CavityFerroTask):
    """Figs. 9-11: eigenfrequencies of the modes whose profiles are drawn."""

    d: float = 1.0
    g: float = 3.5
    omega_p: float = 5.0
    q_values: tuple[float, ...] = (0.1, 7.0)

    @property
    def slug(self) -> str:
        return f"fig9-11-modes-d{self.d:.1f}-g{self.g:.2f}-wp{self.omega_p:.1f}"


class RotonDispersionTask(CavityFerroTask):
    """Fig. 12: RTM0 dispersion at a low plasma frequency."""

    d: float = 1.0
    omega_p: float = 2.0
    g_values: tuple[float, ...] = (0.5, 1.5, 4.0)
    q_max: float = 5.0
    n_q: int = 100

    @property
    def slug(self) -> str:
        return f"fig12-roton-wp{self.omega_p:.1f}-nq{self.n_q}"


class PhaseDiagramTask(CavityFerroTask):
    """Figs. 3(c) and 8(b): boundaries r_c(d, U, omega_p) of the standing-wave estimate."""

    g: float = 3.5
    omega_p: float = 5.0
    lambda_c: float = 100.0
    unit_cell_volume: float = UNIT_CELL_VOLUME
    r_eff_threshold: float = R_EFF_THRESHOLD
    d_values: tuple[float, ...] = (0.6, 0.8, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5)
    wp_inset: tuple[float, ...] = (5.0, 10.0, 15.0, 20.0, 25.0)
    U_values: tuple[float, ...] = (1.0, 2.0, 3.0)
    n_q: int = 40

    @property
    def slug(self) -> str:
        return f"fig3-8-phase-Lc{int(self.lambda_c)}-nq{self.n_q}"


class FreeEnergyLandscapeTask(CavityFerroTask):
    """Fig. 8(a): variational free energy against r_eff."""

    g: float = 3.5
    omega_p: float = 5.0
    lambda_c: float = 100.0
    U: float = 1.0
    unit_cell_volume: float = UNIT_CELL_VOLUME
    r_values: tuple[float, ...] = (-20.0, -40.0, -60.0)
    d_values: tuple[float, ...] = (1.0, 3.0)
    r_eff_min: float = 0.08
    r_eff_max: float = 4.0
    n_grid: int = 80
    n_q: int = 40

    @property
    def slug(self) -> str:
        return f"fig8-free-energy-ng{self.n_grid}-nq{self.n_q}"


class SofteningTask(CavityFerroTask):
    """Fig. 14: RTM0 dispersion at the self-consistent phonon frequency."""

    r: float = -45.0
    U: float = 1.0
    g: float = 3.5
    omega_p: float = 5.0
    lambda_c: float = 100.0
    unit_cell_volume: float = UNIT_CELL_VOLUME
    d_values: tuple[float, ...] = (4.0, 3.0, 2.0, 1.0)
    q_max: float = 7.0
    n_q_disp: int = 140
    n_q_quad: int = 40

    @property
    def slug(self) -> str:
        return f"fig14-softening-r{int(self.r)}-nq{self.n_q_quad}"


class TaskConfig(Config):
    """One cached stage for `cache_or_run`."""

    task: CavityFerroTask
    resources: Resources = Resources()


class SuiteConfig(Config):
    """Command-line options."""

    suite: Literal["all", "dispersion", "variational", "plot"] = "all"
    force: bool = False
    resources: Resources = Resources()


def _table(**columns: Any) -> list[dict[str, Any]]:
    """Rows of a table from equally long (or scalar) columns."""
    arrays = np.broadcast_arrays(*(np.asarray(v) for v in columns.values()))
    return [dict(zip(columns, row, strict=True)) for row in zip(*(a.ravel().tolist() for a in arrays), strict=True)]


def _write_csv(name: str, rows: list[dict[str, Any]]) -> None:
    """Ten significant digits cover the plots and the quoted numbers."""
    with (BENCH_DIR / name).open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(
            {k: f"{v:.10g}" if isinstance(v, float) else v for k, v in row.items()} for row in rows
        )


def _read_csv(name: str, text: tuple[str, ...] = ()) -> list[dict[str, Any]]:
    with (BENCH_DIR / name).open(newline="", encoding="utf-8") as fh:
        return [{k: v if k in text else float(v) for k, v in row.items()} for row in csv.DictReader(fh)]


# ---------------------------------------------------------------------------
# Stages. Each kernel is compiled once and batched over its parameter axis.
# ---------------------------------------------------------------------------


def _run_fig4_bulk(task: BulkDispersionTask) -> dict[str, Any]:
    k = jnp.linspace(0.0, task.k_max, task.n_k)
    disp = cf.bulk_polariton_dispersion(cf.ashida_default_params(g=task.g), k, omega_eff=1.0)
    return {
        "rows": _table(
            k=k, omega_lower=disp.lower, omega_upper=disp.upper, omega_longitudinal=disp.longitudinal
        )
    }


def _band_columns(bands: cf.CavityBandStructure) -> dict[str, jax.Array]:
    """Published labels: even and odd resonant branches interleave as n = 0, 1, 2, ..."""
    columns = {}
    for pol, even, odd in (("rtm", bands.rtm_even, bands.rtm_odd), ("rte", bands.rte_even, bands.rte_odd)):
        for m in range(even.shape[0]):
            columns[f"{pol}{2 * m}"] = even[m]
            columns[f"{pol}{2 * m + 1}"] = odd[m]
    for name in ("as1", "ss", "as2", "tm1", "tm2", "te0", "te1", "longitudinal", "bulk_lower", "bulk_upper"):
        columns[name] = getattr(bands, name)
    return columns


def _run_fig6_bands(task: CavityBandsTask) -> dict[str, Any]:
    p = cf.ashida_default_params(g=task.g, omega_p=task.omega_p)
    q = jnp.linspace(0.02, task.q_max, task.n_q)
    bands = jax.jit(
        lambda q: cf.cavity_band_structure(
            p, q, L_cavity=task.d, omega_eff=1.0, n_res_per_parity=task.n_res_per_parity
        )
    )(q)
    return {"rows": _table(q=q, **_band_columns(bands))}


def _run_fig7_loss(task: CavityLossTask) -> dict[str, Any]:
    p = cf.ashida_default_params(g=task.g, omega_p=task.omega_p)
    gammas = jnp.linspace(0.0, 1.0, task.n_gamma)

    def sweep(omega_bare):
        """Continue the root in gamma from the lossless mode."""

        def step(w_prev, gamma):
            res = cf.cavity_loss_self_energy(
                p, omega_bare=omega_bare, gamma=gamma, L_cavity=task.d, w_init=w_prev
            )
            return res.omega, (res.omega, res.residual, res.omega_lossless)

        w0 = cf.cavity_loss_self_energy(p, omega_bare=omega_bare, gamma=0.0, L_cavity=task.d).omega_lossless
        return jax.lax.scan(step, w0.astype(complex), gammas)[1]

    omegas = jnp.asarray(task.omegas)
    w, residual, w0 = jax.jit(jax.vmap(sweep))(omegas)
    return {
        "rows": _table(
            omega_bare=omegas[:, None], gamma=gammas[None, :], re_omega=w.real, im_omega=w.imag,
            omega_lossless=w0, residual=residual,
        )  # fmt: skip
    }


_mode_profile = jax.jit(cf.cavity_mode_profile, static_argnames=("pol", "parity"))


def _profile(mode: str, omega: float, q: float, z: np.ndarray, task: ModeFrequenciesTask):
    pol, parity = ("TE", TE_MODES[mode]) if mode in TE_MODES else ("TM", TM_MODES[mode])
    with jax.enable_x64():
        return [
            np.asarray(u)
            for u in _mode_profile(
                jnp.asarray(z), omega, q, task.d, 1.0, task.g, task.omega_p, pol=pol, parity=parity
            )
        ]


def _orientation(mode: str, q: float, in_plane: np.ndarray, out_of_plane: np.ndarray) -> int:
    """Overall sign of a mode function, chosen to match the published panels.

    The profiles are sampled at z = (0, 0.125 d, 0.3 d, 1.95 d).
    """
    centre, inner, outer, tail = range(4)
    low = q < 1.0
    if mode in ("AS1", "AS2"):
        value = out_of_plane[centre]
    elif mode == "TM2":
        value = out_of_plane[tail]
    elif mode == "TM1":
        value = in_plane[outer] if low else out_of_plane[centre]
    elif mode == "RTM1":
        value = in_plane[inner] if low else out_of_plane[centre]
    elif mode in ("RTM2", "RTE2"):
        value = -in_plane[centre]
    elif mode in ("RTM0", "RTM4", "TE0", "RTE0", "RTE4"):
        value = in_plane[centre]
    elif mode == "RTE3":
        value = -in_plane[inner]
    else:  # SS, RTM3, RTM5, TE1, RTE1, RTE5
        value = in_plane[inner]
    return -1 if value < 0 else 1


def _run_fig9_11_modes(task: ModeFrequenciesTask) -> dict[str, Any]:
    p = cf.ashida_default_params(g=task.g, omega_p=task.omega_p)
    q = jnp.asarray(task.q_values)
    bands = _band_columns(jax.jit(lambda q: cf.cavity_band_structure(p, q, L_cavity=task.d, omega_eff=1.0))(q))
    probe = np.array([0.0, 0.125, 0.3, 1.95]) * task.d
    rows = []
    for i, q_val in enumerate(task.q_values):
        for mode in (*TM_MODES, *TE_MODES):
            omega = float(bands[mode.lower()][i])
            sign = _orientation(mode, q_val, *_profile(mode, omega, q_val, probe, task))
            rows.append({"q": q_val, "mode": mode, "omega": omega, "sign": sign})
    return {"rows": rows}


def _run_fig12_roton(task: RotonDispersionTask) -> dict[str, Any]:
    p = cf.ashida_default_params(omega_p=task.omega_p)
    q = jnp.linspace(0.05, task.q_max, task.n_q)

    def rtm0(g, q):
        return cf.cavity_polariton_dispersion(
            copy.replace(p, g=g), q, n_z=0, omega_eff=1.0, L_cavity=task.d
        ).lower

    def branch(g):
        omega = rtm0(g, q)
        i = jnp.clip(jnp.argmin(omega), 1, task.n_q - 2)
        q_min, _, omega_min = solvers.minimum(
            lambda x: rtm0(g, x[None])[0], q[i - 1], q[i + 1], xtol=1e-9
        )
        return omega, q_min, omega_min, rtm0(g, jnp.zeros(1))[0]

    g = jnp.asarray(task.g_values)
    omega, q_min, omega_min, omega_0 = jax.jit(jax.vmap(branch))(g)
    return {
        "rows": _table(g=g[:, None], q=q[None, :], omega=omega),
        "minima": _table(g=g, q_min=q_min, omega_min=omega_min, omega_q0=omega_0),
    }


def _variational_params(task, **leaves) -> cf.FerroelectricParams:
    return cf.ashida_default_params(
        g=task.g, omega_p=task.omega_p, lambda_c=task.lambda_c,
        unit_cell_volume=task.unit_cell_volume, **leaves,
    )  # fmt: skip


def _run_fig3_8_phase(task: PhaseDiagramTask) -> dict[str, Any]:
    p = _variational_params(task, n_q=task.n_q)

    def r_c(U, omega_p, d):
        return cf.find_critical_tuning(
            copy.replace(p, U=U, omega_p=omega_p), T=1.0, L_cavity=d, r_eff_threshold=task.r_eff_threshold
        ).r_c

    U, d, wp = (jnp.asarray(v) for v in (task.U_values, task.d_values, task.wp_inset))
    slab = jax.jit(jax.vmap(jax.vmap(r_c, (None, None, 0)), (0, 0, None)))
    bulk = jax.jit(jax.vmap(lambda U: r_c(U, p.omega_p, None)))(U)
    cavity = slab(U, jnp.full_like(U, task.omega_p), d)
    inset = slab(jnp.ones_like(wp), wp, jnp.ones(1))[:, 0]
    return {
        "rows": _table(U=U, d=np.inf, r_c=bulk) + _table(U=U[:, None], d=d[None, :], r_c=cavity),
        "wp_rows": _table(d=1.0, omega_p=wp, r_c=inset),
    }


def _landscape_grid(task: FreeEnergyLandscapeTask) -> jax.Array:
    """Logarithmic below r_eff = 1.5 to resolve the minima, linear above."""
    half = task.n_grid // 2
    return jnp.asarray(
        np.unique(
            np.concatenate(
                [np.geomspace(task.r_eff_min, 1.5, half), np.linspace(1.5, task.r_eff_max, task.n_grid - half + 1)]
            )
        )
    )


def _run_fig8_free_energy(task: FreeEnergyLandscapeTask) -> dict[str, Any]:
    p = _variational_params(task, U=task.U, n_q=task.n_q)
    r_eff = _landscape_grid(task)

    def landscape(r, d):
        """Free energy relative to the Gaussian f0 at r_eff = 1, which removes the zero-point offset."""
        p_r = copy.replace(p, r=r)
        f_ref = cf.variational_free_energy(copy.replace(p, r=jnp.ones(()), U=jnp.zeros(())), 1.0, 0.0, 1.0, d)
        state = cf.solve_ferroelectric_self_consistent(p_r, T=1.0, L_cavity=d)
        curve = jax.lax.map(
            lambda x: cf.variational_free_energy(p_r, x, 0.0, 1.0, d), r_eff, batch_size=8
        )
        return curve - f_ref, state.r_eff, state.free_energy - f_ref, state.residual

    slab, bulk = jax.jit(landscape), jax.jit(lambda r: landscape(r, None))
    rows, minima = [], []
    for r in task.r_values:
        for label, d in [*((f"d={d:g}", d) for d in task.d_values), ("bulk", None)]:
            curve, r_star, f_star, residual = bulk(r) if d is None else slab(r, d)
            rows += _table(r=r, geometry=label, r_eff=r_eff, delta_Fv=curve)
            minima += _table(r=r, geometry=label, r_eff_star=r_star, delta_Fv_min=f_star, residual=residual)
    return {"rows": rows, "minima": minima}


def _run_fig14_softening(task: SofteningTask) -> dict[str, Any]:
    p = _variational_params(task, r=task.r, U=task.U, n_q=task.n_q_quad)
    q = jnp.linspace(0.05, task.q_max, task.n_q_disp)

    def softened(d):
        omega_eff = cf.solve_ferroelectric_self_consistent(p, T=1.0, L_cavity=d).omega_eff
        return omega_eff, cf.cavity_polariton_dispersion(p, q, n_z=0, omega_eff=omega_eff, L_cavity=d).lower

    d = jnp.asarray(task.d_values)
    omega_eff, omega = jax.jit(jax.vmap(softened))(d)
    omega_bulk = cf.solve_ferroelectric_self_consistent(p, T=1.0, L_cavity=None).omega_eff
    return {
        "rows": _table(d=d[:, None], q=q[None, :], omega_rtm0=omega),
        "summary": _table(d=np.inf, omega_eff_star=omega_bulk)
        + _table(d=d, omega_eff_star=omega_eff),
    }


STAGES = {
    BulkDispersionTask: _run_fig4_bulk,
    CavityBandsTask: _run_fig6_bands,
    CavityLossTask: _run_fig7_loss,
    ModeFrequenciesTask: _run_fig9_11_modes,
    RotonDispersionTask: _run_fig12_roton,
    PhaseDiagramTask: _run_fig3_8_phase,
    FreeEnergyLandscapeTask: _run_fig8_free_energy,
    SofteningTask: _run_fig14_softening,
}


def _run_cached(task: CavityFerroTask, suite_cfg: SuiteConfig) -> dict[str, Any]:
    tcfg = TaskConfig(task=task, resources=suite_cfg.resources)

    def compute(run: Any) -> dict[str, Any]:
        start = time.perf_counter()
        with jax.enable_x64():
            payload = STAGES[type(task)](task)
        payload["wall_s"] = time.perf_counter() - start
        (run.path / "payload.json").write_text(json.dumps(payload), encoding="utf-8")
        return {"wall_s": payload["wall_s"]}

    run = cache_or_run(tcfg, compute, root=RUNS_ROOT, slug=task.slug, force=suite_cfg.force)
    return json.loads((run.path / "payload.json").read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Figures from the saved tables
# ---------------------------------------------------------------------------


def _save_pdf_and_webp(fig: Any, pdf_name: str, webp_name: str) -> None:
    import matplotlib.pyplot as plt
    from docs.scripts.render_figure import render_figure_to_webp

    pdf_path = BENCH_DIR / pdf_name
    webp_path = ASSETS_DIR / webp_name
    plotting.savepdf(fig, pdf_path)
    plt.close(fig)
    render_figure_to_webp(pdf_path, webp_path, dpi=220, max_width=1500)
    print(f"  saved {pdf_path.name} + {webp_path.relative_to(REPO_ROOT)}", flush=True)


def plot_all_figures() -> None:
    """Draw the ten comparison figures as PDFs and gallery WebPs."""
    import matplotlib.gridspec as gridspec
    import matplotlib.pyplot as plt

    fig4_rows = _read_csv("fig4_bulk_dispersion.csv")
    fig6_rows = _read_csv("fig6_cavity_bands.csv")
    fig7_rows = _read_csv("fig7_cavity_loss.csv")
    fig12_rows = _read_csv("fig12_roton.csv")
    fig12_minima = _read_csv("fig12_minima.csv")
    phase_rows = _read_csv("fig3_8_phase_diagram.csv")
    wp_rows = _read_csv("fig3_wp_inset.csv")
    fv_rows = _read_csv("fig8_free_energy.csv", text=("geometry",))
    fig14_rows = _read_csv("fig14_softening.csv")
    omega_eff = {row["d"]: row["omega_eff_star"] for row in _read_csv("fig14_effective_frequency.csv")}
    mode_rows = {
        (row["mode"], row["q"]): row for row in _read_csv("fig9_11_mode_frequencies.csv", text=("mode",))
    }
    mode_task = ModeFrequenciesTask()
    q_of = dict(zip(("low", "high"), mode_task.q_values, strict=True))
    zs = np.linspace(-2.0, 2.0, 801)

    def profile(mode: str, q_tag: str, z: np.ndarray = zs):
        row = mode_rows[mode, q_of[q_tag]]
        return [row["sign"] * u for u in _profile(mode, row["omega"], row["q"], z, mode_task)]

    # ------------------------------------------------------------------
    # 1. Fig. 3 — Bulk vs. cavity dispersions & (r, d) / (r, omega_p) phase diagram
    # ------------------------------------------------------------------
    with plotting.style():
        fig = plt.figure(figsize=(6.4, 7.6), constrained_layout=False)
        gs = gridspec.GridSpec(
            2, 2, height_ratios=[1.0, 2.05], hspace=0.25, wspace=0.22,
            left=0.11, right=0.97, top=0.95, bottom=0.07, figure=fig,
        )
        ax_a = fig.add_subplot(gs[0, 0])
        ax_b = fig.add_subplot(gs[0, 1])
        ax_c = fig.add_subplot(gs[1, :])

        # (a) Bulk phonon-polariton dispersion
        ks = np.array([r["k"] for r in fig4_rows])
        w_lo = np.array([r["omega_lower"] for r in fig4_rows])
        w_up = np.array([r["omega_upper"] for r in fig4_rows])
        ax_a.plot(ks, w_lo, "-", color=plotting.INK, lw=1.4)
        ax_a.plot(ks, w_up, "-", color=plotting.INK, lw=1.4)
        ax_a.axhline(1.0, color=plotting.GRAY, ls="--", lw=0.85)
        ax_a.plot(ks, ks, ":", color=plotting.GRAY, lw=0.85)
        ax_a.set_xlim(0.0, 5.5)
        ax_a.set_ylim(0.0, 6.2)
        ax_a.set_yticks([1.0])
        ax_a.set_yticklabels([r"$\Omega$"])
        ax_a.set_xticks([])
        ax_a.set_xlabel(r"$k$")
        ax_a.set_ylabel(r"$\omega$")
        ax_a.set_title("(a) Bulk", fontsize=10.0)

        # (b) Cavity configuration: upper SS + softened RTM_0
        qs = np.array([r["q"] for r in fig6_rows])
        w_ss = np.array([r["ss"] for r in fig6_rows])
        w_rtm0 = np.array([r["rtm0"] for r in fig6_rows])
        p_soft = cf.ashida_default_params(r=0.09, g=3.5, omega_p=5.0)
        w_rtm0_soft = np.asarray(
            cf.cavity_polariton_dispersion(
                p_soft, jnp.asarray(qs), n_z=0, omega_eff=0.30, L_cavity=1.0, pol="TM", parity=1
            ).lower,
            dtype=float,
        )
        ax_b.plot(qs, w_ss, "-", color=plotting.BLUE, lw=1.4, label=r"$\mathrm{SS}$")
        ax_b.plot(qs, w_rtm0, "--", color=plotting.RUST, lw=1.25, label=r"$\mathrm{RTM}_0$ (bare)")
        ax_b.plot(qs, w_rtm0_soft, "-", color=plotting.RUST, lw=1.45, label=r"$\mathrm{RTM}_0$ (soft)")
        ax_b.axhline(1.0, color=plotting.GRAY, ls="--", lw=0.85)
        ax_b.annotate(
            "",
            xy=(1.2, 0.18),
            xytext=(1.2, 1.02),
            arrowprops={"arrowstyle": "-|>", "color": plotting.INK, "lw": 1.3},
        )
        ax_b.set_xlim(0.0, 5.5)
        ax_b.set_ylim(0.0, 6.2)
        ax_b.set_yticks([])
        ax_b.set_xticks([])
        ax_b.set_xlabel(r"$q$")
        ax_b.set_ylabel(r"$\omega$")
        ax_b.set_title("(b) Cavity configuration", fontsize=10.0)
        ax_b.legend(loc="upper right", fontsize=7.0, frameon=False)

        # (c) Phase diagram (r, d) at U = 1
        u1 = [r for r in phase_rows if abs(r["U"] - 1.0) < 1e-9]
        rc_bulk = [r["r_c"] for r in u1 if not np.isfinite(r["d"])][0]
        curve = sorted([r for r in u1 if np.isfinite(r["d"])], key=lambda x: x["d"])
        markers = [r for r in curve if r["d"] in (1.0, 2.0, 3.0, 4.0, 5.0)]

        d_c = np.array([r["d"] for r in curve])
        r_c = np.array([r["r_c"] for r in curve])
        d_shade = np.concatenate([[0.0], d_c, [5.7]])
        r_shade = np.concatenate([[r_c[0]], r_c, [r_c[-1]]])
        ax_c.fill_betweenx(d_shade, -255.0, r_shade, color=plotting.BLUE, alpha=0.10, lw=0)
        ax_c.fill_betweenx(d_shade, r_shade, 110.0, color=plotting.RUST, alpha=0.07, lw=0)
        ax_c.plot(r_c, d_c, ":", color=plotting.TEAL, lw=1.15, alpha=0.85)
        ax_c.axvline(rc_bulk, color=plotting.INK, ls="--", lw=1.2, label=rf"Bulk $r_c = {rc_bulk:.1f}$")
        ax_c.plot(
            [r["r_c"] for r in markers],
            [r["d"] for r in markers],
            "o",
            color=plotting.TEAL,
            mfc="#8FD3C5",
            mec=plotting.TEAL,
            mew=1.4,
            ms=6.5,
            zorder=5,
            label=r"Cavity ($d = 1\text{–}5$)",
        )
        ax_c.annotate(
            "",
            xy=(-95.0, 1.05),
            xytext=(-95.0, 4.75),
            arrowprops={"arrowstyle": "-|>", "color": plotting.INK, "lw": 1.3},
        )
        ax_c.text(-210.0, 1.3, "FE", fontsize=13, fontweight="bold", color=plotting.INK)
        ax_c.text(28.0, 1.3, "PE", fontsize=13, fontweight="bold", color=plotting.INK)
        ax_c.set_xlim(-255.0, 110.0)
        ax_c.set_ylim(0.0, 5.7)
        ax_c.set_xlabel(r"Order tuning parameter $r$")
        ax_c.set_ylabel(r"Dielectric thickness $d$")
        ax_c.set_title(r"(c) Cavity-enhanced ferroelectric phase diagram ($U = 1, \omega_p = 5$)", fontsize=9.8)
        ax_c.legend(loc="lower left", fontsize=7.8, frameon=False)

        # Inset: (r, omega_p) at d = 1
        ax_in = ax_c.inset_axes([0.63, 0.36, 0.33, 0.58])
        wps = np.array([r["omega_p"] for r in wp_rows])
        rcs_wp = np.array([r["r_c"] for r in wp_rows])
        wp_shade = np.concatenate([[3.5], wps, [26.8]])
        rc_wp_shade = np.concatenate([[rcs_wp[0]], rcs_wp, [rcs_wp[-1]]])
        ax_in.fill_betweenx(wp_shade, -100.0, rc_wp_shade, color=plotting.BLUE, alpha=0.10, lw=0)
        ax_in.fill_betweenx(wp_shade, rc_wp_shade, 0.0, color=plotting.RUST, alpha=0.07, lw=0)
        ax_in.plot(rcs_wp, wps, ":", color=plotting.TEAL, lw=1.0)
        ax_in.plot(
            rcs_wp,
            wps,
            "o",
            color=plotting.TEAL,
            mfc="#8FD3C5",
            mec=plotting.TEAL,
            mew=1.2,
            ms=5.2,
            zorder=5,
        )
        ax_in.text(0.08, 0.88, r"$d = 1$", transform=ax_in.transAxes, fontsize=8.5, color=plotting.INK)
        ax_in.set_xlim(-100.0, 0.0)
        ax_in.set_ylim(3.5, 26.8)
        ax_in.set_yticks([5, 10, 15, 20, 25])
        ax_in.set_xlabel(r"$r$", fontsize=8.0)
        ax_in.set_ylabel(r"$\omega_p$", fontsize=8.0)
        ax_in.spines["top"].set_visible(True)
        ax_in.spines["right"].set_visible(True)
        _save_pdf_and_webp(fig, "repro_2003_fig3.pdf", "repro_2003_fig3.webp")

    # ------------------------------------------------------------------
    # 2. Fig. 4 — Bulk phonon-polariton dispersion
    # ------------------------------------------------------------------
    with plotting.style():
        fig, ax = plt.subplots(figsize=(4.4, 4.1))
        ks = np.array([r["k"] for r in fig4_rows])
        ax.plot(ks, [r["omega_upper"] for r in fig4_rows], "-", color=plotting.INK, lw=1.45, label=r"$\omega_{\mathbf{k}\pm}$ (transverse)")
        ax.plot(ks, [r["omega_lower"] for r in fig4_rows], "-", color=plotting.INK, lw=1.45)
        ax.plot(ks, [r["omega_longitudinal"] for r in fig4_rows], "-", color=plotting.BLUE, lw=1.35, label=r"$\Omega^{\parallel} = \sqrt{\Omega^2 + g^2}$")
        ax.axhline(1.0, color=plotting.GRAY, ls="--", lw=0.95, label=r"Bare phonon $\Omega$")
        ax.plot(ks, ks, ":", color=plotting.GRAY, lw=1.0, label=r"Light cone $c k$")
        ax.set_xlim(0.0, 7.0)
        ax.set_ylim(0.0, 7.0)
        ax.set_xlabel(r"$k\;[\Omega / c]$")
        ax.set_ylabel(r"$\omega\;[\Omega]$")
        ax.set_title(r"Bulk phonon–polariton dispersions ($g = 3.5\,\Omega$)", fontsize=9.6)
        ax.legend(loc="upper left", fontsize=7.6, frameon=True, framealpha=0.9, edgecolor="none")
        _save_pdf_and_webp(fig, "repro_2003_fig4.pdf", "repro_2003_fig4.webp")

    # ------------------------------------------------------------------
    # 3. Fig. 6 — 6-panel cavity polariton bands across all (Lambda, P) sectors
    # ------------------------------------------------------------------
    with plotting.style():
        fig, axes = plt.subplots(2, 3, figsize=(10.2, 6.4))
        (a, b, c_ax), (d_ax, e_ax, f_ax) = axes
        qs = np.array([r["q"] for r in fig6_rows])
        b_lo = np.array([r["bulk_lower"] for r in fig6_rows])
        b_up = np.array([r["bulk_upper"] for r in fig6_rows])

        def _plot_bulk_ref(ax_obj: Any, include_up: bool = True) -> None:
            ax_obj.plot(qs, b_lo, ":", color=plotting.INK, lw=0.95)
            if include_up:
                ax_obj.plot(qs, b_up, ":", color=plotting.INK, lw=0.95)

        # (a) (TM, +), (L, ±)
        a.plot(qs, [r["tm2"] for r in fig6_rows], "-", color=plotting.PLUM, lw=1.25)
        a.plot(qs, [r["ss"] for r in fig6_rows], "-", color=plotting.RUST, lw=1.45)
        a.plot(qs, [r["longitudinal"] for r in fig6_rows], "-", color=plotting.PLUM, lw=1.15)
        a.plot(qs, [r["rtm0"] for r in fig6_rows], "-", color=plotting.RUST, lw=1.45)
        a.plot(qs, [r["rtm2"] for r in fig6_rows], "-", color=plotting.PLUM, lw=1.1)
        a.plot(qs, [r["rtm4"] for r in fig6_rows], "-", color=plotting.PLUM, lw=1.0)
        _plot_bulk_ref(a, True)
        a.text(3.3, 5.7, r"$\mathrm{TM}_2$", fontsize=8.5)
        a.text(3.3, 4.45, r"$\mathrm{SS}\;(=\mathrm{TM}_0)$", fontsize=8.5, color=plotting.RUST)
        a.text(3.3, 3.15, r"$\mathrm{L}_\pm$", fontsize=8.5)
        a.text(3.4, 1.25, r"$\mathrm{RTM}_{n\in\mathrm{even}}$", fontsize=8.2)
        a.set_title(r"(a) $(\mathrm{TM}, +),\;(\mathrm{L}, \pm)$", fontsize=9.4)
        a.set_xlim(0.0, 7.0)
        a.set_ylim(0.0, 7.0)
        a.set_xlabel(r"$q\;[\Omega/c]$")
        a.set_ylabel(r"$\omega\;[\Omega]$")

        # (b) (TM, -)
        b.plot(qs, [r["tm1"] for r in fig6_rows], "-", color=plotting.PLUM, lw=1.25)
        b.plot(qs, [r["as2"] for r in fig6_rows], "-", color=plotting.PLUM, lw=1.25)
        b.plot(qs, [r["as1"] for r in fig6_rows], "-", color=plotting.PLUM, lw=1.25)
        for key in ("rtm1", "rtm3", "rtm5"):
            b.plot(qs, [r[key] for r in fig6_rows], "-", color=plotting.PLUM, lw=1.05)
        _plot_bulk_ref(b, True)
        b.text(3.95, 6.20, r"$\mathrm{TM}_1$", fontsize=8.5)
        b.text(4.6, 4.5, r"$\mathrm{AS}_2$", fontsize=8.5)
        b.text(4.3, 1.25, r"$\mathrm{RTM}_{n\in\mathrm{odd}}$", fontsize=8.2)
        b.text(4.6, 0.28, r"$\mathrm{AS}_1$", fontsize=8.5)
        b.set_title(r"(b) $(\mathrm{TM}, -)$", fontsize=9.4)
        b.set_xlim(0.0, 7.0)
        b.set_ylim(0.0, 7.0)
        b.set_xlabel(r"$q\;[\Omega/c]$")
        b.set_ylabel(r"$\omega\;[\Omega]$")

        # (c) (TE, ±)
        c_ax.plot(qs, [r["te1"] for r in fig6_rows], "-", color=plotting.PLUM, lw=1.25)
        c_ax.plot(qs, [r["te0"] for r in fig6_rows], "-", color=plotting.PLUM, lw=1.25)
        for key in ("rte0", "rte1", "rte2", "rte3", "rte4", "rte5"):
            c_ax.plot(qs, [r[key] for r in fig6_rows], "-", color=plotting.PLUM, lw=1.05)
        _plot_bulk_ref(c_ax, True)
        c_ax.text(0.55, 5.45, r"$\mathrm{TE}_1$", fontsize=8.5)
        c_ax.text(0.55, 4.42, r"$\mathrm{TE}_0$", fontsize=8.5)
        c_ax.text(0.55, 1.35, r"$\mathrm{RTE}_n$", fontsize=8.5)
        c_ax.set_title(r"(c) $(\mathrm{TE}, \pm)$", fontsize=9.4)
        c_ax.set_xlim(0.0, 7.0)
        c_ax.set_ylim(0.0, 7.0)
        c_ax.set_xlabel(r"$q\;[\Omega/c]$")
        c_ax.set_ylabel(r"$\omega\;[\Omega]$")

        # (d) Zoom (TM, +), RTM_{n in even}
        d_ax.plot(qs, [r["rtm0"] for r in fig6_rows], "-", color=plotting.RUST, lw=1.55)
        d_ax.plot(qs, [r["rtm2"] for r in fig6_rows], "-", color=plotting.PLUM, lw=1.25)
        d_ax.plot(qs, [r["rtm4"] for r in fig6_rows], "-", color=plotting.PLUM, lw=1.25)
        _plot_bulk_ref(d_ax, False)
        d_ax.text(0.45, 0.925, r"$\mathrm{RTM}_4$", fontsize=8.5)
        d_ax.text(0.45, 0.855, r"$\mathrm{RTM}_2$", fontsize=8.5)
        d_ax.text(0.45, 0.615, r"$\mathrm{RTM}_0$", fontsize=8.5, color=plotting.RUST)
        d_ax.set_title(r"(d) $(\mathrm{TM}, +),\;\mathrm{RTM}_{n\in\mathrm{even}}$", fontsize=9.4)
        d_ax.set_xlim(0.0, 7.0)
        d_ax.set_ylim(0.50, 1.005)
        d_ax.set_xlabel(r"$q\;[\Omega/c]$")
        d_ax.set_ylabel(r"$\omega\;[\Omega]$")

        # (e) Zoom (TM, -), RTM_{n in odd}
        e_ax.plot(qs, [r["rtm1"] for r in fig6_rows], "-", color=plotting.PLUM, lw=1.35)
        e_ax.plot(qs, [r["rtm3"] for r in fig6_rows], "-", color=plotting.PLUM, lw=1.25)
        e_ax.plot(qs, [r["rtm5"] for r in fig6_rows], "-", color=plotting.PLUM, lw=1.25)
        _plot_bulk_ref(e_ax, False)
        e_ax.text(0.45, 0.955, r"$\mathrm{RTM}_5$", fontsize=8.5)
        e_ax.text(0.45, 0.912, r"$\mathrm{RTM}_3$", fontsize=8.5)
        e_ax.text(0.45, 0.768, r"$\mathrm{RTM}_1$", fontsize=8.5)
        e_ax.set_title(r"(e) $(\mathrm{TM}, -),\;\mathrm{RTM}_{n\in\mathrm{odd}}$", fontsize=9.4)
        e_ax.set_xlim(0.0, 7.0)
        e_ax.set_ylim(0.68, 1.02)
        e_ax.set_xlabel(r"$q\;[\Omega/c]$")
        e_ax.set_ylabel(r"$\omega\;[\Omega]$")

        # (f) Zoom (TE, ±), RTE_n
        for key in ("rte0", "rte1", "rte2", "rte3", "rte4", "rte5"):
            f_ax.plot(qs, [r[key] for r in fig6_rows], "-", color=plotting.PLUM, lw=1.25)
        _plot_bulk_ref(f_ax, False)
        f_ax.text(0.35, 0.855, r"$\mathrm{RTE}_2$", fontsize=8.4)
        f_ax.text(0.35, 0.745, r"$\mathrm{RTE}_1$", fontsize=8.4)
        f_ax.text(0.35, 0.498, r"$\mathrm{RTE}_0$", fontsize=8.4)
        f_ax.set_title(r"(f) $(\mathrm{TE}, \pm),\;\mathrm{RTE}_n$", fontsize=9.4)
        f_ax.set_xlim(0.0, 7.0)
        f_ax.set_ylim(0.47, 1.025)
        f_ax.set_xlabel(r"$q\;[\Omega/c]$")
        f_ax.set_ylabel(r"$\omega\;[\Omega]$")

        _save_pdf_and_webp(fig, "repro_2003_fig6.pdf", "repro_2003_fig6.webp")

    # ------------------------------------------------------------------
    # 4. Fig. 7 (fig_app_loss.pdf) — Drude lossy cavity complex RTM_0(q=0)
    # ------------------------------------------------------------------
    with plotting.style():
        fig, (ax_re, ax_im) = plt.subplots(1, 2, figsize=(7.6, 3.6))
        om_styles = [
            (1.0, plotting.BLUE, r"$\Omega = 1$"),
            (0.5, plotting.PLUM, r"$\Omega = 0.5$"),
            (0.1, plotting.TEAL, r"$\Omega = 0.1$"),
            (0.01, plotting.RUST, r"$\Omega = 0.01$"),
        ]
        for om_val, col, lbl in om_styles:
            sub = [r for r in fig7_rows if abs(r["omega_bare"] - om_val) < 1e-9]
            gs_v = [r["gamma"] for r in sub]
            ax_re.plot(gs_v, [r["re_omega"] for r in sub], "-", color=col, lw=1.45, label=lbl)
            ax_im.plot(gs_v, [r["im_omega"] for r in sub], "-", color=col, lw=1.45, label=lbl)

        ax_re.annotate(
            "",
            xy=(0.48, 0.03),
            xytext=(0.70, 0.48),
            arrowprops={"arrowstyle": "-|>", "color": plotting.INK, "lw": 1.25},
        )
        ax_re.text(0.18, 0.42, r"$\Omega$ decrease", fontsize=8.8)
        ax_re.set_xlim(0.0, 1.02)
        ax_re.set_ylim(-0.02, 0.58)
        ax_re.set_xlabel(r"Loss rate $\gamma$")
        ax_re.set_ylabel(r"$\mathrm{Re}[\omega(q=0)]$")
        ax_re.set_title(r"(a) $\mathrm{RTM}_0$ real frequency", fontsize=9.6)
        ax_re.legend(loc="upper right", bbox_to_anchor=(0.99, 0.85), fontsize=7.6, frameon=False)

        ax_im.annotate(
            "",
            xy=(0.76, -0.004),
            xytext=(0.56, -0.055),
            arrowprops={"arrowstyle": "-|>", "color": plotting.INK, "lw": 1.25},
        )
        ax_im.text(0.06, -0.052, r"$\Omega$ decrease", fontsize=8.8)
        ax_im.set_xlim(0.0, 1.02)
        ax_im.set_ylim(-0.082, 0.004)
        ax_im.set_xlabel(r"Loss rate $\gamma$")
        ax_im.set_ylabel(r"$\mathrm{Im}[\omega(q=0)]$")
        ax_im.set_title(r"(b) $\mathrm{RTM}_0$ damping rate", fontsize=9.6)
        _save_pdf_and_webp(fig, "repro_2003_fig7_loss.pdf", "repro_2003_fig7_loss.webp")

    # ------------------------------------------------------------------
    # 5. Fig. 8 (fig9.pdf) — Variational free-energy landscapes & U=1,2,3 phase diagrams
    # ------------------------------------------------------------------
    with plotting.style():
        fig = plt.figure(figsize=(5.4, 9.6))
        outer = gridspec.GridSpec(2, 1, height_ratios=[1.25, 1.0], hspace=0.26, figure=fig)
        gs_a = gridspec.GridSpecFromSubplotSpec(3, 1, subplot_spec=outer[0], hspace=0.10)
        gs_b = gridspec.GridSpecFromSubplotSpec(3, 1, subplot_spec=outer[1], hspace=0.08)

        geom_styles = [
            ("d=1", plotting.RUST, r"$d = 1$"),
            ("d=3", plotting.BLUE, r"$d = 3$"),
            ("bulk", plotting.TEAL, r"Bulk"),
        ]
        for idx, r_val in enumerate((-20.0, -40.0, -60.0)):
            ax = fig.add_subplot(gs_a[idx])
            sub_r = [row for row in fv_rows if abs(row["r"] - r_val) < 1e-9]
            ymins = []
            for g_key, col, lbl in geom_styles:
                sub = [row for row in sub_r if row["geometry"] == g_key]
                xs = np.array([row["r_eff"] for row in sub])
                ys = np.array([row["delta_Fv"] for row in sub])
                ymins.append(float(np.min(ys)))
                ax.plot(xs, ys, "-", color=col, lw=1.4, label=lbl if idx == 0 else None)
                imin = int(np.argmin(ys))
                ax.plot([xs[imin]], [ys[imin]], "o", color=col, ms=3.8, zorder=5)
            y_lo = min(ymins)
            span = max(abs(y_lo) * 0.45, 22.0)
            ax.set_xlim(0.05, 4.0)
            ax.set_ylim(y_lo - 0.10 * span, y_lo + span)
            ax.text(0.81, 0.80, rf"$r = {int(r_val)}$", transform=ax.transAxes, fontsize=9.0)
            if idx == 0:
                ax.set_title(r"(a) Variational free energy $\Delta F_v(r_{\mathrm{eff}})$", fontsize=9.6)
                ax.legend(loc="upper center", ncol=3, fontsize=7.8, frameon=False)
                ax.annotate(
                    r"$d$ decrease",
                    xy=(1.02, y_lo + 0.16 * span),
                    xytext=(2.30, y_lo + 0.62 * span),
                    arrowprops={"arrowstyle": "-|>", "color": plotting.INK, "lw": 1.15},
                    fontsize=8.2,
                )
            if idx == 1:
                ax.set_ylabel(r"$\Delta F_v = F_v - F_0^{\mathrm{ref}}$")
            if idx < 2:
                ax.set_xticklabels([])
            else:
                ax.set_xlabel(r"$r_{\mathrm{eff}}$")

        for idx, U_val in enumerate((1.0, 2.0, 3.0)):
            ax = fig.add_subplot(gs_b[idx])
            sub_u = [row for row in phase_rows if abs(row["U"] - U_val) < 1e-9]
            rc_bulk = [row["r_c"] for row in sub_u if not np.isfinite(row["d"])][0]
            curve = sorted([row for row in sub_u if np.isfinite(row["d"])], key=lambda x: x["d"])
            markers = [row for row in curve if row["d"] in (1.0, 2.0, 3.0, 4.0, 5.0)]

            ax.axvline(rc_bulk, color=plotting.INK, ls="--", lw=1.2)
            ax.axvline(0.0, color=plotting.RUST, ls="--", lw=1.0)
            ax.plot([row["r_c"] for row in curve], [row["d"] for row in curve], ":", color=plotting.TEAL, lw=1.2)
            ax.plot(
                [row["r_c"] for row in markers],
                [row["d"] for row in markers],
                "o",
                color=plotting.TEAL,
                mfc="#8FD3C5",
                mec=plotting.TEAL,
                mew=1.2,
                ms=5.2,
                zorder=5,
            )
            fe_x_positions = {1.0: -290.0, 2.0: -385.0, 3.0: -420.0}
            ax.text(0.10, 0.75, rf"$U = {int(U_val)}$", transform=ax.transAxes, fontsize=9.2)
            ax.text(fe_x_positions[U_val], 2.5, "FE", fontsize=9.5, fontweight="bold")
            ax.text(-35.0, 2.5, "PE", fontsize=9.5, fontweight="bold")
            ax.set_xlim(-535.0, 15.0)
            ax.set_ylim(0.0, 5.7)
            ax.set_yticks([0, 1, 2, 3, 4, 5])
            if idx == 0:
                ax.set_title(r"(b) Phase diagrams for $U = 1, 2, 3$ ($\omega_p = 5$)", fontsize=9.6)
            if idx == 1:
                ax.set_ylabel(r"Dielectric thickness $d$")
            if idx < 2:
                ax.set_xticklabels([])
            else:
                ax.set_xlabel(r"Order tuning parameter $r$")

        _save_pdf_and_webp(fig, "repro_2003_fig8_variational.pdf", "repro_2003_fig8_variational.webp")

    # ------------------------------------------------------------------
    # 6. Fig. 9 (figapp1.pdf) — TM spatial mode profiles (low q & high q)
    # ------------------------------------------------------------------
    with plotting.style():
        fig, axes = plt.subplots(5, 4, figsize=(11.4, 5.8), sharex=True)
        col_specs = [
            ("low", ["TM2", "TM1", "SS", "AS2", "AS1"], r"low $q = 0.1$"),
            ("high", ["TM2", "TM1", "SS", "AS2", "AS1"], r"high $q = 7$"),
            ("low", ["RTM5", "RTM4", "RTM3", "RTM2", "RTM1"], r"low $q = 0.1$"),
            ("high", ["RTM5", "RTM4", "RTM3", "RTM2", "RTM1"], r"high $q = 7$"),
        ]
        pretty_tm = {
            "TM2": r"$\mathrm{TM}_2$",
            "TM1": r"$\mathrm{TM}_1$",
            "SS": r"$\mathrm{SS}\;(=\mathrm{TM}_0)$",
            "AS2": r"$\mathrm{AS}_2$",
            "AS1": r"$\mathrm{AS}_1$",
            "RTM5": r"$\mathrm{RTM}_5$",
            "RTM4": r"$\mathrm{RTM}_4$",
            "RTM3": r"$\mathrm{RTM}_3$",
            "RTM2": r"$\mathrm{RTM}_2$",
            "RTM1": r"$\mathrm{RTM}_1$",
        }
        for col_i, (q_tag, modes, col_title) in enumerate(col_specs):
            for row_i, m_name in enumerate(modes):
                ax = axes[row_i, col_i]
                ux, iuz = profile(m_name, q_tag)
                # Break iuz across interfaces z = ±0.5 where Ez jumps across dielectric step
                mask_l = zs < -0.5
                mask_c = (zs >= -0.5) & (zs <= 0.5)
                mask_r = zs > 0.5
                ax.axhline(0.0, color=plotting.GRAY, lw=0.5, alpha=0.55)
                ax.axvline(-0.5, color=plotting.INK, ls="--", lw=0.75)
                ax.axvline(0.5, color=plotting.INK, ls="--", lw=0.75)
                ax.plot(zs, ux, "-", color=plotting.RUST, lw=1.15, label="in-plane" if row_i == 0 else None)
                ax.plot(zs[mask_l], iuz[mask_l], "-", color=plotting.BLUE, lw=1.05, label="out-of-plane" if row_i == 0 else None)
                ax.plot(zs[mask_c], iuz[mask_c], "-", color=plotting.BLUE, lw=1.05)
                ax.plot(zs[mask_r], iuz[mask_r], "-", color=plotting.BLUE, lw=1.05)
                ax.set_xlim(-2.0, 2.0)
                ax.set_yticks([])
                lbl_y = 0.72 if (m_name in ("RTM5", "RTM4", "RTM3", "RTM2", "RTM1") or (m_name == "SS" and q_tag == "low")) else 0.12
                ax.text(
                    0.96,
                    lbl_y,
                    pretty_tm[m_name],
                    transform=ax.transAxes,
                    ha="right",
                    fontsize=7.6,
                )
                if row_i == 0:
                    ax.set_title(col_title, fontsize=9.2)
                    ax.legend(loc="upper left", fontsize=6.4, handlelength=1.1, frameon=False)
                if row_i == 2 and col_i == 0:
                    ax.set_ylabel("field [a.u.]")
                if row_i == 4:
                    ax.set_xlabel(r"$z\;[d]$")
        _save_pdf_and_webp(fig, "repro_2003_fig9_tm_profiles.pdf", "repro_2003_fig9_tm_profiles.webp")

    # ------------------------------------------------------------------
    # 7. Fig. 10 (figapp2.pdf) — TE spatial mode profiles (low q = 0.1)
    # ------------------------------------------------------------------
    with plotting.style():
        fig, axes = plt.subplots(4, 2, figsize=(7.6, 5.2), sharex=True)
        te_cols = [
            ["TE1", "TE0", "RTE5", "RTE4"],
            ["RTE3", "RTE2", "RTE1", "RTE0"],
        ]
        pretty_te = {m: rf"$\mathrm{{{m[:-1]}}}_{m[-1]}$" for m in TE_MODES}
        for col_i, modes in enumerate(te_cols):
            for row_i, m_name in enumerate(modes):
                ax = axes[row_i, col_i]
                uy, _ = profile(m_name, "low")
                ax.axhline(0.0, color=plotting.GRAY, lw=0.5, alpha=0.55)
                ax.axvline(-0.5, color=plotting.INK, ls="--", lw=0.75)
                ax.axvline(0.5, color=plotting.INK, ls="--", lw=0.75)
                ax.plot(zs, uy, "-", color=plotting.RUST, lw=1.25, label="in-plane" if row_i == 0 else None)
                ax.set_xlim(-2.0, 2.0)
                ax.set_yticks([])
                lbl_y_te = 0.16 if m_name == "TE1" else 0.72
                ax.text(0.95, lbl_y_te, pretty_te[m_name], transform=ax.transAxes, ha="right", fontsize=8.4)
                if row_i == 0:
                    ax.legend(loc="upper left", fontsize=7.4, frameon=False)
                if row_i == 1 and col_i == 0:
                    ax.set_ylabel("field [a.u.]")
                if row_i == 3:
                    ax.set_xlabel(r"$z\;[d]$")
        fig.suptitle(r"TE mode spatial profiles ($q = 0.1\,\Omega/c, d = c/\Omega$)", fontsize=10.0)
        _save_pdf_and_webp(fig, "repro_2003_fig10_te_profiles.pdf", "repro_2003_fig10_te_profiles.webp")

    # ------------------------------------------------------------------
    # 8. Fig. 11 (fig7.pdf) — RTM_0 2D electric flux maps & 1D profiles
    # ------------------------------------------------------------------
    with plotting.style():
        fig = plt.figure(figsize=(9.4, 5.4), constrained_layout=False)
        gs = gridspec.GridSpec(
            2, 2, height_ratios=[2.1, 1.0], hspace=0.32, wspace=0.38,
            left=0.07, right=0.93, top=0.93, bottom=0.10, figure=fig,
        )
        for col_i, (tag, title_2d, lbl_1d) in enumerate(
            (
                ("low", r"(a) $\mathrm{RTM}_0$ low $q = 0.1$", "(c)"),
                ("high", r"(b) $\mathrm{RTM}_0$ high $q = 7$", "(d)"),
            )
        ):
            ax_2d = fig.add_subplot(gs[0, col_i])
            # E = Re[i exp(iqx) u(z)], on a mesh in (q x, z)
            qx = np.linspace(-2.0 * np.pi, 2.0 * np.pi, 161)
            z_arr = np.linspace(-1.0, 1.0, 121)
            ux_2d, iuz_2d = profile("RTM0", tag, z_arr)
            Ex = -np.sin(qx)[None, :] * ux_2d[:, None]
            Ez = np.cos(qx)[None, :] * iuz_2d[:, None]
            # Use shared signed color map anchored at zero for out-of-plane E_z
            sc = plotting.signed_colors()
            im = ax_2d.pcolormesh(qx, z_arr, Ez, shading="gouraud", **sc)
            ax_2d.streamplot(
                qx,
                z_arr,
                Ex,
                Ez,
                color=plotting.INK,
                linewidth=0.8,
                density=0.95,
                arrowsize=0.8,
            )
            ax_2d.axhline(0.5, color=plotting.INK, lw=2.6)
            ax_2d.axhline(-0.5, color=plotting.INK, lw=2.6)
            ax_2d.set_xlim(-2.0 * np.pi, 2.0 * np.pi)
            ax_2d.set_ylim(-1.0, 1.0)
            ax_2d.set_xlabel(r"$x\;[1/q]$")
            ax_2d.set_ylabel(r"$z\;[d]$")
            ax_2d.set_title(title_2d, fontsize=9.8)
            cbar = fig.colorbar(im, ax=ax_2d, fraction=0.042, pad=0.02)
            cbar.ax.tick_params(labelsize=7.0)
            cbar.set_label(r"$E_z$", fontsize=8.0)

            ax_1d = fig.add_subplot(gs[1, col_i])
            ux, iuz = profile("RTM0", tag)
            mask_l = zs < -0.5
            mask_c = (zs >= -0.5) & (zs <= 0.5)
            mask_r = zs > 0.5
            ax_1d.axhline(0.0, color=plotting.GRAY, lw=0.5, alpha=0.55)
            ax_1d.axvline(-0.5, color=plotting.INK, ls="--", lw=0.8)
            ax_1d.axvline(0.5, color=plotting.INK, ls="--", lw=0.8)
            ax_1d.plot(zs, ux, "-", color=plotting.RUST, lw=1.35, label="in-plane")
            ax_1d.plot(zs[mask_l], iuz[mask_l], "-", color=plotting.BLUE, lw=1.2, label="out-of-plane")
            ax_1d.plot(zs[mask_c], iuz[mask_c], "-", color=plotting.BLUE, lw=1.2)
            ax_1d.plot(zs[mask_r], iuz[mask_r], "-", color=plotting.BLUE, lw=1.2)
            ax_1d.set_xlim(-2.0, 2.0)
            ax_1d.set_yticks([])
            ax_1d.set_xlabel(r"$z\;[d]$")
            if col_i == 0:
                ax_1d.set_ylabel("field [a.u.]")
            ax_1d.set_title(f"{lbl_1d} 1D spatial profile", fontsize=9.2)
            ax_1d.legend(loc="upper left" if col_i == 0 else "lower left", fontsize=7.2, frameon=False)
        _save_pdf_and_webp(fig, "repro_2003_fig11_rtm0_fields.pdf", "repro_2003_fig11_rtm0_fields.webp")

    # ------------------------------------------------------------------
    # 9. Fig. 12 (fig8.pdf) — RTM_0 roton dispersion at omega_p = 2
    # ------------------------------------------------------------------
    with plotting.style():
        fig, axes = plt.subplots(3, 1, figsize=(4.6, 5.8), sharex=True)
        for idx, g_val in enumerate((0.5, 1.5, 4.0)):
            ax = axes[idx]
            sub = [r for r in fig12_rows if abs(r["g"] - g_val) < 1e-9]
            qs = np.array([r["q"] for r in sub])
            ws = np.array([r["omega"] for r in sub])
            q_min, w_min = next((m["q_min"], m["omega_min"]) for m in fig12_minima if m["g"] == g_val)
            ax.plot(qs, ws, "-", color=plotting.PLUM, lw=1.55)
            ax.plot([q_min], [w_min], "o", color=plotting.RUST, ms=4.5, zorder=5)
            span = float(np.max(ws) - np.min(ws))
            ax.annotate(
                rf"$q^* = {q_min:.2f},\;\omega_{{\min}} = {w_min:.4f}$",
                xy=(q_min, w_min),
                xytext=(max(q_min + 1.15, 2.55), w_min + 0.03 * span),
                arrowprops={"arrowstyle": "->", "color": plotting.GRAY, "lw": 0.9},
                fontsize=7.8,
                color=plotting.INK,
                ha="left",
                va="bottom",
            )
            g_str = f"{g_val:g}"
            ax.text(0.06, 0.80, rf"$g / \Omega = {g_str}$", transform=ax.transAxes, fontsize=9.2)
            ax.set_xlim(0.0, 5.0)
            if idx == 0:
                ax.set_title(r"$\mathrm{RTM}_0$ roton dispersion ($d = c/\Omega, \omega_p = 2\,\Omega$)", fontsize=9.4)
            if idx == 1:
                ax.set_ylabel(r"$\omega\;[\Omega]$")
        axes[-1].set_xlabel(r"$q\;[\Omega / c]$")
        _save_pdf_and_webp(fig, "repro_2003_fig12_roton.pdf", "repro_2003_fig12_roton.webp")

    # ------------------------------------------------------------------
    # 10. Fig. 14 (fig10.pdf) — Self-consistently softened RTM_0(q) at r = -45
    # ------------------------------------------------------------------
    with plotting.style():
        fig, ax = plt.subplots(figsize=(5.2, 4.1))
        d_styles = [
            (4.0, plotting.PLUM, r"$d = 4$"),
            (3.0, plotting.TEAL, r"$d = 3$"),
            (2.0, plotting.GOLD, r"$d = 2$"),
            (1.0, plotting.RUST, r"$d = 1$"),
        ]
        om_bulk = omega_eff[np.inf]
        ax.axhline(
            om_bulk,
            color=plotting.INK,
            ls="--",
            lw=1.35,
            label=rf"Bulk $\Omega_{{\mathrm{{eff}}}}^* = {om_bulk:.3f}$",
        )
        for d_val, col, lbl in d_styles:
            sub = [r for r in fig14_rows if abs(r["d"] - d_val) < 1e-9]
            om_star = omega_eff[d_val]
            ax.plot(
                [r["q"] for r in sub],
                [r["omega_rtm0"] for r in sub],
                "-",
                color=col,
                lw=1.55,
                label=rf"{lbl} ($\Omega_{{\mathrm{{eff}}}}^* = {om_star:.3f}$)",
            )
        ax.annotate(
            "",
            xy=(5.9, 0.43),
            xytext=(5.9, 0.68),
            arrowprops={"arrowstyle": "-|>", "color": plotting.INK, "lw": 1.25},
        )
        ax.text(4.35, 0.61, r"$d$ decrease", fontsize=8.8)
        ax.set_xlim(0.0, 7.0)
        ax.set_ylim(0.0, 0.92)
        ax.set_xlabel(r"$q$")
        ax.set_ylabel(r"$\omega$")
        ax.set_title(r"Softened $\mathrm{RTM}_0(q)$ mode ($r = -45, U = 1, \omega_p = 5$)", fontsize=9.6)
        ax.legend(loc="lower right", fontsize=7.6, frameon=True, framealpha=0.9, edgecolor="none")
        _save_pdf_and_webp(fig, "repro_2003_fig14_softening.pdf", "repro_2003_fig14_softening.webp")


# ---------------------------------------------------------------------------
# Suite orchestrator (tyro CLI via gaussianx.experiment.run_cli)
# ---------------------------------------------------------------------------


def run_suite(cfg: SuiteConfig) -> None:
    start = time.perf_counter()
    stages = {
        "dispersion": (
            ("Fig. 4 (bulk dispersion)", BulkDispersionTask(), {"rows": "fig4_bulk_dispersion.csv"}),
            ("Fig. 6 (cavity bands)", CavityBandsTask(), {"rows": "fig6_cavity_bands.csv"}),
            ("Fig. 7 (Drude loss)", CavityLossTask(), {"rows": "fig7_cavity_loss.csv"}),
            ("Figs. 9-11 (mode frequencies)", ModeFrequenciesTask(), {"rows": "fig9_11_mode_frequencies.csv"}),
            ("Fig. 12 (roton)", RotonDispersionTask(), {"rows": "fig12_roton.csv", "minima": "fig12_minima.csv"}),
        ),
        "variational": (
            ("Figs. 3(c) and 8(b) (phase boundaries)", PhaseDiagramTask(),
             {"rows": "fig3_8_phase_diagram.csv", "wp_rows": "fig3_wp_inset.csv"}),
            ("Fig. 8(a) (free energy)", FreeEnergyLandscapeTask(),
             {"rows": "fig8_free_energy.csv", "minima": "fig8_minima.csv"}),
            ("Fig. 14 (RTM0 softening)", SofteningTask(),
             {"rows": "fig14_softening.csv", "summary": "fig14_effective_frequency.csv"}),
        ),
    }  # fmt: skip
    for suite, tasks in stages.items():
        if cfg.suite not in ("all", suite):
            continue
        for label, task, tables in tasks:
            result = _run_cached(task, cfg)
            for key, name in tables.items():
                _write_csv(name, result[key])
            print(f"{label}: {result['wall_s']:.2f} s", flush=True)
    if cfg.suite in ("all", "plot"):
        with jax.enable_x64():
            plot_all_figures()
    print(f"Finished suite={cfg.suite!r} in {time.perf_counter() - start:.1f} s.", flush=True)


if __name__ == "__main__":
    run_cli(SuiteConfig, run_suite)
