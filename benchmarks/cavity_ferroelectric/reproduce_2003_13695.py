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
import json
import math
from pathlib import Path
import time
from typing import Any, Literal

import jax
import jax.numpy as jnp
import numpy as np

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parents[1]
ASSETS_DIR = REPO_ROOT / "docs" / "assets" / "benchmarks" / "ashida_2020_cavity_ferroelectric"
RUNS_ROOT = BENCH_DIR / "runs"

from gaussianx import plotting, solvers
from gaussianx.experiment import Choice, Config, Resources, cache_or_run, read_rows, run_cli, write_rows
from gaussianx.models import cavity_ferroelectric as cf

# The paper gives neither the unit-cell volume nor the value of r_eff at which a
# boundary is drawn. These two inputs are chosen so that the bulk boundary at
# U = 1 falls at the published r = -164.9; they are not independent results.
UNIT_CELL_VOLUME = 2.021589e-4
R_EFF_THRESHOLD = 0.17

# The modes of Figs. 9-11, with the names of Table I of the paper.
TM_MODES = ("TM2", "TM1", "SS", "AS2", "AS1", "RTM5", "RTM4", "RTM3", "RTM2", "RTM1", "RTM0")
TE_MODES = ("TE1", "TE0", "RTE5", "RTE4", "RTE3", "RTE2", "RTE1", "RTE0")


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
    formatted = [{k: f"{v:.10g}" if isinstance(v, float) else v for k, v in row.items()} for row in rows]
    write_rows(BENCH_DIR / name, formatted, lineterminator="\n")


def _read_csv(name: str, text: str = "") -> dict[str, np.ndarray]:
    """Columns of a table. The column `text` holds strings, the others numbers."""
    rows = read_rows(BENCH_DIR / name, types={text: str}, default=float)
    return {column: np.array([row[column] for row in rows]) for column in rows[0]}


# ---------------------------------------------------------------------------
# Stages
# ---------------------------------------------------------------------------


def _run_fig4_bulk(task: BulkDispersionTask) -> dict[str, Any]:
    k = jnp.linspace(0.0, task.k_max, task.n_k)
    lower, upper, longitudinal = cf.bulk_polaritons(k, 1.0, task.g)
    return {"rows": _table(k=k, omega_lower=lower, omega_upper=upper, omega_longitudinal=longitudinal)}


def _slab(task) -> cf.FerroelectricParams:
    return cf.FerroelectricParams(g=task.g, omega_p=task.omega_p, d=task.d)


def _run_fig6_bands(task: CavityBandsTask) -> dict[str, Any]:
    q = jnp.linspace(0.02, task.q_max, task.n_q)
    resonant = [f"{polarization}{n}" for polarization in ("RTM", "RTE") for n in range(2 * task.n_res_per_parity)]
    modes = (*resonant, "AS1", "SS", "AS2", "TM1", "TM2", "TE0", "TE1")
    bands = dict(zip(map(str.lower, modes), cf.guided_modes(_slab(task), 1.0, q, modes)))
    lower, upper, longitudinal = cf.bulk_polaritons(q, 1.0, task.g)
    return {"rows": _table(q=q, **bands, longitudinal=longitudinal, bulk_lower=lower, bulk_upper=upper)}


def _run_fig7_loss(task: CavityLossTask) -> dict[str, Any]:
    gamma = jnp.linspace(0.0, 1.0, task.n_gamma)
    rows = []
    for Omega in task.omegas:
        lossless = cf.guided_modes(_slab(task), Omega, jnp.zeros(1), ["RTM0"])[0]
        omega, residual = cf.lossy_soft_mode(_slab(task), Omega, gamma)
        rows += _table(
            omega_bare=Omega, gamma=gamma, re_omega=omega.real, im_omega=omega.imag,
            omega_lossless=lossless, residual=residual,
        )  # fmt: skip
    return {"rows": rows}


def _profile(mode: str, omega: float, q: float, z: np.ndarray, task: ModeFrequenciesTask) -> list[np.ndarray]:
    """In-plane and out-of-plane component of a mode function."""
    with jax.enable_x64():
        return [np.asarray(u) for u in cf.mode_profile(_slab(task), 1.0, z, q, omega, mode)]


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
    modes = (*TM_MODES, *TE_MODES)
    omega = np.asarray(cf.guided_modes(_slab(task), 1.0, jnp.asarray(task.q_values), modes))
    probe = np.array([0.0, 0.125, 0.3, 1.95]) * task.d
    rows = []
    for i, q in enumerate(task.q_values):
        for mode, frequency in zip(modes, omega[:, i].tolist(), strict=True):
            sign = _orientation(mode, q, *_profile(mode, frequency, q, probe, task))
            rows.append({"q": q, "mode": mode, "omega": frequency, "sign": sign})
    return {"rows": rows}


def _run_fig12_roton(task: RotonDispersionTask) -> dict[str, Any]:
    q = jnp.linspace(0.05, task.q_max, task.n_q)

    @jax.jit
    @jax.vmap
    def branch(g):
        slab = cf.FerroelectricParams(g=g, omega_p=task.omega_p, d=task.d)

        def rtm0(q):
            return cf.guided_modes(slab, 1.0, q, ["RTM0"])[0]

        omega = rtm0(q)
        i = jnp.clip(jnp.argmin(omega), 1, task.n_q - 2)
        q_min, _, omega_min = solvers.minimum(lambda x: rtm0(x[None])[0], q[i - 1], q[i + 1], xtol=1e-9)
        return omega, q_min, omega_min, rtm0(jnp.zeros(1))[0]

    g = jnp.asarray(task.g_values)
    omega, q_min, omega_min, omega_0 = branch(g)
    return {
        "rows": _table(g=g[:, None], q=q[None, :], omega=omega),
        "minima": _table(g=g, q_min=q_min, omega_min=omega_min, omega_q0=omega_0),
    }


def _interacting(task, **fields) -> cf.FerroelectricParams:
    return cf.FerroelectricParams(
        g=task.g, omega_p=task.omega_p, cutoff=task.lambda_c, cell_volume=task.unit_cell_volume, **fields
    )


def _run_fig3_8_phase(task: PhaseDiagramTask) -> dict[str, Any]:
    p = _interacting(task, n_q=task.n_q)

    def variance(d, omega_p):
        return cf.phonon_variance(copy.replace(p, d=d, omega_p=omega_p), task.r_eff_threshold)

    def r_c(U, variance):
        """Value of r at which the minimum of the free energy lies at the threshold."""
        return task.r_eff_threshold - 4.0 * U * variance

    U, d, wp = (jnp.asarray(v) for v in (task.U_values, task.d_values, task.wp_inset))
    slabs = jax.vmap(variance, (0, None))(d, task.omega_p)
    metals = jax.vmap(variance, (None, 0))(1.0, wp)
    return {
        "rows": _table(U=U, d=np.inf, r_c=r_c(U, variance(None, task.omega_p)))
        + _table(U=U[:, None], d=d[None, :], r_c=r_c(U[:, None], slabs)),
        "wp_rows": _table(d=1.0, omega_p=wp, r_c=r_c(1.0, metals)),
    }


def _landscape_grid(task: FreeEnergyLandscapeTask) -> jax.Array:
    """Logarithmic below r_eff = 1.5 to resolve the minima, linear above."""
    half = task.n_grid // 2
    below = np.geomspace(task.r_eff_min, 1.5, half)
    return jnp.asarray(np.union1d(below, np.linspace(1.5, task.r_eff_max, task.n_grid - half + 1)))


def _run_fig8_free_energy(task: FreeEnergyLandscapeTask) -> dict[str, Any]:
    p = _interacting(task, U=task.U, n_q=task.n_q)
    r_eff = _landscape_grid(task)

    @jax.jit
    def landscape(params):
        """Free energies relative to the Gaussian one at r_eff = 1, which removes the zero-point energy."""
        reference = cf.free_energy(copy.replace(params, r=1.0, U=0.0), 1.0)
        curve = jax.lax.map(lambda x: cf.free_energy(params, x), r_eff, batch_size=8)
        minimum = cf.equilibrium(params)
        return curve - reference, minimum.value, minimum.objective - reference, minimum.residual

    rows, minima = [], []
    for r in task.r_values:
        for label, d in [*((f"d={d:g}", d) for d in task.d_values), ("bulk", None)]:
            curve, r_star, f_star, residual = landscape(copy.replace(p, r=r, d=d))
            rows += _table(r=r, geometry=label, r_eff=r_eff, delta_Fv=curve)
            minima += _table(r=r, geometry=label, r_eff_star=r_star, delta_Fv_min=f_star, residual=residual)
    return {"rows": rows, "minima": minima}


def _run_fig14_softening(task: SofteningTask) -> dict[str, Any]:
    p = _interacting(task, r=task.r, U=task.U, n_q=task.n_q_quad)
    q = jnp.linspace(0.05, task.q_max, task.n_q_disp)

    def effective_frequency(d):
        return math.sqrt(cf.equilibrium(copy.replace(p, d=d)).checked().value)

    rows, summary = [], _table(d=np.inf, omega_eff_star=effective_frequency(None))
    for d in task.d_values:
        omega_eff = effective_frequency(d)
        summary += _table(d=d, omega_eff_star=omega_eff)
        rows += _table(d=d, q=q, omega_rtm0=cf.guided_modes(copy.replace(p, d=d), omega_eff, q, ["RTM0"])[0])
    return {"rows": rows, "summary": summary}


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


def _save(fig: Any, name: str) -> None:
    webp = ASSETS_DIR / f"repro_2003_{name}.webp"
    plotting.savefig(fig, BENCH_DIR / f"repro_2003_{name}.pdf", webp=webp, dpi=220, max_width=1500, close=True)
    print(f"  saved repro_2003_{name}.pdf + {webp.relative_to(REPO_ROOT)}", flush=True)


def _arrow(ax: Any, start: tuple[float, float], end: tuple[float, float], lw: float = 1.25) -> None:
    ax.annotate("", xy=end, xytext=start, arrowprops={"arrowstyle": "-|>", "color": plotting.INK, "lw": lw})


def _boundary(phase: dict[str, np.ndarray], U: float):
    """Bulk value of r_c, then the thicknesses d and the values of r_c of the slabs in the order of d."""
    rows = phase["U"] == U
    order = np.argsort(phase["d"][rows])
    d, r_c = phase["d"][rows][order], phase["r_c"][rows][order]
    return r_c[-1], d[:-1], r_c[:-1]


def _markers(ax: Any, r_c: np.ndarray, y: np.ndarray, **style: Any) -> None:
    ax.plot(r_c, y, "o", color=plotting.TEAL, mfc="#8FD3C5", mec=plotting.TEAL, zorder=5, **style)


def _plot_profile(ax: Any, z: np.ndarray, profile, lw: tuple[float, float], labels: bool = True) -> None:
    """In-plane and out-of-plane field of a mode. The latter jumps at the interfaces."""
    in_plane, out_of_plane = profile
    ax.axhline(0.0, color=plotting.GRAY, lw=0.5, alpha=0.55)
    for face in (-0.5, 0.5):
        ax.axvline(face, color=plotting.INK, ls="--", lw=0.75)
    ax.plot(z, in_plane, "-", color=plotting.RUST, lw=lw[0], label="in-plane" if labels else None)
    if out_of_plane.any():
        for i, region in enumerate((z < -0.5, (z >= -0.5) & (z <= 0.5), z > 0.5)):
            label = "out-of-plane" if labels and i == 0 else None
            ax.plot(z[region], out_of_plane[region], "-", color=plotting.BLUE, lw=lw[1], label=label)
    ax.set_xlim(-2.0, 2.0)
    ax.set_yticks([])


def _plot_fig3(bulk: dict, bands: dict, phase: dict, metals: dict) -> None:
    """Fig. 3: sketches of the bulk and cavity dispersions, and the phase diagram."""
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(6.4, 7.6), constrained_layout=False)
    gs = fig.add_gridspec(
        2, 2, height_ratios=[1.0, 2.05], hspace=0.25, wspace=0.22, left=0.11, right=0.97, top=0.95, bottom=0.07
    )
    ax_a, ax_b, ax_c = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, :])

    k, q = bulk["k"], bands["q"]
    for branch in ("omega_lower", "omega_upper"):
        ax_a.plot(k, bulk[branch], "-", color=plotting.INK, lw=1.4)
    ax_a.axhline(1.0, color=plotting.GRAY, ls="--", lw=0.85)
    ax_a.plot(k, k, ":", color=plotting.GRAY, lw=0.85)
    ax_a.set(xlim=(0.0, 5.5), ylim=(0.0, 6.2), yticks=[1.0], yticklabels=[r"$\Omega$"], xticks=[])
    ax_a.set(xlabel=r"$k$", ylabel=r"$\omega$")
    ax_a.set_title("(a) Bulk", fontsize=10.0)

    soft = cf.guided_modes(cf.FerroelectricParams(g=3.5, omega_p=5.0, d=1.0), 0.30, q, ["RTM0"])[0]
    ax_b.plot(q, bands["ss"], "-", color=plotting.BLUE, lw=1.4, label=r"$\mathrm{SS}$")
    ax_b.plot(q, bands["rtm0"], "--", color=plotting.RUST, lw=1.25, label=r"$\mathrm{RTM}_0$ (bare)")
    ax_b.plot(q, soft, "-", color=plotting.RUST, lw=1.45, label=r"$\mathrm{RTM}_0$ (soft)")
    ax_b.axhline(1.0, color=plotting.GRAY, ls="--", lw=0.85)
    _arrow(ax_b, (1.2, 1.02), (1.2, 0.18), lw=1.3)
    ax_b.set(xlim=(0.0, 5.5), ylim=(0.0, 6.2), yticks=[], xticks=[], xlabel=r"$q$", ylabel=r"$\omega$")
    ax_b.set_title("(b) Cavity configuration", fontsize=10.0)
    ax_b.legend(loc="upper right", fontsize=7.0, frameon=False)

    def shade(ax, y, r_c, left, right):
        ax.fill_betweenx(y, left, r_c, color=plotting.BLUE, alpha=0.10, lw=0)
        ax.fill_betweenx(y, r_c, right, color=plotting.RUST, alpha=0.07, lw=0)

    r_bulk, d, r_c = _boundary(phase, 1.0)
    shade(ax_c, np.r_[0.0, d, 5.7], np.r_[r_c[0], r_c, r_c[-1]], -255.0, 110.0)
    ax_c.plot(r_c, d, ":", color=plotting.TEAL, lw=1.15, alpha=0.85)
    ax_c.axvline(r_bulk, color=plotting.INK, ls="--", lw=1.2, label=rf"Bulk $r_c = {r_bulk:.1f}$")
    whole = np.isin(d, [1.0, 2.0, 3.0, 4.0, 5.0])
    _markers(ax_c, r_c[whole], d[whole], mew=1.4, ms=6.5, label=r"Cavity ($d = 1\text{–}5$)")
    _arrow(ax_c, (-95.0, 4.75), (-95.0, 1.05), lw=1.3)
    ax_c.text(-210.0, 1.3, "FE", fontsize=13, fontweight="bold", color=plotting.INK)
    ax_c.text(28.0, 1.3, "PE", fontsize=13, fontweight="bold", color=plotting.INK)
    ax_c.set(xlim=(-255.0, 110.0), ylim=(0.0, 5.7))
    ax_c.set(xlabel=r"Order tuning parameter $r$", ylabel=r"Dielectric thickness $d$")
    ax_c.set_title(r"(c) Cavity-enhanced ferroelectric phase diagram ($U = 1, \omega_p = 5$)", fontsize=9.8)
    ax_c.legend(loc="lower left", fontsize=7.8, frameon=False)

    inset = ax_c.inset_axes([0.63, 0.36, 0.33, 0.58])
    omega_p, r_c = metals["omega_p"], metals["r_c"]
    shade(inset, np.r_[3.5, omega_p, 26.8], np.r_[r_c[0], r_c, r_c[-1]], -100.0, 0.0)
    inset.plot(r_c, omega_p, ":", color=plotting.TEAL, lw=1.0)
    _markers(inset, r_c, omega_p, mew=1.2, ms=5.2)
    inset.text(0.08, 0.88, r"$d = 1$", transform=inset.transAxes, fontsize=8.5, color=plotting.INK)
    inset.set(xlim=(-100.0, 0.0), ylim=(3.5, 26.8), yticks=[5, 10, 15, 20, 25])
    inset.set_xlabel(r"$r$", fontsize=8.0)
    inset.set_ylabel(r"$\omega_p$", fontsize=8.0)
    inset.spines[["top", "right"]].set_visible(True)
    _save(fig, "fig3")


def _plot_fig4(bulk: dict) -> None:
    """Fig. 4: bulk phonon polaritons."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(4.4, 4.1))
    k = bulk["k"]
    ax.plot(k, bulk["omega_upper"], "-", color=plotting.INK, lw=1.45, label=r"$\omega_{\mathbf{k}\pm}$ (transverse)")
    ax.plot(k, bulk["omega_lower"], "-", color=plotting.INK, lw=1.45)
    longitudinal = r"$\Omega^{\parallel} = \sqrt{\Omega^2 + g^2}$"
    ax.plot(k, bulk["omega_longitudinal"], "-", color=plotting.BLUE, lw=1.35, label=longitudinal)
    ax.axhline(1.0, color=plotting.GRAY, ls="--", lw=0.95, label=r"Bare phonon $\Omega$")
    ax.plot(k, k, ":", color=plotting.GRAY, lw=1.0, label=r"Light cone $c k$")
    ax.set(xlim=(0.0, 7.0), ylim=(0.0, 7.0), xlabel=r"$k\;[\Omega / c]$", ylabel=r"$\omega\;[\Omega]$")
    ax.set_title(r"Bulk phonon–polariton dispersions ($g = 3.5\,\Omega$)", fontsize=9.6)
    ax.legend(loc="upper left", fontsize=7.6, frameon=True, framealpha=0.9, edgecolor="none")
    _save(fig, "fig4")


def _plot_fig6(bands: dict) -> None:
    """Fig. 6: the cavity bands of every polarization and parity, with magnified views below the phonon."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(10.2, 6.4))
    q = bands["q"]

    def panel(ax, title, ylim, curves, labels, size, both_branches):
        """Draw `curves` (name, color, width), the bulk branches and `labels` (q, omega, text, color)."""
        for name, color, lw in curves:
            ax.plot(q, bands[name], "-", color=color, lw=lw)
        for branch in ("bulk_lower", "bulk_upper") if both_branches else ("bulk_lower",):
            ax.plot(q, bands[branch], ":", color=plotting.INK, lw=0.95)
        for x, y, text, *color in labels:
            whole_family = r"\in" in text
            ax.text(x, y, text, fontsize=8.2 if whole_family else size, color=color[0] if color else None)
        ax.set_title(title, fontsize=9.4)
        ax.set(xlim=(0.0, 7.0), ylim=ylim, xlabel=r"$q\;[\Omega/c]$", ylabel=r"$\omega\;[\Omega]$")

    PLUM, RUST = plotting.PLUM, plotting.RUST
    (a, b, c), (d, e, f) = axes
    panel(
        a, r"(a) $(\mathrm{TM}, +),\;(\mathrm{L}, \pm)$", (0.0, 7.0),
        [("tm2", PLUM, 1.25), ("ss", RUST, 1.45), ("longitudinal", PLUM, 1.15), ("rtm0", RUST, 1.45),
         ("rtm2", PLUM, 1.1), ("rtm4", PLUM, 1.0)],
        [(3.3, 5.7, r"$\mathrm{TM}_2$"), (3.3, 4.45, r"$\mathrm{SS}\;(=\mathrm{TM}_0)$", RUST),
         (3.3, 3.15, r"$\mathrm{L}_\pm$"), (3.4, 1.25, r"$\mathrm{RTM}_{n\in\mathrm{even}}$")],
        8.5, True,
    )  # fmt: skip
    panel(
        b, r"(b) $(\mathrm{TM}, -)$", (0.0, 7.0),
        [("tm1", PLUM, 1.25), ("as2", PLUM, 1.25), ("as1", PLUM, 1.25),
         ("rtm1", PLUM, 1.05), ("rtm3", PLUM, 1.05), ("rtm5", PLUM, 1.05)],
        [(3.95, 6.20, r"$\mathrm{TM}_1$"), (4.6, 4.5, r"$\mathrm{AS}_2$"),
         (4.3, 1.25, r"$\mathrm{RTM}_{n\in\mathrm{odd}}$"), (4.6, 0.28, r"$\mathrm{AS}_1$")],
        8.5, True,
    )  # fmt: skip
    resonant_te = [f"rte{n}" for n in range(6)]
    panel(
        c, r"(c) $(\mathrm{TE}, \pm)$", (0.0, 7.0),
        [("te1", PLUM, 1.25), ("te0", PLUM, 1.25), *((name, PLUM, 1.05) for name in resonant_te)],
        [(0.55, 5.45, r"$\mathrm{TE}_1$"), (0.55, 4.42, r"$\mathrm{TE}_0$"), (0.55, 1.35, r"$\mathrm{RTE}_n$")],
        8.5, True,
    )  # fmt: skip
    panel(
        d, r"(d) $(\mathrm{TM}, +),\;\mathrm{RTM}_{n\in\mathrm{even}}$", (0.50, 1.005),
        [("rtm0", RUST, 1.55), ("rtm2", PLUM, 1.25), ("rtm4", PLUM, 1.25)],
        [(0.45, 0.925, r"$\mathrm{RTM}_4$"), (0.45, 0.855, r"$\mathrm{RTM}_2$"),
         (0.45, 0.615, r"$\mathrm{RTM}_0$", RUST)],
        8.5, False,
    )  # fmt: skip
    panel(
        e, r"(e) $(\mathrm{TM}, -),\;\mathrm{RTM}_{n\in\mathrm{odd}}$", (0.68, 1.02),
        [("rtm1", PLUM, 1.35), ("rtm3", PLUM, 1.25), ("rtm5", PLUM, 1.25)],
        [(0.45, 0.955, r"$\mathrm{RTM}_5$"), (0.45, 0.912, r"$\mathrm{RTM}_3$"),
         (0.45, 0.768, r"$\mathrm{RTM}_1$")],
        8.5, False,
    )  # fmt: skip
    panel(
        f, r"(f) $(\mathrm{TE}, \pm),\;\mathrm{RTE}_n$", (0.47, 1.025),
        [(name, PLUM, 1.25) for name in resonant_te],
        [(0.35, 0.855, r"$\mathrm{RTE}_2$"), (0.35, 0.745, r"$\mathrm{RTE}_1$"),
         (0.35, 0.498, r"$\mathrm{RTE}_0$")],
        8.4, False,
    )  # fmt: skip
    _save(fig, "fig6")


def _plot_fig7(loss: dict) -> None:
    """Fig. 7: complex frequency of the softest mode against the loss rate of the metals."""
    import matplotlib.pyplot as plt

    fig, (real, imag) = plt.subplots(1, 2, figsize=(7.6, 3.6))
    for Omega, color in ((1.0, plotting.BLUE), (0.5, plotting.PLUM), (0.1, plotting.TEAL), (0.01, plotting.RUST)):
        rows = loss["omega_bare"] == Omega
        for ax, part in ((real, "re_omega"), (imag, "im_omega")):
            ax.plot(loss["gamma"][rows], loss[part][rows], "-", color=color, lw=1.45, label=rf"$\Omega = {Omega:g}$")

    _arrow(real, (0.70, 0.48), (0.48, 0.03))
    real.text(0.18, 0.42, r"$\Omega$ decrease", fontsize=8.8)
    real.set(xlim=(0.0, 1.02), ylim=(-0.02, 0.58), xlabel=r"Loss rate $\gamma$", ylabel=r"$\mathrm{Re}[\omega(q=0)]$")
    real.set_title(r"(a) $\mathrm{RTM}_0$ real frequency", fontsize=9.6)
    real.legend(loc="upper right", bbox_to_anchor=(0.99, 0.85), fontsize=7.6, frameon=False)
    _arrow(imag, (0.56, -0.055), (0.76, -0.004))
    imag.text(0.06, -0.052, r"$\Omega$ decrease", fontsize=8.8)
    imag.set(xlim=(0.0, 1.02), ylim=(-0.082, 0.004), xlabel=r"Loss rate $\gamma$", ylabel=r"$\mathrm{Im}[\omega(q=0)]$")
    imag.set_title(r"(b) $\mathrm{RTM}_0$ damping rate", fontsize=9.6)
    _save(fig, "fig7_loss")


def _plot_fig8(landscape: dict, phase: dict) -> None:
    """Fig. 8: variational free energies, and phase diagrams for U = 1, 2, 3."""
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(5.4, 9.6))
    outer = fig.add_gridspec(2, 1, height_ratios=[1.25, 1.0], hspace=0.26)
    above, below = outer[0].subgridspec(3, 1, hspace=0.10), outer[1].subgridspec(3, 1, hspace=0.08)

    geometries = [("d=1", plotting.RUST, "$d = 1$"), ("d=3", plotting.BLUE, "$d = 3$"), ("bulk", plotting.TEAL, "Bulk")]
    for i, r in enumerate((-20.0, -40.0, -60.0)):
        ax = fig.add_subplot(above[i])
        lowest = []
        for geometry, color, label in geometries:
            rows = (landscape["r"] == r) & (landscape["geometry"] == geometry)
            r_eff, energy = landscape["r_eff"][rows], landscape["delta_Fv"][rows]
            ax.plot(r_eff, energy, "-", color=color, lw=1.4, label=label if i == 0 else None)
            at = np.argmin(energy)
            ax.plot([r_eff[at]], [energy[at]], "o", color=color, ms=3.8, zorder=5)
            lowest.append(energy[at])
        bottom = min(lowest)
        span = max(abs(bottom) * 0.45, 22.0)
        ax.set(xlim=(0.05, 4.0), ylim=(bottom - 0.10 * span, bottom + span))
        ax.text(0.81, 0.80, rf"$r = {r:g}$", transform=ax.transAxes, fontsize=9.0)
        if i == 0:
            ax.set_title(r"(a) Variational free energy $\Delta F_v(r_{\mathrm{eff}})$", fontsize=9.6)
            ax.legend(loc="upper center", ncol=3, fontsize=7.8, frameon=False)
            ax.annotate(
                r"$d$ decrease", xy=(1.02, bottom + 0.16 * span), xytext=(2.30, bottom + 0.62 * span),
                arrowprops={"arrowstyle": "-|>", "color": plotting.INK, "lw": 1.15}, fontsize=8.2,
            )  # fmt: skip
        if i == 1:
            ax.set_ylabel(r"$\Delta F_v = F_v - F_0^{\mathrm{ref}}$")
        if i < 2:
            ax.set_xticklabels([])
        else:
            ax.set_xlabel(r"$r_{\mathrm{eff}}$")

    for i, (U, x_label) in enumerate(((1.0, -290.0), (2.0, -385.0), (3.0, -420.0))):
        ax = fig.add_subplot(below[i])
        r_bulk, d, r_c = _boundary(phase, U)
        ax.axvline(r_bulk, color=plotting.INK, ls="--", lw=1.2)
        ax.axvline(0.0, color=plotting.RUST, ls="--", lw=1.0)
        ax.plot(r_c, d, ":", color=plotting.TEAL, lw=1.2)
        whole = np.isin(d, [1.0, 2.0, 3.0, 4.0, 5.0])
        _markers(ax, r_c[whole], d[whole], mew=1.2, ms=5.2)
        ax.text(0.10, 0.75, rf"$U = {U:g}$", transform=ax.transAxes, fontsize=9.2)
        ax.text(x_label, 2.5, "FE", fontsize=9.5, fontweight="bold")
        ax.text(-35.0, 2.5, "PE", fontsize=9.5, fontweight="bold")
        ax.set(xlim=(-535.0, 15.0), ylim=(0.0, 5.7), yticks=[0, 1, 2, 3, 4, 5])
        if i == 0:
            ax.set_title(r"(b) Phase diagrams for $U = 1, 2, 3$ ($\omega_p = 5$)", fontsize=9.6)
        if i == 1:
            ax.set_ylabel(r"Dielectric thickness $d$")
        if i < 2:
            ax.set_xticklabels([])
        else:
            ax.set_xlabel(r"Order tuning parameter $r$")
    _save(fig, "fig8_variational")


def _label(mode: str) -> str:
    """Published label of a mode."""
    return r"$\mathrm{SS}\;(=\mathrm{TM}_0)$" if mode == "SS" else rf"$\mathrm{{{mode[:-1]}}}_{mode[-1]}$"


def _plot_fig9(profile, z: np.ndarray) -> None:
    """Fig. 9: mode functions of the TM modes."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(5, 4, figsize=(11.4, 5.8), sharex=True)
    columns = [(q, modes) for modes in (TM_MODES[:5], TM_MODES[5:10]) for q in (0.1, 7.0)]
    for i, (q, modes) in enumerate(columns):
        for j, mode in enumerate(modes):
            ax = axes[j, i]
            _plot_profile(ax, z, profile(mode, q, z), (1.15, 1.05), labels=j == 0)
            high = mode.startswith("RTM") or (mode == "SS" and q == 0.1)
            ax.text(0.96, 0.72 if high else 0.12, _label(mode), transform=ax.transAxes, ha="right", fontsize=7.6)
            if j == 0:
                ax.set_title(rf"{'low' if q < 1.0 else 'high'} $q = {q:g}$", fontsize=9.2)
                ax.legend(loc="upper left", fontsize=6.4, handlelength=1.1, frameon=False)
            if j == 2 and i == 0:
                ax.set_ylabel("field [a.u.]")
            if j == 4:
                ax.set_xlabel(r"$z\;[d]$")
    _save(fig, "fig9_tm_profiles")


def _plot_fig10(profile, z: np.ndarray) -> None:
    """Fig. 10: mode functions of the TE modes."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(4, 2, figsize=(7.6, 5.2), sharex=True)
    for i, modes in enumerate((TE_MODES[:4], TE_MODES[4:])):
        for j, mode in enumerate(modes):
            ax = axes[j, i]
            _plot_profile(ax, z, profile(mode, 0.1, z), (1.25, 0.0), labels=j == 0)
            y = 0.16 if mode == "TE1" else 0.72
            ax.text(0.95, y, _label(mode), transform=ax.transAxes, ha="right", fontsize=8.4)
            if j == 0:
                ax.legend(loc="upper left", fontsize=7.4, frameon=False)
            if j == 1 and i == 0:
                ax.set_ylabel("field [a.u.]")
            if j == 3:
                ax.set_xlabel(r"$z\;[d]$")
    fig.suptitle(r"TE mode spatial profiles ($q = 0.1\,\Omega/c, d = c/\Omega$)", fontsize=10.0)
    _save(fig, "fig10_te_profiles")


def _plot_fig11(profile, z: np.ndarray) -> None:
    """Fig. 11: field lines and mode functions of the softest mode."""
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(9.4, 5.4), constrained_layout=False)
    gs = fig.add_gridspec(
        2, 2, height_ratios=[2.1, 1.0], hspace=0.32, wspace=0.38, left=0.07, right=0.93, top=0.93, bottom=0.10
    )
    panels = ((0.1, r"(a) $\mathrm{RTM}_0$ low", "(c)"), (7.0, r"(b) $\mathrm{RTM}_0$ high", "(d)"))
    for i, (q, title, panel) in enumerate(panels):
        # E = Re[i exp(iqx) u(z)], on a mesh in (q x, z)
        qx, z_map = np.linspace(-2.0 * np.pi, 2.0 * np.pi, 161), np.linspace(-1.0, 1.0, 121)
        in_plane, out_of_plane = profile("RTM0", q, z_map)
        E_x, E_z = -np.sin(qx)[None, :] * in_plane[:, None], np.cos(qx)[None, :] * out_of_plane[:, None]
        ax = fig.add_subplot(gs[0, i])
        colors = ax.pcolormesh(qx, z_map, E_z, shading="gouraud", **plotting.signed_colors())
        ax.streamplot(qx, z_map, E_x, E_z, color=plotting.INK, linewidth=0.8, density=0.95, arrowsize=0.8)
        for face in (0.5, -0.5):
            ax.axhline(face, color=plotting.INK, lw=2.6)
        ax.set(xlim=(-2.0 * np.pi, 2.0 * np.pi), ylim=(-1.0, 1.0), xlabel=r"$x\;[1/q]$", ylabel=r"$z\;[d]$")
        ax.set_title(rf"{title} $q = {q:g}$", fontsize=9.8)
        bar = fig.colorbar(colors, ax=ax, fraction=0.042, pad=0.02)
        bar.ax.tick_params(labelsize=7.0)
        bar.set_label(r"$E_z$", fontsize=8.0)

        ax = fig.add_subplot(gs[1, i])
        _plot_profile(ax, z, profile("RTM0", q, z), (1.35, 1.2))
        ax.set_xlabel(r"$z\;[d]$")
        if i == 0:
            ax.set_ylabel("field [a.u.]")
        ax.set_title(f"{panel} 1D spatial profile", fontsize=9.2)
        ax.legend(loc="upper left" if i == 0 else "lower left", fontsize=7.2, frameon=False)
    _save(fig, "fig11_rtm0_fields")


def _plot_fig12(roton: dict, minima: dict) -> None:
    """Fig. 12: dispersion of the softest mode at a low plasma frequency."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 1, figsize=(4.6, 5.8), sharex=True)
    for ax, g, q_min, omega_min in zip(axes, minima["g"], minima["q_min"], minima["omega_min"], strict=True):
        q, omega = (roton[name][roton["g"] == g] for name in ("q", "omega"))
        ax.plot(q, omega, "-", color=plotting.PLUM, lw=1.55)
        ax.plot([q_min], [omega_min], "o", color=plotting.RUST, ms=4.5, zorder=5)
        ax.annotate(
            rf"$q^* = {q_min:.2f},\;\omega_{{\min}} = {omega_min:.4f}$",
            xy=(q_min, omega_min), xytext=(max(q_min + 1.15, 2.55), omega_min + 0.03 * np.ptp(omega)),
            arrowprops={"arrowstyle": "->", "color": plotting.GRAY, "lw": 0.9},
            fontsize=7.8, color=plotting.INK, ha="left", va="bottom",
        )  # fmt: skip
        ax.text(0.06, 0.80, rf"$g / \Omega = {g:g}$", transform=ax.transAxes, fontsize=9.2)
        ax.set_xlim(0.0, 5.0)
    axes[0].set_title(r"$\mathrm{RTM}_0$ roton dispersion ($d = c/\Omega, \omega_p = 2\,\Omega$)", fontsize=9.4)
    axes[1].set_ylabel(r"$\omega\;[\Omega]$")
    axes[2].set_xlabel(r"$q\;[\Omega / c]$")
    _save(fig, "fig12_roton")


def _plot_fig14(softening: dict, effective: dict) -> None:
    """Fig. 14: dispersion of the softest mode at the self-consistent phonon frequency."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5.2, 4.1))
    omega_eff = dict(zip(effective["d"], effective["omega_eff_star"], strict=True))

    def name(label, omega):
        return rf"{label}\Omega_{{\mathrm{{eff}}}}^* = {omega:.3f}$"

    bulk = omega_eff[np.inf]
    ax.axhline(bulk, color=plotting.INK, ls="--", lw=1.35, label=name("Bulk $", bulk))
    for d, color in ((4.0, plotting.PLUM), (3.0, plotting.TEAL), (2.0, plotting.GOLD), (1.0, plotting.RUST)):
        q, omega = (softening[column][softening["d"] == d] for column in ("q", "omega_rtm0"))
        ax.plot(q, omega, "-", color=color, lw=1.55, label=name(rf"$d = {d:g}$ ($", omega_eff[d]) + ")")
    _arrow(ax, (5.9, 0.68), (5.9, 0.43))
    ax.text(4.35, 0.61, r"$d$ decrease", fontsize=8.8)
    ax.set(xlim=(0.0, 7.0), ylim=(0.0, 0.92), xlabel=r"$q$", ylabel=r"$\omega$")
    ax.set_title(r"Softened $\mathrm{RTM}_0(q)$ mode ($r = -45, U = 1, \omega_p = 5$)", fontsize=9.6)
    ax.legend(loc="lower right", fontsize=7.6, frameon=True, framealpha=0.9, edgecolor="none")
    _save(fig, "fig14_softening")


@plotting.style()
def plot_all_figures() -> None:
    """Draw the ten comparison figures as PDFs and gallery WebPs."""
    bulk, bands = _read_csv("fig4_bulk_dispersion.csv"), _read_csv("fig6_cavity_bands.csv")
    phase = _read_csv("fig3_8_phase_diagram.csv")
    frequencies = _read_csv("fig9_11_mode_frequencies.csv", text="mode")
    columns = (frequencies[name].tolist() for name in ("mode", "q", "omega", "sign"))
    saved = {(mode, q): (omega, sign) for mode, q, omega, sign in zip(*columns, strict=True)}
    z = np.linspace(-2.0, 2.0, 801)

    def profile(mode, q, z):
        omega, sign = saved[mode, q]
        return [sign * u for u in _profile(mode, omega, q, z, ModeFrequenciesTask())]

    _plot_fig3(bulk, bands, phase, _read_csv("fig3_wp_inset.csv"))
    _plot_fig4(bulk)
    _plot_fig6(bands)
    _plot_fig7(_read_csv("fig7_cavity_loss.csv"))
    _plot_fig8(_read_csv("fig8_free_energy.csv", text="geometry"), phase)
    _plot_fig9(profile, z)
    _plot_fig10(profile, z)
    _plot_fig11(profile, z)
    _plot_fig12(_read_csv("fig12_roton.csv"), _read_csv("fig12_minima.csv"))
    _plot_fig14(_read_csv("fig14_softening.csv"), _read_csv("fig14_effective_frequency.csv"))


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
