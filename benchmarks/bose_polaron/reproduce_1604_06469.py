"""Compare with Shchadilova, Schmidt, Grusdt & Demler, PRL 117, 113002 (2016), arXiv:1604.06469v1.

    python benchmarks/bose_polaron/reproduce_1604_06469.py                  # both stages
    python benchmarks/bose_polaron/reproduce_1604_06469.py --stage quench   # about 5 core-minutes
    python benchmarks/bose_polaron/reproduce_1604_06469.py --stage tmatrix  # Fig. 4(b)
    python benchmarks/bose_polaron/reproduce_1604_06469.py --plot-only      # seconds

Figs. 1 and 2 are absorption spectra of the coherent state at a_BB n^(1/3) = 0.05 and cutoff 20,
Fig. 3 the phonon number against the single-excitation expansion, and Fig. 4 (supplement) the
spectra at a_BB = 0. Fig. 4(b) is the first iteration of the self-consistent T-matrix, the scheme
Rath & Schmidt (arXiv:1308.3457, Sec. IV) use for spectra, on radial grids refined until the map
converges.

The paper does not state its broadening. ETA reproduces the peak heights of Fig. 2(d). The
published curves of Figs. 2 and 3 (`digitize_1604_06469.py`) are compared at the stated
scattering lengths and after a common shift of 1/a fitted to each figure.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

from gaussianx import plotting
from gaussianx.experiment import read_arrays, write_arrays, write_rows
from gaussianx.models.bose_polaron import quench_dynamics as qd
from gaussianx.observable import spectra

HERE = Path(__file__).resolve().parent
ASSETS = HERE.parents[1] / "docs/assets/benchmarks/shchadilova_2016_bose_polaron_dynamics"
DATA = HERE / "data_1604_06469.nc"
TMATRIX = HERE / "data_1604_06469_tmatrix.nc"
# Dimension names of the stored arrays. "line" runs over the polaron energy, the bound-state
# spacing and the dimer energy; "radial_coarse" over the radial grids below the finest.
_MAP, _NUMBER = ("inv_a", "omega_map"), ("shift", "quench", "time")
DIMS = {
    "inv_a": ("inv_a",),
    "omega_map": ("omega_map",),
    "omega_cut": ("omega_cut",),
    "times": ("time",),
    "shifts": ("shift",),
    "map_bec": _MAP,
    "map_ideal": _MAP,
    "map_ideal_single": _MAP,
    "lines_bec": ("line", "inv_a"),
    "lines_ideal": ("line", "inv_a"),
    "cuts": ("shift", "cut", "omega_cut"),
    "coherent": _NUMBER,
    "single": _NUMBER,
}
TMATRIX_DIMS = {
    "inv_a": ("inv_a",),
    "omega": ("omega",),
    "radial": ("radial",),
    "sct": ("inv_a", "omega"),
    "sct_change": ("radial_coarse",),
    "nsct": ("inv_a", "omega"),
}

ETA = 0.25
T_MAX, DT = 40.0, 0.005  # exp(-ETA T_MAX) = 5e-5; the Nyquist frequency exceeds the largest mode frequency
QUENCH_T, QUENCH_STEPS = 5.0, 2000  # window of Fig. 3
CUTS = (-2.0, 0.0, 2.5, 4.5)
QUENCHES = (-2.0, -1.0, 4.0)
SHIFTS = np.round(np.arange(0.0, 0.0501, 0.005), 3)
RADIAL = (480, 960, 1920, 3840)  # radial nodes of the T-matrix maps; the finest is plotted


def _spectra(model, inv_a, omega, *, batch_size: int = 25):
    """Coherent-state absorption spectra for a batch of couplings, compiled once."""

    def one(x):
        overlap = qd.coherent_quench(model, x, t_max=T_MAX, n_steps=round(T_MAX / DT)).overlap
        return spectra.absorption(overlap, DT, eta=ETA, omega_grid=omega)[1]

    return np.asarray(jax.lax.map(one, jnp.asarray(inv_a), batch_size=batch_size))


def _single_excitation_spectra(model, inv_a, omega):
    def one(x):
        energies, weights = qd.chevy_levels(model, x)
        return (ETA / np.pi / ((omega[:, None] - energies) ** 2 + ETA**2)) @ weights

    return np.asarray(jax.lax.map(one, jnp.asarray(inv_a), batch_size=25))


def _lines(model, inv_a):
    x = jnp.asarray(inv_a)
    return np.stack([model.polaron_energy(x), jax.vmap(model.bound_state_energy)(x), jax.vmap(model.dimer_energy)(x)])


def compute() -> None:
    model = qd.BosePolaronQuenchModel.build(a_bb=0.05, cutoff=20.0, n_k=240)
    ideal = qd.BosePolaronQuenchModel.build(a_bb=0.0, cutoff=20.0, n_k=240)
    inv_a = np.linspace(-4.0, 6.0, 201)
    omega_map = jnp.linspace(-20.0, 20.0, 401)
    omega_cut = jnp.linspace(-30.0, 20.0, 2001)
    times = jnp.linspace(0.0, QUENCH_T, QUENCH_STEPS + 1)
    shifted = np.add.outer(SHIFTS, np.asarray(CUTS)).ravel()
    quenched = jnp.asarray(np.add.outer(SHIFTS, np.asarray(QUENCHES)).ravel())
    coherent = jax.vmap(lambda x: qd.coherent_quench(model, x, t_max=QUENCH_T, n_steps=QUENCH_STEPS).phonon_number)
    single = jax.vmap(lambda x: qd.chevy_quench(model, x, times).phonon_number)
    write_arrays(
        DATA,
        dict(
            inv_a=inv_a,
            omega_map=omega_map,
            omega_cut=omega_cut,
            times=times,
            shifts=SHIFTS,
            a0_inv=model.a0_inv(),
            map_bec=_spectra(model, inv_a, omega_map).astype(np.float32),
            map_ideal=_spectra(ideal, inv_a, omega_map).astype(np.float32),
            map_ideal_single=_single_excitation_spectra(ideal, inv_a, omega_map).astype(np.float32),
            lines_bec=_lines(model, inv_a),
            lines_ideal=_lines(ideal, inv_a),
            cuts=_spectra(model, shifted, omega_cut).reshape(len(SHIFTS), len(CUTS), -1),
            coherent=np.asarray(coherent(quenched)).reshape(len(SHIFTS), len(QUENCHES), -1),
            single=np.asarray(single(quenched)).reshape(len(SHIFTS), len(QUENCHES), -1),
        ),
        DIMS,
    )


def compute_tmatrix() -> None:
    """Fig. 4(b) on refined radial grids, and the bare T-matrix on the finest one."""
    inv_a = np.linspace(-4.0, 6.0, 201)
    omega = jnp.linspace(-20.0, 20.0, 401)
    maps = []
    for n_k in RADIAL:
        ideal = qd.BosePolaronQuenchModel.build(a_bb=0.0, cutoff=20.0, n_k=n_k)
        maps.append(np.asarray(qd.tmatrix_spectra(ideal, inv_a, omega, eta=ETA, self_consistent=True, batch_size=8)))
    write_arrays(
        TMATRIX,
        dict(
            inv_a=inv_a,
            omega=omega,
            radial=np.array(RADIAL),
            sct=maps[-1].astype(np.float32),
            sct_change=np.array([np.abs(m - maps[-1]).max() for m in maps[:-1]]),
            nsct=np.asarray(qd.tmatrix_spectra(ideal, inv_a, omega, eta=ETA)).astype(np.float32),
        ),
        TMATRIX_DIMS,
    )


def _rms(x, y, published) -> float:
    return float(np.sqrt(np.mean((np.interp(published[:, 0], x, y) - published[:, 1]) ** 2)))


def _peaks(x, y, floor: float) -> list[tuple[float, float]]:
    """Local maxima above `floor * max(y)`, refined with a parabola through three samples."""
    order = np.argsort(x)
    x, y = x[order], y[order]
    found = []
    for i in np.flatnonzero((y[1:-1] > y[:-2]) & (y[1:-1] >= y[2:]) & (y[1:-1] > floor * y.max())) + 1:
        left, mid, right = y[i - 1 : i + 2]
        offset = 0.5 * (left - right) / (left - 2.0 * mid + right)
        found.append((float(x[i] + offset * (x[i + 1] - x[i])), float(mid - 0.25 * (left - right) * offset)))
    return found


def _write(name: str, header: list[str], rows: list[list]) -> None:
    write_rows(HERE / name, rows, header)


def _save(fig, stem: str) -> None:
    plotting.savefig(fig, HERE / f"{stem}.pdf", webp=ASSETS / f"{stem}.webp", dpi=200, close=True)


def _map(ax, data, inv_a, omega, lines, *, bound: bool, published=None):
    polaron, shift, dimer = lines
    ax.imshow(
        data.T,
        origin="lower",
        aspect="auto",
        extent=[inv_a[0], inv_a[-1], omega[0], omega[-1]],
        cmap=mpl.colors.LinearSegmentedColormap.from_list(
            "absorption", ["#ffffff", "#fff3cc", "#fbd063", "#ef8a2e", "#b52b1e", "#4b134f", "#14082b"]
        ),
        norm=mpl.colors.PowerNorm(0.65, vmin=0.0, vmax=0.6),
        interpolation="bilinear",
    )
    pole = np.argmax(polaron)  # first coupling above 1/a_0, where the repulsive branch starts
    branch = np.where(np.arange(len(inv_a)) == pole, np.nan, polaron)
    ax.plot(inv_a, branch, color="#1b8a2f", lw=1.4, label=r"$E_{\mathrm{pol}}$, Eq. (4)")
    ax.plot(inv_a, dimer, color="#7a7a7a", ls="-.", lw=1.0, label="Dimer at the cutoff")
    if bound:
        for count in (1, 2, 3):
            ax.plot(inv_a[pole + 1 :], (polaron + count * shift)[pole + 1 :], color="#d32f2f", ls="--", lw=1.0, label="Bound states, Eq. (7)" if count == 1 else None)
    for index, line in enumerate(published or []):
        ax.plot(*line.T, color="k", ls=":", lw=0.9, label="Published lines" if index == 0 else None)
    ax.set(xlim=(-4.0, 6.0), ylim=(-20.0, 20.0), xlabel=r"$1/(a_{\mathrm{IB}}\,n^{1/3})$")


def plot() -> None:
    data = read_arrays(DATA, as_dict=True)
    published = read_arrays(HERE / "published_1604_06469.nc", as_dict=True)
    inv_a, omega_map, omega_cut, times, shifts = (data[k] for k in ("inv_a", "omega_map", "omega_cut", "times", "shifts"))
    polaron, shift, dimer = data["lines_bec"]

    # Lines of Fig. 1 against the published vector paths, inside the frame.
    rows = []
    for name, ours in (("polaron", polaron), ("dimer", dimer), *((f"bound{m}", polaron + (m + 1) * shift) for m in range(3))):
        for key in sorted(k for k in published if k.startswith(f"fig1_{name}")):
            line = published[key][np.abs(published[key][:, 1]) < 19.0]
            inside = np.isfinite(np.interp(line[:, 0], inv_a, ours)) & (np.abs(line[:, 0] - data["a0_inv"]) > 0.05)
            rows.append([key, int(inside.sum()), f"{np.abs(np.interp(line[inside, 0], inv_a, ours) - line[inside, 1]).max():.4f}"])
    rows.append(["a0_inv", "", f"{float(data['a0_inv']):.5f}"])
    _write("fig1_1604_lines.csv", ["published_line", "points", "max_abs_difference"], rows)

    with plotting.style():
        fig, ax = plt.subplots(figsize=(6.8, 4.6), layout="constrained")
        _map(ax, data["map_bec"], inv_a, omega_map, data["lines_bec"], bound=True, published=[published[k] for k in published if k.startswith("fig1_")])
        ax.set_ylabel(r"$\omega\,n^{-2/3}$")
        ax.legend(loc="lower left", fontsize=8, framealpha=0.85)
        _save(fig, "repro_1604_fig1_spectrum_map")

        # Fig. 2: stated couplings, with the published curves on top.
        cut_rms = np.array([[_rms(omega_cut, data["cuts"][s, p], published[f"fig2{c}"]) / published[f"fig2{c}"][:, 1].max() for p, c in enumerate("abcd")] for s in range(len(shifts))])
        best = int(np.argmin(cut_rms.sum(axis=1)))
        fig, axes = plt.subplots(4, 1, figsize=(6.2, 6.8), sharex=True, layout="constrained")
        rows = []
        for p, (ax, c, x, top) in enumerate(zip(axes, "abcd", CUTS, (0.8, 0.1, 0.2, 0.8), strict=True)):
            ours, paper = data["cuts"][0, p], published[f"fig2{c}"]
            ax.fill_between(omega_cut, 0.0, ours, color="#f2dc79", alpha=0.7)
            ax.plot(omega_cut, ours, color="#7a3e00", lw=1.2, label="gaussianx")
            ax.plot(*paper.T, color="k", ls=":", lw=1.0, label="Published")
            ax.set(xlim=(-30.0, 20.0), ylim=(0.0, top), ylabel=r"$A(\omega)$")
            ax.text(0.02, 0.8, f"({c})", transform=ax.transAxes, fontweight="bold")
            ax.text(0.98, 0.8, rf"$1/(a_{{\mathrm{{IB}}}}n^{{1/3}}) = {x:g}$", transform=ax.transAxes, ha="right")
            for s, label in ((0, "stated"), (best, "shifted")):
                for (w, h), (wp, hp) in zip(_peaks(omega_cut, data["cuts"][s, p], 0.12), _peaks(*paper.T, 0.12)):
                    rows.append([c, x, label, shifts[s], f"{w:.3f}", f"{wp:.3f}", f"{h:.4f}", f"{hp:.4f}", f"{cut_rms[s, p]:.4f}"])
        axes[0].legend(loc="center left", fontsize=8)
        axes[-1].set_xlabel(r"$\omega\,n^{-2/3}$")
        _save(fig, "repro_1604_fig2_spectral_cuts")
        _write("fig2_1604_cuts_summary.csv", ["panel", "inv_a_ib", "setting", "shift", "peak_omega", "published_peak_omega", "peak_A", "published_peak_A", "rms_over_published_max"], rows)

        # Fig. 3: phonon numbers.
        number_rms = np.array([[[_rms(times, data[kind][s, p], published[f"fig3{c}_{name}"]) for p, c in enumerate("abc")] for kind, name in (("coherent", "coherent"), ("single", "single"))] for s in range(len(shifts))])
        best3 = int(np.argmin(number_rms.sum(axis=(1, 2))))
        fig, axes = plt.subplots(3, 1, figsize=(6.5, 5.4), sharex=True, layout="constrained")
        rows = []
        for p, (ax, c, x) in enumerate(zip(axes, "abc", QUENCHES, strict=True)):
            ax.plot(times, data["coherent"][0, p], color="#d4a017", lw=1.7, label="Coherent state, Eq. (3)")
            ax.plot(times, data["single"][0, p], color="#d32f2f", ls="--", lw=1.4, label="Single excitation, Eq. (8)")
            for name in ("coherent", "single"):
                ax.plot(*published[f"fig3{c}_{name}"].T, color="k", ls=":", lw=0.9, label="Published" if name == "single" else None)
            ax.set(xlim=(0.0, 5.0), ylim=(0.0, None))
            ax.text(0.02, 0.8, f"({c})", transform=ax.transAxes, fontweight="bold")
            ax.text(0.98, 0.8, rf"$1/(a_{{\mathrm{{IB}}}}n^{{1/3}}) = {x:g}$", transform=ax.transAxes, ha="right", bbox={"fc": "white", "ec": "none", "alpha": 0.8})
            for s, label in ((0, "stated"), (best3, "shifted")):
                rows.append([c, x, label, shifts[s], f"{data['coherent'][s, p, -1]:.4f}", f"{published[f'fig3{c}_coherent'][-1, 1]:.4f}", f"{number_rms[s, 0, p]:.4f}", f"{data['single'][s, p, -1]:.4f}", f"{published[f'fig3{c}_single'][-1, 1]:.4f}", f"{number_rms[s, 1, p]:.4f}"])
        axes[0].legend(loc="center right", fontsize=8)
        axes[1].set_ylabel(r"Phonon number $N_{\mathrm{ph}}$")
        axes[-1].set_xlabel(r"$t\,n^{2/3}$")
        _save(fig, "repro_1604_fig3_phonon_number")
        _write("fig3_1604_phonon_number.csv", ["panel", "inv_a_ib", "setting", "shift", "coherent_t5", "published_coherent_t5", "coherent_rms", "single_t5", "published_single_t5", "single_rms"], rows)
        _write("shift_1604_scan.csv", ["shift", *(f"fig2{c}_rms_over_max" for c in "abcd"), *(f"fig3{c}_{k}_rms" for k in ("coherent", "single") for c in "abc")], [[s, *(f"{v:.4f}" for v in cut_rms[i]), *(f"{v:.4f}" for v in number_rms[i].ravel())] for i, s in enumerate(shifts)])

        # Fig. 4 (supplement): three approximations at a_BB = 0.
        tmatrix = read_arrays(TMATRIX, as_dict=True)
        maps = {"single": data["map_ideal_single"], "bare_tmatrix": tmatrix["nsct"], "sct_first_iteration": tmatrix["sct"], "coherent": data["map_ideal"]}
        fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.8), sharey=True, layout="constrained")
        for ax, title, key in zip(axes, ("(a) Single excitation", "(b) Self-consistent T-matrix, first iteration", "(c) Coherent state"), ("single", "sct_first_iteration", "coherent"), strict=True):
            _map(ax, maps[key], inv_a, omega_map, data["lines_ideal"], bound=key == "coherent")
            ax.set_title(title, fontsize=10)
        axes[0].set_ylabel(r"$\omega\,n^{-2/3}$")
        _save(fig, "repro_1604_fig4_method_comparison")
        _write("fig4_1604_tmatrix.csv", ["quantity", "inv_a_ib", *maps], _fig4_features(inv_a, np.asarray(omega_map), maps))
        _write("fig4_1604_tmatrix_convergence.csv", ["radial_nodes", "max_abs_change_to_finest"], [[n, f"{c:.2e}"] for n, c in zip(tmatrix["radial"], tmatrix["sct_change"])])


def _attractive(omega, column) -> float:
    """Position of the highest peak below zero frequency."""
    below = [(h, w) for w, h in _peaks(omega, column, 0.05) if w < 0.0]
    return max(below)[1] if below else np.nan


def _fig4_features(inv_a, omega, maps) -> list[list]:
    """Attractive branch, weight in the gap above it, where it leaves the frame and the repulsive peak height."""
    rows = []
    for x in (-2.0, 0.0, 2.0):
        i = int(np.argmin(np.abs(inv_a - x)))
        branch = {k: _attractive(omega, m[i]) for k, m in maps.items()}
        rows.append(["attractive_peak", x, *(f"{b:.3f}" for b in branch.values())])
        gap = [np.trapezoid(np.where((omega > b + 1.5) & (omega < 0.0), m[i], 0.0), omega) for b, m in zip(branch.values(), maps.values())]
        rows.append(["weight_between_branch_plus_1.5_and_zero", x, *(f"{g:.4f}" for g in gap)])
    exits = []
    for key, m in maps.items():
        branch = np.array([_attractive(omega, column) for column in m])
        gone = (inv_a > 0.0) & ~(branch > -19.5)  # below -19.5 or no peak left below zero
        exits.append("" if key == "coherent" else f"{inv_a[np.argmax(gone)]:.2f}")
    rows.append(["branch_leaves_frame", "", *exits])
    i = int(np.argmin(np.abs(inv_a - 5.0)))
    rows.append(["repulsive_peak_height", 5.0, *(f"{m[i][omega > 0.0].max():.4f}" for m in maps.values())])
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--plot-only", action="store_true", help="Draw the figures from the saved data.")
    parser.add_argument("--stage", choices=("all", "quench", "tmatrix"), default="all", help="Which saved data to recompute.")
    args = parser.parse_args()
    if not args.plot_only:
        with jax.enable_x64():
            if args.stage in ("all", "quench"):
                compute()
            if args.stage in ("all", "tmatrix"):
                compute_tmatrix()
    plot()
