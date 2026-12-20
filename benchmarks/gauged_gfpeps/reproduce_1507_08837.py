#!/usr/bin/env python3
r"""Reproduce the numerical figures of Zohar, Burrello, Wahl & Cirac (`arXiv:1507.08837`).

E. Zohar, M. Burrello, T. B. Wahl, and J. I. Cirac, *Fermionic projected entangled pair
states and local U(1) gauge theories*, Ann. Phys. **363**, 385 (2015).

Stages (each cached in `data/<stage>.nc`, except `degeneracy` and `refine`, which correct
the gap maps in place):

- `matter`: Figs. 4–6, the globally invariant Gaussian state.
- `gap_t0_L6`, `gap_t1_L6`, `gap_t0_L8`, `gap_t1_L8`: the four panels of Fig. 8.
- `degeneracy`: isolated jumps of those panels, checked for a degenerate leading eigenvalue.
- `refine`: unconverged points of those panels, recomputed with a larger Krylov space.
- `pure_gauge`: Fig. 10 ($L_1 = 6$) and Fig. 12 ($L_1 = 8$) at $t = 0$.
- `gap_vs_t`: Fig. 13 ($L_1 = 8$).
- `matter_gauge`: Figs. 14, 16, 17 ($t = 1$, $L_1 = 8$).
- `cuts`: Figs. 18 and 19 ($t = 1$, $L_1 = 6$).

Usage:
    python benchmarks/gauged_gfpeps/reproduce_1507_08837.py --workers 8
    python benchmarks/gauged_gfpeps/reproduce_1507_08837.py --stages matter,cuts
    python benchmarks/gauged_gfpeps/reproduce_1507_08837.py --plot-only
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np

from gaussianx import plotting
from gaussianx.experiment import read_arrays, write_arrays
from gaussianx.models import gauged_gfpeps as gpeps

BENCH_DIR = Path(__file__).resolve().parent
DATA_DIR = BENCH_DIR / "data"
ASSETS_DIR = BENCH_DIR.parents[1] / "docs" / "assets" / "benchmarks" / "zohar_2015_gauged_gfpeps"

# Representative points (y, z) of the four gapped phases, as listed in the captions.
PHASES = {"A": (0.0, 5.0), "B": (1.32, 1.77), "C": (0.1, 0.1), "D": (5.0, 0.1)}
PHASES_FIG10 = {"A": (0.1, 4.0), "B": (1.32, 1.77), "C": (0.1, 0.1), "D": (3.5, 0.1)}
GAP_PANELS = {"gap_t0_L6": (0.0, 6), "gap_t0_L8": (0.0, 8), "gap_t1_L6": (1.0, 6), "gap_t1_L8": (1.0, 8)}
# Fig. 13 labels one curve (0, 5); the published points follow (0, 3.5) instead, so both are computed.
FIG13_POINTS = {"gap_vs_t": PHASES, "gap_vs_t_alt": {"A_alt": (0.0, 3.5)}}
STAGES = ("matter", *GAP_PANELS, "degeneracy", "refine", "pure_gauge", *FIG13_POINTS, "matter_gauge", "cuts")
RESIDUAL_TOL = 1e-3  # Ritz residual, relative to the leading eigenvalue, above which a gap is not drawn
JUMP = 0.3  # a gap that differs by more than this from all four neighbours is checked for a degenerate eigenvalue
DEGENERACY_TOL = 1e-6  # two-start deficit above which the leading eigenvalue counts as degenerate
# Codes of the `correction` array of a gap map, saved with it as `correction_reasons`
CORRECTIONS = ("first pass", "refined", "degenerate")
REFINED, DEGENERATE = 1, 2

# Dimension names of the arrays of each data/<stage>.nc; an array left out is a scalar.
# `fig4_kx` and `fig4_ky` both run over the momenta `fig4_k`, `fig5_sample` over the sampled points
# $(y, z)$, `fig6_x1` and `fig6_x2` over the two components of the separation, `correction_code` over
# CORRECTIONS, and the loop sizes `l1` (around the cylinder) and `l2` (along it) and the string
# length `l` over the values stored under the same names.
_GAP_MAP_DIMS = {
    "y": ("y",),
    "z": ("z",),
    **{key: ("y", "z") for key in ("gap", "residual", "correction", "first_pass_gap", "first_pass_residual", "deficit")},
    "correction_reasons": ("correction_code",),
}
DIMS = {
    "matter": {
        "fig4_k": ("fig4_k",),
        **{f"fig4_{key}": ("fig4_kx", "fig4_ky") for key in ("R", "I", "P", "R_rot", "I_rot", "P_rot")},
        **{f"fig5_{key}": ("fig5_sample",) for key in ("label", "y", "z", "chern")},
        "fig6_normal": ("fig6_x1", "fig6_x2"),
        "fig6_pair": ("fig6_x1", "fig6_x2"),
    },
    **dict.fromkeys(GAP_PANELS, _GAP_MAP_DIMS),
    "pure_gauge": {
        "fig10_l2": ("fig10_l2",),
        "fig12_l1": ("fig12_l1",),
        "fig12_l2": ("fig12_l2",),
        **{f"fig10_corr_L{L1}_{phase}": ("fig10_l2",) for L1 in (4, 6) for phase in PHASES_FIG10},
        **{f"fig12_W_{phase}": ("fig12_l1", "fig12_l2") for phase in "BCD"},
    },
    **{
        stage: {"t": ("t",), **{f"{key}_{phase}": ("t",) for key in ("gap", "residual") for phase in points}}
        for stage, points in FIG13_POINTS.items()
    },
    "matter_gauge": {
        "l": ("l",),
        "l1": ("l1",),
        "l2": ("l2",),
        **{f"W_{phase}": ("l1", "l2") for phase in PHASES},
        **{f"{key}_{phase}": ("l",) for key in ("meson", "half", "rect", "rho") for phase in PHASES},
    },
    "cuts": {
        **{f"fig18_{key}": ("fig18_y",) for key in ("y", "wilson", "thooft", "meson", "gap", "residual")},
        **{f"fig19_{key}": ("fig19_y",) for key in ("y", "wilson_L6", "wilson_L8")},
    },
}


def _pmap(fn, tasks, workers: int, label: str, checkpoint: Path | None = None) -> list:
    """Map `fn` over `tasks`, in spawned single-thread worker processes when `workers > 1`.

    With `checkpoint`, the results so far are saved there about once a minute and a rerun
    continues after them.
    """
    out = list(np.load(checkpoint)) if checkpoint is not None and checkpoint.exists() else []
    todo = tasks[len(out) :]
    t0 = last = time.perf_counter()
    with contextlib.ExitStack() as stack:
        if workers > 1:
            # One XLA thread per worker: the scan is parallel over parameter points already
            os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
            pool = stack.enter_context(mp.get_context("spawn").Pool(workers))
            results = pool.imap(fn, todo, chunksize=1)
        else:
            results = map(fn, todo)
        for res in results:
            out.append(res)
            if (now := time.perf_counter()) - last < 60 and len(out) < len(tasks):
                continue
            last = now
            print(f"  [{label}] {len(out)}/{len(tasks)} in {now - t0:.0f} s", flush=True)
            if checkpoint is not None:
                checkpoint.parent.mkdir(parents=True, exist_ok=True)
                tmp = checkpoint.with_suffix(".tmp")
                with tmp.open("wb") as file:
                    np.save(file, np.array(out))
                tmp.replace(checkpoint)
    return out


def _gap_task(task: tuple[float, float, float, int, int]) -> tuple[float, float]:
    t, y, z, L1, m = task
    with jax.enable_x64():
        res = gpeps.gauged_transfer_spectrum(t, y, z, L1, krylov_m=m)
    return float(res.gap), float(res.residual)


# ---------------------------------------------------------------------------
# Compute stages
# ---------------------------------------------------------------------------


def stage_matter(**_) -> dict[str, np.ndarray]:
    """Figs. 4–6: Bloch covariance, Chern numbers on the gapless lines, magic-point correlators."""
    data: dict[str, np.ndarray] = {}
    state = gpeps.u1_matter_gfpeps(0.2785, 0.5469, 0.9575)
    k = jnp.linspace(-jnp.pi, jnp.pi, 200, endpoint=False)
    kx, ky = jnp.meshgrid(k, k, indexing="ij")
    R, P, I = gpeps.u1_bloch_components(state, kx, ky)
    R_rot, P_rot, I_rot = gpeps.u1_bloch_components(state, -ky, kx)
    E, R0, P0, I0 = gpeps.u1_parent_dispersion(0.2785, 0.5469, 0.9575, kx, ky)
    data.update(fig4_k=k, fig4_R=R, fig4_I=I, fig4_P=P, fig4_R_rot=R_rot, fig4_I_rot=I_rot, fig4_P_rot=P_rot)
    data["fig4_c4_error"] = max(float(jnp.max(jnp.abs(a - b))) for a, b in ((R_rot, R), (I_rot, P), (P_rot, -I)))
    data["fig4_closed_form_error"] = max(
        float(jnp.max(jnp.abs(a - b / E))) for a, b in ((R, R0), (P, P0), (I, I0))
    )

    # Fig. 5: Chern number of the BdG Hamiltonian at sample points of each gapless set, t = 1
    samples = [
        ("A", 2.0, 3.0), ("A", 0.5, 1.5), ("A", 2.0, 1.0), ("A", -0.5, 0.5), ("A", 0.5, -0.5),
        ("A", -2.0, -1.0), ("A", -0.5, -1.5), ("A", -2.0, -3.0),
        ("B", -2.0, 3.0), ("B", -0.5, 1.5), ("B", -2.0, 1.0), ("B", 0.5, 0.5), ("B", -0.5, -0.5),
        ("B", 2.0, -1.0), ("B", 0.5, -1.5), ("B", 2.0, -3.0),
        *[("C", sy * 2.0, sz * math.sqrt(3.0)) for sy in (1, -1) for sz in (1, -1)],
        ("D", 0.0, 1.0), ("D", 0.0, -1.0), ("E", 1.0, 0.0), ("E", -1.0, 0.0),
        ("gapped", 0.0, 0.0), ("gapped", 0.0, 2.5), ("gapped", 2.0, 0.5), ("gapped", 1.0, math.sqrt(2.0)),
    ]
    data["fig5_label"] = np.array([s[0] for s in samples])
    data["fig5_y"] = np.array([s[1] for s in samples])
    data["fig5_z"] = np.array([s[2] for s in samples])
    data["fig5_chern"] = np.array([float(gpeps.u1_chern_number_bcs(1.0, y, z, n_grid=64)) for _, y, z in samples])

    magic = gpeps.u1_matter_gfpeps(0.6324, 1.0, math.sqrt(2.0))
    normal, pair = gpeps.u1_realspace_correlators(magic, 50, 50)
    data.update(fig6_normal=jnp.abs(normal), fig6_pair=jnp.abs(pair))
    return data


def stage_gap_map(
    stage: str, *, workers: int, gap_step: float, krylov_m: int, shard: tuple[int, int] | None = None, **_
) -> dict[str, np.ndarray] | None:
    r"""One panel of Fig. 8: $\Delta(y, z)$ on $[-2.5, 2.5] \times [-1.75, 1.75]$.

    Only the part of the plane that is independent under the virtual symmetries is computed:
    $y, z \ge 0$ at $t = 0$ (both signs are irrelevant) and $z \ge 0$ at $t > 0$
    ($(y, z) \to (-y, -z)$ only). The points are checkpointed in part files, so an interrupted
    run resumes. With `shard = (k, n)` only every $n$-th point, starting at the $k$-th, is
    computed; a run without `shard` completes and merges the parts.
    """
    t, L1 = GAP_PANELS[stage]
    y_pos = np.arange(0.0, 2.5 + 1e-9, gap_step)
    z_pos = np.arange(0.0, 1.75 + 1e-9, gap_step)
    y_full = np.concatenate((-y_pos[:0:-1], y_pos))
    z_full = np.concatenate((-z_pos[:0:-1], z_pos))
    ys = y_pos if t == 0.0 else y_full
    tasks = [(t, float(y), float(z), L1, krylov_m) for y in ys for z in z_pos]

    def part(k: int, n: int) -> Path:
        return DATA_DIR / f"{stage}.part{k}of{n}.npy"

    if shard is not None:
        _pmap(_gap_task, tasks[shard[0] :: shard[1]], workers, stage, part(*shard))
        return None
    counts = {int(path.stem.rpartition("of")[2]) for path in DATA_DIR.glob(f"{stage}.part*of*.npy")} or {1}
    if len(counts) > 1:
        raise ValueError(f"{stage}: part files with different shard counts {sorted(counts)} in {DATA_DIR}")
    (n,) = counts
    res = np.empty((len(tasks), 2))
    for k in range(n):
        res[k::n] = _pmap(_gap_task, tasks[k::n], workers, stage, part(k, n))
    for k in range(n):
        part(k, n).unlink()
    res = res.reshape(len(ys), len(z_pos), 2)
    if t == 0.0:
        res = np.concatenate((res[:0:-1], res), axis=0)
    # (y, z) -> (-y, -z): the z < 0 half is the point reflection of the z > 0 half
    full = np.concatenate((res[::-1, :0:-1], res), axis=1)
    shape = full.shape[:2]
    return {
        "y": y_full, "z": z_full, "gap": full[..., 0], "residual": full[..., 1], "computed_points": len(tasks),
        # Provenance, filled in by `degeneracy` and `refine` (see `_set`)
        "correction": np.zeros(shape, np.int8), "correction_reasons": np.array(CORRECTIONS),
        "first_pass_gap": np.full(shape, np.nan), "first_pass_residual": np.full(shape, np.nan),
        "deficit": np.full(shape, np.nan),
    }


def _images(t: float, y: float, z: float) -> set[tuple[float, float]]:
    """Points of the $(y, z)$ plane with the same gap: both signs together, and separately at $t = 0$."""
    return {(y, z), (-y, -z)} | ({(y, -z), (-y, z)} if t == 0.0 else set())


def _classes(t: float, d: dict[str, np.ndarray], mask: np.ndarray) -> list[tuple[float, float]]:
    """One point `(y, z)` per symmetry class of the gap map `d` where `mask` holds."""
    return sorted({max(_images(t, float(d["y"][i]), float(d["z"][j]))) for i, j in np.argwhere(mask)})


def _set(d: dict[str, np.ndarray], t: float, y: float, z: float, **values) -> None:
    """Set fields of the gap map `d` at `(y, z)` and its images; a corrected point keeps its first-pass values."""
    for yi, zi in _images(t, y, z):
        index = np.argmin(np.abs(d["y"] - yi)), np.argmin(np.abs(d["z"] - zi))
        if "gap" in values and d["correction"][index] == 0:
            d["first_pass_gap"][index], d["first_pass_residual"][index] = d["gap"][index], d["residual"][index]
        for key, value in values.items():
            d[key][index] = value


def _first_pass(d: dict[str, np.ndarray], key: str) -> np.ndarray:
    """The `gap` or `residual` of a gap map as its stage computed it, before `degeneracy` and `refine`."""
    return np.where(d["correction"] > 0, d[f"first_pass_{key}"], d[key])


def _isolated_jump(gap: np.ndarray) -> np.ndarray:
    padded = np.pad(gap, 1, constant_values=np.inf)
    neighbours = np.stack([padded[:-2, 1:-1], padded[2:, 1:-1], padded[1:-1, :-2], padded[1:-1, 2:]])
    return np.abs(gap - neighbours).min(axis=0) > JUMP


def _correct_panels(stage: str, select, correct) -> None:
    """Apply `correct(d, t, L1, y, z)` to one point per class of `select(d)` and save the gap maps that changed."""
    for panel, (t, L1) in GAP_PANELS.items():
        if (d := _load(panel)) is None or not (points := _classes(t, d, select(d))):
            continue
        t0 = time.perf_counter()
        for y, z in points:
            correct(d, t, L1, y, z)
        _write(panel, d)
        print(f"[{stage}] {panel}: {len(points)} points in {time.perf_counter() - t0:.1f} s", flush=True)


def stage_degeneracy(*, krylov_m: int, **_) -> None:
    r"""Fig. 8: check every isolated jump of the first-pass gap maps for a degenerate leading eigenvalue.

    One Lanczos pass returns the gap to the next distinct eigenvalue, so a point where
    $\lambda_1$ is degenerate stands out from its neighbours. Each checked point keeps its
    two-start `deficit`; above `DEGENERACY_TOL` its gap is set to zero. Checked points are skipped.
    """

    def correct(d, t, L1, y, z):
        deficit = float(gpeps.gauged_leading_degeneracy(t, y, z, L1, krylov_m=krylov_m))
        _set(d, t, y, z, deficit=deficit)
        if deficit > DEGENERACY_TOL:
            _set(d, t, y, z, gap=0.0, residual=0.0, correction=DEGENERATE)

    _correct_panels("degeneracy", lambda d: _isolated_jump(_first_pass(d, "gap")) & np.isnan(d["deficit"]), correct)


def stage_refine(*, krylov_m: int, **_) -> None:
    """Fig. 8: recompute the unconverged points of the gap maps with four times the Krylov dimension.

    Points corrected before are skipped.
    """

    def correct(d, t, L1, y, z):
        gap, residual = _gap_task((t, y, z, L1, 4 * krylov_m))
        _set(d, t, y, z, gap=gap, residual=residual, correction=REFINED)

    _correct_panels("refine", lambda d: (d["residual"] >= RESIDUAL_TOL) & (d["correction"] == 0), correct)


GAP_CORRECTIONS = {"degeneracy": stage_degeneracy, "refine": stage_refine}


def _wilson_grid(t: float, y: float, z: float, fp: tuple) -> np.ndarray:
    """Wilson loops on the L1 = 8 cylinder for l1 = 1..7 (rows) and l2 = 1..20 (columns)."""
    return np.stack(
        [np.asarray(gpeps.rectangular_wilson_loop(t, y, z, 8, l1, range(1, 21), fixed_point=fp)) for l1 in range(1, 8)]
    )


def _pure_gauge_task(phase: str) -> np.ndarray:
    y, z = PHASES[phase]
    with jax.enable_x64():
        return _wilson_grid(0.0, y, z, gpeps.gauged_cylinder_fixed_point(0.0, y, z, 8))


def stage_pure_gauge(*, workers: int, **_) -> dict[str, np.ndarray]:
    """Fig. 10 (non-contractible loop correlator, L1 = 4 and 6) and Fig. 12 (Wilson loops, L1 = 8)."""
    data: dict[str, np.ndarray] = {"fig10_l2": np.arange(10), "fig12_l1": np.arange(1, 8), "fig12_l2": np.arange(1, 21)}
    for phase, (y, z) in PHASES_FIG10.items():
        for L1 in (4, 6):
            w, corr = gpeps.wilson_loop_correlator(0.0, y, z, L1, 9)
            data[f"fig10_W_L{L1}_{phase}"], data[f"fig10_corr_L{L1}_{phase}"] = w, corr
    phases = ("B", "C", "D")
    for phase, W in zip(phases, _pmap(_pure_gauge_task, phases, min(workers, 3), "fig12")):
        data[f"fig12_W_{phase}"] = W
    return data


def stage_gap_vs_t(stage: str, *, workers: int, krylov_m: int, **_) -> dict[str, np.ndarray]:
    """Fig. 13: gap as a function of t at L1 = 8, at the caption's points or at the alternative point for A."""
    points = FIG13_POINTS[stage]
    t = np.concatenate(([0.0], np.geomspace(0.005, 0.6, 16), np.linspace(0.6, 6.4, 30)[1:]))
    tasks = [(float(tv), y, z, 8, krylov_m) for y, z in points.values() for tv in t]
    res = np.array(_pmap(_gap_task, tasks, workers, "fig13")).reshape(len(points), len(t), 2)
    data: dict[str, np.ndarray] = {"t": t}
    for i, phase in enumerate(points):
        data[f"gap_{phase}"], data[f"residual_{phase}"] = res[i, :, 0], res[i, :, 1]
    return data


def _matter_gauge_task(phase: str) -> dict[str, np.ndarray]:
    y, z = PHASES[phase]
    lengths = list(range(1, 22, 2))
    with jax.enable_x64():
        fp = gpeps.gauged_cylinder_fixed_point(1.0, y, z, 8)
        W = _wilson_grid(1.0, y, z, fp)
        meson = gpeps.meson_string_expectation(1.0, y, z, 8, lengths, fixed_point=fp)
        half, rect, rho = gpeps.fredenhagen_marcu_horseshoe(1.0, y, z, 8, lengths, width=4, fixed_point=fp)
    return {"W": W, "meson": np.asarray(meson), "half": np.asarray(half), "rect": np.asarray(rect), "rho": np.asarray(rho)}


def stage_matter_gauge(*, workers: int, **_) -> dict[str, np.ndarray]:
    """Figs. 14, 16, 17: mesons, Wilson loops and the horseshoe order parameter at t = 1, L1 = 8."""
    data: dict[str, np.ndarray] = {"l": np.arange(1, 22, 2), "l1": np.arange(1, 8), "l2": np.arange(1, 21)}
    for phase, res in zip(PHASES, _pmap(_matter_gauge_task, list(PHASES), min(workers, 4), "figs14-17")):
        data.update({f"{key}_{phase}": val for key, val in res.items()})
    return data


def _cut_task(task: tuple[str, float]) -> tuple[float, ...]:
    kind, y = task
    with jax.enable_x64():
        if kind == "fig18":
            fp = gpeps.gauged_cylinder_fixed_point(1.0, y, 1.5, 6)
            spectrum = gpeps.gauged_transfer_spectrum(1.0, y, 1.5, 6, krylov_m=60)
            return (
                abs(complex(gpeps.rectangular_wilson_loop(1.0, y, 1.5, 6, 3, [5], fixed_point=fp)[0])),
                abs(complex(gpeps.thooft_loop_expectation(1.0, y, 1.5, 6, 3, 5, q=1.0, fixed_point=fp))),
                abs(complex(gpeps.meson_string_expectation(1.0, y, 1.5, 6, [5], fixed_point=fp)[0])),
                float(spectrum.gap),
                float(spectrum.residual),
            )
        z = 0.5 + 4.0 * y / 3.0
        return tuple(
            abs(complex(gpeps.rectangular_wilson_loop(1.0, y, z, L1, 4, [3])[0])) for L1 in (6, 8)
        )


def stage_cuts(*, workers: int, **_) -> dict[str, np.ndarray]:
    """Fig. 18 (z = 1.5, L1 = 6) and Fig. 19 (4 x 3 Wilson loop on z = 1/2 + 4y/3, L1 = 6 and 8)."""
    y18, y19 = np.linspace(0.0, 3.0, 61), np.linspace(0.0, 2.0, 41)
    res = _pmap(_cut_task, [("fig18", float(y)) for y in y18] + [("fig19", float(y)) for y in y19], workers, "cuts")
    r18, r19 = np.array(res[: len(y18)]), np.array(res[len(y18) :])
    return {
        "fig18_y": y18, "fig18_wilson": r18[:, 0], "fig18_thooft": r18[:, 1], "fig18_meson": r18[:, 2],
        "fig18_gap": r18[:, 3], "fig18_residual": r18[:, 4],
        "fig19_y": y19, "fig19_wilson_L6": r19[:, 0], "fig19_wilson_L8": r19[:, 1],
    }


def run_stage(stage: str, *, force: bool, **options) -> None:
    if stage in GAP_CORRECTIONS:
        # These update the cached gap maps and skip the points they have already corrected
        GAP_CORRECTIONS[stage](**options)
        return
    if (DATA_DIR / f"{stage}.nc").exists() and not force:
        print(f"[{stage}] cached", flush=True)
        return
    t0 = time.perf_counter()
    if stage in GAP_PANELS:
        data = stage_gap_map(stage, **options)
    elif stage in FIG13_POINTS:
        data = stage_gap_vs_t(stage, **options)
    else:
        data = {
            "matter": stage_matter, "pure_gauge": stage_pure_gauge, "matter_gauge": stage_matter_gauge,
            "cuts": stage_cuts,
        }[stage](**options)
    if data is None:
        print(f"[{stage}] shard done in {time.perf_counter() - t0:.1f} s", flush=True)
        return
    data["compute_seconds"] = time.perf_counter() - t0
    _write(stage, data)
    print(f"[{stage}] done in {data['compute_seconds']:.1f} s", flush=True)


def _write(stage: str, data: dict) -> None:
    write_arrays(DATA_DIR / f"{stage}.nc", data, DIMS[stage])


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


def _save(fig, stem: str) -> None:
    """Write the vector PDF next to the script and a WebP copy for the docs page."""
    plotting.savefig(fig, BENCH_DIR / f"{stem}.pdf", webp=ASSETS_DIR / f"{stem}.webp", close=True)


def _load(stage: str) -> dict[str, np.ndarray] | None:
    path = DATA_DIR / f"{stage}.nc"
    return read_arrays(path, as_dict=True) if path.exists() else None


def _drawn_gap(d: dict[str, np.ndarray]) -> np.ndarray:
    """Gap map with unconverged points as NaN."""
    return np.where(d["residual"] < RESIDUAL_TOL, d["gap"], np.nan)


def _neg_log(W: np.ndarray) -> np.ndarray:
    return -np.log(np.abs(W))


def plot_matter(d: dict[str, np.ndarray]) -> None:
    import matplotlib.pyplot as plt

    C = plotting
    ext = [-math.pi, math.pi, -math.pi, math.pi]
    # The paper's panels have unlabelled axes with k_1 running vertically (matrix rows); every
    # panel has its own colour scale there, so only the pattern is compared.
    fig, axes = plt.subplots(2, 3, figsize=(8.4, 5.0), sharex=True, sharey=True)
    panels = [
        ("fig4_R", r"$R(\mathbf{k})$"), ("fig4_I", r"$I(\mathbf{k})$"), ("fig4_P", r"$P(\mathbf{k})$"),
        ("fig4_R_rot", r"$R(\Lambda\mathbf{k}) = R(\mathbf{k})$"),
        ("fig4_I_rot", r"$I(\Lambda\mathbf{k}) = P(\mathbf{k})$"),
        ("fig4_P_rot", r"$P(\Lambda\mathbf{k}) = -I(\mathbf{k})$"),
    ]
    for ax, (key, title) in zip(axes.flat, panels):
        colors = {"cmap": "viridis"} if "_R" in key else C.signed_colors()
        im = ax.imshow(d[key], origin="lower", extent=ext, **colors)
        ax.set(title=title, xticks=[-2, 0, 2], yticks=[-2, 0, 2])
        fig.colorbar(im, ax=ax)
    for ax in axes[1]:
        ax.set_xlabel(r"$k_2$")
    for ax in axes[:, 0]:
        ax.set_ylabel(r"$k_1$")
    _save(fig, "repro_1507_fig04_bloch")

    fig, ax = plt.subplots(figsize=(6.0, 4.6))
    line = np.linspace(-3.0, 3.0, 2)
    colors = {"A": C.BLUE, "B": C.RUST, "C": C.TEAL, "D": C.PLUM, "E": C.GOLD, "gapped": C.GRAY}
    for offset in (1.0, -1.0):
        ax.plot(line, line + offset, color=colors["A"], lw=1.6)
        ax.plot(line, -line + offset, color=colors["B"], lw=1.6)
    y_hyp = np.linspace(1.0, 3.0, 400)
    for sy in (1.0, -1.0):
        for sz in (1.0, -1.0):
            ax.plot(sy * y_hyp, sz * np.sqrt(y_hyp**2 - 1.0), color=colors["C"], lw=1.6)
    ax.plot([0, 0], [1, -1], "o", color=colors["D"], ms=8, zorder=5)
    ax.plot([1, -1], [0, 0], "o", color=colors["E"], ms=8, zorder=5)
    for label, y, z, chern in zip(d["fig5_label"], d["fig5_y"], d["fig5_z"], d["fig5_chern"]):
        on_line = str(label) in "ABC"
        ax.annotate(
            f"{round(float(chern)):+d}".replace("+0", "0"), (y, z), xytext=(4, 5) if on_line else (7, -3),
            textcoords="offset points", color=colors[str(label)], fontsize=8, fontweight="bold",
        )
        if on_line or str(label) == "gapped":
            ax.plot([y], [z], ".", color=colors[str(label)], ms=5)
    handles = [
        plt.Line2D([], [], color=colors["A"], label=r"A: $z = y \pm 1$"),
        plt.Line2D([], [], color=colors["B"], label=r"B: $z = -y \pm 1$"),
        plt.Line2D([], [], color=colors["C"], label=r"C: $y^2 - z^2 = 1$"),
        plt.Line2D([], [], color=colors["D"], marker="o", ls="none", label=r"D: $(0, \pm 1)$"),
        plt.Line2D([], [], color=colors["E"], marker="o", ls="none", label=r"E: $(\pm 1, 0)$"),
        plt.Line2D([], [], color=colors["gapped"], marker=".", ls="none", label="gapped sample"),
    ]
    ax.legend(handles=handles, loc="center left", bbox_to_anchor=(1.0, 0.5))
    ax.set(xlim=(-2.6, 2.6), ylim=(-3.9, 3.9), xlabel=r"$y$", ylabel=r"$z$")
    ax.set_title("Gapless lines with computed Chern numbers")
    _save(fig, "repro_1507_fig05_phasediag")

    fig, axes = plt.subplots(1, 2, figsize=(7.8, 3.5))
    for ax, key, title, vmin, vmax in [
        (axes[0], "fig6_normal", r"$\ln|\langle\psi^\dagger_{\mathbf{x}}\psi_{\mathbf{0}}\rangle|$", -52, -1),
        (axes[1], "fig6_pair", r"$\ln|\langle\psi^\dagger_{\mathbf{x}}\psi^\dagger_{\mathbf{0}}\rangle|$", -52, -11),
    ]:
        im = ax.imshow(np.log(np.maximum(d[key], 1e-300)).T, origin="lower", cmap="turbo", vmin=vmin, vmax=vmax)
        ax.set(title=title, xlabel=r"$x_1$", ylabel=r"$x_2$", xticks=[0, 49], yticks=[0, 49])
        fig.colorbar(im, ax=ax)
    _save(fig, "repro_1507_fig06_realspace")


def plot_gap_maps(panels: dict[str, dict[str, np.ndarray]]) -> None:
    """Fig. 8."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(7.8, 6.0), sharex=True, sharey=True)
    cmap = plt.get_cmap("turbo").copy()
    cmap.set_bad("white")
    for ax, stage in zip(axes.flat, GAP_PANELS):
        t, L1 = GAP_PANELS[stage]
        ax.set_title(rf"$t = {t:g}$, $L_1 = {L1}$")
        if stage not in panels:
            ax.text(0.5, 0.5, "not computed", transform=ax.transAxes, ha="center")
            continue
        d = panels[stage]
        im = ax.pcolormesh(d["y"], d["z"], _drawn_gap(d).T, shading="nearest", cmap=cmap, vmin=0.0, vmax=1.0)
        ax.set_title(rf"$t = {t:g}$, $L_1 = {L1}$ ({len(d['y'])}$\times${len(d['z'])})")
    for ax in axes[1]:
        ax.set_xlabel(r"$y$")
    for ax in axes[:, 0]:
        ax.set_ylabel(r"$z$")
    fig.colorbar(im, ax=axes, shrink=0.7, label=r"$\Delta$")
    _save(fig, "repro_1507_fig08_gap_maps")


def plot_pure_gauge(d: dict[str, np.ndarray]) -> None:
    import matplotlib.pyplot as plt

    C = plotting
    # Left: the caption's settings. Right: the settings that reproduce the published values.
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 4.0), sharey=True)
    for ax, L1, shift, xlabel in [
        (axes[0], 6, 0, r"row separation $l_2$"),
        (axes[1], 4, 1, r"row separation minus one"),
    ]:
        for (phase, (y, z)), marker, color in zip(PHASES_FIG10.items(), "ox>s", (C.BLUE, C.TEAL, C.RUST, C.GOLD)):
            ax.semilogy(
                d["fig10_l2"][shift:] - shift, np.abs(d[f"fig10_corr_L{L1}_{phase}"][shift:]), marker,
                color=color, mfc="none", ms=5, label=rf"{phase}: $(y, z) = ({y:g}, {z:g})$",
            )
        ax.set(xlim=(-0.2, 9), ylim=(1e-35, 1e-5), xlabel=xlabel, title=rf"$t = 0$, $L_1 = {L1}$")
    axes[0].set_ylabel(r"$|\langle W^{\mathrm{NC}} W^{\mathrm{NC}}\rangle - \langle W^{\mathrm{NC}}\rangle^2|$")
    axes[1].legend(loc="upper right")
    _save(fig, "repro_1507_fig10_wilsoncorr")

    area = np.outer(d["fig12_l1"], d["fig12_l2"])
    perimeter = 2.0 * np.add.outer(d["fig12_l1"], d["fig12_l2"])
    fig, axes = plt.subplots(1, 3, figsize=(8.6, 3.0))
    for ax, phase, x, xlabel, color in [
        (axes[0], "B", area, r"$A = l_1 l_2$", C.RUST),
        (axes[1], "C", perimeter, r"$P = 2(l_1 + l_2)$", C.BLUE),
        (axes[2], "D", perimeter, r"$P = 2(l_1 + l_2)$", C.BLUE),
    ]:
        y, z = PHASES[phase]
        ax.plot(x.ravel(), _neg_log(d[f"fig12_W_{phase}"]).ravel(), ".", color=color, ms=3)
        ax.set(xlabel=xlabel, title=rf"{phase}: $t = 0$, $y = {y:g}$, $z = {z:g}$")
    axes[0].set_ylabel(r"$-\ln\langle W(l_1, l_2)\rangle$")
    _save(fig, "repro_1507_fig12_wloops_t0")


def plot_gap_vs_t(d: dict[str, np.ndarray]) -> None:
    import matplotlib.pyplot as plt

    C = plotting
    fig, ax = plt.subplots(figsize=(6.0, 4.2))
    inset = ax.inset_axes([0.1, 0.09, 0.42, 0.4])
    for phase, marker, color in zip("BADC", "ox>s", (C.BLUE, C.TEAL, C.RUST, C.GOLD)):
        y, z = PHASES[phase]
        gap = np.where(d[f"residual_{phase}"] < RESIDUAL_TOL, d[f"gap_{phase}"], np.nan)
        style = dict(marker=marker, ls="none", color=color, mfc="none")
        ax.plot(d["t"], gap, ms=4.5, label=rf"$(y, z) = ({y:g}, {z:g})$", **style)
        inset.plot(d["t"], gap, ms=3, **style)
    if (alt := _load("gap_vs_t_alt")) is not None:
        y, z = FIG13_POINTS["gap_vs_t_alt"]["A_alt"]
        ax.plot(alt["t"], alt["gap_A_alt"], "+", color=C.GRAY, ms=5, label=rf"$(y, z) = ({y:g}, {z:g})$")
    ax.set(xlim=(0, 6.45), ylim=(0, 1.02), xlabel=r"$t$", ylabel=r"$\Delta$", title=r"$L_1 = 8$")
    inset.set(xlim=(0, 0.6), ylim=(0.998, 1.0001), yticks=[0.998, 1.0])
    inset.tick_params(labelsize=7)
    ax.legend(loc="lower right")
    _save(fig, "repro_1507_fig13_increase_t")


def plot_matter_gauge(d: dict[str, np.ndarray]) -> None:
    import matplotlib.pyplot as plt

    C = plotting
    styles = {"A": ("s", C.RUST), "B": ("o", C.BLUE), "C": ("*", C.PLUM), "D": ("^", C.INK)}
    for key, stem, ylabel, ylim in [
        ("meson", "repro_1507_fig14_mesons", r"$\ln|\langle M^\dagger(l)\rangle|$", (-70, 0)),
        ("rho", "repro_1507_fig17_horseshoe", r"$\ln|\rho(l)|$", (-8.5, 1)),
    ]:
        fig, ax = plt.subplots(figsize=(5.4, 4.2))
        for phase, (marker, color) in styles.items():
            ax.plot(d["l"], np.log(np.abs(d[f"{key}_{phase}"])), marker, color=color, mfc="none", ms=5.5, label=phase)
        ax.set(xlim=(0, 22.5), xticks=range(0, 21, 5), ylim=ylim, xlabel=r"$l$", ylabel=ylabel, title=r"$t = 1$, $L_1 = 8$")
        ax.legend(loc="lower left")
        _save(fig, stem)

    area = np.outer(d["l1"], d["l2"])
    perimeter = 2.0 * np.add.outer(d["l1"], d["l2"])
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.6))
    for ax, phase in zip(axes.flat, "ABCD"):
        y, z = PHASES[phase]
        x, xlabel, color = (area, r"$A = l_1 l_2$", C.RUST) if phase == "B" else (perimeter, r"$P = 2(l_1 + l_2)$", C.BLUE)
        ax.plot(x.ravel(), _neg_log(d[f"W_{phase}"]).ravel(), "*", color=color, ms=3.5)
        ax.set(xlabel=xlabel, ylabel=r"$-\ln\langle W(l_1, l_2)\rangle$", title=rf"{phase}: $t = 1$, $y = {y:g}$, $z = {z:g}$")
    _save(fig, "repro_1507_fig16_wloops_t1")


def plot_cuts(d: dict[str, np.ndarray]) -> None:
    import matplotlib.pyplot as plt

    C = plotting
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    right = ax.twinx()
    right.spines["right"].set_visible(True)
    y = d["fig18_y"]
    gap = np.where(d["fig18_residual"] < RESIDUAL_TOL, d["fig18_gap"], np.nan)
    lines = [
        *ax.semilogy(y, d["fig18_wilson"], "*", color=C.BLUE, ms=4.5, label=r"Wilson loop $3 \times 5$"),
        *ax.semilogy(y, d["fig18_meson"], "+", color=C.BLUE, ms=5, label=r"meson $l = 5$"),
        *right.plot(y, gap, "s", color=C.RUST, mfc="none", ms=3.5, label=r"gap $\Delta$"),
        *right.plot(y, d["fig18_thooft"], "o", color=C.RUST, mfc="none", ms=3.5, label=r"'t Hooft loop $3 \times 5$"),
    ]
    ax.set(xlim=(0, 3), ylim=(1e-8, 3e-2), xlabel=r"$y$", title=r"$L_1 = 6$, $t = 1$, $z = 1.5$")
    ax.tick_params(axis="y", colors=C.BLUE)
    right.set_ylim(0, 1.1)
    right.tick_params(axis="y", colors=C.RUST)
    ax.legend(handles=lines, loc="lower center", ncols=2)
    _save(fig, "repro_1507_fig18_phase_trans")

    fig, ax = plt.subplots(figsize=(5.8, 4.0))
    ax.plot(d["fig19_y"], 1e3 * d["fig19_wilson_L8"], "*", color=C.BLUE, ms=5, label=r"$L_1 = 8$")
    ax.plot(d["fig19_y"], 1e3 * d["fig19_wilson_L6"], ".", color=C.GRAY, ms=4, label=r"$L_1 = 6$")
    ax.set(xlim=(0, 2), ylim=(0, 1.8), xlabel=r"$y$", ylabel=r"$\langle W(4, 3)\rangle \times 10^3$")
    ax.set_title(r"$t = 1$, $z = 1/2 + 4y/3$")
    ax.legend()
    _save(fig, "repro_1507_fig19_wilson_diag")


def plot_all() -> None:
    import matplotlib

    matplotlib.use("Agg")
    with plotting.style():
        panels = {stage: d for stage in GAP_PANELS if (d := _load(stage)) is not None}
        if panels:
            plot_gap_maps(panels)
        for stage, plot in [
            ("matter", plot_matter), ("pure_gauge", plot_pure_gauge), ("gap_vs_t", plot_gap_vs_t),
            ("matter_gauge", plot_matter_gauge), ("cuts", plot_cuts),
        ]:
            if (d := _load(stage)) is not None:
                plot(d)


def write_summary() -> None:
    """Collect the headline numbers quoted in the README into `data/summary.json`."""
    summary: dict[str, object] = {"paper": "arXiv:1507.08837", "compute_seconds": {}}
    for stage in STAGES:
        if (d := _load(stage)) is None:
            continue
        summary["compute_seconds"][stage] = round(float(d["compute_seconds"]), 1)
        if stage == "matter":
            summary["fig4_c4_error"] = float(d["fig4_c4_error"])
            summary["fig4_closed_form_error"] = float(d["fig4_closed_form_error"])
            summary["fig5_chern"] = {
                label: sorted({round(float(c)) for c in d["fig5_chern"][d["fig5_label"] == label]})
                for label in ("A", "B", "C", "D", "E", "gapped")
            }
            x1, x2 = np.meshgrid(np.arange(50), np.arange(50), indexing="ij")
            odd = (x1 + x2) % 2 == 1
            summary["fig6_forbidden_max"] = float(max(d["fig6_normal"][odd].max(), d["fig6_pair"][~odd].max()))
        elif stage in GAP_PANELS:
            gap, first_gap, refined = _drawn_gap(d), _first_pass(d, "gap"), d["correction"] == REFINED
            summary[stage] = {
                "grid": [len(d["y"]), len(d["z"])],
                "computed_points": int(d["computed_points"]),
                "unconverged_points_first_pass": int(np.sum(_first_pass(d, "residual") >= RESIDUAL_TOL)),
                "unconverged_points": int(np.isnan(gap).sum()),
                "min_gap": float(np.nanmin(gap)),
                "refined_points": int(refined.sum()),
                "refined_max_residual": float(d["residual"][refined].max(initial=0.0)),
                "degenerate_points": int(np.sum(d["correction"] == DEGENERATE)),
                "checked_jumps_y_z_first_pass_gap_deficit": [
                    [float(d["y"][i]), float(d["z"][j]), float(first_gap[i, j]), float(d["deficit"][i, j])]
                    for i, j in np.argwhere(np.isfinite(d["deficit"]))
                ],
            }
        elif stage == "pure_gauge":
            for L1 in (4, 6):
                summary[f"fig10_W_nc_L{L1}"] = {p: float(np.real(d[f"fig10_W_L{L1}_{p}"])) for p in PHASES_FIG10}
                summary[f"fig10_corr_L{L1}"] = {p: np.abs(d[f"fig10_corr_L{L1}_{p}"]).tolist() for p in PHASES_FIG10}
            chi = {p: np.asarray(gpeps.creutz_ratio(d[f"fig12_W_{p}"])) for p in "BCD"}
            # chi[i, j] belongs to (l1, l2) = (i + 2, j + 2)
            summary["fig12_creutz_B_l1_2to5_l2_2to10"] = [float(chi["B"][:4, :9].min()), float(chi["B"][:4, :9].max())]
            summary["fig12_creutz_C_l1_4_l2_gt4_max"] = float(np.abs(chi["C"][2, 3:]).max())
            summary["fig12_creutz_D_l1_4_l2_gt4_max"] = float(np.abs(chi["D"][2, 3:]).max())
            summary["fig12_neg_log_W_1x1"] = {p: float(_neg_log(d[f"fig12_W_{p}"])[0, 0]) for p in "BCD"}
            summary["fig12_neg_log_W_7x20"] = {p: float(_neg_log(d[f"fig12_W_{p}"])[-1, -1]) for p in "BCD"}
        elif stage == "gap_vs_t_alt":
            i = [int(np.argmin(np.abs(d["t"] - t_ref))) for t_ref in (3.0, 5.0, 6.4)]
            summary["fig13_gap_alt_t3_t5_t6.4"] = d["gap_A_alt"][i].tolist()
        elif stage == "gap_vs_t":
            for t_ref in (1.0, 3.0, 6.4):
                i = int(np.argmin(np.abs(d["t"] - t_ref)))
                summary[f"fig13_gap_t{d['t'][i]:.2f}"] = {p: float(d[f"gap_{p}"][i]) for p in PHASES}
            summary["fig13_max_residual"] = float(max(d[f"residual_{p}"].max() for p in PHASES))
        elif stage == "matter_gauge":
            summary["fig14_ln_meson_l1_l21"] = {
                p: [float(np.log(np.abs(d[f"meson_{p}"][i]))) for i in (0, -1)] for p in PHASES
            }
            summary["fig17_ln_rho_l1_l21"] = {p: [float(np.log(d[f"rho_{p}"][i])) for i in (0, -1)] for p in PHASES}
            summary["fig16_neg_log_W_7x20"] = {p: float(_neg_log(d[f"W_{p}"])[-1, -1]) for p in PHASES}
            chi_B = np.asarray(gpeps.creutz_ratio(d["W_B"]))
            summary["fig16_creutz_B_l1_2to4_l2_2to10"] = [float(chi_B[:3, :9].min()), float(chi_B[:3, :9].max())]
        elif stage == "cuts":
            for y_ref in (0.0, 0.65, 1.1, 1.85, 2.2, 3.0):
                i = int(np.argmin(np.abs(d["fig18_y"] - y_ref)))
                summary[f"fig18_y{y_ref:g}"] = {
                    key: float(d[f"fig18_{key}"][i]) for key in ("wilson", "meson", "gap", "thooft")
                }
            for L1 in (6, 8):
                w = d[f"fig19_wilson_L{L1}"]
                summary[f"fig19_peak_L{L1}"] = [float(d["fig19_y"][np.argmax(w)]), float(w.max())]
    (DATA_DIR / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce the numerical figures of arXiv:1507.08837.")
    parser.add_argument("--stages", default=",".join(STAGES), help=f"Comma-separated subset of {STAGES}.")
    parser.add_argument("--plot-only", action="store_true", help="Render figures from cached data only.")
    parser.add_argument("--no-plot", action="store_true", help="Compute and cache data without rendering.")
    parser.add_argument("--force", action="store_true", help="Recompute stages even if cached.")
    parser.add_argument("--workers", type=int, default=1, help="Worker processes for parameter scans.")
    parser.add_argument("--gap-step", type=float, default=0.05, help="Grid spacing in y and z for Fig. 8.")
    parser.add_argument("--shard", default=None, help="k/n: compute only part k of n of a Fig. 8 panel.")
    parser.add_argument("--krylov-m", type=int, default=40, help="Krylov dimension of the gap calculations.")
    args = parser.parse_args()

    if not args.plot_only:
        for stage in args.stages.split(","):
            run_stage(
                stage, force=args.force, workers=args.workers, gap_step=args.gap_step, krylov_m=args.krylov_m,
                shard=None if args.shard is None else tuple(int(v) for v in args.shard.split("/")),
            )
    if not args.no_plot:
        plot_all()
        write_summary()


if __name__ == "__main__":
    with jax.enable_x64():
        main()
