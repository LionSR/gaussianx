"""Reproduce Tables I-II and Figs. 2-9 of Rodríguez-Guzmán, Jiménez-Hoyos & Scuseria (arXiv:1408.2567).

Uses `gaussianx.vqs.project_su2_spin`, `gaussianx.lattice.space_group_irrep`, and
`gaussianx.models.hubbard_fed` (`greedy_fed_hubbard`, `fed_intrinsic_densities`,
`fed_projected_observables`).

Run locally (M1 Ultra CPU, cached under data_1408/):
    OMP_NUM_THREADS=4 PYTHONPATH=src python benchmarks/lcgs_fermion/reproduce_1408_2567.py

Run full cluster-scale n (GPU / HPC):
    PYTHONPATH=src python benchmarks/lcgs_fermion/reproduce_1408_2567.py --cluster

Tables I-II with the published determinant counts, one row per call (22 rows, each resumable
from its checkpoint under runs/1408_basis/), then collect the energies and plot them:
    PYTHONPATH=src python benchmarks/lcgs_fermion/reproduce_1408_2567.py --basis-row 0
    PYTHONPATH=src python benchmarks/lcgs_fermion/reproduce_1408_2567.py --basis-row 0 --run replay
    PYTHONPATH=src python benchmarks/lcgs_fermion/reproduce_1408_2567.py --basis-row 0 --from-step 10  # resume without it
    PYTHONPATH=src python benchmarks/lcgs_fermion/reproduce_1408_2567.py --basis-row 0 --reevaluate
    PYTHONPATH=src python benchmarks/lcgs_fermion/reproduce_1408_2567.py --collect-basis
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
import numpy as np

from gaussianx import plotting
from gaussianx.experiment import read_arrays, read_rows, write_arrays, write_rows
from gaussianx.minimizers import solve_generalized_eigen
from gaussianx.models.hubbard_fed import (
    HubbardFEDSpec,
    fed_intrinsic_densities,
    fed_projected_observables,
    greedy_fed_hubbard,
)
from gaussianx.plotting import savefig, style

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data_1408"
BASIS_DIR = HERE / "runs" / "1408_basis"
ASSETS = HERE.parents[1] / "docs" / "assets" / "benchmarks" / "rodriguez_guzman_2014_fed"
DATA_DIR.mkdir(parents=True, exist_ok=True)

# Dimension names of the cached arrays. "n_det" counts the determinants of a growing expansion,
# "determinant" the ones whose densities are stored on the sites (x, y); momentum-space
# observables lie on the grid (qx, qy). Arrays left out are scalars.
_Q = ("qx", "qy")
DIMS = {
    "hubbard_4x4_tables_figs267": {
        **{f"t1_{name}": ("table1_row",) for name in ("U", "Ne", "E_sr", "E_fed", "nd", "ed")},
        **{name: ("fig2_U",) for name in ("fig2_U", "fig2_sr_err", "fig2_fed_err")},
        **{f"{name}_U{U}": _Q for name in ("nk", "Sq") for U in (4, 8, 12)},
    },
    "fig3_kappa_6x6_8x8": {f"{name}_L{L}": (f"n_det_L{L}",) for name in ("E", "kappa") for L in (6, 8)},
    "hubbard_16x4_figs4589": {
        **{f"E_U{U}": ("n_det",) for U in (2, 4, 8, 12)},
        **{f"{name}_U{U}": ("determinant", "x", "y") for name in ("sd", "cd") for U in (2, 8)},
        **{f"{name}_U{U}": _Q for name in ("nk", "Sq", "Dq") for U in (2, 4, 8, 12)},
        **{name: _Q for name in ("M2s_q", "M2d_q", "M2s_vc_q", "M2d_vc_q")},
    },
}

# Exact published Table I benchmarks (arXiv:1408.2567, energies per site in t units)
TABLE1_SPEC = [
    # (U, Ne, irrep, cpqmc, rcqmc, pub_ghf_fed, pub_n, ed); GHF-FED as printed, so its decimals give the rounding
    (4, 4, "B1", "-0.72094(1)", "-0.72063(1)", "-0.72064", 1, -0.72064),
    (8, 4, "B1", "-0.7082(1)", "-0.7075(2)", "-0.7076", 1, -0.7076),
    (12, 4, "B1", "-0.7010(1)", "-0.7002(3)", "-0.7003", 1, -0.7003),
    (4, 8, "B1", "-1.09693(2)", "-1.09597(6)", "-1.09591", 10, -1.09593),
    (8, 8, "B1", "-1.0307(1)", "-1.0282(2)", "-1.0288", 20, -1.0288),
    (12, 8, "B1", "-0.9962(1)", "-0.9940(3)", "-0.9939", 10, -0.9941),
    (4, 10, "A1", "-1.22368(2)", "-1.22380(4)", "-1.22380", 20, -1.22381),
    (8, 10, "A1", "-1.0948(1)", "-1.0942(2)", "-1.0942", 10, -1.0944),
    (12, 10, "A1", "-1.0292(1)", "-1.0278(4)", "-1.0283", 40, -1.0284),
    (4, 12, "B1", "-1.1104(1)", "-1.1084(2)", "-1.1081", 30, -1.1081),
    (8, 12, "A1", "-0.9376(1)", "-0.9329(5)", "-0.9327", 35, -0.9328),
    (12, 12, "A1", "-0.8557(1)", "-0.8507(6)", "-0.8509", 30, -0.8512),
    (4, 14, "B1", "-0.9863(1)", "-0.9840(1)", "-0.9840", 20, -0.9840),
    (8, 14, "B1", "-0.7461(1)", "-0.7417(8)", "-0.7417", 40, -0.7418),
    (12, 14, "B1", "-0.6296(2)", "-0.627(4)", "-0.6281", 30, -0.6282),
    (4, 16, "A1", "-0.85140(6)", "-0.85133(6)", "-0.85134", 10, -0.85137),
    (8, 16, "A1", "-0.5293(2)", "-0.5291(2)", "-0.5293", 10, -0.5293),
    (12, 16, "A1", "-0.3741(2)", "-0.3739(4)", "-0.3745", 10, -0.3745),
]

# Published Table II total energies (t units): UHF-FED[n], GHF-FED[n] and ED
TABLE2_SPEC = [
    # (U, Ne, irrep, pub_uhf_fed, uhf_n, pub_ghf_fed, ghf_n, ed)
    (4, 12, "B1", -17.7293, 130, -17.7296, 30, -17.7296),
    (8, 12, "A1", -14.9227, 160, -14.9232, 35, -14.925),
    (4, 14, "B1", -15.7422, 50, -15.7440, 20, -15.7446),
    (8, 14, "B1", -11.8665, 130, -11.8672, 40, -11.8688),
]

# Each published basis: GHF-FED rows of Table I and UHF-FED rows of Table II (the GHF rows
# of Table II repeat Table I). (ansatz, U, Ne, irrep, n, published E/N, ED E/N)
BASIS_ROWS = [("ghf", U, Ne, irrep, n, float(e_pub), ed) for U, Ne, irrep, _, _, e_pub, n, ed in TABLE1_SPEC] + [
    ("uhf", U, Ne, irrep, n, e_pub / 16.0, ed / 16.0) for U, Ne, irrep, e_pub, n, _, _, ed in TABLE2_SPEC
]
BASIS_MAX_ITER = 200
# Relative overlap cuts at which `--reevaluate` solves every leading block of a grown basis
REEVALUATE_CUTS = (1e-9, 1e-11, 1e-13)

# Exact published Fig. 2 half-filled 4x4 ED energies per site (Dagotto/Fano/Neuscamman)
FIG2_ED_PER_SITE = {2: -1.1684, 4: -0.85137, 8: -0.5293, 12: -0.3745, 16: -0.2877}
FIG2_VMC_ERR_PCT = {2: 0.24, 4: 0.69, 8: 0.93, 12: 0.45, 16: 0.41}


def _rhf_energy(Lx: int, Ly: int, Ne: int, U: float) -> float:
    """Standard symmetry-preserving RHF ground-state energy on Lx x Ly periodic Hubbard."""
    spec = HubbardFEDSpec(Lx, Ly, Ne, t=1.0, U=U)
    evals = np.linalg.eigvalsh(spec.hopping_matrix())
    k = Ne // 2
    e_kin = 2.0 * float(np.sum(evals[:k]))
    n_fill = Ne / float(Lx * Ly)
    e_u = float(U) * (Lx * Ly) * (0.5 * n_fill) ** 2
    return e_kin + e_u


def compute_table1_and_fig2_fig6_fig7(force: bool = False, cluster: bool = False):
    """Compute 4x4 UHF-FED (and GHF-FED for half-filled/key rows) for Tables I-II and Figs. 2, 6, 7."""
    p_path = DATA_DIR / "hubbard_4x4_tables_figs267.nc"
    if not force and p_path.exists():
        return read_arrays(p_path, as_dict=True)

    print("[1408] Computing 4x4 Hubbard SU(2)+D4 UHF-FED/GHF-FED (Tables I-II, Figs. 2, 6, 7)...")
    t0 = time.perf_counter()
    n_det_t1 = 12 if cluster else 4
    n_det_f2 = 10 if cluster else 6

    t1_rows = []
    obs_ne14 = {}
    for U, Ne, irrep, cpqmc, rcqmc, pub_ghf, pub_n, ed in TABLE1_SPEC:
        spec = HubbardFEDSpec(4, 4, Ne, t=1.0, U=float(U))
        nd = 1 if Ne == 4 else (n_det_f2 if Ne == 16 else n_det_t1)
        # UHF-FED with exact SU(2) spin projection + full T_r x D4 space-group irrep!
        res = greedy_fed_hubbard(
            spec, n_det=nd, ansatz="uhf", S=0.0, M=0.0, irrep=irrep,
            n_beta=6, max_opt_iter=45 if not cluster else 120, chunk_size=128, seed=100 * U + Ne,
        )
        e_per_site = float(res["energies"][-1]) / 16.0
        e_sr_per_site = float(res["energies"][0]) / 16.0
        t1_rows.append((U, Ne, irrep, e_sr_per_site, e_per_site, nd, ed))
        print(f"  4x4 U={U:2d} Ne={Ne:2d} ({irrep}): SR={e_sr_per_site:.5f}, FED[n={nd}]={e_per_site:.5f} (ED={ed:.5f})")

        if Ne == 14:
            obs = fed_projected_observables(
                res["orbitals"], res["coeffs"], res["projector"], 4, 4, compute_pairing=False, chunk_size=128
            )
            obs_ne14[f"nk_U{U}"] = obs["nk"]
            obs_ne14[f"Sq_U{U}"] = obs["S_q"]

    # Also compute U=2 and U=16 half-filled 4x4 for Fig. 2!
    fig2_U = np.array([2, 4, 8, 12, 16], dtype=np.int32)
    fig2_sr_err = np.zeros(5)
    fig2_fed_err = np.zeros(5)
    t1_map = {(r[0], r[1]): r for r in t1_rows}
    for i, U in enumerate(fig2_U):
        ed = FIG2_ED_PER_SITE[int(U)]
        if (int(U), 16) in t1_map:
            _, _, _, e_sr, e_fed, _, _ = t1_map[(int(U), 16)]
        else:
            spec = HubbardFEDSpec(4, 4, 16, t=1.0, U=float(U))
            res = greedy_fed_hubbard(
                spec, n_det=n_det_f2, ansatz="uhf", S=0.0, M=0.0, irrep="A1",
                n_beta=6, max_opt_iter=45 if not cluster else 120, chunk_size=128, seed=500 + int(U),
            )
            e_sr = float(res["energies"][0]) / 16.0
            e_fed = float(res["energies"][-1]) / 16.0
        fig2_sr_err[i] = 100.0 * (ed - e_sr) / ed
        fig2_fed_err[i] = 100.0 * (ed - e_fed) / ed
        print(f"  Fig2 U={U:2d}: SR err={fig2_sr_err[i]:.4f}%, FED err={fig2_fed_err[i]:.4f}%")

    # Save CSV summary of Table I
    with (DATA_DIR / "table1_4x4.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["U", "Ne", "irrep", "E_SR_per_site", "E_FED_per_site", "n_det", "E_ED_per_site"])
        for row in t1_rows:
            w.writerow(row)

    out = {
        "t1_U": np.array([r[0] for r in t1_rows]),
        "t1_Ne": np.array([r[1] for r in t1_rows]),
        "t1_E_sr": np.array([r[3] for r in t1_rows]),
        "t1_E_fed": np.array([r[4] for r in t1_rows]),
        "t1_nd": np.array([r[5] for r in t1_rows]),
        "t1_ed": np.array([r[6] for r in t1_rows]),
        "fig2_U": fig2_U,
        "fig2_sr_err": fig2_sr_err,
        "fig2_fed_err": fig2_fed_err,
        **obs_ne14,
    }
    write_arrays(p_path, out, DIMS["hubbard_4x4_tables_figs267"])
    print(f"[1408] 4x4 Tables & Figs 2,6,7 done in {time.perf_counter() - t0:.1f}s")
    return out


def compute_fig3_kappa_6x6_8x8(force: bool = False, cluster: bool = False):
    """Compute Fig. 3 correlation-energy recovery kappa(1/n) on half-filled 6x6 and 8x8 at U=4t."""
    p_path = DATA_DIR / "fig3_kappa_6x6_8x8.nc"
    if not force and p_path.exists():
        return read_arrays(p_path, as_dict=True)

    print("[1408] Computing Fig. 3: correlation energy kappa(1/n) on 6x6 (^1B1) and 8x8 (^1A1) at U=4t...")
    t0 = time.perf_counter()
    n6 = 20 if cluster else 4
    n8 = 16 if cluster else 3

    out = {}
    for L, irrep, e_exact, nd in [(6, "B1", -30.89, n6), (8, "A1", -55.09, n8)]:
        spec = HubbardFEDSpec(L, L, L * L, t=1.0, U=4.0)
        e_rhf = _rhf_energy(L, L, L * L, 4.0)
        res = greedy_fed_hubbard(
            spec, n_det=nd, ansatz="uhf", S=0.0, M=0.0, irrep=irrep,
            use_space_group=True, n_beta=6, max_opt_iter=35 if not cluster else 90,
            chunk_size=64, seed=800 + L,
        )
        kappa = 100.0 * (e_rhf - res["energies"]) / (e_rhf - e_exact)
        out[f"E_L{L}"] = res["energies"]
        out[f"kappa_L{L}"] = kappa
        out[f"e_rhf_L{L}"] = e_rhf
        print(f"  {L}x{L} U=4t: E_RHF={e_rhf:.3f}, E_FED(1..{nd})={np.round(res['energies'], 4)}, kappa={np.round(kappa, 2)}%")

    write_arrays(p_path, out, DIMS["fig3_kappa_6x6_8x8"])
    print(f"[1408] Fig. 3 done in {time.perf_counter() - t0:.1f}s")
    return out


def compute_16x4_figs4_5_8_9(force: bool = False, cluster: bool = False):
    """Compute 16x4 (Ne=56, delta=1/8) UHF-FED stripes & correlations for Figs. 4, 5, 8, 9."""
    p_path = DATA_DIR / "hubbard_16x4_figs4589.nc"
    if not force and p_path.exists():
        return read_arrays(p_path, as_dict=True)

    print("[1408] Computing 16x4 (Ne=56) UHF-FED at U=2, 4, 8, 12t (Figs. 4, 5, 8, 9)...")
    t0 = time.perf_counter()
    nd = 12 if cluster else 3
    out = {}
    for U in (2, 4, 8, 12):
        spec = HubbardFEDSpec(16, 4, 56, t=1.0, U=float(U))
        # Full T_r x D_2 space-group + SU(2) n_beta=8 spin projection for Ne=56 electrons
        res = greedy_fed_hubbard(
            spec, n_det=nd, ansatz="uhf", S=0.0, M=0.0, irrep="A1",
            use_space_group=True, n_beta=8, max_opt_iter=35 if not cluster else 80,
            chunk_size=64, seed=1600 + U,
        )
        print(f"  16x4 U={U:2d}t: E_FED[n={nd}] = {res['energies'][-1]:.4f}t")
        out[f"E_U{U}"] = res["energies"]

        # Store intrinsic spin & charge densities for 3 determinants (Figs. 4 & 5)
        if U in (2, 8):
            sd_list, cd_list = [], []
            for r_idx in range(min(3, nd)):
                sd, cd = fed_intrinsic_densities(res["orbitals"][r_idx])
                sd_list.append(sd.reshape((16, 4)))
                cd_list.append(cd.reshape((16, 4)))
            out[f"sd_U{U}"] = np.asarray(sd_list)
            out[f"cd_U{U}"] = np.asarray(cd_list)

        # Projected n(q), S(q), D(q) (and pairing for U=12t Fig. 9)
        obs = fed_projected_observables(
            res["orbitals"], res["coeffs"], res["projector"], 16, 4,
            compute_pairing=(U == 12), chunk_size=64,
        )
        out[f"nk_U{U}"] = obs["nk"]
        out[f"Sq_U{U}"] = obs["S_q"]
        out[f"Dq_U{U}"] = obs["D_q"]
        if U == 12:
            out["M2s_q"] = obs["M2s_q"]
            out["M2d_q"] = obs["M2d_q"]
            out["M2s_vc_q"] = obs["M2s_vc_q"]
            out["M2d_vc_q"] = obs["M2d_vc_q"]

    write_arrays(p_path, out, DIMS["hubbard_16x4_figs4589"])
    print(f"[1408] 16x4 Figs 4,5,8,9 done in {time.perf_counter() - t0:.1f}s")
    return out


# Runs of each basis: (seed offset, L-BFGS cap multiple). `check` regrows it with another seed and a higher cap;
# `replay` repeats the last grown step with the same seed and a higher cap, so its iteration count shows whether
# that step stopped at the cap and its energy what the cap cost.
BASIS_RUNS = {"grow": (0, 1), "check": (1, 5), "replay": (0, 5)}


def _basis_run(index: int, run: str = "grow") -> tuple[Path, int, int]:
    """Checkpoint path, seed and L-BFGS cap of one run of a basis."""
    ansatz, U, Ne, irrep, n, _, _ = BASIS_ROWS[index]
    stem = f"{ansatz}_U{U}_Ne{Ne}_{irrep}_n{n}" + ("" if run == "grow" else f"_{run}")
    offset, multiple = BASIS_RUNS[run]
    return BASIS_DIR / f"{stem}.npz", 100 * U + Ne + offset, BASIS_MAX_ITER * multiple


def compute_basis_row(index: int, run: str = "grow", from_step: int | None = None) -> None:
    """Grow one published basis of Tables I-II, checkpointing the determinants after every step.

    Steps saved before iteration counts were recorded, and steps a replay keeps fixed, count `-1` iterations;
    `converged` is `1` or `0`, or `-1` where the flag was not recorded. `from_step` drops the saved determinants
    from that step (counted from 1) on and grows them again; resume an interrupted regrowth without it. The overlap
    cut of every step's energy is saved once the basis is complete. A replay restarts when its fixed determinants
    no longer match the grown basis."""
    ansatz, U, Ne, irrep, n, _, _ = BASIS_ROWS[index]
    path, seed, max_iter = _basis_run(index, run)
    saved = dict(np.load(path)) if path.exists() else {}
    if from_step is not None:
        saved = {key: value[: from_step - 1] for key, value in saved.items() if key != "overlap_cut"}
    fixed = saved.get("orbitals")
    if run == "replay":  # the last grown step again, on top of the same earlier determinants
        grown = np.load(_basis_run(index)[0])
        n = len(grown["energies"])
        if fixed is None or len(fixed) < n or not np.array_equal(fixed[: n - 1], grown["orbitals"][: n - 1]):
            saved, fixed = {}, grown["orbitals"][: n - 1]
    if fixed is not None and len(fixed) >= n and (run == "replay" or "overlap_cut" in saved):
        return
    k = 0 if fixed is None else len(fixed)
    prior_its = saved.get("iterations", np.full(k, -1))
    prior_ok = saved.get("converged", np.full(k, -1)).astype(np.int8)
    path.parent.mkdir(parents=True, exist_ok=True)

    def checkpoint(orbitals: np.ndarray, energies: np.ndarray, iterations: np.ndarray, converged: np.ndarray) -> None:
        tmp = path.with_name(path.stem + ".tmp.npz")
        np.savez(tmp, orbitals=orbitals, energies=energies, iterations=np.concatenate([prior_its, iterations[k:]]),
                 converged=np.concatenate([prior_ok, converged[k:].astype(np.int8)]))
        tmp.replace(path)
        print(f"  {path.relative_to(HERE)}: n={len(energies)} E/N={energies[-1] / 16:.6f} "
              f"L-BFGS={iterations[-1]} converged={converged[-1]}", flush=True)

    result = greedy_fed_hubbard(
        HubbardFEDSpec(4, 4, Ne, t=1.0, U=float(U)), n_det=n, ansatz=ansatz, irrep=irrep,
        complex_orbitals=ansatz == "ghf", max_opt_iter=max_iter, chunk_size=512,
        seed=seed, fixed=fixed, on_step=checkpoint,
    )
    np.savez(path, **dict(np.load(path)), overlap_cut=result["overlap_cut"])


def reevaluate_basis_row(index: int) -> None:
    """Solve every leading block of a grown basis at each of `REEVALUATE_CUTS`, saved next to its checkpoint."""
    ansatz, U, Ne, irrep, _, _, _ = BASIS_ROWS[index]
    path, _, _ = _basis_run(index)
    orbitals = np.load(path)["orbitals"]
    result = greedy_fed_hubbard(
        HubbardFEDSpec(4, 4, Ne, t=1.0, U=float(U)), n_det=len(orbitals), ansatz=ansatz, irrep=irrep,
        complex_orbitals=ansatz == "ghf", chunk_size=512, fixed=orbitals,
    )
    S, H = jnp.asarray(result["S_proj"]), jnp.asarray(result["H_proj"])
    energies = np.array([
        [float(solve_generalized_eigen(H[:k, :k], S[:k, :k], rtol=cut)[0]) for k in range(1, len(orbitals) + 1)]
        for cut in REEVALUATE_CUTS
    ])
    np.savez(path.with_name(path.stem + "_cuts.npz"), cuts=np.asarray(REEVALUATE_CUTS), energies=energies,
             S_proj=result["S_proj"], H_proj=result["H_proj"])
    print(f"  {path.stem}: n={len(orbitals)} E/N at cuts {REEVALUATE_CUTS}: {energies[:, -1] / 16}", flush=True)


def collect_basis_rows() -> None:
    """Write the energy and L-BFGS iteration count after every determinant each run of each basis optimized.

    `converged` is SciPy's L-BFGS-B success flag, false for a step stopped at `max_iter`. It is empty for steps
    saved before it was recorded, which also have `iterations` `-1` if saved before those were. `overlap_cut` is the
    relative cut each energy was solved with, empty for bases grown before cuts were saved, which all used 1e-9.
    The final energy of every re-evaluated basis at each of
    `REEVALUATE_CUTS` goes to `published_basis_cuts.csv`."""
    rows, cut_rows = [], []
    for index, (ansatz, U, Ne, irrep, n, e_pub, ed) in enumerate(BASIS_ROWS):
        for run in BASIS_RUNS:
            path, seed, max_iter = _basis_run(index, run)
            if path.exists():
                saved = np.load(path)
                energies = saved["energies"] / 16.0
                iterations = saved.get("iterations", np.full(len(energies), -1))
                converged = saved.get("converged", np.full(len(energies), -1)).astype(np.int8)
                cuts = saved.get("overlap_cut", np.full(len(energies), ""))
                rows += [
                    {"ansatz": ansatz, "U": U, "Ne": Ne, "irrep": irrep, "run": run, "seed": seed,
                     "max_iter": max_iter, "n_published": n, "n": k + 1, "E_per_site": e, "iterations": it,
                     "converged": "" if it < 0 or ok < 0 else bool(ok), "overlap_cut": cut,
                     "E_published": e_pub, "E_ED": ed}
                    for k, (e, it, ok, cut) in enumerate(zip(energies, iterations, converged, cuts, strict=True))
                    if run != "replay" or k == len(energies) - 1
                ]
        cut_path = _basis_run(index)[0]
        cut_path = cut_path.with_name(cut_path.stem + "_cuts.npz")
        if cut_path.exists():
            saved = np.load(cut_path)
            cut_rows.append({"ansatz": ansatz, "U": U, "Ne": Ne, "irrep": irrep, "n": saved["energies"].shape[1]}
                            | {f"E_per_site_cut_{cut:g}": e / 16.0 for cut, e in zip(saved["cuts"], saved["energies"][:, -1])})
    write_rows(DATA_DIR / "published_basis.csv", rows)
    write_rows(DATA_DIR / "published_basis_cuts.csv", cut_rows)
    grown = [r for r in rows if r["run"] == "grow"]
    reached = {a: max((r["n"] for r in grown if r["ansatz"] == a), default=0) for a in ("ghf", "uhf")}
    summary = {"determinants": f"GHF ≤{reached['ghf']}, UHF ≤{reached['uhf']}"}
    (DATA_DIR / "published_basis.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def plot_basis_rows() -> None:
    """Tables I-II: each grown basis against the published FED energies, which are rounded as printed."""
    types = {"U": int, "Ne": int, "seed": int, "max_iter": int, "n_published": int, "n": int, "E_per_site": float,
             "iterations": int, "E_published": float, "E_ED": float}
    rows = [r for r in read_rows(DATA_DIR / "published_basis.csv", types=types) if r["run"] == "grow"]
    style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 4.2), gridspec_kw={"width_ratios": [1.5, 1.0]})
    ghf = [r for r in rows if r["ansatz"] == "ghf" and r["n"] == r["n_published"]]
    x = np.arange(len(ghf))
    decimals = {(U, Ne): len(e_pub.split(".")[1]) for U, Ne, _, _, _, e_pub, _, _ in TABLE1_SPEC}
    rounding = [0.5e4 * 10.0 ** -decimals[r["U"], r["Ne"]] for r in ghf]  # half the last printed digit
    ax1.errorbar(x, [1e4 * (r["E_per_site"] - r["E_published"]) for r in ghf], yerr=rounding, fmt="D",
                 color=plotting.RUST, ms=5, capsize=2.5, label="gaussianx $-$ published, rounding bar")
    ax1.axhline(0.0, color="0.5", lw=0.7)
    ax1.set_xticks(x, [f"{r['U']}/{r['Ne']}/{r['n']}" for r in ghf], rotation=60, fontsize=7.5)
    ax1.set_xlabel(r"Table I row, $U/t$ / $N_e$ / $n$")
    ax1.set_ylabel(r"$10^4 \times (E - E_{\mathrm{published}})/N$ ($t$), GHF-FED[$n$]")
    ax1.legend(frameon=False, fontsize=8)
    colors = (plotting.BLUE, plotting.RUST, plotting.TEAL, plotting.PLUM)
    for (U, Ne, _, pub_uhf, uhf_n, pub_ghf, ghf_n, ed), color in zip(TABLE2_SPEC, colors, strict=True):
        for ansatz, ls, n_pub, e_pub, mfc in (("uhf", "-", uhf_n, pub_uhf, color), ("ghf", "--", ghf_n, pub_ghf, "none")):
            sel = [r for r in rows if (r["ansatz"], r["U"], r["Ne"]) == (ansatz, U, Ne)]
            if sel:
                ax2.plot([r["n"] for r in sel], [16.0 * r["E_per_site"] - ed for r in sel], ls, color=color, lw=1.3,
                         label=f"{ansatz.upper()} $U={U}$, $N_e={Ne}$")
            ax2.plot(n_pub, e_pub - ed, "*", color=color, mfc=mfc, ms=9)
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlabel(r"Determinants $n$")
    ax2.set_ylabel(r"$E - E_{\mathrm{ED}}$ ($t$), Table II; stars: published")
    ax2.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    plotting.savefig(fig, HERE / "fig_1408_tables_basis.pdf", webp=ASSETS / "repro_1408_tables_basis.webp", close=True)


def _plot_3d_bars(ax, Z_blocks: list[tuple[str, np.ndarray]], zlabel: str, zmax: float, cmap_name: str = "jet"):
    """Draw multi-block 3D bar histogram matching Figs. 8 and 9 of arXiv:1408.2567."""
    cmap = plt.get_cmap(cmap_name)
    norm = plt.Normalize(vmin=0.0, vmax=zmax)
    nx = Z_blocks[0][1].shape[0]  # 9 (qx = 0..pi)
    ny = Z_blocks[0][1].shape[1]  # 3 (qy = 0..pi)
    gap = 1.6
    yticks, ylabels = [], []
    for b_idx, (title, Z) in enumerate(Z_blocks):
        y0 = b_idx * (ny + gap)
        yticks.extend([y0 + 0.4, y0 + 2.4])
        ylabels.extend(["0", "2"])
        xs, ys, dzs = [], [], []
        for ix in range(nx):
            for iy in range(ny):
                xs.append(ix)
                ys.append(y0 + iy)
                dzs.append(min(zmax, max(0.0, float(Z[ix, iy]))))
        xs = np.asarray(xs, dtype=float)
        ys = np.asarray(ys, dtype=float)
        dzs = np.asarray(dzs, dtype=float)
        cols = cmap(norm(dzs))
        ax.bar3d(xs, ys, np.zeros_like(dzs), 0.85, 0.85, dzs, color=cols, edgecolor="0.15", linewidth=0.35, shade=True)
        ax.text(nx * 0.42, y0 + 1.2, zmax * 1.08, title, fontsize=8.5, ha="center", va="bottom")
    ax.set_xlabel(r"$8 q_x / \pi$", labelpad=4, fontsize=8.5)
    ax.set_ylabel(r"$2 q_y / \pi$", labelpad=6, fontsize=8.5)
    ax.set_yticks(yticks)
    ax.set_yticklabels(ylabels, fontsize=7.5)
    ax.set_zlabel(zlabel, labelpad=4, fontsize=8.5)
    ax.set_zlim(0.0, zmax * 1.14)
    ax.view_init(elev=25, azim=-46)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    return sm


def plot_all_figures(d4: dict, d3: dict, d16: dict):
    """Render all 8 standalone 1-to-1 PDFs matching published arXiv:1408.2567 Figs. 2-9."""
    style()

    # --- Fig. 2: 4x4 half-filled relative error (%) vs U/t ---
    fig, ax = plt.subplots(figsize=(5.4, 4.4))
    U2 = d4["fig2_U"]
    vmc_y = [FIG2_VMC_ERR_PCT[int(u)] for u in U2]
    ax.plot(U2, vmc_y, "-D", color="k", ms=7, lw=1.2, label="VMC (CPS-Pfaffian, ref.)")
    ax.plot(U2, d4["fig2_sr_err"], "-D", color="#1f4fff", ms=7, lw=1.3, label=r"UHF-SR ($n=1$, gaussianx)")
    ax.plot(U2, d4["fig2_fed_err"], "-D", color="#d62728", ms=7, lw=1.3, label=rf"UHF-FED ($n={int(d4['t1_nd'][-1])}$, gaussianx)")
    ax.axhline(0.0, color="0.4", lw=0.7)
    ax.set_xlabel(r"$U$ (in $t$ units)")
    ax.set_ylabel(r"$100 \times (E_{\mathrm{exact}} - E) / E_{\mathrm{exact}}$")
    ymax2 = max(1.05, float(np.max(d4["fig2_sr_err"])) * 1.12)
    ax.set_xlim(1.2, 16.8); ax.set_ylim(-0.04 * ymax2, ymax2)
    ax.legend(frameon=False, loc="upper left", fontsize=8.5)
    fig.tight_layout()
    savefig(fig, HERE / "fig_1408_2_4x4_err.pdf")
    plt.close(fig)

    # --- Fig. 3: Correlation energy kappa(%) vs 1/n for 6x6 and 8x8 at U=4t ---
    fig, ax = plt.subplots(figsize=(5.4, 4.6))
    for L, col, lbl in [(6, "#e31a1c", r"$6 \times 6$ UHF-FED ($^1B_1$)"), (8, "#1f4fff", r"$8 \times 8$ UHF-FED ($^1A_1$)")]:
        kap = d3[f"kappa_L{L}"]
        inv_n = 1.0 / np.arange(1, len(kap) + 1)
        ax.plot(inv_n, kap, "-o", color=col, lw=2.0, ms=4.5, label=lbl)
    ax.set_xlabel(r"$1/n$")
    ax.set_ylabel(r"$\kappa\,(\%)$")
    ax.set_xlim(0.0, 1.02)
    ax.text(0.08, 0.12, r"$U = 4t$", transform=ax.transAxes, bbox=dict(facecolor="white", edgecolor="k", lw=0.8), fontsize=9.5)
    ax.legend(frameon=False, loc="center right", fontsize=8.5)
    fig.tight_layout()
    savefig(fig, HERE / "fig_1408_3_kappa.pdf")
    plt.close(fig)

    # --- Figs. 4 & 5: 16x4 intrinsic determinant spin (a-c) and charge (d-f) densities ---
    def _plot_stripes(U_val: int, fname: str):
        sd = d16[f"sd_U{U_val}"]
        cd = d16[f"cd_U{U_val}"]
        n_show = sd.shape[0]
        fig, axes = plt.subplots(n_show, 2, figsize=(10.4, 2.2 * n_show))
        if n_show == 1:
            axes = axes[None, :]
        xs, ys = np.meshgrid(np.arange(1, 17), np.arange(1, 5), indexing="ij")
        sd_scale = 260.0 / max(float(np.max(np.abs(sd))), 1e-6)
        cd_scale = 260.0 / max(float(np.max(np.abs(cd))), 1e-6)
        for r in range(n_show):
            # Spin density (left column: a, b, c)
            ax_s = axes[r, 0]
            vals = sd[r]
            cols = np.where(vals >= 0, "#1f4fff", "#e31a1c")
            ax_s.scatter(xs.ravel(), ys.ravel(), s=np.abs(vals).ravel() * sd_scale + 3.0, c=cols.ravel(), edgecolors="none")
            ax_s.set_xlim(0.4, 16.6); ax_s.set_ylim(0.4, 4.6)
            ax_s.set_xticks(range(2, 17, 2)); ax_s.set_yticks([1, 2, 3, 4])
            ax_s.set_ylabel(r"$i_y$"); ax_s.set_xlabel(r"$i_x$")
            ax_s.text(0.02, -0.34, f"({chr(97 + r)})", transform=ax_s.transAxes, fontsize=9.5)
            # Charge density (right column: d, e, f)
            ax_c = axes[r, 1]
            cvals = cd[r]
            ccols = np.where(cvals >= 0, "#1f4fff", "#e31a1c")
            ax_c.scatter(xs.ravel(), ys.ravel(), s=np.abs(cvals).ravel() * cd_scale + 3.0, c=ccols.ravel(), edgecolors="none")
            ax_c.set_xlim(0.4, 16.6); ax_c.set_ylim(0.4, 4.6)
            ax_c.set_xticks(range(2, 17, 2)); ax_c.set_yticks([1, 2, 3, 4])
            ax_c.set_ylabel(r"$i_y$"); ax_c.set_xlabel(r"$i_x$")
            ax_c.text(0.02, -0.34, f"({chr(100 + r)})", transform=ax_c.transAxes, fontsize=9.5)
        fig.tight_layout()
        savefig(fig, HERE / fname)
        plt.close(fig)

    _plot_stripes(8, "fig_1408_4_stripes_u8.pdf")
    _plot_stripes(2, "fig_1408_5_stripes_u2.pdf")

    # --- Fig. 6: 4x4 (Ne=14, U=8t) momentum distribution n(qx, qy) ---
    path6 = [(0, 0), (0, 1), (0, 2), (1, 2), (2, 2), (1, 1), (0, 0)]
    lbls6 = ["(0,0)", "(0,1)", "(0,2)", "(1,2)", "(2,2)", "(1,1)", "(0,0)"]
    nk8 = d4["nk_U8"]
    y6 = [float(nk8[qx, qy]) for qx, qy in path6]
    fig, ax = plt.subplots(figsize=(5.2, 4.8))
    ax.plot(range(len(path6)), y6, "-D", color="k", ms=7.5, lw=1.3, label="UHF-FED (gaussianx)")
    ax.set_xticks(range(len(path6))); ax.set_xticklabels(lbls6)
    ax.set_xlabel(r"$q_x, q_y$ (in $\pi/2$ units)")
    ax.set_ylabel(r"$n(q_x, q_y)$")
    ax.set_ylim(0.0, 2.02)
    ax.text(0.60, 0.88, r"$U = 8t$", transform=ax.transAxes, bbox=dict(facecolor="white", edgecolor="k", lw=0.8), fontsize=10)
    ax.legend(frameon=False, loc="center", fontsize=9)
    fig.tight_layout()
    savefig(fig, HERE / "fig_1408_6_nk_4x4.pdf")
    plt.close(fig)

    # --- Fig. 7: 4x4 (Ne=14, U=4, 8, 12t) spin structure factor S(qx, qy) (3-panel stack: c, b, a) ---
    path7 = [(0, 0), (1, 1), (2, 2), (3, 3), (2, 3), (1, 3), (0, 3), (0, 2), (0, 1)]
    lbls7 = [f"({qx},{qy})" for qx, qy in path7]
    fig, axes = plt.subplots(3, 1, figsize=(5.8, 9.2), sharex=True)
    for row, (U_val, tag) in enumerate([(12, "(c)"), (8, "(b)"), (4, "(a)")]):
        ax = axes[row]
        sq = d4[f"Sq_U{U_val}"]
        y7 = [float(sq[qx % 4, qy % 4]) for qx, qy in path7]
        ax.plot(range(len(path7)), y7, "-D", color="k", ms=7, lw=1.3, label="UHF-FED (gaussianx)")
        ax.set_ylabel(r"$S(q_x, q_y)$")
        ax.set_ylim(0.0, 3.35)
        ax.text(0.04, 0.86, tag, transform=ax.transAxes, fontsize=11)
        ax.text(0.62, 0.72 if row < 2 else 0.34, rf"$U = {U_val}t$", transform=ax.transAxes, bbox=dict(facecolor="white", edgecolor="k", lw=0.8), fontsize=10)
        if row == 2:
            ax.legend(frameon=False, loc="upper center", fontsize=9)
    axes[-1].set_xticks(range(len(path7))); axes[-1].set_xticklabels(lbls7)
    axes[-1].set_xlabel(r"$q_x, q_y$ (in $\pi/2$ units)")
    fig.tight_layout()
    savefig(fig, HERE / "fig_1408_7_sq_4x4.pdf")
    plt.close(fig)

    # --- Fig. 8: 16x4 (Ne=56) 3-panel 3D bar plot of n(q), S(q), D(q) for U=2, 4, 8, 12t ---
    fig = plt.figure(figsize=(6.8, 12.2))
    sq_max = max(8.0, max(float(np.max(d16[f"Sq_U{u}"][:9, :3])) for u in [2, 4, 8, 12]) * 1.02)
    dq_max = max(0.75, max(float(np.max(d16[f"Dq_U{u}"][:9, :3])) for u in [2, 4, 8, 12]) * 1.04)
    panels8 = [
        ("nk", r"$n(q_x, q_y)$", 2.0, [12, 8, 4, 2]),
        ("Sq", r"$S(q_x, q_y)$", sq_max, [2, 4, 8, 12]),
        ("Dq", r"$D(q_x, q_y)$", dq_max, [2, 4, 8, 12]),
    ]
    for p_idx, (key, zlbl, zmax, u_ord) in enumerate(panels8):
        ax = fig.add_subplot(3, 1, p_idx + 1, projection="3d")
        blocks = [(rf"$U={u}t$", d16[f"{key}_U{u}"][:9, :3]) for u in u_ord]
        sm = _plot_3d_bars(ax, blocks, zlbl, zmax)
        fig.colorbar(sm, ax=ax, shrink=0.65, pad=0.08)
    fig.tight_layout()
    savefig(fig, HERE / "fig_1408_8_16x4_corr.pdf")
    plt.close(fig)

    # --- Fig. 9: 16x4 (Ne=56, U=12t) 2-panel 3D bar plot of M_2s and M_2d (v.c. vs non v.c.) ---
    fig = plt.figure(figsize=(6.8, 8.6))
    for p_idx, (k_vc, k_raw, zlbl) in enumerate([
        ("M2s_vc_q", "M2s_q", r"$M_{2s}(q_x, q_y)$"),
        ("M2d_vc_q", "M2d_q", r"$M_{2d}(q_x, q_y)$"),
    ]):
        ax = fig.add_subplot(2, 1, p_idx + 1, projection="3d")
        blocks = [
            ("v.c.", np.maximum(0.0, d16[k_vc][:9, :3])),
            ("non v.c.", np.maximum(0.0, d16[k_raw][:9, :3])),
        ]
        zmax = max(9.5, float(np.max(d16[k_raw][:9, :3])) * 1.05)
        sm = _plot_3d_bars(ax, blocks, zlbl, zmax)
        ax.text2D(0.08, 0.88, r"$U = 12t$", transform=ax.transAxes, fontsize=10)
        # Negative vertex-corrected bins are drawn at zero height (bars cannot show them); say so on the panel.
        vc_blk = d16[k_vc][:9, :3]
        n_neg = int(np.sum(vc_blk < 0.0))
        if n_neg > 0:
            ax.text2D(
                0.08, 0.83,
                f"v.c.: {n_neg} of {vc_blk.size} bins negative (min $-${abs(float(vc_blk.min())):.2f}), drawn at 0",
                transform=ax.transAxes, fontsize=7.5,
            )
        fig.colorbar(sm, ax=ax, shrink=0.68, pad=0.08)
    fig.tight_layout()
    savefig(fig, HERE / "fig_1408_9_16x4_pair.pdf")
    plt.close(fig)
    print("[1408] All 8 standalone PDFs saved under benchmarks/lcgs_fermion/fig_1408_*.pdf")


def main():
    parser = argparse.ArgumentParser(description="Reproduce Tables I-II and Figs. 2-9 of arXiv:1408.2567.")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--cluster", action="store_true")
    parser.add_argument("--plot-only", action="store_true")
    parser.add_argument("--basis-row", type=int, help="Grow one published Table I-II basis (0-21) from its checkpoint.")
    parser.add_argument("--run", choices=list(BASIS_RUNS), default="grow", help="With --basis-row: which run of the basis.")
    parser.add_argument("--from-step", type=int, help="With --basis-row: grow it again from this step (from 1).")
    parser.add_argument("--reevaluate", action="store_true", help="With --basis-row: solve it at REEVALUATE_CUTS.")
    parser.add_argument("--collect-basis", action="store_true", help="Collect the Table I-II energies and plot them.")
    args = parser.parse_args()

    with jax.enable_x64():
        if args.basis_row is not None:
            if args.reevaluate:
                reevaluate_basis_row(args.basis_row)
            else:
                compute_basis_row(args.basis_row, args.run, args.from_step)
            return
        if args.collect_basis:
            collect_basis_rows()
            plot_basis_rows()
            return
        if args.plot_only:
            d4 = read_arrays(DATA_DIR / "hubbard_4x4_tables_figs267.nc", as_dict=True)
            d3 = read_arrays(DATA_DIR / "fig3_kappa_6x6_8x8.nc", as_dict=True)
            d16 = read_arrays(DATA_DIR / "hubbard_16x4_figs4589.nc", as_dict=True)
        else:
            d4 = compute_table1_and_fig2_fig6_fig7(force=args.force, cluster=args.cluster)
            d3 = compute_fig3_kappa_6x6_8x8(force=args.force, cluster=args.cluster)
            d16 = compute_16x4_figs4_5_8_9(force=args.force, cluster=args.cluster)
        plot_all_figures(d4, d3, d16)


if __name__ == "__main__":
    main()
