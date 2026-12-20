"""Parallelized reproduction of arXiv:2306.09075 Figs. 1 and 7 (stability diagrams at n0=1e-6, 1e-5, 1e-4).

Uses `multiprocessing` (`spawn` context) to parallelize rows of the `(M/m, a_B/L_U)`
stability diagrams across CPU cores with zero XLA re-JIT inside each worker.
Saves `data_2306_fig1_7.nc` and renders:
  - fig_2306_1_overview.pdf
  - fig_2306_7_stab_diag.pdf
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import math
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time

import numpy as np

OUT = Path(__file__).resolve().parent
CACHE = OUT / "data_2306_fig1_7.nc"


def _worker_row(args: tuple[str, float, int, float, np.ndarray, np.ndarray]) -> tuple[str, int, np.ndarray, float]:
    """Compute one M/m row of the stability diagram for a given density n0."""
    os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=2"
    os.environ["OMP_NUM_THREADS"] = "2"
    import jax

    # Import locally inside spawned worker:
    sys.path.insert(0, str(OUT))
    from repro_2306_part2 import _FastBBWorkspace, _hysteresis_sweep

    tag, n0, row_i, mass_r, ab_grid, ia_scan = args
    with jax.enable_x64():
        ws = _FastBBWorkspace(1.0, n_grid=18, l_max=3)
        ac_row = np.full(ab_grid.size, np.nan, dtype=np.float64)
        ab_bound = 0.0
        last_ok_j = -1
        for j, ab_val in enumerate(ab_grid):
            hs = _hysteresis_sweep(
                float(mass_r), n0, float(ab_val), 1.0, ia_scan, ws=ws, refine_steps=5, find_first_order=False
            )
            if hs["has_instability"]:
                ac_row[j] = hs["inv_a_instab"]
                last_ok_j = j
            else:
                if last_ok_j >= 0:
                    lo_ab, hi_ab = float(ab_grid[last_ok_j]), float(ab_val)
                    for _ in range(4):
                        mid_ab = 0.5 * (lo_ab + hi_ab)
                        hs_m = _hysteresis_sweep(
                            float(mass_r), n0, mid_ab, 1.0, ia_scan, ws=ws, refine_steps=4, find_first_order=False
                        )
                        if hs_m["has_instability"]:
                            lo_ab = mid_ab
                        else:
                            hi_ab = mid_ab
                    ab_bound = 0.5 * (lo_ab + hi_ab)
                break
        else:
            ab_bound = float(ab_grid[-1])
    return tag, row_i, ac_row, ab_bound


def _worker_fig1a(_: int) -> dict[str, np.ndarray]:
    """Compute high-resolution Fig. 1(a) instability & crossover curves."""
    os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=2"
    os.environ["OMP_NUM_THREADS"] = "2"
    import jax
    from gaussianx.models import bose_polaron as bp

    sys.path.insert(0, str(OUT))
    from repro_2306_part2 import _FastBBWorkspace, _hysteresis_sweep

    with jax.enable_x64():
        lvdw_a_grid = np.linspace(-0.20, 0.10, 31)
        inv_a_1a = 2.0 * lvdw_a_grid
        M_inst, aB_inst = 0.068, 0.50
        mu_inst = M_inst / (1.0 + M_inst)
        ws1a = _FastBBWorkspace(1.0, n_grid=28, l_max=3)
        hs_1a = _hysteresis_sweep(M_inst, 1e-5, aB_inst, 1.0, inv_a_1a, ws=ws1a, refine_steps=9, find_first_order=True)
        ac_1a_lvdw = 0.5 * float(hs_1a["inv_a_instab"])
        E_pol_1a = hs_1a["E_fwd"] * (mu_inst / 4.0)
        E_pol_ac_1a = float(hs_1a["E_pol_ac"]) * (mu_inst / 4.0)
        E_clu_ac_1a = float(hs_1a["E_clu_ac"]) * (mu_inst / 4.0)

        bwd_a_1a = np.linspace(float(hs_1a["inv_a_instab"]), -0.38, 28)
        clu_lvdw_list, clu_E_list = [], []
        seed_c = None
        for ia in bwd_a_1a:
            gc = ws1a.solve_gs(M_inst, float(ia), 1e-5, aB_inst, init=seed_c, branch="cluster", tol=1e-7)
            seed_c = gc["state"]
            e_c_sc = float(gc["E"]) * (mu_inst / 4.0)
            e_p_sc = float(np.interp(0.5 * ia, lvdw_a_grid, E_pol_1a))
            if gc["N_ex"] < 3.0 or e_c_sc > e_p_sc * 0.98:
                break
            clu_lvdw_list.append(0.5 * float(ia))
            clu_E_list.append(e_c_sc)

        M_xo, aB_xo = 0.45, 1.25
        mu_xo = M_xo / (1.0 + M_xo)
        ref_xo = bp.BeyondBogoliubovBosePolaron.create(M_xo, 0.0, 1e-5, aB_xo, L_g=1.0, L_U=1.0, n_grid=28, l_max=3)
        E_de_1a = np.zeros(lvdw_a_grid.size)
        prev_de = None
        for i, ia in enumerate(inv_a_1a):
            mod = bp.BeyondBogoliubovBosePolaron.create(
                M_xo, float(ia), 1e-5, aB_xo, L_g=1.0, L_U=1.0, l_max=3, grid=ref_xo.grid, r_grid=ref_xo.r_grid
            )
            de = mod.solve_double_excitation(init_vec=prev_de, max_iter=110, tol=1e-9)
            prev_de = de["vec"]
            E_de_1a[i] = de["E"] * (mu_xo / 4.0)

        return {
            "f1a_lvdw_a": lvdw_a_grid,
            "f1a_E_gs": E_pol_1a,
            "f1a_ac_lvdw": np.array(ac_1a_lvdw),
            "f1a_E_pol_ac": np.array(E_pol_ac_1a),
            "f1a_E_clu_ac": np.array(E_clu_ac_1a),
            "f1a_clu_lvdw": np.array(clu_lvdw_list[::-1]),
            "f1a_clu_E": np.array(clu_E_list[::-1]),
            "f1a_E_de": E_de_1a,
        }


def main() -> None:
    t0 = time.perf_counter()
    sys.path.insert(0, str(OUT))
    if "--plot-only" in sys.argv and CACHE.exists():
        from gaussianx.experiment import read_arrays

        data = read_arrays(CACHE, as_dict=True)
    else:
        mass_grid = np.geomspace(0.016, 1.8, 13)
        ab_grid = np.linspace(0.05, 1.70, 14)
        ia_scan = np.linspace(-0.90, 0.14, 24)
        dens_specs = [("1e6", 1e-6), ("1e5", 1e-5), ("1e4", 1e-4)]

        maps = {tag: np.full((mass_grid.size, ab_grid.size), np.nan) for tag, _ in dens_specs}
        bounds = {tag: np.zeros(mass_grid.size) for tag, _ in dens_specs}

        jobs = []
        for tag, n0 in dens_specs:
            for i, m_r in enumerate(mass_grid):
                jobs.append((tag, n0, i, float(m_r), ab_grid, ia_scan))

        ctx = mp.get_context("spawn")
        done = 0
        with ProcessPoolExecutor(max_workers=6, mp_context=ctx) as ex:
            f_1a = ex.submit(_worker_fig1a, 0)
            futs = [ex.submit(_worker_row, jb) for jb in jobs]
            for fut in as_completed(futs):
                tag, row_i, ac_row, ab_b = fut.result()
                maps[tag][row_i] = ac_row
                bounds[tag][row_i] = ab_b
                done += 1
                if done % 6 == 0 or done == len(jobs):
                    print(f"  Figs. 1 & 7 progress: {done}/{len(jobs)} rows ({time.perf_counter()-t0:.1f}s)", flush=True)
            data = f_1a.result()

        data["mass_grid"] = mass_grid
        data["ab_grid"] = ab_grid
        for tag, _ in dens_specs:
            data[f"ac_map_{tag}"] = maps[tag]
            data[f"ab_bound_{tag}"] = bounds[tag]
        from repro_2306_part2 import DIMS  # imported after the pool, which starts its workers before JAX loads here

        from gaussianx.experiment import write_arrays

        write_arrays(CACHE, data, DIMS["fig1_7"])
        print(f"=== Figs. 1 & 7 parallel compute done in {time.perf_counter() - t0:.2f} s ===", flush=True)

    from repro_2306_part2 import render_fig1_and_7

    render_fig1_and_7(data)
    print("Rendered fig_2306_1_overview.pdf and fig_2306_7_stab_diag.pdf.")


if __name__ == "__main__":
    main()
