"""Compute standalone 1-to-1 ground-state datasets for Knörzer et al. (arXiv:2108.13730v2).

Generates cached `.nc` / `.csv` files consumed by ``benchmarks/ions/plot_2108_figures.py``:

- ``--s4`` -> ``s4_textures.nc``: the 4 quarter-filling (nu=1/4, N=48) ground states of
  Fig. S4 / Fig. 3 (Pi_{ji}, site density, and S(q) for panels S5(b,c)).
- ``--s5`` -> ``s5_structure.nc``: combines S5(b, c) from ``s4_textures.nc`` with
  S5(a) (nu=1/2, N=48, xi=-2.4, F_z=2.1).
- ``--s5s6`` -> ``s6_profile.nc``: Fig. S6(a) phase-separated domain-wall density profile
  (N=48, nu=1/2, xi=3.0). The widths W_z(F_z) of Fig. S6(b) come from
  ``compute_figS6_and_fig2.py --s6-point INDEX`` and ``--s6-merge``.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import jax
import jax.numpy as jnp
from jax.flatten_util import ravel_pytree
import numpy as np
from scipy.optimize import minimize

from gaussianx.experiment import read_arrays, write_arrays
from gaussianx.gaussian import fermions
from gaussianx.models import ions

from . import ground, solve

HERE_DIMS = {"Pi": ("site", "site_prime"), "dens": ("site",), "density": ("site",), "q": ("q_index",), "S": ("q_index",)}


def _save(path: Path, arrays: dict) -> None:
    """Write named arrays as NetCDF; the dimensions follow from the name before the first underscore."""
    write_arrays(path, arrays, {k: HERE_DIMS[k.split("_")[0]] for k, v in arrays.items() if np.ndim(v)})

HERE = Path(__file__).resolve().parent


def _fast_observables(H, state) -> dict[str, np.ndarray]:
    """Compute density, textures, phonons, and structure factor without eager pairing Pfaffians."""
    N = H.K.shape[-1]
    b, Gamma_f = state.reference.bosons, state.reference.fermions.Gamma_f
    lam = state.transformation.lam
    omega, M, _ = ions.modes(H.K)
    x, cdw, Pi = ions.textures(Gamma_f, lam, b.Delta_R[:N])
    coherent, fluctuation = ions.phonons(
        omega, M, Gamma_f, lam, b.Delta_R[:N], b.Gamma_b
    )
    q = jnp.linspace(0.0, 2.0 * jnp.pi, 2 * N + 1)
    return {
        "density": np.asarray(fermions.density_correlations(Gamma_f)[0]),
        "displacement": np.asarray(x),
        "cdw": float(cdw),
        "Pi": np.asarray(Pi),
        "n_coherent": float(coherent),
        "n_fluctuation": float(fluctuation),
        "q": np.asarray(q),
        "structure": np.asarray(ions.structure_factor(Gamma_f, q)),
    }


def _make_slater_solver(N: int, N_e: int):
    """Compile ONE JAX value_and_grad kernel reusable across all (xi, F_z) at fixed (N, N_e)."""
    chart_dummy = {
        "orbitals": jnp.zeros((N, N_e), dtype=jnp.float64),
        "lam": jnp.zeros((N, N), dtype=jnp.float64),
        "root": jnp.eye(N, dtype=jnp.float64),
    }
    _, unpack = ravel_pytree(chart_dummy)

    def pack(tree) -> np.ndarray:
        return np.array(ravel_pytree(tree)[0], dtype=np.float64)

    vg = jax.jit(jax.value_and_grad(lambda c, H_: solve._objective(c, H_, None, 0.0, 0.0)))

    # Trigger single XLA compile once
    t0 = time.perf_counter()
    H0 = solve.model(N, 0.0, jnp.asarray(1.0, dtype=jnp.float64))
    rng0 = np.random.default_rng(0)
    c0 = {
        "orbitals": jnp.asarray(ground.orbitals(H0, N_e, "free", rng0), dtype=jnp.float64),
        "lam": solve.polaron(H0, 1.0),
        "root": solve.vacuum_root(H0),
    }
    v0, g0 = vg(c0, H0)
    jax.block_until_ready((v0, g0))
    print(f"[compile N={N}, N_e={N_e}] {time.perf_counter() - t0:.1f}s", flush=True)

    def run(
        xi: float,
        F_z: float,
        *,
        seed: str = "free",
        fraction: float = 1.0,
        x_init: np.ndarray | None = None,
        maxiter: int = 250,
        gtol: float = 1e-5,
        ftol: float = 1e-12,
        rng_seed: int = 0,
    ):
        H = solve.model(N, float(xi), jnp.asarray(float(F_z), dtype=jnp.float64))
        if x_init is None:
            rng = np.random.default_rng(rng_seed)
            orb = ground.orbitals(H, N_e, seed, rng)
            chart = {
                "orbitals": jnp.asarray(orb, dtype=jnp.float64),
                "lam": solve.polaron(H, fraction),
                "root": solve.vacuum_root(H),
            }
            x0 = pack(chart)
        else:
            x0 = np.asarray(x_init, dtype=np.float64).copy()

        def fg(v):
            val, gr = vg(unpack(v), H)
            g_flat = pack(gr)
            return float(val), g_flat

        t_s = time.perf_counter()
        res = minimize(
            fg,
            x0,
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": maxiter, "gtol": gtol, "ftol": ftol, "maxcor": 25},
        )
        dt = time.perf_counter() - t_s
        chart_opt = unpack(res.x)
        state = solve.state_of(H, chart_opt, None)
        obs = _fast_observables(H, state)
        return {
            "H": H,
            "x": res.x,
            "chart": chart_opt,
            "state": state,
            "obs": obs,
            "E_2N": float(res.fun) / (2 * N),
            "grad": float(np.max(np.abs(res.jac))),
            "nit": int(res.nit),
            "converged": bool(res.success),
            "dt": dt,
        }

    return run


def compute_s4(maxiter: int = 20000) -> None:
    """Compute the 4 quarter-filling states (N=48, N_e=12) for Fig. S4 / Fig. 3."""
    run = _make_slater_solver(48, 12)
    specs = [
        ("a", 2.1, 1.6, [("free", 1.0)]),
        ("b", -2.1, 0.6, [("free", 1.0)]),
        ("c", -2.1, 1.2, [("free", 0.5), ("cdw", 0.5)]),
        ("d", -2.1, 1.5, [("half", 0.5)]),
    ]
    out: dict[str, np.ndarray] = {}
    for lbl, xi, Fz, starts in specs:
        best = None
        for seed, frac in starts:
            res = run(xi, Fz, seed=seed, fraction=frac, maxiter=maxiter, gtol=1e-6, ftol=1e-13)
            print(
                f"S4({lbl}) ({Fz}, {xi}) [{seed}, f={frac}]: E/2N={res['E_2N']:.6f}, "
                f"nc={float(res['obs']['n_coherent']):.4f}, ns={float(res['obs']['n_fluctuation'])+0.5:.4f}, "
                f"|g|={res['grad']:.2e}, nit={res['nit']}, converged={res['converged']}, {res['dt']:.1f}s",
                flush=True,
            )
            if best is None or res["E_2N"] < best["E_2N"]:
                best = res
        out[f"Pi_{lbl}"] = np.asarray(best["obs"]["Pi"])
        out[f"dens_{lbl}"] = np.asarray(best["obs"]["density"])
        out[f"q_{lbl}"] = np.asarray(best["obs"]["q"])
        out[f"S_{lbl}"] = np.asarray(best["obs"]["structure"])
        out[f"E_{lbl}"] = np.asarray(best["E_2N"])
        out[f"nc_{lbl}"] = np.asarray(float(best["obs"]["n_coherent"]))
        out[f"ns_{lbl}"] = np.asarray(float(best["obs"]["n_fluctuation"]) + 0.5)
        out[f"converged_{lbl}"] = np.asarray(best["converged"])
        out[f"grad_{lbl}"] = np.asarray(best["grad"])
    _save(HERE / "s4_textures.nc", out)
    print(f"Saved {HERE / 's4_textures.nc'}", flush=True)


def compute_s5_and_s6_n48(maxiter_s5: int = 20000, maxiter_s6: int = 20000) -> tuple[list[dict], dict]:
    """Compute S5(a) and Fig. S6 at N=48, N_e=24 using ONE compiled kernel."""
    run = _make_slater_solver(48, 24)

    # S5(a): nu=1/2, xi=-2.4, F_z=2.1
    res_a = run(-2.4, 2.1, seed="cdw", fraction=0.5, maxiter=maxiter_s5, gtol=1e-6, ftol=1e-13)
    print(
        f"S5(a) (2.1, -2.4): E/2N={res_a['E_2N']:.6f}, cdw={float(res_a['obs']['cdw']):.4f}, "
        f"nc={float(res_a['obs']['n_coherent']):.4f}, |g|={res_a['grad']:.2e}, nit={res_a['nit']}, "
        f"converged={res_a['converged']}, {res_a['dt']:.1f}s",
        flush=True,
    )
    s4 = read_arrays(HERE / "s4_textures.nc", as_dict=True)
    _save(
        HERE / "s5_structure.nc",
        dict(
            q_a=np.asarray(res_a["obs"]["q"]),
            S_a=np.asarray(res_a["obs"]["structure"]),
            dens_a=np.asarray(res_a["obs"]["density"]),
            converged_a=np.asarray(res_a["converged"]),
            q_b=s4["q_b"],
            S_b=s4["S_b"],
            q_c=s4["q_c"],
            S_c=s4["S_c"],
        ),
    )
    print(f"Saved {HERE / 's5_structure.nc'}", flush=True)

    # Fig. S6 (N=48, nu=1/2, xi=3.0): sweep F_z downward from 10.0 to 4.5 (warm-started!)
    Fz_list = [10.0, 9.0, 8.0, 7.0, 6.5, 6.0, 5.5, 5.0, 4.75, 4.5]
    rows: list[dict] = []
    profile_data: dict[str, np.ndarray] = {}
    x_warm = None
    pos = np.arange(1.0, 49.0)
    for Fz in Fz_list:
        res = run(
            3.0,
            Fz,
            seed="ps",
            fraction=1.0,
            x_init=x_warm,
            maxiter=maxiter_s6,
            gtol=1e-5,
            ftol=1e-12,
        )
        n = np.asarray(res["obs"]["density"])
        # Check if still phase separated (half-chain contrast > 0.3)
        contrast = abs(float(n[:24].mean() - n[24:].mean()))
        w = 1.0 - np.abs(2.0 * n - 1.0)
        zc = float(np.sum(pos * w) / max(np.sum(w), 1e-12))
        wz_s46 = float(ions.domain_wall(jnp.asarray(n), jnp.asarray(pos), zc))
        wz_rms = float(np.sqrt(max(wz_s46, 0.0)))
        wz_l1 = float(np.sum(w))
        print(
            f"S6 N=48 F_z={Fz:4.2f}: E/2N={res['E_2N']:+.6f}, contrast={contrast:.3f}, "
            f"W_s46={wz_s46:.3f}, sqrt={wz_rms:.3f}, W_l1={wz_l1:.3f}, zc={zc:.2f}, "
            f"|g|={res['grad']:.2e}, nit={res['nit']}, converged={res['converged']}, {res['dt']:.1f}s",
            flush=True,
        )
        if contrast > 0.3:
            x_warm = res["x"]
            rows.append(
                {
                    "N": 48,
                    "F_z": Fz,
                    "E_2N": res["E_2N"],
                    "contrast": contrast,
                    "W_z_s46": wz_s46,
                    "W_z_rms": wz_rms,
                    "W_z_l1": wz_l1,
                    "z_c": zc,
                    "grad": res["grad"],
                }
            )
            if abs(Fz - 5.0) < 1e-9:
                profile_data = {
                    "density_profile": n,
                    "F_z_profile": np.asarray(Fz),
                    "W_z_s46_profile": np.asarray(wz_s46),
                    "W_z_l1_profile": np.asarray(wz_l1),
                    "converged_profile": np.asarray(res["converged"]),
                }
    if profile_data:
        _save(HERE / "s6_profile.nc", profile_data)
        print(f"Saved {HERE / 's6_profile.nc'}", flush=True)
    return rows, profile_data


@jax.enable_x64()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--s4", action="store_true")
    parser.add_argument("--s5s6", action="store_true")
    args = parser.parse_args()

    if args.s4:
        compute_s4()
    if args.s5s6:
        compute_s5_and_s6_n48()


if __name__ == "__main__":
    main()
