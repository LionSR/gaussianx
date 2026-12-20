r"""Constrained and spin-mixed Slater minima for Fig. 6 of arXiv:2308.06700v1.

The partial particle–hole transformation fixes the rank in the repulsive
frame. A collinear determinant keeps both spin ranks fixed separately.
For a spin-mixed determinant one can set the mean magnetization along the
measurement axis to zero by a global rotation. The corresponding number
difference in the attractive frame is sharp in either case.

The choices of trial orbitals and the energy selection do not use the
ordinates of any of the published curves.
"""

from __future__ import annotations

from functools import partial
from pathlib import Path
from time import perf_counter
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np

from gaussianx.experiment import Config, Run, replace, run_cli, sweep, write_rows
from gaussianx.gaussian import fermions
from gaussianx.geometry.tangent import qr_orthonormalize
from gaussianx.lattice import rectangular_hopping
from gaussianx.minimizers import minimize
from gaussianx.models import hubbard_fgs as hf
from gaussianx.operator import Hubbard
from gaussianx.vqs import FermionGaussian, SpinSlater

OUT = Path(__file__).resolve().parent
RINGS = (("1_8", 40, 5), ("1_4", 60, 15), ("3_8", 40, 15), ("1_2", 60, 30))
SQUARES = (("005", 10, 5), ("013", 10, 13), ("025", 10, 25), ("050", 10, 50))


class Series(Config):
    shape: tuple[int, ...]
    n_up: int
    g: tuple[int, ...]
    mode: Literal[
        "fflo",
        "collinear",
        "spiral",
        "flow",
        "flow_collinear",
        "flow_complex",
        "continued",
        "continued_complex",
        "continued_collinear",
    ]
    starts: int
    offset: int = 0
    tol: float = 1e-7
    steps: int = 4000


class Options(Config):
    root: Path = Path("runs/hubbard_spin")
    pilot: bool = False
    refine: bool = False
    flow: bool = False
    refine_flow: bool = False
    extend_flow: bool = False
    continue_minimum: bool = False
    trajectory: int | None = None
    shard: tuple[int, int] | None = None


def grid():
    for dim, cases in enumerate((RINGS, SQUARES), 1):
        for _, L, n in cases:
            for first in range(12, 0, -3):
                g = tuple(range(first, first - 3, -1))
                for mode, starts in (("fflo", 8), ("collinear", 4), ("spiral", 4)):
                    yield Series(
                        shape=(L,) * dim, n_up=n, g=g, mode=mode, starts=starts
                    )


def flow_trials():
    # The paper specifies a random trial without fixing its distribution.
    # Run real and complex orthonormal spinors, and a block-diagonal
    # determinant with independent real frames for the two spin species.
    for dim, cases in enumerate((RINGS, SQUARES), 1):
        for _, L, n in cases:
            for first in range(12, 0, -3):
                g = tuple(range(first, first - 3, -1))
                for mode, starts in (
                    ("flow", 4),
                    ("flow_complex", 2),
                    ("flow_collinear", 4),
                ):
                    yield Series(
                        shape=(L,) * dim,
                        n_up=n,
                        g=g,
                        mode=mode,
                        starts=starts,
                        tol=1e-8,
                        steps=30000,
                    )


def retrace(root: Path, trials, steps: int):
    """Repeat each capped trajectory from the same orbitals with a larger limit."""
    for c in trials:
        run = Run.of(c, root=root)
        if not run.metrics:
            raise FileNotFoundError(
                f"Run initial time evolution before refinement ({run.id})"
            )
        for i, j in np.argwhere(~run.load_arrays()["converged"]):
            yield Series(
                shape=c.shape,
                n_up=c.n_up,
                g=(c.g[i],),
                mode=c.mode,
                starts=1,
                offset=int(c.offset + j),
                tol=c.tol,
                steps=steps,
            )


def extended_trials(root):
    first = retrace(root, flow_trials(), 240000)
    return list(retrace(root, first, 2400000))


def continuation_trials(root):
    """Test stationarity separately when long pure imaginary time remains slow."""
    for c in extended_trials(root):
        previous = Run.of(c, root=root)
        if not previous.complete:
            raise FileNotFoundError(previous.path)
        if not previous.metrics["converged"]:
            yield replace(c, mode=c.mode.replace("flow", "continued"), steps=50000)


def random_trial(mode, V, n, seed, index):
    key = jax.random.fold_in(jax.random.PRNGKey(seed + 433 * n), index)
    dtype = jnp.complex128 if mode == "flow_complex" else jnp.float64

    def frame(key, size):
        return qr_orthonormalize(jax.random.normal(key, size, dtype=dtype))

    if mode == "flow_collinear":
        kd, ku = jax.random.split(key)
        return SpinSlater(frame(kd, (V, n)), frame(ku, (V, n)))
    return frame(key, (2 * V, 2 * n))


def extra_trials():
    # The first pass reached the step limit at these sixteen endpoints.
    # Reuse the same keys, retaining both records for the convergence check.
    for n, g, mode, indices in (
        (5, 12, "fflo", [5]),
        (5, 11, "fflo", [2, 6, 7]),
        (5, 11, "collinear", [1, 2]),
        (5, 11, "spiral", [3]),
        (13, 8, "fflo", [0, 1, 2, 3, 7]),
        (13, 8, "collinear", [2]),
        (13, 8, "spiral", [0]),
        (25, 4, "collinear", [2, 3]),
    ):
        for index in indices:
            yield Series(
                shape=(10, 10),
                n_up=n,
                g=(g,),
                mode=mode,
                starts=1,
                offset=index,
                steps=25000,
            )
    # A previous two-start calculation had a lower energy at this point.
    # Repeat at its tolerance and test additional initial states.
    yield Series(
        shape=(40,), n_up=15, g=(10,), mode="fflo", starts=16, tol=1.0e-8, steps=12000
    )


def seed_for(shape, n, g):
    # Reuse the initial random keys of the earlier two-start chain and
    # one-start square calculation, including its order U = -12,...,-1.
    return (10 if len(shape) == 1 else 42 + n) + (12 - g)


def spiral(h, shape, n, g, r, seed):
    V = h.shape[0]
    x = jnp.indices(shape).reshape(len(shape), V)
    if len(shape) == 1:
        modes = jnp.array([[n], [n - 1], [n + 1], [V // 2]])
    else:
        modes = jnp.array([[5, 5], [4, 5], [3, 5], [3, 3]])
    phase = (2 * jnp.pi / shape[0]) * (modes[r] @ x)
    state = hf.spin_spiral_determinant(h, 2 * n, phase, 0.3 * g)
    key = jax.random.PRNGKey(seed + 367 * r + 29 * n)
    rotation = fermions.small_unitary_rotation(2 * V, key, h.dtype, scale=1e-4)
    return FermionGaussian.from_density(rotation @ state.density_matrix @ rotation.T)


@partial(jax.jit, static_argnames=("shape", "n", "mode", "steps"))
def solutions(gs, indices, tol, saved=None, *, shape, n, mode, steps):
    h = rectangular_hopping(shape, pbc=True)
    V = h.shape[0]
    signs = jnp.repeat(jnp.array([-1.0, 1.0]), V)
    collinear = mode.endswith("collinear")

    def point(g):
        H = Hubbard(h, g.astype(h.dtype))
        seed = seed_for(shape, n, g)

        def descend(index):
            if mode.startswith("continued"):
                # The collinear Hamiltonian derivative preserves the spin
                # blocks of a block-diagonal input without choosing an
                # eigenbasis of a degenerate one-particle projector.
                result = minimize(
                    H,
                    FermionGaussian(saved),
                    normal_only=True,
                    tol=tol,
                    max_steps=steps,
                )
            elif mode.startswith("flow"):
                init = random_trial(mode, V, n, seed, index)
                result = hf.relax_hubbard_determinant(
                    H, init, dt=1.6 / (4 * len(shape) + g), tol=tol, max_steps=steps
                )
            else:
                if mode == "spiral":
                    init = spiral(h, shape, n, g, index, seed)
                else:
                    init = hf.repulsive_hubbard_trial(
                        h, shape, n, g, index, seed=seed, ansatz=mode
                    )
                extra = {} if collinear else dict(normal_only=True)
                result = minimize(H, init, tol=tol, max_steps=steps, **extra)
            rep = FermionGaussian(result.value.Gamma_f)
            C = rep.density_matrix
            xx = jnp.trace(C[V:, :V])
            zz = 0.5 * jnp.trace(C[V:, V:] - C[:V, :V])
            spin = jnp.sqrt(abs(xx) ** 2 + abs(zz) ** 2)
            aligned = rep if collinear else hf.align_spin_sz_zero(rep)
            att = hf.partial_particle_hole_state(aligned, shape)
            obs = hf.hubbard_fgs_observables(att, h, -g)
            dual = hf.hubbard_fgs_observables(rep, h, g)
            _, cov = fermions.density_correlations(att.Gamma_f)
            return dict(
                **({"Gamma_f": rep.Gamma_f} if steps == 2400000 else {}),
                steps=result.steps,
                residual=result.residual,
                converged=result.converged,
                E=obs.energy_per_site,
                d=obs.double_occupancy,
                E_rep=dual.energy_per_site,
                d_rep=dual.double_occupancy,
                spin=spin,
                rho_up=obs.rho_up,
                rho_dn=obs.rho_dn,
                var_difference=signs @ cov @ signs,
                var_sum=cov.sum(),
                pairing=jnp.sum(abs(att.pairing_matrix) ** 2) / V,
                delta_E=obs.energy_total + g * n - result.objective,
                delta_d=obs.double_occupancy + dual.double_occupancy - n / V,
            )

        return jax.lax.map(descend, indices)

    return jax.lax.map(point, gs)


def compute(c: Series, run: Run):
    start = perf_counter()
    saved = None
    if c.mode.startswith("continued"):
        parent = replace(c, mode=c.mode.replace("continued", "flow"), steps=2400000)
        source = Run.of(parent, root=run.path.parent).load_arrays()
        saved = source["Gamma_f"][0, 0]
    x = jax.device_get(
        solutions(
            jnp.asarray(c.g),
            jnp.arange(c.offset, c.offset + c.starts),
            c.tol,
            saved,
            shape=c.shape,
            n=c.n_up,
            mode=c.mode,
            steps=c.steps,
        )
    )
    if saved is not None:
        if np.max(x["E"] - source["E"]) > 1.0e-10:
            raise ArithmeticError("Continuation raised the energy.")
    if not all(np.isfinite(v).all() for v in x.values()):
        raise ArithmeticError(f"Nonfinite result for {c}")
    for k in ("delta_E", "delta_d", "var_difference"):
        np.testing.assert_allclose(x[k], 0, atol=1e-7)
    for k in ("rho_up", "rho_dn"):
        density = c.n_up / np.prod(c.shape)
        np.testing.assert_allclose(
            x[k], density if k == "rho_up" else 1 - density, atol=1e-9
        )
    if c.mode.endswith("collinear"):
        np.testing.assert_allclose(x["pairing"], 0, atol=1e-12)
    elapsed = perf_counter() - start
    count = int(x["converged"].sum())
    print(
        f"{run.id} {c.mode} {c.shape} n={c.n_up} g={c.g} "
        f"{count}/{x['E'].size} converged in {elapsed:.3f}s "
        f"min E/V={x['E'].min(axis=1)} max residual={x['residual'].max():.2e}",
        flush=True,
    )
    return dict(converged=count, seconds=elapsed), x


def collect(runs, out: Path = OUT):
    """Report each trajectory and select by energy, without reading the paper."""
    rows = []
    groups = {}
    for run in runs:
        c = run.load_config(Series)
        values = run.load_arrays()
        for i, g in enumerate(c.g):
            group = groups.setdefault((c.shape, c.n_up, g), [])
            for j in range(c.starts):
                row = dict(
                    run=run.id,
                    dim=len(c.shape),
                    L=c.shape[0],
                    N_up=c.n_up,
                    U=-g,
                    family="mixed" if c.mode == "fflo" else c.mode,
                    continued=c.mode.startswith("continued"),
                    start=c.offset + j,
                    seed=seed_for(c.shape, c.n_up, g),
                    tol=c.tol,
                    limit=c.steps,
                    **{k: a[i, j] for k, a in values.items() if k != "Gamma_f"},
                    best_collinear=False,
                    best_mixed=False,
                    best=False,
                )
                group.append(row)
                rows.append(row)

    grid_u = np.arange(-12, 1)
    series = []
    for dim, cases in enumerate((RINGS, SQUARES), 1):
        for _, L, n in cases:
            shape = (L,) * dim
            V = L**dim
            for u in grid_u:
                if u == 0:
                    # At U = 0 choose a translation-invariant filled set
                    # of momenta, including on an open shell.
                    levels = np.linalg.eigvalsh(
                        np.asarray(rectangular_hopping(shape, pbc=True))
                    )
                    energy = (levels[:n].sum() + levels[: V - n].sum()) / V
                    best = dict(
                        E=energy,
                        d=n * (V - n) / V**2,
                        spin=0.0,
                        family="free",
                        pairing=0.0,
                        residual=0.0,
                        converged=True,
                        run="",
                        start=-1,
                    )
                    col = mix = best
                    lowest = energy
                else:
                    group = groups[shape, n, -u]

                    def choose(family):
                        allowed = [
                            r
                            for r in group
                            if r["family"].endswith("collinear")
                            == (family == "collinear")
                        ]
                        finished = [r for r in allowed if r["converged"]]
                        # Never silently remove a whole family whose minimizations
                        # stop early. The selected flag is retained in the table.
                        return min(finished or allowed, key=lambda r: r["E"])

                    col = choose("collinear")
                    mix = choose("mixed")
                    col["best_collinear"] = mix["best_mixed"] = True
                    best = min((mix, col), key=lambda r: (not r["converged"], r["E"]))
                    best["best"] = True
                    lowest = min(r["E"] for r in group)
                point = dict(
                    dim=f"{dim}D",
                    L=L,
                    N_up=n,
                    N_dn=V - n,
                    U=u,
                    E_mixed_per_site=mix["E"],
                    E_collinear_per_site=col["E"],
                    E_BA_per_site="",
                    err_mixed_pct="",
                    err_col_pct="",
                    E_best_per_site=best["E"],
                    d=mix["d"],
                    d_best=best["d"],
                    E_lowest_per_site=lowest,
                    family=best["family"],
                    run=best["run"],
                    start=best["start"],
                    spin=mix["spin"],
                    pairing=mix["pairing"],
                    converged_mixed=mix["converged"],
                    converged_collinear=col["converged"],
                    residual_mixed=mix["residual"],
                    residual_collinear=col["residual"],
                    BA_residual="",
                )
                if dim == 1:
                    ba = hf.exact_1d_attractive_bethe_ansatz(L, n, L - n, float(u))
                    ref = ba.energy_per_site
                    point.update(
                        E_BA_per_site=ref,
                        BA_residual=ba.max_residual,
                        err_mixed_pct=100 * abs(mix["E"] - ref) / abs(ref),
                        err_col_pct=100 * abs(col["E"] - ref) / abs(ref),
                    )
                    if best["E"] < ref - 1e-8:
                        raise ValueError(f"Variational bound failed for {point}")
                series.append(point)

    # A longer time interval or a minimization from the final covariance
    # continues the same initial determinant. Keep the failed attempts in
    # the complete table, and count a repeated seed only once here.
    import pandas as pd

    starts = pd.DataFrame(rows)
    starts["initial"] = starts.family.str.replace("continued", "flow")
    labels = ["dim", "L", "N_up", "U", "initial", "seed", "start"]
    ends = starts.sort_values(
        ["converged", "continued", "limit"], kind="stable"
    ).drop_duplicates(labels, keep="last")
    stats = (
        ends.groupby(labels[:5], sort=True)
        .agg(
            starts=("E", "size"),
            converged=("converged", "sum"),
            continued=("continued", "sum"),
            lowest=("E", "min"),
            median=("E", "median"),
            highest=("E", "max"),
            max_residual=("residual", "max"),
            min_pair_weight=("pairing", "min"),
            max_pair_weight=("pairing", "max"),
        )
        .reset_index()
    )
    write_rows(
        out / "2308_06700_spin_families.csv",
        stats.to_dict("records"),
        lineterminator="\n",
    )
    print("Distinct trial labels", len(ends), "converged", int(ends.converged.sum()))
    write_rows(out / "2308_06700_spin_starts.csv", rows, lineterminator="\n")
    write_rows(out / "2308_06700_fig6_imbalanced.csv", series, lineterminator="\n")
    print("Converged starts", sum(r["converged"] for r in rows), "/", len(rows))
    return curves(out)


def curves(out=OUT):
    """Recover the plotted series from the energy table, in increasing order of U."""
    import pandas as pd

    f = pd.read_csv(out / "2308_06700_fig6_imbalanced.csv")
    grid_u = np.arange(-12, 1)
    data = {"U": grid_u}
    for dim, cases in enumerate((RINGS, SQUARES), 1):
        for tag, L, n in cases:
            local = f[(f.dim == f"{dim}D") & (f.L == L) & (f.N_up == n)].sort_values(
                "U"
            )
            np.testing.assert_array_equal(local.U, grid_u)

            def curve(key):
                return local[key].to_numpy()

            if dim == 1:
                data[f"e1d_mixed_{tag}"] = curve("E_mixed_per_site")
                data[f"e1d_col_{tag}"] = curve("E_collinear_per_site")
                data[f"e1d_ba_{tag}"] = curve("E_BA_per_site")
                data[f"err1d_mixed_{tag}"] = curve("err_mixed_pct") / 100
                data[f"err1d_col_{tag}"] = curve("err_col_pct") / 100
                data[f"spin1d_{tag}"] = curve("spin")
            else:
                data[f"e2d_{tag}"] = curve("E_mixed_per_site")
                data[f"d2d_{tag}"] = curve("d")
            for key in (
                "converged_mixed",
                "converged_collinear",
                "E_lowest_per_site",
                "E_best_per_site",
            ):
                data[f"{key}_{tag}"] = curve(key)
    data["u_rep_6d"] = -grid_u[::-1]
    data["d_rep_half_6d"] = 0.5 - data["d2d_050"][::-1]
    return data


def main(opts: Options):
    cases = [*grid(), *extra_trials(), *flow_trials()]
    if opts.continue_minimum:
        with jax.enable_x64():
            trials = list(continuation_trials(opts.root))
            if opts.trajectory is not None:
                trials = [trials[opts.trajectory]]
            return sweep(trials, compute, root=opts.root, shard=opts.shard)
    if opts.extend_flow:
        cases = extended_trials(opts.root)
        if opts.trajectory is not None:
            cases = [cases[opts.trajectory]]
    elif opts.trajectory is not None:
        raise ValueError("Use --trajectory with --extend-flow.")
    elif opts.refine_flow:
        cases = list(retrace(opts.root, flow_trials(), 240000))
    elif opts.refine:
        cases = list(extra_trials())
    elif opts.flow:
        cases = list(flow_trials())
    if opts.pilot:
        cases = [
            c
            for c in (flow_trials() if opts.flow else grid())
            if (c.shape, c.n_up) in (((40,), 5), ((10, 10), 25)) and c.g[0] == 6
        ]
    with jax.enable_x64():
        results = sweep(cases, compute, root=opts.root, shard=opts.shard)
        if (
            opts.pilot
            or opts.refine
            or opts.flow
            or opts.refine_flow
            or opts.extend_flow
            or opts.shard is not None
        ):
            return
        more = list(retrace(opts.root, flow_trials(), 240000))
        results.extend(sweep(more, compute, root=opts.root))
        results.extend(sweep(extended_trials(opts.root), compute, root=opts.root))
        results.extend(sweep(continuation_trials(opts.root), compute, root=opts.root))
        return collect(results)


if __name__ == "__main__":
    run_cli(Options, main)
