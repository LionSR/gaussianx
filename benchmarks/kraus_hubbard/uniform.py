r"""Homogeneous gHFT calculations of arXiv:1005.5284v2.

Use independent imaginary-time and scalar gap equations in Figs. 2 and 3.
For Figs. 4 and 5 iterate the Gibbs map in decreasing beta. For Figs. 8–11
save the energy of each independent descent and both spin orientations.
Fit the direction to Fig. 10 alone. The comparison with Fig. 11 uses the
same direction at each coupling.
"""

from __future__ import annotations

from pathlib import Path
from time import perf_counter
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np

from gaussianx.experiment import Config, Run, read_rows, run_cli, sweep, write_rows
from gaussianx.lattice import PeriodicLattice, dispersion_cubic, rectangular_hopping
from gaussianx.models import hubbard_equilibrium as eq, kraus_hubbard as kh
from gaussianx.observable.mean_field import critical_beta
from gaussianx.operator import Hubbard
from gaussianx.vqs import FermionGaussian

if __package__:
    from . import kraus_data as kd
else:
    import kraus_data as kd


SHAPE = (10, 10)
OUT = Path(__file__).resolve().parent
PATH = (
    [(i, 0) for i in range(5)]
    + [(5, i) for i in range(5)]
    + [(i, i) for i in range(5, -1, -1)]
)
PUBLISHED_GAMMA = (0.87, 0.90, 0.80, 1.04, 1.14, 1.00)


class Scan(Config):
    kind: Literal["axis", "ground", "thermal", "mott", "critical"]
    L: int = 10
    couplings: tuple[float, ...] = ()
    seed: int = 0


class Options(Config):
    root: Path = Path("runs/hubbard_uniform")
    pilot: bool = False
    shard: tuple[int, int] | None = None


def grid():
    return [
        Scan("axis", couplings=tuple(float(i) for i in range(1, 11))),
        Scan("ground"),
        Scan("thermal"),
        Scan("mott"),
        *(Scan("critical", L) for L in (8, 10, 12)),
    ]


@jax.jit
def axes(us, key):
    """Check spin rotation invariance after two independent descents."""
    h = rectangular_hopping(SHAPE, pbc=True)
    stag = jnp.diag(jnp.asarray(PeriodicLattice.hypercube(SHAPE).sublattice_signs()))
    sites = jnp.indices(SHAPE).reshape(2, -1)
    k = jnp.arange(11) * jnp.pi / 10
    momenta = jnp.concatenate(
        (
            jnp.stack([k, k]),
            jnp.stack([jnp.full(10, jnp.pi), k[-2::-1]]),
            jnp.stack([k[-2::-1], jnp.zeros(10)]),
        ),
        axis=1,
    )
    phase = jnp.exp(1j * momenta.T @ sites) / 10
    ix, iy = jnp.array(PATH).T

    def point(u):
        H = Hubbard(h - u / 2 * jnp.eye(100), u)
        h_neel = jax.scipy.linalg.block_diag(h + u / 2 * stag, h - u / 2 * stag)
        start = FermionGaussian.fermi_sea(h_neel, 100)
        noise = jax.random.normal(key, (200, 200))
        displaced = FermionGaussian.fermi_sea(
            h_neel + 0.1 * (noise + noise.T) / 20, 100
        )

        def descend(s):
            sol = kh.solve_ghft_ground_state(
                H, SHAPE, u=u, init=s, normal_only=True, tol=1.0e-9, max_steps=5000
            )
            return (
                sol.value,
                sol.objective + 25 * u,
                sol.converged,
                sol.steps,
                sol.residual,
            )

        starts = jax.tree.map(lambda a, b: jnp.stack([a, b]), start, displaced)
        states, e, ok, steps, res = jax.lax.map(descend, starts)
        # Compare orientations of the collinear state even if the displaced
        # run converges to a different representative of the SU(2) orbit.
        state = jax.tree.map(lambda x: x[0], states)

        def rotate(angle):
            st = kh.rotate_spin_axis(state, angle)
            o = kh.hubbard_ghft_observables(st, SHAPE)
            return H.energy(st) + 25 * u, o.C_y[ix, iy], o.S_k[ix, iy], o.A_y[1, 0]

        E, C, S, A = jax.vmap(rotate)(jnp.array([0.0, jnp.pi / 2]))
        density = state.density_matrix
        c = 0.5 * (density[:100, :100] + density[100:, 100:])
        nk = jnp.real(jnp.einsum("pa,ab,pb->p", phase.conj(), c, phase))
        return dict(
            start_energy=e,
            converged=ok,
            iterations=steps,
            residuals=res,
            E_z=E[0],
            E_xy=E[1],
            C_z=C[0],
            C_xy=C[1],
            S_z=S[0],
            S_xy=S[1],
            n_k=nk,
            A_nn=A[0],
            steps=steps[0],
            residual=res[0],
        )

    ans = jax.lax.map(point, us)
    ans.update(u=us, S_pipi_z=ans["S_z"][:, 10], S_pipi_xy=ans["S_xy"][:, 10])
    for key in ("C", "S", "S_pipi"):
        ans[key + "_iso"] = (ans[key + "_z"] + 2 * ans[key + "_xy"]) / 3
    return ans


@jax.jit
def ground(eps):
    g = jnp.arange(11.0)

    def flow(g, mu):
        return eq.uniform_descent(
            eps, -g, mu, 0.1 + 0.25 * g, dt=0.035, tol=1.0e-10, max_steps=250000
        )

    def half(g):
        return flow(g, g / 2)

    num = jax.lax.map(half, g)
    exact = jax.vmap(lambda g: eq.half_filled_bcs(eps, g))(g)
    us = jnp.arange(-10.0, 11.0)
    pairs = lambda p: jnp.where(us < 0, p[abs(us).astype(int)], 0.0)
    symmetric = lambda e: e[abs(us).astype(int)] - 25 * abs(us)
    grid = jnp.arange(-100, 101) / 10
    ref = jax.vmap(lambda u: eq.half_filled_bcs(eps, abs(u)).energy - 25 * abs(u))(grid)
    # Eq. (27) at potential mu+u/2. Keep the shown potential and the
    # additive constant distinct from the grand potential in the trap.
    u3 = jnp.array([-2.0, -6.0, -10.0])
    m3 = jnp.arange(1, 11) / 2
    fine = jnp.linspace(0.0, 5.0, 101)
    sol = jax.lax.map(lambda u: jax.lax.map(lambda m: flow(-u, m), m3), u3)
    ref3 = jax.vmap(
        lambda u: jax.vmap(lambda m: eq.uniform_bcs(eps, u, m).energy)(fine)
    )(u3)
    us6 = jnp.linspace(-10.0, -1.0, 37)
    mus6 = jnp.linspace(0.0, 5.0, 41)
    exact6 = jax.vmap(lambda mu: jax.vmap(lambda u: eq.uniform_bcs(eps, u, mu))(us6))(
        mus6
    )
    return dict(
        us_gs=us,
        E_num_gs=symmetric(num.objective),
        E_ex_gs=symmetric(exact.energy),
        P_num_gs=pairs(num.aux.pairing),
        P_ex_gs=pairs(exact.pairing),
        conv_gs=num.converged,
        steps_gs=num.steps,
        residual_gs=num.residual,
        u_dense_fig2=grid,
        E_dense_fig2=ref,
        us_fig3=u3,
        mus_fig3_num=m3,
        mus_fig3_ex=fine,
        E_fig3_num=sol.objective + 25 * u3[:, None],
        E_fig3_ex=ref3 + 25 * u3[:, None],
        P_fig3=sol.aux.pairing,
        conv_fig3=sol.converged,
        steps_fig3=sol.steps,
        residual_fig3=sol.residual,
        us_fig6=us6,
        mus_fig6=mus6,
        P_fig6=exact6.pairing,
        N_fig6=200 * exact6.density,
    )


def branch(eps, g, beta):
    """Warm the cold branch. The normal state would also be a fixed point."""
    start = eq.half_filled_bcs(eps, g).gap

    def update(gap, b):
        result = eq.half_filled_gibbs(eps, g, b, gap, max_steps=500000, tol=1.0e-12)
        return result.value, result

    _, num = jax.lax.scan(update, start, beta[::-1])
    num = jax.tree.map(lambda x: x[::-1], num)
    ex = jax.vmap(lambda b: eq.half_filled_bcs(eps, g, b))(beta)
    return dict(
        gap=num.value,
        converged=num.converged,
        steps=num.steps,
        residual=num.residual,
        P=num.aux.pairing,
        F=num.objective - g * eps.size / 4,
        exact_P=ex.pairing,
        exact_F=ex.free_energy - g * eps.size / 4,
        exact_gap=ex.gap,
    )


@jax.jit
def thermal(eps):
    g = jnp.arange(1.0, 11.0)
    b = jnp.arange(1.0, 161.0) / 100
    y = jax.lax.map(lambda x: branch(eps, x, b), g)
    idx = slice(39, None)
    order = 2 * y["gap"][-1, :100] / 10
    A = (1 + order[:, None]) * (1 - (-1.0) ** jnp.arange(1, 11) * order[:, None]) / 4
    return dict(
        us_fig4=-g,
        betas_fig4_num=b[idx],
        betas_fig4_ex=b[idx],
        F_fig4_num=y["F"][:, idx],
        F_fig4_ex=y["exact_F"][:, idx],
        us_fig5=-g[4:],
        betas_fig5=b[:120],
        betas_fig5_num=b[:120],
        P_fig5_num=y["P"][4:, :120],
        P_fig5_ex=y["exact_P"][4:, :120],
        beta_c_fig5=jax.vmap(lambda v: critical_beta(eps, v / 2))(g[4:]),
        betas_fig13=jnp.r_[0.0, b[:100]],
        A_fig13=jnp.vstack([jnp.full(10, 0.25), A]),
        thermal_beta=b,
        **{"thermal_" + k: v for k, v in y.items()},
    )


@jax.jit
def mott(eps):
    g = jnp.array([25.0, 50.0, 75.0, 100.0])
    b = jnp.arange(1.0, 401.0) / 1000
    y = jax.lax.map(lambda x: branch(eps, x, b), g)
    order = 2 * jnp.column_stack([jnp.zeros(4), y["gap"]]) / g[:, None]
    return dict(
        us_fig14=g,
        betas_fig14=jnp.r_[0.0, b],
        A12_fig14=(1 + order**2) / 4,
        A_majority_fig14=(1 + order) ** 2 / 4,
        OM_fig14=(1 - order**2) / 2,
        **{"mott_" + k: v for k, v in y.items()},
    )


@jax.jit
def critical(eps):
    g = jnp.arange(5.0, 11.0)

    def point(g):
        bc = critical_beta(eps, g / 2)
        offsets = jnp.geomspace(1.0e-5, 1.0e-3, 12)
        beta = jnp.r_[bc / (1 - offsets), bc + jnp.arange(1.0, 16.0) * 0.01]
        state = jax.vmap(lambda b: eq.half_filled_bcs(eps, g, b))(beta)
        return bc, beta, state.pairing, state.gap

    bc, beta, p, gap = jax.vmap(point)(g)
    strengths = jnp.array([2.0, 4.0, 8.0, 10.0])
    # At half filling E_rep/V = E_att/V + g/2 for the unshifted
    # Hamiltonians. In the solver E_att already includes g N/2.
    energies = jax.vmap(lambda u: eq.half_filled_bcs(eps, u).energy / eps.size)(
        strengths
    )
    return dict(
        beta_c=bc,
        beta=beta,
        pairing=p,
        gap=gap,
        us_fig7=strengths,
        E_ghft_fig7=energies,
    )


def compute(c: Scan, run: Run):
    t0 = perf_counter()
    eps = dispersion_cubic((c.L, c.L), double_bonds=False).reshape(-1)
    if c.kind == "axis":
        a = axes(jnp.asarray(c.couplings), jax.random.PRNGKey(c.seed))
    else:
        a = {"ground": ground, "thermal": thermal, "mott": mott, "critical": critical}[
            c.kind
        ](eps)
    a = jax.device_get(a)
    if not all(np.isfinite(v).all() for v in a.values()):
        raise ArithmeticError(f"Nonfinite result at {c}")
    stats = {k: int((~v).sum()) for k, v in a.items() if v.dtype == np.bool_}
    seconds = perf_counter() - t0
    print(
        run.id,
        c.kind,
        c.L,
        "unconverged",
        stats,
        "seconds",
        round(seconds, 3),
        flush=True,
    )
    return dict(seconds=seconds, unconverged=stats), a


def correlations(a, folder):
    """Infer a spin direction from C and predict S without adjusting the angle."""
    published = read_rows(
        folder / "published_1005_5284_fig10_11.csv",
        types=dict(figure=int, u=int, x=int, y=int, value=float),
    )
    detail = []
    summary = []
    cos2 = []
    nk = []
    for i, interaction in enumerate(a["u"]):
        u = int(interaction)
        group = [r for r in published if r["u"] == u]
        obs = [r for r in group if r["figure"] == 10]
        if [(r["x"], r["y"]) for r in obs] != PATH:
            raise ValueError(f"Incomplete Fig. 10 path for u={u}")
        c = np.array([r["value"] for r in obs])
        d = a["C_z"][i] - a["C_xy"][i]
        weight = np.clip(np.dot(d, c - a["C_xy"][i]) / np.dot(d, d), 0.0, 1.0)
        cos2.append(weight)
        pred = {}
        refs = {}
        for q in ("C", "S"):
            z, xy = a[q + "_z"][i], a[q + "_xy"][i]
            pred[q] = xy + weight * (z - xy)
            obs = [r for r in group if r["quantity"] == q]
            pos = [j for j in range(16) if not (u == 10 and q == "S" and j == 10)]
            if [(r["x"], r["y"]) for r in obs] != [PATH[j] for j in pos]:
                raise ValueError(f"Unexpected {q} path for u={u}")
            refs[q] = np.full(16, np.nan)
            refs[q][pos] = [r["value"] for r in obs]
            for j, (x, y) in enumerate(PATH):
                detail.append(
                    dict(
                        u=u,
                        quantity=q,
                        index=j,
                        x=x,
                        y=y,
                        published=refs[q][j] if j in pos else "",
                        collinear=z[j],
                        transverse=xy[j],
                        average=a[q + "_iso"][i, j],
                        cos2=weight,
                        inferred=pred[q][j],
                        delta=pred[q][j] - refs[q][j] if j in pos else "",
                    )
                )
        np.testing.assert_allclose(
            a["start_energy"][i], a["E_z"][i], rtol=0.0, atol=1.0e-8
        )
        row = dict(
            u=u,
            C00=a["C_z"][i, 0],
            C00_difference=abs(c[0] - a["C_z"][i, 0]),
            C55_z=a["C_z"][i, 10],
            C55_xy=a["C_xy"][i, 10],
            C55_iso=a["C_iso"][i, 10],
            Spipi_z=a["S_z"][i, 10],
            Spipi_xy=a["S_xy"][i, 10],
            Spipi_iso=a["S_iso"][i, 10],
            dE_rotation=abs(a["E_xy"][i] - a["E_z"][i]),
            cos2=weight,
            max_delta_C=np.max(abs(c - pred["C"])),
            published_peak=refs["S"][10] if u < 10 else "",
            predicted_peak=pred["S"][10],
            max_delta_S=np.nanmax(abs(refs["S"] - pred["S"])),
        )
        for j, s in enumerate(("collinear", "perturbed")):
            row.update(
                {
                    s + "_" + k: a[k][i, j]
                    for k in ("start_energy", "iterations", "residuals", "converged")
                }
            )
        summary.append(row)
        for j, y in enumerate(a["n_k"][i]):
            x1, x2 = (j, j) if j <= 10 else ((10, 20 - j) if j <= 20 else (30 - j, 0))
            nk.append(
                dict(
                    u=u,
                    path_idx=j,
                    kx_pi_over_10=x1,
                    ky_pi_over_10=x2,
                    n_k=y,
                    C00=a["C_z"][i, 0],
                )
            )
    a["cos2"] = np.asarray(cos2)
    for q in ("C", "S"):
        a[q + "_inferred"] = a[q + "_xy"] + a["cos2"][:, None] * (
            a[q + "_z"] - a[q + "_xy"]
        )
    write_rows(folder / "1005_5284_fig10_spin_axis.csv", summary, lineterminator="\n")
    write_rows(
        folder / "1005_5284_fig10_11_comparison.csv", detail, lineterminator="\n"
    )
    write_rows(folder / "1005_5284_repulsive_nk.csv", nk, lineterminator="\n")
    kd.axis(folder / "data_1005/fig10_spin_axis.nc", a)


def exponent_tables(critical_sets, folder):
    """Temperature windows and the unshifted mean-field energies of Fig. 7."""
    fits = []
    points = []
    for i, g in enumerate(range(5, 11)):
        row = dict(
            u=-g,
            beta_c=critical_sets[10]["beta_c"][i],
            T_c=1 / critical_sets[10]["beta_c"][i],
            gamma_published=PUBLISHED_GAMMA[i],
        )
        for L, a in sorted(critical_sets.items()):
            bc = a["beta_c"][i]
            beta = a["beta"][i]
            p = a["pairing"][i]
            m = 2 * a["gap"][i] / g
            for window, part in (
                ("asymptotic", slice(0, 12)),
                ("finite", slice(12, None)),
            ):
                delta = 1 / bc - 1 / beta[part]
                series = {"gamma": p[part]}
                # A(1) tends to 1/4. The two distinct
                # choices of an origin have different leading powers.
                if g == 10:
                    series.update(
                        alpha_average=m[part] ** 2 / 4,
                        alpha_majority=(2 * m[part] + m[part] ** 2) / 4,
                    )
                for key, y in series.items():
                    row[f"{key}_{window}_{L}x{L}"] = np.polyfit(
                        np.log(delta), np.log(y), 1
                    )[0]
                for b, t, z, mag in zip(
                    beta[part], delta, p[part], m[part], strict=True
                ):
                    points.append(
                        dict(
                            u=-g,
                            L=L,
                            window=window,
                            beta=b,
                            Tc_minus_T=t,
                            P=z,
                            staggered_moment=mag,
                            A_average=(1 + mag**2) / 4,
                            A_majority=(1 + mag) ** 2 / 4,
                        )
                    )
        fits.append(row)
    # Keep the second exponent in its own table since the paper gives it only at U=10.
    alpha = [{"u": 10, **{k: v for k, v in fits[-1].items() if k.startswith("alpha")}}]
    write_rows(folder / "1005_5284_magnetic_exponents.csv", alpha, lineterminator="\n")
    write_rows(
        folder / "1005_5284_table1.csv",
        [{k: v for k, v in r.items() if not k.startswith("alpha")} for r in fits],
        lineterminator="\n",
    )
    write_rows(folder / "1005_5284_critical_windows.csv", points, lineterminator="\n")
    return dict(
        us_fig7=critical_sets[10]["us_fig7"],
        Ls_fig7=np.array([8, 10, 12]),
        E_ghft_fig7=np.stack([critical_sets[L]["E_ghft_fig7"] for L in (8, 10, 12)]),
    )


def collect(results: list[Run], folder: Path = OUT):
    a = {}
    sizes = {}
    (folder / "data_1005").mkdir(exist_ok=True, parents=True)
    for run in results:
        c = run.load_config(Scan)
        values = run.load_arrays()
        for k, v in values.items():
            if v.dtype == np.bool_ and not np.all(v):
                raise ArithmeticError(f"Unfinished trajectories in {c.kind}: {k}")
        if c.kind == "critical":
            sizes[c.L] = values
        elif c.kind == "axis":
            axis = values
        else:
            a.update(values)
    correlations(axis, folder)
    a.update(exponent_tables(sizes, folder))
    a.update(nk31_rep=axis["n_k"], Cy16_rep=axis["C_z"], Sk16_rep=axis["S_z"])
    # The partial particle-hole transformation sends C(0) to 1-C(0).
    # At zero interaction the unpaired equal mixture on the open shell has
    # n_up=n_down=1/2. For u<0 use the uniform paired representative.
    c = axis["C_z"][:, 0]
    a["C0_gs"] = np.r_[1.0 - c[::-1], 0.5, c]
    np.testing.assert_allclose(axis["E_z"], a["E_num_gs"][11:], rtol=0.0, atol=1.0e-8)
    rows = []
    for j, u in enumerate(a["us_gs"]):
        i = abs(int(u))
        e, ref = a["E_num_gs"][j], a["E_ex_gs"][j]
        rows.append(
            dict(
                u=u,
                E_num=e,
                E_exact_gHFT=ref,
                rel_err=abs(e / ref - 1),
                P_num=a["P_num_gs"][j],
                P_exact=a["P_ex_gs"][j],
                C00=a["C0_gs"][j],
                S_pipi=axis["S_pipi_z"][i - 1]
                if u > 0
                else (0.91 if u == 0 else 1.0 - 2 * a["P_num_gs"][j]),
                A_nn=axis["A_nn"][i - 1] if u > 0 else 0.25,
                converged=a["conv_gs"][i],
                steps=a["steps_gs"][i],
                residual=a["residual_gs"][i],
            )
        )
    write_rows(folder / "1005_5284_half_filling_gs.csv", rows, lineterminator="\n")
    rows = []
    for i, u in enumerate(a["us_fig3"]):
        for j, m in enumerate(a["mus_fig3_num"]):
            e, ref = a["E_fig3_num"][i, j], a["E_fig3_ex"][i, 10 * (j + 1)]
            rows.append(
                dict(
                    u=u,
                    mu_unshifted=m,
                    E_num=e,
                    E_exact_gHFT=ref,
                    rel_err=abs(e - ref) / max(abs(ref), 1.0e-12),
                    P_num=a["P_fig3"][i, j],
                    converged=a["conv_fig3"][i, j],
                    steps=a["steps_fig3"][i, j],
                    residual=a["residual_fig3"][i, j],
                )
            )
    write_rows(folder / "1005_5284_doped_attractive.csv", rows, lineterminator="\n")
    rows = []
    for i, u in enumerate(a["us_fig4"]):
        for j, b in enumerate(a["thermal_beta"]):
            f = a["thermal_F"][i, j]
            exact = a["thermal_exact_F"][i, j]
            rows.append(
                dict(
                    u=u,
                    beta=b,
                    T=1 / b,
                    F_num=f,
                    F_exact_gHFT=exact,
                    rel_err=abs(f / exact - 1),
                    P_num=a["thermal_P"][i, j],
                    P_exact=a["thermal_exact_P"][i, j],
                    gap=a["thermal_gap"][i, j],
                    gap_exact=a["thermal_exact_gap"][i, j],
                    steps=a["thermal_steps"][i, j],
                    residual=a["thermal_residual"][i, j],
                    converged=a["thermal_converged"][i, j],
                )
            )
    write_rows(
        folder / "1005_5284_thermal_free_energy.csv",
        [r for r in rows if r["beta"] >= 0.4],
        lineterminator="\n",
    )
    write_rows(
        folder / "1005_5284_pairing_vs_T.csv",
        [r for r in rows if r["u"] <= -5 and r["beta"] <= 1.2],
        lineterminator="\n",
    )
    rows = []
    for i, u in enumerate(a["us_fig14"]):
        for j, b in enumerate(a["betas_fig14"][1:]):
            rows.append(
                dict(
                    u=u,
                    beta=b,
                    A_nn=a["A12_fig14"][i, j + 1],
                    A_onsite=a["OM_fig14"][i, j + 1] / 2,
                    O_M=a["OM_fig14"][i, j + 1],
                    A_majority=a["A_majority_fig14"][i, j + 1],
                    gap=a["mott_gap"][i, j],
                    gap_exact=a["mott_exact_gap"][i, j],
                    steps=a["mott_steps"][i, j],
                    residual=a["mott_residual"][i, j],
                    converged=a["mott_converged"][i, j],
                )
            )
    write_rows(folder / "1005_5284_repulsive_thermal.csv", rows, lineterminator="\n")
    kd.uniform(folder / "data_1005/stage1_homogeneous.nc", a)
    print(
        "Maximum errors against the bracketed gap solution",
        "Fig. 2",
        np.max(abs(a["E_num_gs"] - a["E_ex_gs"])),
        "Fig. 3",
        np.max(abs(a["E_fig3_num"] - a["E_fig3_ex"][:, 10::10])),
        "Fig. 4",
        np.max(abs(a["F_fig4_num"] - a["F_fig4_ex"])),
        "Fig. 5",
        np.max(abs(a["P_fig5_num"] - a["P_fig5_ex"])),
    )
    return a


def main(opts: Options):
    configs = grid()
    if opts.pilot:
        configs = [Scan("axis", couplings=(2.0, 6.0)), Scan("thermal")]
    with jax.enable_x64():
        results = sweep(configs, compute, root=opts.root, shard=opts.shard)
        if opts.shard is None and not opts.pilot:
            return collect(results)


if __name__ == "__main__":
    run_cli(Options, main)
