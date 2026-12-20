r"""Compare the equilibrium calculations with the vector paths in 1005.5284.

Each ordinary row uses the stated Hamiltonian. For the trap, give the
fixed chemical potential and the exact central density separately.
The direction in charge space at half filling is inferred from the
zero-temperature pairing in Fig. 18. There is no adjustment at nonzero
temperature. The spin direction used for the single-origin interpretation
of Fig. 14 is inferred from the terminal point of that curve only.
"""

from itertools import combinations, product
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from gaussianx.lattice import dispersion_cubic
from gaussianx.models import hubbard_equilibrium as eq
from gaussianx.models.hubbard_equilibrium import uniform_bcs
from gaussianx.observable.mean_field import critical_beta

from gaussianx.experiment import read_rows, write_rows

if __package__:
    from . import kraus_data as kd
else:
    import kraus_data as kd


OUT = Path(__file__).parent
VT = (0.0, 0.05, 0.1, 0.25)


def interval(x, dx, grid, y):
    # Piecewise linear interpolation. Include interior knots if a
    # nonmonotone curve turns inside the horizontal reading interval.
    samples = np.r_[np.interp([x - dx, x + dx], grid, y), y[abs(grid - x) <= dx]]
    return np.interp(x, grid, y), samples.min(), samples.max()


def fit_weights(ref, a):
    rows = []
    for r in ref:
        u = r["u"]
        if r["figure"] == 18 and r["V_t"] == 0 and u < 0:
            den = a["P_fig18"][0, 10 + u]
            w = r["published"] / den
            dw = r["dy"] / den
            rows.append(dict(u=u, fitted_to="Fig. 18", weight=w, reading=dw))
        if r["figure"] == 14 and r["quantity"] == "A" and r["x"] == 0.4:
            m = np.sqrt(4 * a["A12_fig14"][u // 25 - 1, -1] - 1)
            value = r["published"]
            z = (2 * np.sqrt(value) - 1) / m
            dz = 2 * (np.sqrt(value) - np.sqrt(value - r["dy"])) / m
            rows.append(
                dict(u=u, fitted_to="Fig. 14 at beta=0.4", weight=z, reading=dz)
            )
    if len(rows) != 14 or any(abs(r["weight"]) > 1 for r in rows):
        raise ArithmeticError("Invalid direction in spin or charge space")
    return rows


def continue_gibbs(eps, g, beta, counts):
    """Continue from zero temperature. Record the defect of the last gap."""
    initial = eq.half_filled_bcs(eps, g).gap

    def step(gap, args):
        b, k = args

        def advance(_, d):
            return eq.half_filled_update(eps, g, b, d)[0]

        start = jax.lax.fori_loop(1, k, advance, gap)
        end, f = eq.half_filled_update(eps, g, b, start)
        residual = jnp.abs(advance(0, end) - end)
        return end, (end, 2 * jnp.mean(f**2), residual)

    return jax.lax.scan(step, initial, (beta, counts), reverse=True)[1]


@jax.jit
def warm_curves(eps, counts):
    r"""Pairing on the Fig. 5 mesh after a prescribed number of Gibbs steps.

    Start from the zero-temperature solution and decrease beta by 0.01.
    Zero steps denotes a separate solution of the scalar gap equation at
    every point. A finite count tests sensitivity to critical slowing down.
    """
    beta = jnp.arange(21.0, 121.0) / 100

    def branch(g):
        def run(k):
            return continue_gibbs(eps, g, beta, jnp.broadcast_to(k, beta.shape))[1:]

        p, err = jax.lax.map(run, counts)
        ex = jax.vmap(lambda b: eq.half_filled_bcs(eps, g, b))(beta)
        upd = jax.vmap(lambda b, d: eq.half_filled_update(eps, g, b, d)[0])
        res = jnp.abs(upd(beta, ex.gap) - ex.gap)
        return (
            critical_beta(eps, g / 2),
            jnp.vstack((ex.pairing, p)),
            jnp.vstack((res, err)),
        )

    return jnp.r_[0, counts], beta, jax.vmap(branch)(jnp.arange(5.0, 11.0))


COLD_COUNTS = (183, 184, 218, 219)


@jax.jit
def mott_curves(eps, g):
    """Continue with fixed counts, or take one step on the warm side.

    Compare 200 steps through the first mesh point at or below beta_c
    followed by one step per temperature with constant counts. Check
    neighbouring counts with the observed switch for g=50,75,100.
    """
    beta = jnp.arange(1.0, 401.0) / 1000
    bc = critical_beta(eps, g / 2)
    single = jnp.arange(1, 401) < jnp.floor(1000 * bc)
    steps = jnp.broadcast_to(jnp.array([1, 100, 200])[:, None], (3, beta.size))
    steps = jnp.vstack((steps, jnp.where(single, 1, 200)))
    probes = jnp.where(single & (g > 25), 1, jnp.asarray(COLD_COUNTS)[:, None])
    steps = jnp.vstack((steps, probes))
    gaps, _, errors = jax.lax.map(lambda k: continue_gibbs(eps, g, beta, k), steps)
    stationary = jax.vmap(lambda b: eq.half_filled_bcs(eps, g, b).gap)(beta)
    updated = jax.vmap(lambda b, d: eq.half_filled_update(eps, g, b, d)[0])
    residual = jnp.abs(updated(beta, stationary) - stationary)
    return (
        beta,
        bc,
        jnp.vstack((jnp.zeros_like(steps[0]), steps)),
        (2 / g) * jnp.vstack((stationary, gaps)),
        jnp.vstack((residual, errors)),
    )


def mott_directions(vertices, directions):
    """Eliminate m using pairs of drawn vertices on the same abscissa.

    For a nonnegative projection z the two readings can agree if
    m_min*z <= 2 sqrt(A_max)-1 and m_max*z >= 2 sqrt(A_min)-1.
    This test uses no gap equation or iteration count.
    """
    lookup = {(r["u"], r["beta"], r["quantity"]): r for r in vertices}
    if len(lookup) != len(vertices):
        raise ValueError("Repeated vertex of Fig. 14.")
    for u in (25, 50, 75, 100):
        lower, upper = 0.0, 1.0
        pairs = axial = 0
        for (g, b, name), a in lookup.items():
            if g != u or name != "A" or (u, b, "O_M") not in lookup:
                continue
            o = lookup[u, b, "O_M"]
            mn = np.sqrt(max(0, 1 - 2 * (o["published"] + o["dy"])))
            mx = np.sqrt(max(0, 1 - 2 * (o["published"] - o["dy"])))
            left = 2 * np.sqrt(a["published"] - a["dy"]) - 1
            right = 2 * np.sqrt(a["published"] + a["dy"]) - 1
            pairs += 1
            axial += int(mn <= right and mx >= left)
            if mx > 0:
                lower = max(lower, left / mx)
            elif left > 0:
                raise ValueError(f"No allowed magnetization at u={u}, beta={b}.")
            if mn > 0:
                upper = min(upper, right / mn)
            elif right < 0:
                raise ValueError(f"No nonnegative projection at u={u}, beta={b}.")
        if not pairs:
            raise ValueError(f"No paired readings at u={u}.")
        z, _ = directions[u]
        yield dict(
            u=u,
            pairs=pairs,
            axial_matches=axial,
            z_min=lower,
            z_max=upper,
            z_from_endpoint=z,
            compatible=lower <= z <= upper,
        )


def count_limits(vertices, u, z, bc, steps, m, err):
    """Test the ends of the candidate range of constant cold-side counts."""
    for i, count in enumerate(COLD_COUNTS, start=5):
        for name in ("A", "O_M"):
            part = [r for r in vertices if r["u"] == u and r["quantity"] == name]
            b, y, dy = np.array(
                [[r[k] for r in part] for k in ("beta", "published", "dy")]
            )
            j = np.rint(b * 1000).astype(int) - 1
            moments = m[i, j]
            values = (1 + z * moments) ** 2 / 4 if name == "A" else (1 - moments**2) / 2
            above, below = values - y - dy, y - values - dy
            worst = np.argmax(abs(values - y) - dy)
            yield dict(
                u=u,
                quantity=name,
                cold_steps=count,
                warm_steps=int(steps[i, 0]),
                beta_c=bc,
                projection=z if name == "A" else "",
                total=len(part),
                within=np.sum(abs(values - y) <= dy),
                excess_above=max(above),
                excess_below=max(below),
                beta=b[worst],
                published=y[worst],
                dy=dy[worst],
                calculated=values[worst],
                residual=err[i, j[worst]],
                max_residual=max(err[i]),
            )


def fig14_vertices(folder, eps, directions):
    """Use only the last point of A to set the axis. O_M is independent of it."""
    vertices = read_rows(
        folder / "published_1005_5284_fig14_vertices.csv",
        types=dict(u=int, beta=float, published=float, dy=float),
    )
    write_rows(
        folder / "1005_5284_fig14_directions.csv",
        list(mott_directions(vertices, directions)),
        lineterminator="\n",
    )
    methods = ("stationary", "1", "100", "200", "200 then 1")
    limits = []
    rows = []
    for u in (25, 50, 75, 100):
        z, _ = directions[u]
        beta, bc, steps, m, err = jax.tree.map(np.asarray, mott_curves(eps, float(u)))
        limits.extend(count_limits(vertices, u, z, bc, steps, m, err))
        for v in (r for r in vertices if r["u"] == u):
            j = round(v["beta"] * 1000) - 1
            if abs(v["beta"] - beta[j]) > 1e-14:
                raise ValueError(f"Unknown inverse temperature at u={u}.")
            magnetic = v["quantity"] == "A"
            expected = (
                (1 + z * m[:, j]) ** 2 / 4 if magnetic else (1 - m[:, j] ** 2) / 2
            )
            for i, method in enumerate(methods):
                diff = expected[i] - v["published"]
                rows.append(
                    dict(
                        u=u,
                        quantity=v["quantity"],
                        beta=v["beta"],
                        beta_c=bc,
                        method=method,
                        steps=steps[i, j],
                        gap_residual=err[i, j],
                        magnetization=m[i, j],
                        projection=z if magnetic else "",
                        calibration=magnetic and j == beta.size - 1,
                        calculated=expected[i],
                        published=v["published"],
                        dy=v["dy"],
                        delta=diff,
                        overlap=abs(diff) <= v["dy"],
                    )
                )
    if len(rows) != len(methods) * len(vertices):
        raise ValueError("Incomplete coverage of the vertices of Fig. 14.")
    write_rows(folder / "1005_5284_fig14_vertices.csv", rows, lineterminator="\n")
    write_rows(folder / "1005_5284_fig14_limits.csv", limits, lineterminator="\n")


def fig5_vertices(folder, ref, table, directions, ks, beta, curves, errors):
    """Compare path vertices at their mesh points and read slopes from Fig. 5.

    The published slope check uses only PDF coordinates. Every fit uses
    the first nine mesh points strictly above the marked abscissa.
    """
    vertices = read_rows(
        folder / "published_1005_5284_fig5_vertices.csv",
        types=dict(u=int, beta=float, published=float, dy=float),
    )
    comparisons, fits = [], []
    for i, t in enumerate(table):
        u, printed = t["u"], t["gamma_published"]
        (circle,) = [r for r in ref if r["quantity"] == "beta_circle" and r["u"] == u]
        bc = round(circle["x"], 2)
        line = [r for r in vertices if r["u"] == u]
        b, y, dy = np.array([[r[k] for r in line] for k in ("beta", "published", "dy")])
        j = np.searchsorted(np.rint(beta * 100), np.rint(b * 100))
        np.testing.assert_allclose(beta[j], b, rtol=0, atol=1e-14)
        if not np.all(np.diff(b) > 0):
            raise ValueError("Duplicated or unordered temperature.")
        window = (b > bc) & (b <= round(bc + 0.09, 2))
        np.testing.assert_allclose(
            b[window], bc + 0.01 * np.arange(1, 10), rtol=0, atol=1e-14
        )
        x = np.log(1 / bc - 1 / b[window])
        coeff = (x - x.mean()) / np.sum((x - x.mean()) ** 2)
        values, widths = y[window], dy[window]
        if np.any(values <= widths):
            raise ArithmeticError(
                "The slope interval needs strictly positive ordinates."
            )
        centre = coeff @ np.log(values)
        lo = coeff @ np.log(values - np.sign(coeff) * widths)
        hi = coeff @ np.log(values + np.sign(coeff) * widths)
        leverage = np.zeros_like(y)
        leverage[window] = coeff
        w, dw = directions[u]
        for k, p, res in zip(ks, curves[i], errors[i], strict=True):
            z = w * p[j]
            gamma = coeff @ np.log(z[window])
            for n, reading in enumerate(line):
                comparisons.append(
                    dict(
                        **reading,
                        steps=k,
                        slope_coefficient=leverage[n],
                        weight=w,
                        weight_error=dw,
                        predicted=z[n],
                        difference=z[n] - y[n],
                        gap_residual=res[j[n]],
                        centre_overlap=abs(z[n] - y[n]) <= dy[n],
                        overlap=abs(z[n] - y[n]) <= dy[n] + dw * p[j[n]],
                    )
                )
            fits.append(
                dict(
                    u=u,
                    steps=k,
                    marked_beta=bc,
                    window=len(x),
                    vertices=len(line),
                    within_centre=np.count_nonzero(abs(z - y) <= dy),
                    within_reading=np.count_nonzero(abs(z - y) <= dy + dw * p[j]),
                    max_difference=max(abs(z - y)),
                    excess_above=max((w - dw) * p[j] - y - dy),
                    excess_below=max(y - dy - (w + dw) * p[j]),
                    max_gap_residual=max(res[j]),
                    printed=printed,
                    from_drawing=centre,
                    lower=lo,
                    upper=hi,
                    drawing_contains_printed=lo <= printed <= hi,
                    prediction=gamma,
                    rounds_to_table=abs(gamma - printed) < 0.005,
                )
            )
    write_rows(folder / "1005_5284_fig5_vertices.csv", comparisons, lineterminator="\n")
    write_rows(folder / "1005_5284_fig5_slopes.csv", fits, lineterminator="\n")


def critical_fits(folder, ref, directions):
    """Use one common fit prescription per column of Table I.

    A constant rotation of the order parameter multiplies P by a constant.
    It cancels out of the slope. Use the same grid indices for the fits
    with exact and rounded transition temperatures, so that their difference
    isolates the uncertainty in the abscissa.
    """
    table = read_rows(
        folder / "1005_5284_table1.csv", types=dict(u=int, gamma_published=float)
    )
    grid_data = {}
    rows = []
    for L in (8, 10, 12):
        with jax.enable_x64():
            eps = dispersion_cubic((L, L), double_bonds=False).reshape(-1)
            # The two extra endpoints exclude all more extreme constant
            # counts by monotonicity of the warming schedule.
            counts = [10, 50, *range(94, 112), 200] if L == 10 else [10, 50, 100, 200]
            ks, beta, (bc, curves, errors) = jax.tree.map(
                np.asarray, warm_curves(eps, jnp.asarray(counts))
            )
        if L == 10:
            fig5_vertices(folder, ref, table, directions, ks, beta, curves, errors)
            keep = np.isin(ks, [0, 10, 50, 100, 200])
            ks, curves, errors = ks[keep], curves[:, keep], errors[:, keep]
            with jax.enable_x64():
                fig14_vertices(folder, eps, directions)
        for i, t in enumerate(table):
            u, gamma = t["u"], t["gamma_published"]
            if u != -5 - i:
                raise ValueError("Unexpected order of the Table I rows.")
            br = round(bc[i], 2)
            v = sorted(
                (r["x"], r["published"])
                for r in ref
                if r["figure"] == 5 and r["u"] == u and r["quantity"] == "P"
            )
            if not np.allclose(np.array(v)[:, 0], beta, atol=1e-4):
                raise ValueError("Fig. 5 and the assumed beta mesh differ.")
            for k, p, res in zip(ks, curves[i], errors[i], strict=True):
                if L == 10 and k == 100:
                    grid_data[u] = (beta, p)
                rms = np.sqrt(np.mean((directions[u][0] * p - np.array(v)[:, 1]) ** 2))
                for size in (5, 8, 9, 10, 15):
                    start = int(round(100 * br)) - 20
                    keep = slice(start, start + size)
                    for approx in (False, True):
                        b0 = br if approx else bc[i]
                        x = np.log(1 / b0 - 1 / beta[keep])
                        slope, intercept = np.polyfit(x, np.log(p[keep]), 1)
                        rows.append(
                            dict(
                                L=L,
                                u=u,
                                steps=k,
                                beta_c=b0,
                                rounded=approx,
                                count=size,
                                beta_min=beta[start],
                                beta_max=beta[start + size - 1],
                                gamma=slope,
                                amplitude=np.exp(intercept),
                                published=gamma,
                                difference=slope - gamma,
                                rounds_to_table=abs(slope - gamma) < 0.005,
                                max_gap_residual=np.max(res[keep]),
                                max_grid_residual=np.max(res),
                                rms_fig5=rms if L == 10 else "",
                            )
                        )
    write_rows(folder / "1005_5284_critical_fits.csv", rows, lineterminator="\n")
    return grid_data


def fig18_comparison(folder, ref):
    """Use all three flow starts at fixed potential and both normalizations.

    The repulsive rows are the matching subset of the Fig. 15 calculation.
    Energies include the chemical potential and are in units of t.
    """
    targets = {
        (r["u"], r["V_t"]): r
        for r in ref
        if r["figure"] == 18 and r["V_t"] and r["u"] != 0
    }
    fixed = {
        (float(r["u"]), float(r["V_trap"])): r
        for r in read_rows(folder / "1005_5284_trap_pairing.csv")
        if r["condition"] == "fixed_mu"
    }
    rows = []
    used = set()
    for part in ("pairing_flow", "trap_flow"):
        for r in read_rows(folder / f"1005_5284_{part}.csv"):
            u, v, mu = (float(r[k]) for k in ("u", "V_t", "mu"))
            if (u, v) not in targets or mu != -u / 2:
                continue
            key = (u, v, int(r["seed"]))
            if key in used:
                raise ValueError(f"Duplicate Fig. 18 trajectory {key}")
            used.add(key)
            target = targets[u, v]
            p = float(r["P_pp"])
            n = float(r["N_tot"])
            theory = dict(
                per_site=p * n / 100,
                per_particle=p,
                twice_per_particle=2 * p,
            )
            y, dy = target["published"], target["dy"]
            row = dict(
                run=r["run"],
                u=u,
                V_t=v,
                mu=mu,
                seed=key[2],
                energy=r["energy"],
                N_tot=n,
                center_mean=r["center_mean"],
                residual=r["residual"],
                converged=r["converged"],
                published=y,
                reading=dy,
            )
            for name, value in theory.items():
                row[name] = value
                row[name + "_delta"] = value - y
                row[name + "_overlap"] = abs(value - y) <= dy
            if u < 0:
                other = fixed[u, v]
                row.update(
                    self_consistent=other["run"],
                    energy_change=float(r["energy"]) - float(other["energy"]),
                    pairing_change=p - float(other["P_per_particle"]),
                )
            rows.append(row)
    if used != {(u, v, s) for u, v in targets for s in range(3)}:
        raise ValueError("Incomplete coverage of the trapped points of Fig. 18")
    write_rows(folder / "1005_5284_fig18_comparison.csv", rows, lineterminator="\n")


def fig7_ratios(folder, ref, arrays):
    """Test a shared comparison energy without estimating that energy.

    For a common nonzero denominator q, cancellation gives
    g_i/g_j = (1 + sign_i*r_i)/(1 + sign_j*r_j), with g the calculated
    energy per site and r the absolute relative error. Keep all signs.
    """
    sizes = tuple(int(v) for v in arrays["Ls_fig7"])
    if sizes != (8, 10, 12):
        raise ValueError("Check the size order for Fig. 7.")
    inputs = {
        (int(r["L"]), r["u"]): (r["published"], r["dy"])
        for r in ref
        if r["figure"] == 7
    }
    rows = []
    for k, u in enumerate(arrays["us_fig7"]):
        energy = arrays["E_ghft_fig7"][:, k]
        values, errors = np.asarray([inputs[L, u] for L in sizes]).T
        if not (values + errors < 1.0).all():
            raise ValueError("A sign test would cross zero.")
        for signs in product((-1, 1), repeat=3):
            relative = 1 + np.asarray(signs) * values
            branch = "".join("-" if x == -1 else "+" for x in signs)
            for i, j in combinations(range(3), 2):
                predicted = energy[i] / energy[j]
                centre = relative[i] / relative[j]
                lower = (relative[i] - errors[i]) / (relative[j] + errors[j])
                upper = (relative[i] + errors[i]) / (relative[j] - errors[j])
                rows.append(
                    dict(
                        u=u,
                        branch=branch,
                        L_i=sizes[i],
                        L_j=sizes[j],
                        reported_i=values[i],
                        reported_j=values[j],
                        reading_i=errors[i],
                        reading_j=errors[j],
                        ghft_i=energy[i],
                        ghft_j=energy[j],
                        calculated=predicted,
                        from_errors=centre,
                        lower=lower,
                        upper=upper,
                        delta=predicted - centre,
                        overlap=lower <= predicted <= upper,
                    )
                )
    write_rows(folder / "1005_5284_fig7_ratios.csv", rows)
    return rows


def compare(folder=OUT):
    ref = read_rows(
        folder / "published_1005_5284_equilibrium.csv",
        types=dict(
            figure=int,
            u=int,
            x=float,
            dx=float,
            dy=float,
            published=float,
            V_t=lambda s: float(s) if s else None,
        ),
    )
    a = {}
    for name in ("stage1_homogeneous", "stage2_trap_maps", "stage3_trapped"):
        a.update(kd.load(folder / f"data_1005/{name}.nc"))
    fig7_ratios(folder, ref, a)
    # At exactly the same numerical abscissa m, the two readings of
    # Eq. (27) differ by u/2 in the one-particle potential. Re-solve
    # the number and gap equations even beyond the displayed range.
    with jax.enable_x64():
        eps = dispersion_cubic((10, 10), double_bonds=False).reshape(-1)

        def literal(u):
            return (
                jax.vmap(lambda m: uniform_bcs(eps, u, m - u / 2).energy)(
                    jnp.asarray(a["mus_fig3_num"])
                )
                + 25 * u
            )

        direct = np.asarray(jax.vmap(literal)(jnp.asarray(a["us_fig3"])))
    fig18_comparison(folder, ref)
    weights = fit_weights(ref, a)
    write_rows(folder / "1005_5284_directions.csv", weights, lineterminator="\n")
    directions = {row["u"]: (row["weight"], row["reading"]) for row in weights}
    warm = critical_fits(folder, ref, directions)
    rows = []
    for r in ref:
        fig, name, x, dx, u, vt, refval, dy = (
            r[key]
            for key in ("figure", "quantity", "x", "dx", "u", "V_t", "published", "dy")
        )

        def add(model, y, grid=None, *, factor=1.0, df=0.0, calibration=False):
            if grid is None:
                value = lo = hi = y
            else:
                value, lo, hi = interval(x, dx, grid, y)
            lo, hi = lo * (factor - df), hi * (factor + df)
            rows.append(
                dict(
                    **r,
                    model=model,
                    calibration=calibration,
                    calculated=value * factor,
                    delta=value * factor - refval,
                    lower=lo,
                    upper=hi,
                    overlap=(lo <= refval + dy and hi >= refval - dy),
                )
            )

        if fig == 2:
            add("imaginary time", a["E_num_gs"][u + 10])
        elif fig == 3:
            j = (-2, -6, -10).index(u)
            add("shifted potential", a["E_fig3_num"][j], a["mus_fig3_num"])
            add("Eq. (27)", direct[j], a["mus_fig3_num"])
        elif fig == 4:
            f = a["F_fig4_num"][-u - 1]
            add("Eq. (27)", f, a["betas_fig4_num"])
            add("constant omitted", f - 25 * u, a["betas_fig4_num"])
        elif fig == 5:
            i = -u - 5
            if name == "beta_circle":
                # Only the abscissa of a circle denotes the transition.
                r = dict(r, x=0.0, dx=0.0, published=x, dy=dx)
                refval, dy = x, dx
                bc = a["beta_c_fig5"][i]
                add("critical beta", bc)
                add("critical beta on the 0.01 grid", np.round(bc, 2))
            else:
                grid = a["betas_fig5_num"]
                y = a["P_fig5_num"][i]
                add("uniform BCS", y, grid)
                w, dw = directions[u]
                add("direction from Fig. 18", y, grid, factor=w, df=dw)
                b, p = warm[u]
                add("100 steps and direction from Fig. 18", p, b, factor=w, df=dw)
        elif fig == 8:
            add("momentum distribution", a["nk31_rep"][u - 1, int(x)])
        elif fig == 9 and name == "C0":
            add("local moment", a["C0_gs"][u + 10])
        elif fig == 12:
            for sign in (-1, 1):
                k = 0, int(2 * (sign * x - 3) + 10), 16
                for field, label in (
                    ("N_tot", "equal populations"),
                    ("mean_N_tot", "equal means"),
                ):
                    add(f"{label}, {sign:+d} mu N", a[field][k] / 100)
        elif fig == 14:
            j = u // 25 - 1
            grid = a["betas_fig14"]
            if name == "O_M":
                add("number variance", a["OM_fig14"][j], grid)
            else:
                avg = a["A12_fig14"][j]
                add("origin average", avg, grid)
                add("majority origin", a["A_majority_fig14"][j], grid)
                w, dw = directions[u]
                m = np.sqrt(4 * avg - 1)

                # n_up(A) = n_down(B) = (1 + m cos(theta))/2.
                # No exchange term for opposite spins at odd separation.
                def A(z):
                    return (1 + m * z) ** 2 / 4

                add("direction from beta=0.4", A(w), grid, calibration=x == 0.4)
                row = rows[-1]
                row["lower"] = interval(x, dx, grid, A(w - dw))[1]
                row["upper"] = interval(x, dx, grid, A(w + dw))[2]
                row["overlap"] = (
                    row["lower"] <= refval + dy and row["upper"] >= refval - dy
                )
        elif fig == 18:
            iv = VT.index(vt)
            if vt == 0.0:
                add("uniform BCS" if u < 0 else "normal", a["P_fig18"][0, 10 + u])
            elif u < 0:
                add("fixed potential", a["P_fig18_nominal"][iv, 10 + u])
                add("unit central density", a["P_fig18"][iv, 10 + u])
            else:
                add("normal", 0.0)
        elif fig == 19:
            j = (-10, -5).index(u)
            iv = VT.index(vt)
            grid = a["betas_fig19"]
            if vt == 0.0:
                y = a["P_fig19"][j, iv]
                add("uniform BCS", y, grid)
                w, dw = directions[u]
                add("direction from Fig. 18", y, grid, factor=w, df=dw)
            else:
                add("fixed potential", a["P_fig19_nominal"][j, iv], grid)
                add("unit central density", a["P_fig19"][j, iv], grid)
                add("half curvature", a["P_fig19_half_curvature"][j, iv], grid)
                k = iv - 1
                add(
                    "trap list of Fig. 16",
                    a["P_fig19_nominal"][j, k] if k else a["P_fig19_weak"][j],
                    grid,
                )
        # Compare the QMC references of Figs. 7 and 9 in the projector table.
    write_rows(
        folder / "1005_5284_equilibrium_comparison.csv", rows, lineterminator="\n"
    )
    return rows


if __name__ == "__main__":
    compare()
