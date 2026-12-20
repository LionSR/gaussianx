r"""Compare the maps and surfaces of arXiv:1005.5284v2.

Use the stated axes and converged solutions first. Inferred settings are
evaluated separately. The direction of the Néel vector comes from Fig. 10
and the direction of the charge order at half filling from Fig. 18.
Neither is estimated from a surface.
"""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.ndimage import map_coordinates

from gaussianx.experiment import read_rows, write_rows
from gaussianx.lattice import PeriodicLattice, dispersion_cubic
from gaussianx.models import hubbard_equilibrium as eq
from gaussianx.vqs import HFBKet

if __package__:
    from . import kraus_data as kd
else:
    import kraus_data as kd


OUT = Path(__file__).parent
VT = (0.0, 0.05, 0.1, 0.25)
WAVE_CONDITIONS = (
    ("fixed_mu", "_nominal"),
    ("centre", ""),
    ("half_curvature", "_half_curvature"),
)


def published(folder, fig):
    return read_rows(folder / f"published_1005_5284_fig{fig}.csv", default=float)


def write(folder, fig, rows):
    write_rows(folder / f"1005_5284_fig{fig}_comparison.csv", rows, lineterminator="\n")


def check(row, name, value, width=0.0):
    if "published" in row:
        lo, hi = row["published"] - row["dy"], row["published"] + row["dy"]
    else:
        lo, hi = row["lower"], row["upper"]
    row[name] = value
    # A saturated site can give e.g. 2 + 4e-16. Keep that value and
    # compare the closed intervals to floating-point accuracy.
    rounding = 32 * np.finfo(float).eps * max(1.0, abs(lo), abs(hi))
    row[name + "_overlap"] = (value + width >= lo - rounding) and (
        value - width <= hi + rounding
    )


def antiferro(a, folder):
    """Compare the literal distance and a one-based site index on the line."""
    axis = read_rows(
        folder / "1005_5284_fig10_spin_axis.csv", types={"u": int, "cos2": float}
    )
    z = np.sqrt(next(r["cos2"] for r in axis if r["u"] == 10))
    peaks = read_rows(folder / "1005_5284_spin_intervals.csv", default=float)
    peak = np.sqrt(next(r["cos2_from_peak"] for r in peaks if r["u"] == 10))
    with jax.enable_x64():
        eps = dispersion_cubic((10, 10), double_bonds=False).reshape(10, 10)
        beta = jnp.arange(1.0, 101.0) / 100
        delta = jnp.asarray(a["thermal_gap"][-1, :100])
        start = eq.half_filled_bcs(eps, 10.0).gap

        def update(gap, b):
            g, f = eq.half_filled_update(eps, 10.0, b, gap)
            return g, (g, f)

        _, (g1, f1) = jax.lax.scan(update, start, beta, reverse=True)
        _, (_, f) = jax.vmap(update)(delta, beta)
        repeat = jax.vmap(lambda b, g: eq.half_filled_update(eps, 10.0, b, g)[0])(
            beta, g1
        )

        def at_sites(f, direction):
            return np.asarray(jax.vmap(lambda x: eq.neel_opposite_spin(x, direction)[0])(f))

        converged = at_sites(f, z)
        once = at_sites(f1, z)
        from_peak = at_sites(f1, peak)
        gap_error = np.asarray(abs(g1 - repeat))
    rows = published(folder, 13)
    for r in rows:
        k, d = round(100 * r["beta"]) - 1, int(r["d"])
        for name, val in (
            ("printed_distance", converged[k, d % 10]),
            ("site_index", converged[k, d - 1]),
            ("one_update_distance", once[k, d % 10]),
            ("one_update_index", once[k, d - 1]),
            ("one_update_peak", from_peak[k, d - 1]),
        ):
            check(r, name, val)
        r.update(
            gap=delta[k].item(),
            gap_one_update=g1[k].item(),
            residual_one_update=gap_error[k],
        )
    write(folder, 13, rows)
    return dict(converged=converged, one_update=once, gap_error=gap_error)


def pair_symmetry(a, folder):
    r"""Check the signed pair amplitudes behind Fig. 20.

    Exchange acts on the two spatial indices of a singlet block. An
    operation on the square acts on both indices about the trap centre.
    The two control states have square-symmetric intensities despite
    having no component in the trivial representation.
    """
    lattice = np.arange(100).reshape(10, 10)
    group = [np.rot90(b, k).ravel() for b in (lattice, lattice.T) for k in range(4)]

    def defects(z):
        scale = np.linalg.norm(z)
        images = np.stack([z[np.ix_(p, p)] for p in group])
        return dict(
            norm=scale,
            odd_fraction=np.linalg.norm(z - z.T) / (2 * scale),
            outside_A1=np.linalg.norm(z - images.mean(axis=0)) / scale,
            max_operation=np.linalg.norm(images - z, axis=(1, 2)).max() / scale,
        )

    # Signed nearest-neighbour amplitudes on the periodic 10 by 10 lattice.
    # A quarter turn negates the first and changes the phase of the second.
    x, y = (np.eye(100)[np.roll(lattice, -1, axis=j).ravel()] for j in (0, 1))
    controls = []
    for label, z, odd in [
        ("d_x2-y2", x + x.T - y - y.T, 0),
        ("p_x+i_p_y", (x - x.T) + 1j * (y - y.T), 1),
    ]:
        result = defects(z)
        weight = np.abs(np.fft.fft2(z[0].reshape(10, 10))) ** 2
        k = np.arange(10)
        error = np.max(np.abs(weight - weight[np.ix_(-k, k)].T)) / np.max(weight)
        np.testing.assert_allclose(
            [result["outside_A1"], result["odd_fraction"], error],
            [1, odd, 0],
            atol=1.0e-14,
            rtol=0.0,
        )
        controls.append(dict(channel=label, **result, intensity_rotation_error=error))
    write_rows(folder / "1005_5284_fig20_controls.csv", controls)

    rows = []
    for condition, suffix in (("fixed_mu", "_nominal"), ("centre", "")):
        for i, vt in enumerate(VT):
            if vt == 0 and not suffix:
                continue
            z = a["Z_du_fig20" + suffix][i]
            result = defects(z)
            # Parseval in both arguments with the unitary Fourier transform.
            intensity = a["phi2_fig20" + suffix][i]
            opposite = a["phi2_opposite_fig20" + suffix][i]
            np.testing.assert_allclose(
                intensity.sum(), result["norm"] ** 2, atol=1.0e-11, rtol=0.0
            )
            rows.append(
                dict(
                    V_t=vt,
                    condition=condition,
                    **result,
                    opposite_weight=opposite.sum() / intensity.sum(),
                )
            )
    write_rows(folder / "1005_5284_fig20_symmetry.csv", rows, lineterminator="\n")


def weighted_projection(a, folder):
    r"""Project Z onto opposite momenta in the norm from the hole density H.

    With F = -H Z, minimization of Tr[(Z-D)^* H (Z-D)] gives
    D(k,-k) = -F(k,-k)/H(k,k). For a trapped system this does not
    recover the original Thouless amplitude at opposite momenta.
    """

    def projection(du):
        null = jnp.zeros_like(du)
        z = jnp.block([[null, du], [-du.T, null]])
        gamma = HFBKet.from_thouless(z).Gamma_f
        h, f = gamma[:100, :100], gamma[:100, 300:]
        # For opposite momenta the right Fourier factor is the adjoint.
        hole = jnp.diag(transform @ h @ transform.conj().T).real
        pair = jnp.diag(transform @ f @ transform.conj().T)
        ratio = -pair / hole
        residual = jnp.max(abs(h @ du + f))
        projected = (transform.conj().T * ratio) @ transform
        normal = jnp.diag(transform @ h @ (du - projected) @ transform.conj().T)
        return hole, abs(pair) ** 2, abs(ratio) ** 2, residual, jnp.max(abs(normal))

    fields = np.concatenate([a["Z_du_fig20" + s] for _, s in WAVE_CONDITIONS])
    with jax.enable_x64():
        transform = PeriodicLattice.square(10, 10).F_qr
        h, f2, d2, defect, err = jax.tree.map(
            np.asarray, jax.lax.map(projection, fields)
        )
    np.testing.assert_allclose(defect, 0, atol=1.0e-12)
    np.testing.assert_allclose(err, 0, atol=1.0e-12)
    mixed = h * (1 - h) - f2
    if not np.all(h > 0) or not np.all(mixed >= -1.0e-12):
        raise ValueError("Invalid pair or hole density in Fig. 20.")

    def panels(arr):
        return np.fft.fftshift(arr.reshape(-1, 4, 10, 10), axes=(-2, -1))

    details = []
    occupations = panels(h)
    anomalous = panels(f2)
    resolved = []
    for j, (condition, suffix) in enumerate(WAVE_CONDITIONS):
        field = panels(d2)[j]
        same = panels(mixed)[j]
        a["weighted_fig20" + suffix] = field
        np.testing.assert_allclose(
            field[0], a["phi2_fig20" + suffix][0], rtol=0, atol=1e-12
        )
        np.testing.assert_allclose(same[0], 0, atol=1e-12)
        for i, vt in enumerate(VT):
            resolved.extend(
                dict(
                    V_t=vt,
                    curvature=vt / 2 if condition == "half_curvature" else vt,
                    condition=condition,
                    kx=x + 1,
                    ky=y + 1,
                    hole=occupations[j, i, x, y],
                    pair_squared=anomalous[j, i, x, y],
                    projected=field[i, x, y],
                    mixing=same[i, x, y],
                )
                for x, y in np.ndindex(10, 10)
            )
            details.append(
                dict(
                    V_t=vt,
                    condition=condition,
                    smallest_hole=h[4 * j + i].min(),
                    matrix_defect=defect[4 * j + i],
                    projection_defect=err[4 * j + i],
                    min_mixing=same[i].min(),
                    max_mixing=same[i].max(),
                    max_change=np.max(
                        abs(field[i] - a["phi2_opposite_fig20" + suffix][i])
                    ),
                )
            )
    write_rows(folder / "1005_5284_fig20_projection.csv", details, lineterminator="\n")
    write_rows(folder / "1005_5284_fig20_momenta.csv", resolved, lineterminator="\n")


def contour_scale(rows):
    """Eliminate the common offset of a family of height intervals.

    For colour index c assume a + c*d <= height <= a + (c+1)*d,
    with d>0 and no upper cutoff in the saturated band c=63.
    Equal contour spacing instead imposes height = a + level*d.
    """
    base = rows[0]
    lo, hi, c, k = np.array(
        [[r[key] for r in rows] for key in ("lower", "upper", "colour", "level")]
    )
    result = {key: base[key] for key in ("V_t", "quantity", "condition")}
    result["common"] = int(np.sum(lo <= hi))
    result["on_grid"] = sum(int(r["grid_common"]) for r in rows)
    result["contours"] = len(lo)
    for key, start, end in (("equal", k, k), ("colour", c, c + 1)):
        # A lower bound on a from contour i must be at most every
        # upper bound on a, including that of contour i itself.
        gap = lo[:, None] - hi[None, :]
        scale = end[:, None] - start[None, :]
        keep = (
            np.ones_like(gap, dtype=bool)
            if key == "equal"
            else np.broadcast_to(c[:, None] < 63, gap.shape)
        )
        up = keep & (scale < 0)
        down = keep & (scale > 0)
        low = max(0.0, np.max(gap[down] / scale[down]))
        high = np.min(gap[up] / scale[up])
        result[key + "_min"] = low
        result[key + "_max"] = high
        result[key + "_possible"] = bool(
            np.all(lo <= hi)
            and np.all(gap[keep & (scale == 0)] <= 0)
            and high > 0
            and low <= high
        )
    return result


def contour_ranges(data, xy, dr):
    """Extrema on each reading box and on the mesh lines inside it.

    Coordinates follow the array axes. A box is narrower than one cell
    in each direction. Split at every enclosed mesh line and check the
    corners of each bilinear piece. If both lines intersect the box, their
    ranges meet at the common grid point.
    """
    if np.max(dr) >= 0.5:
        raise ValueError("A reading box spans more than one cell.")
    options = np.stack((xy - dr, np.clip(np.rint(xy), xy - dr, xy + dr), xy + dr))
    locations = np.array([(x, y) for x in options[:, 0] for y in options[:, 1]])
    samples = np.array(
        [map_coordinates(data, q, order=1, mode="nearest") for q in locations]
    )
    on_line = np.any(locations == np.rint(locations), axis=1)
    if not np.all(np.any(on_line, axis=0)):
        raise ValueError("A contour vertex misses both mesh lines.")
    edge = np.where(on_line, samples, np.nan)
    return (samples.min(0), samples.max(0)), (np.nanmin(edge, 0), np.nanmax(edge, 0))


def symmetry(a, folder):
    """Compare shape only. The paper does not give a scale for the contours.

    A test independent of the contour level is whether one and the same
    height could pass through all the indicated reading boxes. Interpolate
    the calculated intensity bilinearly and include grid lines in each box.
    Also report the range on each contour in units of the panel maximum.
    """
    pts = published(folder, 20)
    weighted_projection(a, folder)
    rows, scales = [], []
    for i, vt in enumerate(VT):
        panel = [r for r in pts if r["V_t"] == vt]
        for field in ("phi2", "phi2_opposite", "anomalous2", "weighted"):
            for condition, suffix in WAVE_CONDITIONS:
                first = len(rows)
                data = a[field + "_fig20" + suffix][i]
                peak = np.max(data)
                grid = np.arange(10)
                rotated = data[np.ix_(-grid, grid)].T
                defect = np.max(abs(data - rotated)) / peak
                last = None
                for level in sorted(set(int(r["level"]) for r in panel)):
                    points = [r for r in panel if r["level"] == level]
                    xy = np.array([[r["kx"] - 1, r["ky"] - 1] for r in points]).T
                    dr = np.array([points[0]["dx"], points[0]["dy"]])[:, None]
                    (lo, hi), (edge_lo, edge_hi) = contour_ranges(data, xy, dr)
                    grid_lower = edge_lo.max()
                    grid_upper = edge_hi.min()
                    height = map_coordinates(data, xy, order=1, mode="nearest")
                    lower = lo.max()
                    upper = hi.min()
                    rows.append(
                        dict(
                            V_t=vt,
                            quantity=field,
                            condition=condition,
                            level=level,
                            colour=int(points[0]["colour"]),
                            points=len(height),
                            peak=peak,
                            rotation_error=defect,
                            mean=height.mean(),
                            relative_range=np.ptp(height) / peak,
                            increasing="" if last is None else height.mean() > last,
                            lower=lower,
                            upper=upper,
                            common_height=lower <= upper,
                            grid_lower=grid_lower,
                            grid_upper=grid_upper,
                            grid_common=grid_lower <= grid_upper,
                        )
                    )
                    last = height.mean()
                scales.append(contour_scale(rows[first:]))
    write(folder, 20, rows)
    write_rows(folder / "1005_5284_fig20_scales.csv", scales, lineterminator="\n")


def densities(a, folder):
    rows = published(folder, 16)
    for r in rows:
        pos = (0.01, 0.05, 0.1, 0.25).index(r["V_t"]), int(r["h"]) - 1, int(r["v"]) - 1
        check(r, "unit_centre", a["profiles_fig16"][pos])
        check(r, "fixed_mu", a["profiles_fig16_nominal"][pos])
    write(folder, 16, rows)
    rows = published(folder, 15)
    trials = {}
    complete = {}
    for t in read_rows(
        folder / "1005_5284_trap_flow.csv",
        types={k: float for k in ("V_t", "u", "mu", "n_center", "energy")},
    ):
        if t["converged"] == "True":
            key = (t["V_t"], t["mu"], t["u"])
            complete.setdefault(key, []).append(t)
            if t["method"] == "imaginary_time":
                trials.setdefault(key, []).append(t)
    for r in rows:
        k = VT.index(r["V_t"])
        i, j = round(2 * r["mu_low"] + 10), int(r["u_left"] + 10)
        # Compare all four possible assignments of a flat cell to a
        # grid value. The lower-left convention is used for the controls.
        for di, dj in np.ndindex(2, 2):
            check(r, f"corner_{di}{dj}", a["n_center"][k, i + di, j + dj])
        for name, key in [
            ("mean", "mean_n_center"),
            ("direct", "direct_n_center"),
            ("four_sites", "center_mean"),
        ]:
            check(r, name, a[key][k, i, j])
        key = (r["V_t"], r["mu_low"], r["u_left"])
        if key in complete:
            assert len(complete[key]) == 3
            best = min(complete[key], key=lambda t: t["energy"])
            check(r, "continued", best["n_center"])
            r["continued_by"] = best["method"]
        else:
            r.update(continued="", continued_overlap="", continued_by="")
        if k == 0:
            check(r, "uniform_average", a["N_tot"][k, i, j] / 100)
        else:
            r.update(uniform_average="", uniform_average_overlap="")
        points = trials.get(key, [])
        if points:
            check(
                r, "imaginary_time", min(points, key=lambda x: x["energy"])["n_center"]
            )
            r["trials"] = len(points)
            r["trials_in_bin"] = sum(
                r["lower"] - 1e-14 <= t["n_center"] <= r["upper"] + 1e-14
                for t in points
            )
        else:
            r.update(
                imaginary_time="", imaginary_time_overlap="", trials=0, trials_in_bin=""
            )
    write(folder, 15, rows)
    cross_check_density(folder, rows)


def cross_check_density(folder, rows):
    r"""Compare two published density plots without using any calculation.

    Let x denote the abscissa in Fig. 12 and m the unshifted coefficient
    of particle number in Eq. (30). For the increasing graph, m=-x-u/2.
    Particle-hole conjugation of both spins sends m to -u-m. On a
    periodic bipartite lattice the two conjugate ground states then have
    densities adding to two, including at a fixed site. A degenerate
    ground space may admit other choices at the two abscissae.
    """
    cells = {(r["u_left"], r["mu_low"]): r for r in rows if r["V_t"] == 0}
    raw = read_rows(
        folder / "published_1005_5284_equilibrium.csv",
        types={k: float for k in ("figure", "x", "published", "dy")},
    )
    line = {r["x"]: r for r in raw if r["figure"] == 12}
    assert len(line) == 9
    stationary_densities(folder, line)
    checks = []
    for x, r in sorted(line.items()):
        z = line[-x]
        row = dict(x=x, published=r["published"], dy=r["dy"])
        for name, mu in (("increasing", -x - 3), ("printed", x - 3)):
            c = cells[6, mu]
            row[name + "_mu"] = mu
            row[name + "_lower"] = c["lower"]
            row[name + "_upper"] = c["upper"]
            row[name + "_overlap"] = (
                c["lower"] <= r["published"] + r["dy"]
                and c["upper"] >= r["published"] - r["dy"]
            )
        defect = r["published"] + z["published"] - 2
        bound = r["dy"] + z["dy"]
        row.update(ph_defect=defect, ph_bound=bound, conjugate=abs(defect) <= bound)
        checks.append(row)
    write_rows(folder / "1005_5284_density_axes.csv", checks, lineterminator="\n")
    pairs = []
    for (u, m), cell in sorted(cells.items()):
        other = -u - m
        if other <= m or (u, other) not in cells:
            continue
        z = cells[u, other]
        low = max(cell["lower"], 2 - z["upper"])
        high = min(cell["upper"], 2 - z["lower"])
        # An integer restriction applies to the spatial average only
        # in a fixed-number state with exactly equal spin populations.
        pairs.append(
            dict(
                u=u,
                mu=m,
                partner=other,
                lower=low,
                upper=high,
                intersect=low <= high,
                even_counts=sum(low <= n / 100 <= high for n in range(0, 201, 2)),
            )
        )
    write_rows(folder / "1005_5284_density_partners.csv", pairs, lineterminator="\n")


def stationary_densities(folder, line):
    """Test local and spatial mean interpretations of each Fig. 12 point.

    The sign follows the increasing curve, so that x = -mu. A matching
    stationary state with positive excess grand potential cannot minimize
    the grand potential if the competing determinant is admissible.
    """
    refs = read_rows(folder / "1005_5284_fig12_sectors.csv", default=float)
    trials = {r["mu"]: r for r in refs if r["coefficient"] == -1}
    flows = read_rows(
        folder / "1005_5284_fig12_flow.csv",
        default=float,
        types=dict(run=str, start=str, converged=str, seed=int),
    )
    profiles = kd.load(folder / "data_1005/doped.nc")
    rows = []
    for r, label, density in zip(
        flows, profiles["trial"], profiles["density"], strict=True
    ):
        if label != r["run"] + "/" + r["start"]:
            raise ValueError(f"Trial labels differ for {label}")
        mean = r["N_tot"] / density.size
        np.testing.assert_allclose(
            [density.mean(), density[4, 4]], [mean, r["n_center"]], rtol=0, atol=1e-12
        )
        x = -r["mu"]
        trial = trials[x]
        if trial["mu_unshifted"] != r["mu_unshifted"]:
            raise ValueError(f"Inconsistent chemical potential at x = {x}")
        target = line[x]["published"]
        err = line[x]["dy"]
        delta = np.abs(density - target)
        i, j = np.unravel_index(delta.argmin(), density.shape)
        fixed = (
            abs(r["number_variance"]) < 1e-8
            and abs(r["spin_variance"]) < 1e-8
            and abs(r["imbalance"]) < 1e-8
        )
        rows.append(
            dict(
                run=r["run"],
                start=r["start"],
                seed=r["seed"],
                x=x,
                converged=r["converged"],
                residual=r["residual"],
                fixed_equal=fixed,
                imbalance=r["imbalance"],
                min_imbalance2=r["min_imbalance2"],
                published=target,
                dy=err,
                mean=mean,
                mean_overlap=abs(mean - target) <= err,
                center=r["n_center"],
                center_overlap=delta[4, 4] <= err,
                matching_sites=int((delta <= err).sum()),
                nearest_i=i,
                nearest_j=j,
                nearest=density[i, j],
                energy=r["E_shifted"],
                trial_energy=trial["E"],
                excess=r["E_shifted"] - trial["E"],
            )
        )
    write_rows(folder / "1005_5284_fig12_stationary.csv", rows, lineterminator="\n")


def _intersects(paths, xy, radius):
    """Does a line segment enter the rectangle around each point?"""
    starts = np.vstack([line[:-1] for line in paths])
    delta = np.vstack([np.diff(line, axis=0) for line in paths])
    relative = xy[:, None, :] - starts
    parallel = delta == 0
    slope = np.where(parallel, 1, delta)
    lo = (relative - radius[:, None, :]) / slope
    hi = (relative + radius[:, None, :]) / slope
    start = np.where(parallel, 0, np.minimum(lo, hi)).max(axis=2)
    end = np.where(parallel, 1, np.maximum(lo, hi)).min(axis=2)
    inside = (~parallel | (abs(relative) <= radius[:, None, :])).all(axis=2)
    return (inside & (np.maximum(start, 0) <= np.minimum(end, 1))).any(axis=1)


def band_edges(band):
    """Midpoints of pairs of adjacent pixels with adjacent palette indices."""
    parts = []
    for a, b, dx, dy in (
        (band[:-1], band[1:], 0, 0.5),
        (band[:, :-1], band[:, 1:], 0.5, 0),
    ):
        i, j = np.nonzero((a >= 0) & (b >= 0) & (abs(a - b) == 1))
        k = np.maximum(a[i, j], b[i, j])
        parts.append(np.column_stack((j + dx, i + dy, k)))
    x, y, k = np.vstack(parts).T
    # Select one scan line nearest to each edge of the 10 by 11 grid.
    mesh = (
        np.where(
            x % 1 == 0,
            abs(x - np.rint(x * 9 / 598) * 598 / 9),
            abs(y - np.rint(y * 10 / 534) * 534 / 10),
        )
        <= 0.5
    )
    return np.column_stack((x, y)), k, mesh


def patch_bands(cs, levels, band):
    """Compare the same readable pixels in 5 by 5 patches inside the frame."""
    from matplotlib.path import Path as Polygon

    ij, patches = [], []
    for j in range(10):
        for i in range(11):
            x = np.clip(round(598 * j / 9), 1, 597)
            y = np.clip(round(534 - 534 * i / 10), 1, 533)
            yy, xx = np.mgrid[
                max(y - 2, 0) : min(y + 3, 535), max(x - 2, 0) : min(x + 3, 599)
            ]
            mask = band[yy, xx] >= 0
            ij.append(np.column_stack([xx[mask], yy[mask]]))
            patches.append((j - 10, i / 2, mask.sum()))
    pos = np.vstack(ij)
    observed = band[pos[:, 1], pos[:, 0]]
    # Test the limit from inside the frame on the outermost rows.
    sample = np.clip(pos, 1e-8, np.array([598, 534]) - 1e-8)
    predicted = np.zeros(len(sample), dtype=int)
    for k, value in enumerate(levels, 1):
        polygons, offsets = cs.filled(value, 1.0)
        for path, ends in zip(polygons, offsets, strict=True):
            inside = Polygon(path[: ends[1]]).contains_points(sample)
            for start, end in zip(ends[1:-1], ends[2:], strict=True):
                inside &= ~Polygon(path[start:end]).contains_points(sample)
            predicted[inside] = k
    start = 0
    for u, mu, count in patches:
        cut = slice(start, start + count)
        diff = abs(predicted[cut] - observed[cut])
        yield dict(
            u=u,
            mu=mu,
            pixels=count,
            matched=(diff == 0).sum(),
            max_band_error=diff.max(),
        )
        start += count


def palette_thresholds(n, strict):
    """First contour above each colour threshold, with the tie rule specified."""
    values = np.arange(1, 64) * n / 64
    return (np.floor(values) + 1 if strict else np.ceil(values)) * 0.43 / n


def pairing_per_site(folder, printed, exchanged):
    """Test P6 = n P17 on the uniform panel using only the drawings.

    Read n from the lower left of the cell in Fig. 15. The last row
    of Fig. 6, at mu = 5, has no corresponding density cell.
    """
    cells = {
        (r["u_left"], r["mu_low"]): r for r in published(folder, 15) if not r["V_t"]
    }
    edges = np.r_[0.0, palette_thresholds(172, True), 0.5]
    checks = []
    for r in published(folder, 6):
        u, mu = r["u"], r["mu"]
        if mu == 5:
            continue
        cell = cells[u, mu]
        low, high = cell["lower"], cell["upper"]
        a, b = r["lower"], r["upper"]
        a1, b1 = edges[int(r["colour_min"])], edges[int(r["colour_max"]) + 1]
        q, p = printed[0, u, mu], exchanged[0, u, mu]
        lower, upper = low * p["lower"], high * p["upper"]
        checks.append(
            dict(
                u=u,
                mu=mu,
                lower_6=a,
                upper_6=b,
                fine_lower_6=a1,
                fine_upper_6=b1,
                density_lower=low,
                density_upper=high,
                printed_lower_17=q["lower"],
                printed_upper_17=q["upper"],
                exchanged_lower_17=p["lower"],
                exchanged_upper_17=p["upper"],
                product_lower=lower,
                product_upper=upper,
                printed_axes_overlap=a <= high * q["upper"] and b >= low * q["lower"],
                equal_normalization_overlap=a <= p["upper"] and b >= p["lower"],
                overlap=a <= upper and b >= lower,
                fine_overlap=a1 <= upper and b1 >= lower,
            )
        )
    if len({(r["u"], r["mu"]) for r in checks}) != 100 or len(checks) != 100:
        raise ValueError("Missing or repeated common readings in Figs. 6, 15 and 17.")
    write_rows(folder / "1005_5284_fig6_17.csv", checks)


def pairing_at_half_filling(folder, mesh):
    """The axis exchange fixes every point on mu = -u/2.

    Compare the readings before testing any choice of potential.
    The two sets of certified minima are available only in the traps.
    """
    refs = read_rows(folder / "published_1005_5284_equilibrium.csv")
    bounds = {}
    for r in read_rows(folder / "1005_5284_trap_bounds.csv"):
        key = float(r["trap"]), float(r["u"])
        if r["certified"] != "True":
            raise ValueError(f"Uncertified Fig. 18 entry at {key}.")
        if r["fixed_density"] == "False" and int(r["tenths"]) == 0:
            bounds["nominal", key] = r
        if r["inferred"] == "True":
            bounds["inferred", key] = r
    checks = []
    for r in refs:
        if r["figure"] != "18" or float(r["u"]) >= 0:
            continue
        v, u = float(r["V_t"]), float(r["u"])
        q = mesh[v, u, -u / 2]
        a, b = q["lower"], q["upper"]
        y, dy = float(r["published"]), float(r["dy"])
        row = dict(
            V_t=v,
            u=u,
            mu=-u / 2,
            lower_17=a,
            upper_17=b,
            published_18=y,
            dy_18=dy,
            difference_lower=a - (y + dy),
            difference_upper=b - (y - dy),
            overlap=a <= y + dy and b >= y - dy,
        )
        for setting in ("nominal", "inferred"):
            values = dict(mu="", lower="", upper="", overlap_17="", overlap_18="")
            if v:
                sol = bounds[setting, (v, u)]
                lo, hi = float(sol["pairing_lower"]), float(sol["pairing_upper"])
                values.update(
                    mu=sol["mu"],
                    lower=lo,
                    upper=hi,
                    overlap_17=lo <= b and hi >= a,
                    overlap_18=lo <= y + dy and hi >= y - dy,
                )
            row.update({f"{setting}_{k}": value for k, value in values.items()})
        checks.append(row)
    if len({(r["V_t"], r["u"]) for r in checks}) != 40 or len(checks) != 40:
        raise ValueError("Missing or repeated attractive points in Fig. 18.")
    write_rows(folder / "1005_5284_fig17_18.csv", checks)


def uniform_bands(folder, rows):
    """Test the contour spacing apart from the direct colour-bar readings.

    The colour scale extends from 0 to approximately 0.43. Test 64 equal
    bands and a set of finer contour grids. When several contours have
    the same colour, only the first crossing of a new colour is visible.
    """
    from contourpy import contour_generator

    raw = kd.load(folder / "published_1005_5284_fig6_palette.nc")
    band = raw["band"]
    xy, k, mesh = band_edges(band)
    cuts, patches = [], []
    for name in ("uniform", "rotated"):
        field = np.full((11, 10), np.nan)
        for row in rows:
            field[round(2 * row["mu"]), 10 + int(row["u"])] = row[name]
        if not np.all(np.isfinite(field)):
            raise ValueError("Missing calculation on the Fig. 6 mesh.")
        cs = contour_generator(
            x=np.linspace(0, 598, 10),
            y=np.linspace(534, 0, 11),
            z=field,
            fill_type="OuterOffset",
        )
        for n in (64, 86, 172, 215, 344, 430):
            for strict in (False, True) if n == 172 else (False,):
                levels = palette_thresholds(n, strict)
                label = dict(model=name, intervals=n, strict=strict)
                for i, level in enumerate(levels, 1):
                    inside = k == i
                    points = xy[inside]
                    edge = mesh[inside]
                    paths = cs.lines(level)
                    hit = (
                        _intersects(paths, points, np.full_like(points, 1.5))
                        if paths
                        else np.zeros(len(points), bool)
                    )
                    cuts.append(
                        dict(
                            **label,
                            band=i,
                            threshold=level,
                            mesh=edge.sum(),
                            mesh_matched=hit[edge].sum(),
                            other=(~edge).sum(),
                            other_matched=hit[~edge].sum(),
                        )
                    )
                if n in (64, 172):
                    patches.extend(
                        dict(**label, **r) for r in patch_bands(cs, levels, band)
                    )
    write(folder, "6_bands", cuts)
    write(folder, "6_patches", patches)


def uniform_contours(a, folder):
    """Compare contours interpolated on the displayed and refined grids."""
    from contourpy import contour_generator

    rows = published(folder, "6_particles")
    # The plotting program joins intersections with cell edges by
    # straight lines. This differs from a bilinear level set inside a cell.
    for stride, label in ((4, "displayed"), (1, "fine")):
        cs = contour_generator(
            x=a["us_fig6"][::stride],
            y=a["mus_fig6"][::stride],
            z=a["N_fig6"][::stride, ::stride],
        )
        for n in (50, 100, 150):
            subset = [r for r in rows if r["N"] == n]
            xy = np.array([(r["u"], r["mu"]) for r in subset])
            radius = np.array([(r["du"], r["dmu"]) for r in subset])
            for r, hit in zip(
                subset, _intersects(cs.lines(n), xy, radius), strict=True
            ):
                r[label + "_segment_overlap"] = hit
    for r in rows:
        u, m = r["u"] + 10, 2 * r["mu"]
        for name, factor in (("displayed", 1), ("fine", 4)):
            grid = a["N_fig6"][::4, ::4] if factor == 1 else a["N_fig6"]

            def span(x, dx, maximum):
                low, high = max(x - dx, 0), min(x + dx, maximum)
                return factor * np.array(
                    [low, x, np.clip(round(factor * x) / factor, low, high), high]
                )

            ij = np.meshgrid(
                span(m, 2 * r["dmu"], 10), span(u, r["du"], 9), indexing="ij"
            )
            values = map_coordinates(grid, np.array(ij), order=1, mode="nearest")
            r[name] = values[1, 1]
            r[name + "_min"] = values.min()
            r[name + "_max"] = values.max()
            r[name + "_overlap"] = values.min() - 1e-6 <= r["N"] <= values.max() + 1e-6
    write(folder, "6_particles", rows)


def particles(a, folder):
    rows = published(folder, "17_particles")
    for r in rows:
        k = VT.index(r["V_t"])
        n = a["N_tot"][k, 10:, :11]
        u, m = r["u"] + 10, 2 * r["mu"]
        # Compare interpolated N to each labelled level using the
        # printed coordinate intervals. Include integer grid crossings.
        x = np.clip([u - r["du"], u, u + r["du"]], 0, 10)
        y = np.clip([m - 2 * r["dmu"], m, m + 2 * r["dmu"]], 0, 10)
        for name, Z in (("printed", n), ("exchanged", n[::-1, ::-1].T)):
            values = map_coordinates(
                Z, np.array(np.meshgrid(y, x, indexing="ij")), order=1
            )
            r[name] = values[1, 1]
            r[name + "_min"] = values.min()
            r[name + "_max"] = values.max()
            r[name + "_overlap"] = values.min() - 1e-6 <= r["N"] <= values.max() + 1e-6
        # A proposed reflection about half filling sends each reading
        # rectangle to a parallelogram. Bound it by an axis-aligned box,
        # including all internal grid lines when interpolating N. The
        # overlap count on this control is therefore an upper bound.
        p = 30 - 2 * u - m
        r["reflected_inside"] = 0 <= p <= 20
        r.update(reflected="", reflected_min="", reflected_max="", reflected_overlap="")
        if r["reflected_inside"]:

            def ticks(lo, hi):
                return np.r_[lo, np.arange(np.ceil(lo), hi), hi]

            xx = ticks(x.min(), x.max())
            yy = ticks(
                max(0, 30 - 2 * x.max() - y.max()), min(20, 30 - 2 * x.min() - y.min())
            )
            field = a["N_tot"][k, :, :11]
            values = map_coordinates(
                field, np.array(np.meshgrid(yy, xx, indexing="ij")), order=1
            )
            r.update(
                reflected=map_coordinates(field, [[p], [u]], order=1)[0],
                reflected_min=values.min(),
                reflected_max=values.max(),
                reflected_overlap=values.min() - 1e-6 <= r["N"] <= values.max() + 1e-6,
            )
    write(folder, "17_particles", rows)


def trap_contours(folder, readings):
    """Check all the interior contour vertices with one height per path."""
    points = published(folder, "17_boundaries")
    fits = []
    for vt in VT:
        rows = [r for r in readings if r["V_t"] == vt]
        group = [r for r in points if r["V_t"] == vt]
        x, y, dx, dy, path = np.array(
            [[r[k] for r in group] for k in ("x", "y", "dx", "dy", "path")]
        )

        bounds = {}
        for name in ("printed", "exchanged", "rotated", "threshold"):
            field = np.full((11, 11), np.nan)
            for r in rows:
                field[round(2 * r["mu"]), 10 + int(r["u"])] = r[name]
            bounds[name], bounds[name + "_grid"] = contour_ranges(
                field, np.array([y, x]), np.array([dy, dx])
            )
        for j in np.unique(path):
            idx = np.flatnonzero(path == j)
            r = group[idx[0]]
            k = r["level"]
            fit = dict(
                V_t=vt,
                path=int(j),
                colour=int(r["colour"]),
                hole=int(r["hole"]),
                choices=int(r["choices"]),
                level=k,
                points=len(idx),
            )
            for label, (lo, hi) in bounds.items():
                fit[label] = np.sum((lo[idx] <= k + 1e-12) & (hi[idx] >= k - 1e-12))
            fits.append(fit)
    write(folder, "17_boundaries", fits)


def trap_mesh(folder, readings, weights):
    """Apply the same four predictions to the contour-derived intervals."""
    at = {(r["V_t"], r["u"], r["mu"]): r for r in readings}
    bounds = {
        (float(r["trap"]), float(r["u"]), float(r["mu"])): r
        for r in read_rows(folder / "1005_5284_map_bounds.csv")
    }
    cells = published(folder, "17_mesh")
    by_point = {}
    for c in cells:
        v, u, mu = c["V_t"], c["u"], c["mu"]
        r = at[v, u, mu]
        for name in ("printed", "exchanged", "rotated", "threshold"):
            width = 0.0
            if name in ("rotated", "threshold") and v == 0 and 2 * mu == -u and u < 0:
                width = weights[u][1] * r["exchanged"]
            check(c, name, r[name], width)
        key = v, r["exchanged_u"], r["exchanged_mu"]
        c.update(
            exchanged_u=key[1],
            exchanged_mu=key[2],
            exchanged_N=r["exchanged_N"],
            certified_min="",
            certified_max="",
            certified_overlap="",
        )
        if key in bounds:
            b = bounds[key]
            if b["certified"] != "True":
                raise ValueError(f"No interval bound at {key}.")
            lo, hi = float(b["pairing_lower"]), float(b["pairing_upper"])
            c.update(
                certified_min=lo,
                certified_max=hi,
                certified_overlap=lo <= c["upper"] and hi >= c["lower"],
            )
        by_point[key] = c
    write(folder, "17_mesh", cells)
    printed = {(c["V_t"], c["u"], c["mu"]): c for c in cells}
    pairing_per_site(folder, printed, by_point)
    pairing_at_half_filling(folder, printed)
    joint = []
    for r in read_rows(folder / "1005_5284_pairing_flow.csv"):
        key = tuple(float(r[k]) for k in ("V_t", "u", "mu"))
        if key not in bounds:
            continue
        b, c = bounds[key], by_point[key]
        lo, hi = float(b["density_lower"]), float(b["density_upper"])
        site = lo <= float(r["n_center"]) <= hi
        mean = lo <= float(r["center_mean"]) <= hi
        pair = c["lower"] <= float(r["P_pp"]) <= c["upper"]
        joint.append(
            dict(
                **{
                    k: r[k]
                    for k in (
                        "run",
                        "u",
                        "V_t",
                        "mu",
                        "seed",
                        "limit",
                        "steps",
                        "residual",
                        "converged",
                        "energy",
                        "N_tot",
                        "P_pp",
                        "n_center",
                        "center_mean",
                    )
                },
                energy_minus_upper=float(r["energy"]) - float(b["energy_upper"]),
                density_lower=lo,
                density_upper=hi,
                pairing_lower=c["lower"],
                pairing_upper=c["upper"],
                site_overlap=site,
                mean_overlap=mean,
                pairing_overlap=pair,
                site_and_pairing=site and pair,
                mean_and_pairing=mean and pair,
            )
        )
    expected = {
        (v, u, mu, j)
        for (v, u, mu), b in bounds.items()
        if b["density_overlap"] == "False"
        for j in range(12)
    }
    actual = {
        (float(r["V_t"]), float(r["u"]), float(r["mu"]), int(r["seed"])) for r in joint
    }
    if expected != actual or len(actual) != len(joint):
        raise ValueError("Missing or repeated starts at the disputed densities.")
    write_rows(folder / "1005_5284_fig17_starts.csv", joint)


def pairing(a, folder):
    directions = read_rows(
        folder / "1005_5284_directions.csv",
        types=dict(u=int, weight=float, reading=float),
    )
    weights = {r["u"]: (r["weight"], r["reading"]) for r in directions if r["u"] < 0}
    rows = published(folder, 6)
    for r in rows:
        u, mu = int(r["u"]), r["mu"]
        val = a["P_fig6"][round(8 * mu), 4 * (10 + u)]
        factor, err = weights[u] if 2 * mu == -u else (1.0, 0.0)
        check(r, "uniform", val)
        check(r, "rotated", factor * val, err * val)
    write(folder, 6, rows)
    uniform_bands(folder, rows)
    rows = published(folder, 17)
    for r in rows:
        u, mu = int(r["u"]), r["mu"]
        k = VT.index(r["V_t"])
        i, j = round(2 * mu), 10 + u
        val = a["P_pp"][k, 10 + i, j]
        alt = a["P_pp"][k, 20 - j, 10 - i]
        n = a["N_tot"][k, 20 - j, 10 - i]
        factor, err = weights[u] if k == 0 and 2 * mu == -u and u < 0 else (1.0, 0.0)
        check(r, "printed", val)
        ir = 30 - 2 * j - i
        r["reflected_inside"] = 0 <= ir <= 20
        if r["reflected_inside"]:
            check(r, "reflected", a["P_pp"][k, ir, j])
        else:
            r.update(reflected="", reflected_overlap="")
        check(r, "exchanged", alt)
        check(r, "rotated", alt * factor, err * alt)
        # Inferred display convention. A nonzero anomalous expectation
        # can occur even for fewer than two particles on average.
        check(r, "threshold", 0.0 if n < 2.0 - 1e-6 else alt * factor, err * alt)
        r.update(exchanged_u=-2 * mu, exchanged_mu=-u / 2, exchanged_N=n)
    write(folder, 17, rows)
    trap_contours(folder, rows)
    trap_mesh(folder, rows, weights)


def compare(folder=OUT):
    a = {}
    for name in ("stage1_homogeneous", "stage2_trap_maps", "stage3_trapped"):
        a.update(kd.load(folder / f"data_1005/{name}.nc"))
    spin = antiferro(a, folder)
    symmetry(a, folder)
    pair_symmetry(a, folder)
    pairing(a, folder)
    particles(a, folder)
    uniform_contours(a, folder)
    densities(a, folder)
    return spin


if __name__ == "__main__":
    compare()
