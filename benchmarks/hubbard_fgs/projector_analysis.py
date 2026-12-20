r"""Independent square-lattice projector comparisons in two Hubbard papers.

All estimates refer to the unshifted Hamiltonian and to energy per site.
An error bar is a standard error over independent chains. Separate columns
test sensitivity to the projector length, the time step and the location
of the measurement window. The standard error does not include those shifts.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from scipy.stats import t as student

from gaussianx.experiment import (
    Config,
    Run,
    read_arrays,
    run_cli,
    write_arrays,
    write_rows,
)

if __package__:
    from . import projector as af
else:
    import projector as af


SHI = Path(__file__).resolve().parent
KRAUS = SHI.parent / "kraus_hubbard"
OBSERVABLES = ("e", "d", "e_inner", "d_inner", "e_edge", "d_edge", "flipped")
# The last two columns give the standard number of discarded and retained sweeps.
SETTINGS = (
    ("rings", 16.0, 0.05, 8, 256, 4096),
    ("pilot", 16.0, 0.05, 4, 256, 1024),
    ("squares", 32.0, 0.05, 6, 512, 2048),
    ("squares", 32.0, 0.025, 8, 512, 2048),
    ("sizes", 32.0, 0.0125, 8, 512, 2048),
    ("sizes", 64.0, 0.025, 6, 512, 2048),
    ("sizes", 64.0, 0.0125, 8, 512, 2048),
    ("limits", 128.0, 0.025, 6, 512, 2048),
    ("tail", 32.0, 0.0125, 4, 512, 2048),
    ("tail", 64.0, 0.025, 4, 512, 2048),
    ("strong", 32.0, 0.025, 8, 2048, 16384),
)


class Options(Config):
    root: Path = Path("runs/hubbard_projector")
    from_runs: bool = False


def plan():
    for name, length, dt, seeds, warmup, samples in SETTINGS:
        yield from af.grid(
            af.Options(
                grid=name,
                offset=8 if name == "strong" else 0,
                length=length,
                dt=dt,
                seeds=seeds,
                warmup=warmup,
                samples=samples,
            )
        )


def _table(path, frame):
    write_rows(
        path,
        frame.astype(object).where(frame.notna(), None).to_dict("records"),
        lineterminator="\n",
    )


def block_files(chains, folder):
    """Combine paths with the same lattice size and number of measurements."""
    for (dim, L, w, n), part in chains.groupby(["dim", "L", "warmup", "samples"]):
        yield (
            folder / "projector_blocks" / f"{dim}d_L{L}_w{w}_n{n}.nc",
            part,
            32 * np.arange(1, (w + n) // 32 + 1),
        )


def chain_parameters(c, run_id):
    return dict(
        run=run_id,
        L=c.shape[0],
        dim=len(c.shape),
        n=c.n,
        U=-c.g,
        length=c.length,
        dt=c.dt,
        seed=c.seed,
        split=c.split,
        stabilize=c.stabilize,
        warmup=c.warmup,
        samples=c.samples,
    )


def check_index(chains, cases):
    """Match every parameter and seed to exactly one path in the declared calculation."""
    expected = pd.DataFrame([chain_parameters(c, Run.of(c).id) for c in cases])
    if expected.run.duplicated().any() or chains.run.duplicated().any():
        raise ValueError("An independent chain was counted twice")
    pd.testing.assert_frame_equal(
        expected.set_index("run").sort_index(),
        chains[expected.columns].set_index("run").sort_index(),
        check_exact=True,
    )
    trace = chains.max_trace_error
    if not np.isfinite(trace).all() or not trace.between(0, 1e-5).all():
        raise ArithmeticError(
            "The archived number residual exceeds the sampling tolerance"
        )


def read_chains(root, cases, folder=SHI):
    bodies, chains = [], []
    for c in cases:
        run = Run.of(c, root=root)
        if not run.metrics:
            raise FileNotFoundError(f"Missing chain {run.id} for {c}")
        data = run.load_arrays()
        blocks = np.stack([data[name] for name in OBSERVABLES], axis=1)
        if blocks.shape != ((c.samples + c.warmup) // 32, len(OBSERVABLES)):
            raise ValueError(f"Wrong number of blocks in {run.id}")
        chains.append(
            chain_parameters(c, run.id)
            | dict(max_trace_error=data["trace_error"].max())
        )
        # The time profiles and the block means use independent reductions
        # of the same observations. Check all three windows before archiving.
        for key in ("e", "d"):
            profile = data[key + "_profile"]
            if profile.shape != (c.slices // af.STRIDE,):
                raise ValueError(f"Wrong number of measurement times in {run.id}")
            bulk, inner = af.windows(len(profile))
            np.testing.assert_allclose(
                [profile[bulk].mean(), profile[inner].mean(), profile[-1]],
                [run.metrics[key + suffix] for suffix in ("", "_inner", "_edge")],
                rtol=1e-12,
                atol=1e-13,
            )
        bodies.append(blocks)
        averages = blocks[c.warmup // 32 :].mean(axis=0)
        np.testing.assert_allclose(
            averages, [run.metrics[k] for k in OBSERVABLES], rtol=1e-12, atol=1e-13
        )
    df = pd.DataFrame(chains)
    if df.run.duplicated().any():
        raise ValueError("An independent chain was counted twice")
    _table(folder / "projector_chains.csv", df)
    for path, part, sweep in block_files(df, folder):
        values = np.stack([bodies[i] for i in part.index])
        ds = xr.Dataset(
            {
                key: (("run", "sweep"), values[:, :, j])
                for j, key in enumerate(OBSERVABLES)
            },
            coords=dict(run=part.run.to_numpy(dtype=str), sweep=sweep),
            attrs=dict(
                description="Balanced attractive Hubbard model. Means over 32 sweeps, including equilibration. Sweep labels give the final sweep in each block. Energies per site exclude the chemical potential. d denotes double occupancy per site.",
                source="Parameters and seeds are listed by run in projector_chains.csv.",
            ),
        )
        for key in ds.variables:
            ds[key].attrs["units"] = "t" if key in ("e", "e_inner", "e_edge") else "1"
        write_arrays(path, ds)
        if path.stat().st_size >= 10_000_000:
            raise ValueError(f"{path} is too large to archive with this grouping")


def split_diagnostic(values):
    """Classical split R-hat on consecutive averages over 32 sweeps."""
    split = values.reshape(2 * len(values), -1)
    within = np.var(split, axis=1, ddof=1).mean()
    between = np.var(split.mean(axis=1), ddof=1)
    if within == 0:
        return 1.0 if between == 0 else np.inf
    return np.sqrt((1 - 1 / split.shape[1]) + between / within)


def mean_se(x):
    means = x.mean(axis=1)
    return means.mean(), means.std(ddof=1) / np.sqrt(len(means))


def summarize(folder=SHI, *, cases=None):
    chains = pd.read_csv(folder / "projector_chains.csv", dtype={"run": str})
    keys = [
        "dim",
        "L",
        "n",
        "U",
        "length",
        "dt",
        "warmup",
        "samples",
        "stabilize",
        "split",
    ]
    rows, checks = [], []
    square = pd.read_csv(folder / "2308_06700_exact_square.csv").set_index(
        ["L", "n", "U"]
    )
    check_index(chains, plan() if cases is None else cases)
    blocks = {}
    for path, part, sweep in block_files(chains, folder):
        data = read_arrays(path)
        np.testing.assert_array_equal(part.run, data["run"].values)
        np.testing.assert_array_equal(sweep, data["sweep"].values)
        values = np.stack([data[key].values for key in OBSERVABLES], axis=2)
        if not np.isfinite(values).all():
            raise ValueError(f"Nonfinite block in {path}")
        blocks.update(zip(part.index, values, strict=True))
    for group, df in chains.groupby(keys):
        if len(df) < 2 or df.seed.duplicated().any():
            raise ValueError("Each estimate needs distinct independent chains")
        row = dict(zip(keys, group, strict=True))
        first = row["warmup"] // 32
        a = np.stack([blocks[i][first:] for i in df.index])
        row.update(
            chains=len(df),
            rho=row["n"] / row["L"] ** row["dim"],
            max_trace_error=df.max_trace_error.max(),
            t975=student.ppf(0.975, len(df) - 1),
        )
        for j, field in enumerate(OBSERVABLES):
            x = a[:, :, j]
            row[field], row[field + "_se"] = mean_se(x)
            if field in ("e", "d"):
                row[field + "_rhat"] = split_diagnostic(x)
                left, right = np.split(x, 2, axis=1)
                row[field + "_drift"], row[field + "_drift_se"] = mean_se(right - left)
                row[field + "_window"], row[field + "_window_se"] = mean_se(
                    a[:, :, j + 2] - x
                )
        rows.append(row)
        checks.extend(small_checks(df, a, row, square))
    _table(folder / "projector_checks.csv", pd.DataFrame(checks))
    samples = pd.DataFrame(rows)
    _table(folder / "projector_estimates.csv", samples)
    return samples


def lattice_table(samples):
    """Report one declared estimate per system together with its controls."""
    rows = []
    for (L, n, u), q in samples[samples.dim == 2].groupby(["L", "n", "U"]):
        estimates = q[q.samples == 2048].set_index(["length", "dt"])
        longer = q[q.samples == 16384]
        key = (64.0, 0.0125) if L <= 10 else (64.0, 0.025)
        main = estimates.loc[key]
        row = dict(
            L=L,
            n=n,
            U=u,
            rho=n / L**2,
            dt=key[1],
            length=key[0],
            chains=int(main.chains),
            t975=main.t975,
        )
        for k in ("e", "d"):
            for tail in (
                "",
                "_se",
                "_rhat",
                "_drift",
                "_drift_se",
                "_window",
                "_window_se",
            ):
                row[k + tail] = main[k + tail]
            if not longer.empty:
                high = longer.iloc[0]
                low = estimates.loc[32.0, 0.025]
                row[k + "_sampling"] = high[k] - low[k]
                row[k + "_sampling_se"] = np.hypot(high[k + "_se"], low[k + "_se"])
                row[k + "_sampling_rhat"] = high[k + "_rhat"]
            for label, a, b in [
                ("time_step", (32.0, 0.0125), (32.0, 0.025)),
                ("time_step64", (64.0, 0.0125), (64.0, 0.025)),
                ("length_fine", (64.0, 0.0125), (32.0, 0.0125)),
                ("length", (64.0, 0.025), (32.0, 0.025)),
                ("long", (128.0, 0.025), (64.0, 0.025)),
            ]:
                if a in estimates.index:
                    high, low = estimates.loc[a], estimates.loc[b]
                    row[k + "_" + label] = high[k] - low[k]
                    row[k + "_" + label + "_se"] = np.hypot(
                        high[k + "_se"], low[k + "_se"]
                    )
        rows.append(row)
    result = pd.DataFrame(rows)
    if len(result) != len(af.systems("squares")):
        raise ValueError("Incomplete production grid")
    return result


def step_checks(samples, exact=None):
    """Cancel the quadratic time-step term at fixed projection length.

    The third length-32 estimate uses twice the coarser step. The two
    extrapolations at length 32 share one sample, so take their difference
    before propagating the sampling variance. All chains for distinct
    choices of step and length use different keys.
    """
    rows = []
    data = samples[(samples.dim == 2) & (samples.L <= 10) & (samples.samples == 2048)]
    for (L, n, u), q in data.groupby(["L", "n", "U"]):
        steps = [(32, 0.05), (32, 0.025), (32, 0.0125), (64, 0.025), (64, 0.0125)]
        part = q.set_index(["length", "dt"]).loc[steps]
        count = part.chains.to_numpy()
        if len(part) != len(steps) or min(count) <= 1:
            raise ValueError(f"Incomplete time-step comparison for {(L, n, u)}")
        for field in ("e", "d"):
            values = part[field].to_numpy()
            errors = part[field + "_se"].to_numpy()
            row = dict(L=L, n=n, rho=n / L**2, U=u, observable=field)
            for name, coeff in [
                ("at32", [0, -1, 4, 0, 0]),
                ("at64", [0, 0, 0, -1, 4]),
                ("step", [1, -5, 4, 0, 0]),
                ("length", [0, 1, -4, -1, 4]),
            ]:
                a = np.asarray(coeff) / 3
                var = (a * errors) ** 2
                df = var.sum() ** 2 / np.sum(var**2 / (count - 1))
                row[name] = a @ values
                row[name + "_se"] = np.sqrt(var.sum())
                row[name + "_df"] = df
                row[name + "_half95"] = student.ppf(0.975, df) * row[name + "_se"]
            if L == 4 and exact is not None:
                target = exact.at[(L, n, u), "ed_energy" if field == "e" else "ed_d"]
                row.update(
                    ed=target,
                    fine=values[-1],
                    fine_half95=part.t975.iloc[-1] * errors[-1],
                    fine_error=values[-1] - target,
                    extrapolated_error=row["at64"] - target,
                )
            rows.append(row)
    return pd.DataFrame(rows)


def ring_projection(group):
    r"""Evaluate the same finite product on the two small rings, without sampling.

    The estimator at a boundary j has numerator
    $\langle v|B^{m-j} O B^j|v\rangle$ and denominator
    $\langle v|B^m|v\rangle$. Divide B by its largest eigenvalue.
    """
    import jax
    from gaussianx import fock
    from gaussianx.lattice import rectangular_hopping
    from gaussianx.operator import Hubbard
    from gaussianx.vqs import SpinSectorSpace, SpinSlater

    c = next(group.itertuples())
    L, n = int(c.L), int(c.n)
    if L not in (2, 4) or n * 2 != L:
        raise ValueError("The direct projection is restricted to the two small rings.")
    steps = round(c.length / c.dt)
    cuts = np.arange(af.STRIDE, steps + 1, af.STRIDE)
    bulk, inner = af.windows(len(cuts))
    with jax.enable_x64():
        h = rectangular_hopping((L,), pbc=True)
        space = SpinSectorSpace.create(L, n, n)
        kinetic = fock.to_dense(Hubbard(h, 0.0), space)
        energy = fock.to_dense(Hubbard(h, float(c.U)), space)
        double = (energy - kinetic) / c.U
        e0, ground = fock.ground_state(energy)
        residual = float(np.linalg.norm(energy @ ground - e0 * ground))
        half = fock.expm_herm(kinetic, -c.dt / 2)
        transfer = half @ fock.expm_herm(double, -c.U * c.dt) @ half
        values, vectors = fock.eigh(transfer)
        residual = max(
            residual, float(np.linalg.norm(transfer @ vectors - vectors * values))
        )
        if not residual < 1e-11:
            raise ArithmeticError("Unresolved ring eigenvectors.")
        ratios = np.asarray(values / values.max())

        def vector(seed, name):
            trial, _ = af.starting_frame(af.path_key(seed, name), h, n, c.split)
            return fock.state_vector(SpinSlater(trial, trial), space)

        trials = np.stack([vector(row.seed, row.run) for row in group.itertuples()])
        vectors = np.asarray(vectors)
        weights = trials @ vectors.conj()

        def powers(j):
            return (
                weights[:, None, :] * ratios[None, None, :] ** j[None, :, None]
            ) @ vectors.T

        bra = powers(steps - cuts).conj()
        ket = powers(cuts)
        denominator = (bra * ket).sum(axis=-1)
        np.testing.assert_allclose(
            denominator / denominator[:, :1], 1, atol=1e-12, rtol=0
        )
        # Holding the right state fixed at the first cut removes time
        # steps from the product. This must change the normalized overlap.
        wrong = (bra * ket[:, :1]).sum(axis=-1)
        if np.max(abs(wrong / denominator - 1)) < 1e-4:
            raise ArithmeticError("The misplaced projection cut was undetected.")
        exact, finite = {}, {}
        for name, op in (("e", energy), ("d", double)):
            exact[name] = float(fock.expect(op, ground).real) / L
            path = (
                (bra * (ket @ np.asarray(op).T)).sum(axis=-1) / denominator
            ).real / L
            finite[name] = path[:, bulk].mean(axis=1)
            finite[name + "_inner"] = path[:, inner].mean(axis=1)
            finite[name + "_edge"] = path[:, -1]
        return exact, finite, residual


def small_checks(df, samples, row, square):
    """Distinguish a finite product identity from a ground-state comparison."""
    if row["dim"] == 1:
        exact, finite, residual = ring_projection(df)
    elif row["L"] == 4 and row["U"] == -4:
        point = square.loc[(row["L"], row["n"], row["U"])]
        exact, finite = {"e": point.ed_energy, "d": point.ed_d}, {}
        residual = point.residual
    else:
        return
    measurements = samples.mean(axis=1)
    for label, reference in (("finite product", finite), ("ground state", exact)):
        for name, value in reference.items():
            measured = measurements[:, OBSERVABLES.index(name)]
            # Subtract the value for each chain's own trial determinant first.
            deviations = measured - value
            delta = deviations.mean()
            se = deviations.std(ddof=1) / np.sqrt(row["chains"])
            yield dict(
                dim=row["dim"],
                L=row["L"],
                n=row["n"],
                U=row["U"],
                length=row["length"],
                dt=row["dt"],
                warmup=row["warmup"],
                samples=row["samples"],
                chains=row["chains"],
                observable=name,
                target=label,
                exact=np.mean(value),
                residual=residual,
                measured=measured.mean(),
                difference=delta,
                se=se,
                half_width95=row["t975"] * se,
                overlap=abs(delta) <= row["t975"] * se,
            )


def free_energy(L, n):
    """Kinetic energy of two independent filled Fermi seas on the square."""
    band = -2 * np.cos(2 * np.pi * np.arange(L) / L)
    levels = (band[:, None] + band).ravel()
    return 2 * np.sort(levels)[:n].sum() / L**2


def relative(energy, projection, se):
    return abs((energy - projection) / projection), abs(energy) * se / projection**2


def compare_shi(production, folder=SHI):
    """Use only the Gaussian energy and independent estimates in the ratio."""
    src = pd.read_csv(folder / "published_2308_06700.csv")
    mask = (src.method == "QMC") | src.panel.isin(("4c", "4d"))
    q = production.set_index(["L", "rho", "U"])
    baseline = pd.read_csv(folder / "2308_06700_fig4_5_2d.csv").set_index(
        ["L", "rho", "U"]
    )
    values = []
    for p in src[mask].itertuples():
        e_gaussian = baseline.at[(p.L, p.rho, p.U), "E_GS_per_site"]
        if p.U == 0:
            e, d = free_energy(p.L, round(p.rho * p.L**2)), p.rho**2
            e_se = d_se = multiplier = 0.0
        else:
            c = q.loc[p.L, p.rho, p.U]
            e, d = c.e, c.d
            e_se, d_se, multiplier = c.e_se, c.d_se, c.t975
        if p.panel in ("4a", "4b"):
            y, se = e, e_se
        elif p.panel in ("4c", "4d"):
            y, se = relative(e_gaussian, e, e_se)
        else:
            y, se = d, d_se
        # Apply the energy interval before taking a ratio. The minimum
        # of |1-E_G/E| can occur at E_G inside this interval.
        a, b = y - multiplier * se, y + multiplier * se
        if p.panel in ("4c", "4d"):
            lo, hi = e - multiplier * e_se, e + multiplier * e_se
            a, b = sorted([relative(e_gaussian, z, 0.0)[0] for z in (lo, hi)])
            if lo <= e_gaussian <= hi:
                a = 0.0
        values.append(
            dict(
                panel=p.panel,
                L=p.L,
                rho=p.rho,
                U=p.U,
                published=p.published,
                reading=p.reading,
                calculated=y,
                se=se,
                lower95=a,
                upper95=b,
                delta=y - p.published,
                reading_only=abs(y - p.published) <= p.reading,
                overlap=(b >= p.published - p.reading and a <= p.published + p.reading),
            )
        )
    result = pd.DataFrame(values)
    assert len(result) == 234
    _table(folder / "2308_06700_projector.csv", result)
    return result


# Hirsch, Phys. Rev. B 31, 4403 (1985), p. 4410, paragraph on Fig. 9.
# The reported uncertainties concern extrapolation to T = 0.
HIRSCH = {2: (-1.17, 0.02), 4: (-0.88, 0.03), 8: (-0.48, 0.05)}


def compare_kraus(production, folder=KRAUS):
    """Under partial particle–hole conjugation e_rep=e_att+U/2, C(0)=2d_att."""
    q = production[production.rho == 0.5].set_index(["L", "U"])
    pub = pd.read_csv(folder / "published_1005_5284_equilibrium.csv")
    f = read_arrays(folder / "data_1005/stage1_homogeneous.nc")
    ghft = {
        (L, u): f["E_ghft_fig7"].values[i, j]
        for i, L in enumerate(f["Ls_fig7"].values)
        for j, u in enumerate(f["us_fig7"].values)
    }
    results = []
    for p in pub[pub.quantity.isin(("relative_error", "C0_QMC"))].itertuples():
        row = dict(figure=p.figure, L=p.L, u=p.u, published=p.published, reading=p.dy)
        c = q.loc[p.L, -p.u]
        if p.figure == 7:
            ref = c.e + 0.5 * p.u
            eg = ghft[p.L, p.u]
            y, se = relative(eg, ref, c.e_se)
            row.update(ghft=eg, repulsive=ref, repulsive_se=c.e_se)
            if p.u in HIRSCH:
                h, bound = HIRSCH[p.u]
                r = relative(eg, h, 0.0)[0]
                ends = sorted(relative(eg, x, 0.0)[0] for x in (h - bound, h + bound))
                row.update(
                    hirsch=h,
                    extrapolation=bound,
                    historical_ratio=r,
                    historical_lower=0.0 if abs(eg - h) <= bound else ends[0],
                    historical_upper=ends[1],
                    historical_delta=r - p.published,
                    historical_reading=abs(r - p.published) <= p.dy,
                )
        else:
            # Varney et al. show several finite temperatures. Only compare
            # with the published markers as a zero-temperature control.
            y, se = 2 * c.d, 2 * c.d_se
        row.update(
            projector=y,
            se=se,
            delta=y - p.published,
            t975=c.t975,
            lower95=y - se * c.t975,
            upper95=y + se * c.t975,
        )
        if p.figure == 7:
            lo, hi = ref - c.t975 * c.e_se, ref + c.t975 * c.e_se
            a, b = sorted(relative(eg, x, 0.0)[0] for x in (lo, hi))
            row.update(lower95=0.0 if lo <= eg <= hi else a, upper95=b)
        row["overlap"] = (
            row["upper95"] >= p.published - p.dy
            and row["lower95"] <= p.published + p.dy
        )
        results.append(row)
    result = pd.DataFrame(results)
    assert len(result) == 20
    _table(folder / "1005_5284_projector.csv", result)
    return result


def main(opts: Options):
    if opts.from_runs:
        read_chains(opts.root, plan())
    estimates = summarize()
    prod = lattice_table(estimates)
    exact = pd.read_csv(SHI / "2308_06700_exact_curve.csv").set_index(["L", "n", "U"])
    steps = step_checks(estimates, exact)
    if len(steps) != 192 or steps.ed.count() != 48:
        raise ValueError("Incomplete time-step or diagonalization table.")
    _table(SHI / "projector_steps.csv", steps)
    _table(SHI / "projector_production.csv", prod)
    print(compare_shi(prod).groupby("panel").overlap.agg(["sum", "size"]))
    print(compare_kraus(prod).groupby("figure").overlap.agg(["sum", "size"]))


if __name__ == "__main__":
    run_cli(Options, main)
