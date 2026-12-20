"""Compare the Hubbard modes in arXiv:1205.5113v1 and its journal revision.

Frequencies are in the units of the preprint's Eq. (2). The plots and
Tables II and IV are compared independently. In particular a descending
assignment of marker indices is a hypothesis, not a renumbering of the
published tables. All signs and reference states are retained.
"""

from pathlib import Path

import jax
import numpy as np
import pandas as pd
import xarray as xr

from gaussianx.models.kraus_dispersion import kraus_osborne_k_block_modes as blocks
from gaussianx.observable.fermion_rpa import solve_hubbard_bcs
from gaussianx.experiment import Config, Run, records, run_cli, sweep, write_arrays, write_rows

if __package__:
    from . import dispersion_data, journal_surfaces
else:
    import dispersion_data
    import journal_surfaces


HERE = Path(__file__).parent
L = 31
# Numbers from Tables I, III. The journal (p. 195126-4) gives 0.45.
PARAMETERS = {
    (-4, 1): (.83, .028),
    (-2, 2): (.24, .045),
    (-4, 3): (.17, .13),
    (4, 0): (.18, 0.),
    (4, -3): (.70, 0.),
    (4, -4): (.81, 0.),
}
# Inferred from the three marker shapes and the flat fourth branch.
RANK = {"circle": 1, "square": 2, "diamond": 4,
        "flat_diamond": 7, "flat_triangle": 7, "surface": 1}
# A common window for adding complete one-spin shells above the bare sea.
# This is a diagnostic of the reference state, not a magnetic field in H.
SHELL = .02


def save(name, table):
    def value(x):
        if pd.isna(x):
            return None
        return format(x, ".10g") if isinstance(x, float) else x

    rows = pd.DataFrame(table).to_dict("records")
    write_rows(HERE / f"{name}.csv", ({k: value(x) for k,x in row.items()} for row in rows), lineterminator="\n")


def spin_sea(eps, u, mu, shell):
    field = eps + mu + u / 2
    return np.stack([field < 0, field < shell])


def spin_controls(eps, u, mu, occ):
    """Enumerate all normal collinear uniform Slater fillings and compare their energies."""
    levels = np.sort(eps.ravel())
    sums = np.r_[0, np.cumsum(levels + mu)]
    size = eps.size
    ns = np.arange(size + 1)
    E = sums[:, None] + sums + u * ns[:, None] * ns / size
    best = np.unravel_index(E.argmin(), E.shape)
    down, up = occ.sum(axis=(1, 2))
    field = levels + mu + u / 2
    return dict(
        N_down=down, N_up=up, n_split=occ.mean(),
        m_z=(up - down) / (2 * size), flat=u * (up - down) / (4 * size),
        last_in=field[up-1], first_out=field[up],
        N_low=min(best), N_high=max(best), e_min=E[best] / size,
        e_balanced=np.min(np.diag(E)) / size, e_split=E[down, up] / size,
        changes_down=np.count_nonzero((eps + mu + u * up / size < 0) != occ[0]),
        changes_up=np.count_nonzero((eps + mu + u * down / size < 0) != occ[1]),
    )


def pairing(s, solution):
    """Check the spin sum by Fourier inversion and by purity."""
    f = solution.gap / (2 * np.asarray(solution.E_k))
    n = s.n_per_spin
    real = np.fft.ifft2(f)
    variance = np.asarray(solution.v_k)**2 * np.asarray(solution.u_k)**2
    full = np.sum(abs(real)**2) / n
    np.testing.assert_allclose([full, variance.mean() / n], s.pairing_full, atol=1e-13, rtol=0)
    r_gap = abs(s.gap - abs(s.u) * f.mean())
    r_n = abs(n - np.mean(np.asarray(solution.v_k)**2))
    if max(r_gap, r_n) > 1e-12:
        raise ArithmeticError("BCS number or gap equation not satisfied")
    return dict(r_gap=r_gap, r_n=r_n, p_full=full, p_full_single=full/2, p_onsite=2*s.pairing_onsite,
                p_onsite_single=s.pairing_onsite,
                parseval=abs(full - s.pairing_full), purity=abs(variance.mean()/n - full))


def frequencies(spectrum, i, j, ranks, *, descending):
    values = spectrum[i, j]
    rank = np.broadcast_to(np.asarray(ranks), len(values))
    valid = np.count_nonzero(values > 1e-9, axis=1)
    idx = valid - rank if descending else rank - 1
    # A missing frequency has no marker at that rank.
    return np.where(rank <= valid, values[np.arange(len(values)), np.clip(idx, 0, values.shape[1]-1)], np.nan)


def compare(raw, minus, plus, normal, bare, split, transposed):
    result = raw.copy()
    i, j = raw.i.to_numpy(), raw.j.to_numpy()
    rank = raw.symbol.map(RANK).to_numpy()
    assert np.isfinite(rank).all()
    result["rank"] = rank
    # An interior 30 x 30 grid in the source surfaces. Flatten its first
    # 31 entries for the upper panels. This also predicts the last point.
    x, y = (i - 1) % (L - 1) + 1, j + (i - 1) // (L - 1)
    result["kx_index"], result["ky_index"] = x, y
    for name, ref, a, b, desc in [
        ("minus", minus, i-1, j-1, False), ("plus", plus, i-1, j-1, False),
        ("interior", plus, x, y, False), ("descending", plus, x, y, True),
        ("normal", normal, x, y, True), ("bare", bare, x, y, True), ("split", split, x, y, True),
        ("reversed", transposed, x, y, True),
    ]:
        predicted = frequencies(ref, a, b, rank, descending=desc)
        error = predicted - raw.omega
        result[name] = predicted
        result[f"{name}_error"] = error
        result[f"{name}_within"] = abs(error) <= raw.bound
    return result


def channels(ref, order, u, mu, convention):
    """Group each frequency multiplet before reporting the observable strengths."""
    weight = {k:ref[f"{convention}_{k}"] for k in ("Delta_k0", "Delta_k", "Delta_S", "S_z", "S_T", "C")}
    w = ref[convention]
    for i, j in [*((x, 1) for x in range(1, L)), (1, 2)]:
        vals = w[i, j]
        indices = np.flatnonzero(vals > 1e-9)
        if order == "descending":
            indices = indices[::-1]
        for k, mode in enumerate(indices, start=1):
            yield dict(u=u, mu=mu, convention=convention, order=order, i=i, j=j, rank=k, omega=vals[mode],
                       multiplicity=np.count_nonzero(abs(vals-vals[mode]) < 1e-9),
                       tangent_defect=ref[convention + "_defect"][i, j, mode],
                       **{name: data[i, j, mode] for name, data in weight.items()})


def journal_controls(rows, solution, plus, reversed_response):
    """Read the revised energy scale separately from the arXiv axes.

    An equal incoherent mixture of the six *two-quasiparticle states*
    gives each of the four quasiparticles occupation 1/2. Its physical
    two-point matrix is I/2. An equal *mode intensity* is a different
    object. As a second check average the particle-particle and hole-hole
    weights of the six normalized two-forms over the two frequency signs.
    For a unit Frobenius norm (counting both triangles), the coefficient
    on a single unordered pair is 1/sqrt(8). The corresponding fraction
    is (u_k^4 + v_k^4)/8. Either spin flip between time-reversed
    partners has no linear pair amplitude by antisymmetry. A signed
    spin expectation in the unpolarized mixture is zero. These controls
    do not specify phases
    for a coherent sum of oscillating eigenvectors.
    """
    t = rows.copy()
    k = t.i.to_numpy()
    x, y = 1 + (k - 1) % (L - 1), 1 + (k - 1) // (L - 1)
    sign = np.where(t.panel == "4c", -1, 1)
    old = frequencies(plus, k-1, np.zeros_like(k), 1, descending=False)
    high = frequencies(reversed_response, x, y, 1, descending=True)
    t["arxiv_units"] = np.where(t.panel.str.startswith("3"), np.nan, sign * high)
    order = t.panel.str.startswith("3")
    t["baseline"] = np.where(order, 0, sign * old)
    t["half_scale"] = np.where(order, np.nan, .5 * sign * high)
    uk = solution["u_k"][x, y]
    vk = solution["v_k"][x, y]
    t["intensity"] = np.where(t.quantity == "Delta", (uk**4 + vk**4) / 8, np.nan)
    uk0 = solution["u_k"][x, 0]
    vk0 = solution["v_k"][x, 0]
    t["intensity_ky0"] = np.where(t.quantity == "Delta", (uk0**4 + vk0**4) / 8, np.nan)
    for name in ("arxiv_units", "baseline", "half_scale", "intensity", "intensity_ky0"):
        t[f"{name}_error"] = t[name] - t.value
        t[f"{name}_within"] = abs(t[f"{name}_error"]) <= t.bound
    return t


class Point(Config):
    """One physical parameter pair and the shell convention in the comparison."""

    u: int
    mu: int
    side: int = L
    shell: float = SHELL


class Options(Config):
    """Compute one shard or collect the complete comparison from saved runs."""

    root: Path = Path("runs/kraus_dispersion")
    shard: tuple[int, int] | None = None


def grid():
    return [Point(u=u, mu=mu) for u, mu in PARAMETERS]


def compute(c: Point, run: Run):
    """Keep the momentum blocks separate from the drawing and marker assignments."""
    u, mu = c.u, c.mu
    shape = (c.side, c.side)
    state = solve_hubbard_bcs(shape, u=u, mu=mu)
    eps = np.asarray(state.eps_k)
    minus = blocks(shape, u=u, mu=-mu)
    plus = blocks(shape, u=u, mu=mu, eigenspace_weights=True)
    reference = {}
    if u > 0:
        occ = spin_sea(eps, u, mu, c.shell)
        reference["spin_occupations"] = occ
        bare = blocks(shape, u=u, mu=mu, non_sc_t_sea=True)
        split = blocks(shape, u=u, mu=mu, eigenspace_weights=True, **reference)
        extra = spin_controls(eps, u, mu, occ)
        n_balanced = np.sum(np.asarray(state.v_k)**2)
        np.testing.assert_allclose(n_balanced, eps.size * plus.n_per_spin, rtol=0, atol=1e-12)
        extra["N_balanced"] = int(n_balanced)
        extra["N_sign"] = np.count_nonzero(np.asarray(state.xi_k) < 0)
        extra["n_bare"] = bare.n_per_spin
        levels = np.sort(eps.ravel())
        ranks = [extra["N_low"], extra["N_high"]]
        thresholds = [(levels[n-1] + levels[n]) / 2 for n in ranks]
        occupied = np.stack([eps < a for a in thresholds])
        np.testing.assert_array_equal(occupied.sum(axis=(1, 2)), ranks)
        normal = blocks(shape, u=u, mu=mu, spin_occupations=occupied)
        extra["n_normal"] = normal.n_per_spin
    else:
        normal = bare = split = plus
        extra = pairing(plus, state)
    # Reverse the response at fixed covariance, independently of the sign of mu.
    reverse = blocks(shape, u=u, mu=mu, response_u=-u, eigenspace_weights=True, **reference)
    metrics = dict(n_minus=minus.n_per_spin, n_plus=plus.n_per_spin, gap=plus.gap, **extra)
    k = np.asarray(plus.kx)
    coords = {
        "kx": ("kx", k, {"units": "1/a"}),
        "ky": ("ky", k, {"units": "1/a"}),
    }
    fields = {
        "u_k": (("kx", "ky"), np.asarray(state.u_k), {"units": "1"}),
        "v_k": (("kx", "ky"), np.asarray(state.v_k), {"units": "1"}),
        "E_k": (("kx", "ky"), np.asarray(state.E_k), {"units": "t"}),
    }

    def add_branches(key: str, data: np.ndarray, unit: str) -> None:
        arr = np.asarray(data)
        rank = f"rank{arr.shape[-1]}"
        coords.setdefault(rank, (rank, np.arange(1, arr.shape[-1] + 1), {"units": "1"}))
        fields[key] = (("kx", "ky", rank), arr, {"units": unit})

    for key, arr in (("minus", minus.omegas), ("normal", normal.omegas), ("bare", bare.omegas)):
        add_branches(key, arr, "t")
    for name, spec in (("plus", plus), ("split", split), ("reversed", reverse)):
        add_branches(name, spec.omegas, "t")
        add_branches(name + "_defect", spec.tangent_defect, "1")
        for channel, values in spec.channel_weights.items():
            add_branches(f"{name}_{channel}", values, "1")

    dataset = xr.Dataset(
        fields,
        coords=coords,
        attrs=dict(
            source="arXiv:1205.5113v1",
            u=u,
            mu=mu,
            side=c.side,
            shell=c.shell,
            conventions="Hopping t = 1. Lattice spacing a = 1. Periodic square lattice.",
        ),
    )
    write_arrays(run.arrays_path, dataset)
    return metrics


def collect(runs):
    """Apply the published coordinates and tabulated values to the saved spectra."""
    raw = pd.read_csv(HERE / "published_1205_5113.csv")
    journal = pd.read_csv(HERE / "published_prb_88_195126.csv")
    results, checks, spectra, projections, revised = [], [], {}, [], []
    attractive = []
    summaries = records(runs)
    if [(r["u"], r["mu"]) for r in summaries] != list(PARAMETERS):
        raise ValueError("The published comparison needs the six parameter pairs in table order.")
    for run, row in zip(runs, summaries, strict=True):
        if row["side"] != L or row["shell"] != SHELL:
            raise ValueError("The reference drawings use the stated lattice and shell convention.")
        u, mu = row["u"], row["mu"]
        n, p = PARAMETERS[u, mu]
        data = run.load_arrays()
        if u < 0:
            row["relative"] = p / row["p_full"]
            attractive.append((row, data))
        checks.append(dict(n_source=n, p_source=p, **row))
        names = ("minus", "plus", "normal", "bare", "split", "reversed")
        results.append(compare(raw[(raw.u == u) & (raw.mu == mu)], *(data[k] for k in names)))
        for key in names:
            spectra[f"{key}_u{u}_mu{mu}"] = data[key]
        for key, order in (("plus", "ascending"), ("split", "ascending"), ("reversed", "descending")):
            projections.extend(channels(data, order, u, mu, key))
        panels = {(-4, 1): ("2a", "3a", "3b"), (-2, 2): ("2b", "3c", "3d"), (4, 0): ("4a",)}
        mask = journal.panel.isin(panels.get((u, mu), ()))
        if u == 4:
            mask |= (journal.panel == "4c") & (journal.quantity == f"mu={mu}")
        if mask.any():
            r = journal_controls(journal[mask], data, data["plus"], data["reversed"])
            revised.append(r.assign(u=u, mu=mu))
    all_rows = pd.concat(results, ignore_index=True)
    all_journal = pd.concat(revised, ignore_index=True)
    assert len(all_rows) == len(raw) and len(all_journal) == len(journal)
    save("1205_5113_comparison", all_rows)
    columns = (
        "u mu n_source p_source n_minus n_plus gap r_gap r_n p_full p_full_single "
        "p_onsite p_onsite_single relative parseval purity N_down N_up n_split m_z flat "
        "last_in first_out N_low N_high e_min e_balanced e_split changes_down changes_up "
        "N_balanced N_sign n_bare n_normal run side shell"
    ).split()
    save("1205_5113_states", pd.DataFrame(checks)[columns])
    save("1205_5113_channels", projections)
    save("prb_88_195126_comparison", all_journal)
    dispersion_data.frequencies(HERE / "1205_5113_spectra.nc", spectra)
    save("prb_88_195126_outlines", journal_surfaces.compare(spectra))
    print(all_rows.groupby("figure")[[c for c in all_rows if c.endswith("_within")]].sum().to_string())
    print(all_journal.groupby("panel")[[c for c in all_journal if c.endswith("_within")]].sum().to_string())

    return attractive


@jax.enable_x64()
def main(opts: Options):
    runs = sweep(grid(), compute, root=opts.root, shard=opts.shard)
    if opts.shard is None:
        return collect(runs)
    return None


if __name__ == "__main__":
    run_cli(Options, main)
