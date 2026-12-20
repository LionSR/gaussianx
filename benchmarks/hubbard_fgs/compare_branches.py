r"""Stationary states and variational bounds in Fig. 6 of 2308.06700v1.

The variational space at fixed filling is independent of U. Its lower
energy envelope is concave in U. Its difference quotient is bounded by
the minority density, since 0 <= n_up n_down <= n_up on each site.
These tests need neither the authors' minimizing states nor a solver.

The branch choices below are hypotheses suggested by the data. The
lowest variational energies are reported separately by spin_scan.py.
"""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

from gaussianx import solvers
from gaussianx.experiment import write_rows
from gaussianx.gaussian import fermions
from gaussianx.lattice import PeriodicLattice
from gaussianx.models import hubbard_fgs as hf
from gaussianx.operator import Hubbard
from gaussianx.vqs import FermionGaussian, SpinSlater

if __package__:
    from .compare_2308_06700 import error_vs_publication
else:
    from compare_2308_06700 import error_vs_publication

OUT = Path(__file__).parent


def bounds(f):
    r"""Check each first and second difference using both ends of each reading interval."""
    f = f.sort_values("U").copy()
    e, r = f.published, f.reading
    np.testing.assert_array_equal(np.diff(f.U), 1)
    f["slope"] = e.shift(-1) - e
    f["slope_reading"] = r + r.shift(-1)
    f["slope_excess"] = f.slope - f.slope_reading - f.rho
    f["curvature"] = e.shift(-1) - 2 * e + e.shift(1)
    f["curvature_reading"] = r.shift(-1) + 2 * r + r.shift(1)
    f["curvature_excess"] = f.curvature - f.curvature_reading
    f["above_normal"] = e - r - f.normal
    f["above_mixed"] = e - r - f.mixed
    return f


def two_wave_state(lattice, promoted, normal):
    r"""An orthogonal pair of spin waves at (π,0) and (0,π) in Fig. 6(c).

    Follow the lowest pair of bands *at each folded momentum*, even when
    its energy range overlaps that of the next pair. The text gives the
    spectrum and the equation for the squared exchange field. Check the
    formula on a real-space Gaussian state before comparing any readings.
    """
    shape = (10, 10)
    hopping = lattice.hopping_matrix()
    indices = np.rint(lattice.q_grid * 10 / (2 * np.pi)).astype(int) % 5
    sector = 5 * indices[:, 0] + indices[:, 1]
    fourier = jnp.asarray(lattice.F_qr)

    def sector_error(C):
        D = C[:100, :100] + C[100:, 100:]
        levels = jnp.diag(fourier.conj() @ D @ fourier.T).real
        counts = jnp.zeros(25).at[sector].add(levels)
        return jnp.max(jnp.abs(counts - 2))

    free_error = sector_error(FermionGaussian(normal).density_matrix)
    np.testing.assert_allclose(free_error, 2.0, rtol=0, atol=1e-12)
    x, y = jnp.indices(shape).reshape(2, 100)
    phase = jnp.arctan2((-1.0) ** y, (-1.0) ** x)
    a = (2 * jnp.cos(2 * jnp.pi * jnp.arange(-2, 3) / 10)) ** 2
    b = a[:, None]

    def bands(z):
        r = jnp.sqrt(a * b + (a + b) * z / 2)
        outer = jnp.sqrt(a + b + z + 2 * r)
        inner = jnp.sqrt(jnp.maximum(a + b + z - 2 * r, 0.0))
        response = jnp.mean((1 + (a + b) / (2 * r)) / outer) / 4
        return outer, inner, response

    critical = 1 / bands(0.0)[2]
    assert 4 < critical < 5

    def residual(z, g):
        return 1 - g * bands(z)[2]

    def check(g, z):
        outer, inner, _ = bands(z)
        field = jnp.sqrt(z)

        # When the two bands overlap the continuation at zero field
        # occupies the promoted shell. Otherwise take the lowest 50 levels.
        def order(strength):
            return hf.spin_spiral_determinant(hopping, 50, phase, strength)

        state = jax.lax.cond(
            z == 0, lambda: FermionGaussian(promoted), lambda: order(field)
        )
        C = state.density_matrix
        m = 2 * field / g
        deviations = jnp.stack(
            (
                jnp.diag(C[:100, :100] + C[100:, 100:]) - 0.5,
                jnp.diag(C[:100, :100] - C[100:, 100:]) + m * jnp.cos(phase),
                2 * jnp.diag(C[:100, 100:]) + m * jnp.sin(phase),
            )
        )
        H = Hubbard(hopping, g)

        def rate(p):
            return jnp.max(jnp.abs(p.imaginary_time_rhs(H).Gamma_f))

        att = hf.partial_particle_hole_state(state, shape)
        obs = hf.hubbard_fgs_observables(att, hopping, -g)
        return dict(
            U=-g,
            critical=critical,
            field=field,
            spin_length=m,
            indirect_gap=jnp.min(outer) - jnp.max(inner),
            equation_error=jnp.abs(field * residual(z, g)),
            density_error=jnp.max(jnp.abs(deviations)),
            sector_error=sector_error(C),
            free_sector_error=free_error,
            flow_residual=rate(state),
            changed_field_residual=rate(order(field + 0.1)),
            two_q=z / g - jnp.mean(outer) / 2 - 3 * g / 16,
            repulsive_shifted=H.energy(state) / 100 - g / 4,
            attractive=obs.energy_per_site,
            rho_up=obs.rho_up,
            rho_dn=obs.rho_dn,
            double_occupancy=obs.double_occupancy,
        )

    @jax.jit
    def calculate():
        g = jnp.arange(1.0, 13.0)

        def root(coupling):
            z, _, _ = solvers.bracketed(residual, 0.0, 9.0, coupling)
            return z

        z = jnp.concatenate((jnp.zeros(4), jax.vmap(root)(g[4:])))
        return jax.lax.map(lambda pair: check(*pair), (g, z))

    rows = pd.DataFrame(jax.device_get(calculate()))
    if not np.isfinite(rows.to_numpy()).all():
        raise ArithmeticError("Unresolved field or nonfinite energy.")
    assert ((rows.field > 0) == (rows.indirect_gap > 0)).all()
    assert (rows.changed_field_residual > 1e-5).all()
    for name in ("equation_error", "density_error", "sector_error", "flow_residual"):
        np.testing.assert_allclose(rows[name], 0, rtol=0, atol=1e-12)
    for name in ("attractive", "repulsive_shifted"):
        np.testing.assert_allclose(rows[name], rows.two_q, rtol=0, atol=1e-12)
    np.testing.assert_allclose(rows.rho_up, 0.25, rtol=0, atol=1e-12)
    np.testing.assert_allclose(rows.rho_dn, 0.75, rtol=0, atol=1e-12)
    np.testing.assert_allclose(
        rows.double_occupancy, 3 / 16 + (rows.field / rows.U) ** 2, rtol=0, atol=1e-12
    )
    return rows


def shell_energies():
    r"""Compare two filled shells on the 10 by 10 square, at 25 particles per spin in the dual.

    In one determinant both spins fill the 25 lowest levels. In the
    second, both promote four particles from the highest filled shell
    to the next empty shell. In either case the opposite spin density
    is spatially constant and the orbitals diagonalize the Fock operator.
    Rotating one promoted orbital back into the hole lowers the energy
    quadratically in the angle, proving that the second state is unstable.
    """
    lattice = PeriodicLattice.hypercube((10, 10))
    h = lattice.hopping_matrix()
    eps = np.asarray(lattice.dispersion())
    order = np.argsort(eps)
    f = jnp.asarray(lattice.F_qr[order].T.conj())
    np.testing.assert_allclose(h @ f, f * eps[order], atol=2e-14)
    np.testing.assert_allclose(np.diff(eps[order][21:25]), 0, atol=1.0e-13)
    np.testing.assert_allclose(np.diff(eps[order][25:29]), 0, atol=1.0e-13)
    gap = eps[order[25]] - eps[order[21]]
    assert gap > 0
    x = jnp.concatenate((f[:, :21], f[:, 25:29]), axis=1)
    d = x.at[:, 21].set((f[:, 25] + f[:, 21]) / jnp.sqrt(2.0))
    u = np.arange(-12, 1)

    def evaluate(g):
        H = Hubbard(h, g)
        promoted = SpinSlater(x, x)
        residual = max_entry(promoted.imaginary_time_rhs(H))

        def energy(p):
            return (H.energy(p) - 25 * g) / 100

        return (
            energy(SpinSlater(f[:, :25], f[:, :25])),
            energy(promoted),
            energy(SpinSlater(d, x)),
            residual,
        )

    def max_entry(r):
        return jnp.max(jnp.stack([jnp.max(abs(v)) for v in jax.tree.leaves(r)]))

    ground, excited, lower, residual = jax.device_get(
        jax.jit(jax.vmap(evaluate))(jnp.asarray(-u, dtype=float))
    )
    np.testing.assert_allclose(residual, 0, atol=1.0e-12)
    np.testing.assert_allclose(excited - ground, 8 * gap / 100, atol=2.0e-14, rtol=0.0)
    np.testing.assert_allclose(excited - lower, gap / 200, atol=2.0e-14, rtol=0.0)
    two_q = two_wave_state(
        lattice,
        SpinSlater(x, x).Gamma_f.real,
        SpinSlater(f[:, :25], f[:, :25]).Gamma_f.real,
    )
    return two_q, pd.DataFrame(
        dict(
            U=u,
            normal_check=ground,
            promoted=excited,
            rotated=lower,
            shell_residual=residual,
        )
    )


def conical_states():
    """Check a diagonal conical spiral and its continuation at fixed occupied bands."""
    shape = (10, 10)
    lattice = PeriodicLattice.hypercube(shape)
    T = lattice.hopping_matrix()
    energy = lattice.dispersion()
    shifted = jnp.roll(energy.reshape(shape), (1, 1), axis=(0, 1)).ravel()
    b, d = (energy + shifted) / 2, (energy - shifted) / 2
    n, V = 13, 100
    phase = 2 * jnp.pi * jnp.indices(shape).sum(axis=0).ravel() / 10

    def bands(fields):
        axial, radius = fields
        omega = jnp.hypot(d - axial, radius)
        return jnp.concatenate((b - omega, b + omega))

    # These fields select the occupied bands, including four doubly
    # occupied momentum blocks. The energies do not enter the root solve.
    start = jnp.array([0.58, 0.50])
    order = jnp.argsort(bands(start))
    occupied = jnp.argsort(order) < 2 * n
    single = occupied[:V] ^ occupied[V:]
    assert int(single.sum()) == 18

    def equations(fields, g):
        axial, radius = fields
        inv = single / jnp.hypot(d - axial, radius)
        return jnp.array([inv.sum() / V - 2 / g, (inv @ d) / V])

    def evaluate(g):
        v, steps, error = solvers.newton(
            equations, start, g, atol=1e-14, max_steps=20, restart=2
        )
        axial, radius = v
        spectrum = bands(v)
        gap = jnp.min(spectrum[order[2 * n :]]) - jnp.max(spectrum[order[: 2 * n]])
        predicted = (
            spectrum[order[: 2 * n]].sum() / V + v @ v / g - g * n * (V - n) / V**2
        )

        def state(r):
            return hf.spin_spiral_determinant(T, 2 * n, phase, r, axial=axial)

        H = Hubbard(T, g)

        def rate(x):
            return jnp.max(jnp.abs(x.imaginary_time_rhs(H).Gamma_f))

        rep = state(radius)
        c = rep.density_matrix
        charge = jnp.diag(c[:V, :V] + c[V:, V:]).real
        z = jnp.diag(c[:V, :V] - c[V:, V:]).real
        off = jnp.diag(c[:V, V:])
        residual = jnp.stack(
            [
                z / 2 + radius * jnp.cos(phase) / g,
                off.real + radius * jnp.sin(phase) / g,
                off.imag - axial / g,
            ]
        )
        att = hf.partial_particle_hole_state(rep, shape)
        obs = hf.hubbard_fgs_observables(att, T, -g)
        _, cov = fermions.density_correlations(att.Gamma_f)
        signs = jnp.repeat(jnp.array([1.0, -1.0]), V)
        return dict(
            U=-g,
            n=n,
            axial=axial,
            radius=radius,
            gap=gap,
            steps=steps,
            equation_error=error,
            density_error=jnp.max(jnp.abs(charge - 2 * n / V)),
            spin_error=jnp.max(jnp.abs(residual)),
            flow_residual=rate(rep),
            changed_radius_residual=rate(state(radius + 0.1)),
            predicted=predicted,
            real_space=obs.energy_per_site,
            repulsive_shifted=(rep.expect(H) - g * n) / V,
            rho_up=obs.rho_up,
            rho_dn=obs.rho_dn,
            var_sum=cov.sum(),
            var_difference=signs @ cov @ signs,
        )

    rows = pd.DataFrame(
        jax.device_get(jax.jit(jax.vmap(evaluate))(jnp.arange(8.0, 12.0)))
    )
    assert (rows.gap > 0).all() and (rows.radius > 0).all()
    assert (rows.changed_radius_residual > 1e-4).all()
    for name in (
        "equation_error",
        "density_error",
        "spin_error",
        "flow_residual",
        "var_difference",
    ):
        np.testing.assert_allclose(rows[name], 0, atol=1e-12)
    for name in ("real_space", "repulsive_shifted"):
        np.testing.assert_allclose(rows[name], rows.predicted, atol=2e-13, rtol=0)
    np.testing.assert_allclose(rows.rho_up, 0.13, atol=2e-14, rtol=0)
    np.testing.assert_allclose(rows.rho_dn, 0.87, atol=2e-14, rtol=0)
    return rows


def square_examples(frame, double_q, folder):
    """Keep the original comparison and two separate choices made after inspection."""
    sq = frame[frame.panel == "6c"].copy()
    assert len(sq) == 52
    extra = pd.read_csv(folder / "2308_06700_uniform_excitations.csv")
    excited = extra[(extra.U == -11) & (extra.n == 13) & (extra.j == 13)].iloc[0]
    cones = conical_states()
    checks = sq[sq.N_up == 13][["U", "published", "reading"]]
    cones = cones.merge(checks, on="U", validate="1:1")
    assert len(cones) == 4
    cones["difference"] = cones.real_space - cones.published
    cones["agrees"] = cones.difference.abs() <= cones.reading
    assert (cones.agrees == (cones.U == -10)).all()
    write_rows(
        folder / "2308_06700_conical.csv", cones.to_dict("records"), lineterminator="\n"
    )

    basis = double_q.set_index("U")
    tilted = cones.set_index("U")
    rows = []
    for p in sq.itertuples():
        name, energy = p.inferred, p.trial
        residual = ""
        test = "plane waves"
        if p.N_up == 13 and p.U == -10:
            candidate = tilted.loc[p.U]
            name, energy = "conical", candidate.real_space
            residual, test = candidate.flow_residual, "flow"
        elif p.N_up == 13 and p.U == -11:
            name, energy = "polarized", excited.real_space
            residual, test = excited.flow_residual, "flow"
        elif name == "two_q":
            residual, test = basis.loc[p.U, "flow_residual"], "flow"
        elif name == "mixed":
            residual, test = p.residual_mixed, "solver"
        elif name != "normal":
            raise ValueError(f"Unknown square state {name}")
        rows.append(
            dict(
                L=p.L,
                n=p.N_up,
                U=p.U,
                published=p.published,
                reading=p.reading,
                mixed=p.mixed,
                branch=p.inferred,
                trial=p.trial,
                example=name,
                energy=energy,
                difference=energy - p.published,
                agrees=abs(energy - p.published) <= p.reading,
                check=test,
                residual=residual,
            )
        )
    assert all(r["agrees"] for r in rows)
    write_rows(folder / "2308_06700_square_examples.csv", rows, lineterminator="\n")


def imbalanced(folder):
    pub = pd.read_csv(folder / "published_2308_06700.csv")
    f = pub[pub.panel.isin(("6a", "6c")) & (pub.method == "FGS")].copy()
    f["N_up"] = np.rint(f.rho * np.where(f.panel == "6a", f.L, f.L**2)).astype(int)
    key = ["L", "N_up", "U"]

    def join(data):
        return f.merge(data, on=key, how="left", validate="1:1")

    scan = pd.read_csv(folder / "2308_06700_fig6_imbalanced.csv")
    f = join(
        scan[
            key
            + [
                "E_mixed_per_site",
                "E_collinear_per_site",
                "converged_mixed",
                "residual_mixed",
            ]
        ].rename(
            columns={"E_mixed_per_site": "mixed", "E_collinear_per_site": "collinear"}
        )
    )
    if not f.converged_mixed.all():
        raise ValueError("Missing or capped spin-mixed solutions.")
    # In a plane-wave determinant each spin density is constant. The
    # kinetic contribution is the U=0 energy in the specified sectors.
    free = np.asarray(f.groupby(["L", "N_up"]).U.transform("max"))
    np.testing.assert_allclose(free, 0)
    zero = f[f.U == 0][["L", "N_up", "mixed"]].rename(columns={"mixed": "free"})
    f = f.merge(zero, on=["L", "N_up"], validate="m:1")
    f["normal"] = f.free + f.U * f.rho * (1 - f.rho)
    waves = pd.read_csv(folder / "2308_06700_waves.csv")
    if not waves.converged.all():
        raise ValueError("At least one wave is capped.")
    for label, offset in (("site", 0.0), ("bond", 0.5)):
        names = {
            "E": label,
            "residual": label + "_residual",
            "pair_amplitude": label + "_pair",
        }
        f = join(
            waves.loc[waves.offset == offset, key + list(names)].rename(columns=names)
        )
    double_q, shells = shell_energies()
    write_rows(
        folder / "2308_06700_double_q.csv",
        double_q.to_dict("records"),
        lineterminator="\n",
    )
    shells = shells.merge(double_q[["U", "two_q"]], on="U", how="left", validate="1:1")
    shells["L"], shells["N_up"] = 10, 25
    f = join(shells)
    sq = f.panel == "6c"
    quarter = sq & (f.N_up == 25)
    np.testing.assert_allclose(
        f.normal[quarter], f.normal_check[quarter], rtol=0, atol=2.0e-14
    )

    # This rule was inferred after reading the curves. Apply it unchanged
    # across each interval and save the alternatives in adjoining columns.
    f["inferred"] = np.select(
        [
            f.U == 0,
            ~sq & (f.U >= -2) & (f.rho < 0.5),
            ~sq & f.rho.isin((0.125, 0.5)),
            ~sq,
            sq & ((f.N_up == 5) | ((f.N_up == 13) & (f.U >= -9))),
            quarter,
        ],
        ["normal", "normal", "site", "bond", "normal", "two_q"],
        default="mixed",
    )
    f["trial"] = np.nan
    for name in f.inferred.unique():
        selected = f.inferred == name
        f.loc[selected, "trial"] = f.loc[selected, name]
    for name in (
        "normal",
        "site",
        "bond",
        "promoted",
        "two_q",
        "mixed",
        "collinear",
        "trial",
    ):
        f[name + "_difference"] = f[name] - f.published
    if not np.isfinite(f.trial).all():
        raise ValueError("Incomplete trial table.")
    f = pd.concat(
        [bounds(g) for _, g in f.groupby(["panel", "rho"])], ignore_index=True
    )
    write_rows(
        folder / "2308_06700_branches.csv",
        f.astype(object).where(f.notna(), None).to_dict("records"),
        lineterminator="\n",
    )

    square_examples(f, double_q, folder)
    ratios = f[f.panel == "6a"].copy()
    for panel, method, name in (("6a", "MPS", "mps"), ("6b", "error", "ratio")):
        m = pub[(pub.panel == panel) & (pub.method == method)]
        ratios = ratios.merge(
            m[["L", "rho", "U", "published", "reading"]].rename(
                columns={"published": name, "reading": name + "_reading"}
            ),
            on=["L", "rho", "U"],
            validate="1:1",
        )
    m, r = ratios.mps, ratios.mps_reading
    for name in ("published", "trial", "mixed", "collinear"):
        calc, uncertainty = error_vs_publication(ratios[name], m, r)
        if name == "published":
            uncertainty = uncertainty + ratios.reading / (abs(m) - r)
        ratios[name + "_ratio"] = calc
        ratios[name + "_ratio_difference"] = calc - ratios.ratio
        ratios[name + "_ratio_reading"] = uncertainty + ratios.ratio_reading
    write_rows(
        folder / "2308_06700_ratios.csv",
        ratios.astype(object).where(ratios.notna(), None).to_dict("records"),
        lineterminator="\n",
    )
    return f, ratios


if __name__ == "__main__":
    with jax.enable_x64():
        imbalanced(OUT)
