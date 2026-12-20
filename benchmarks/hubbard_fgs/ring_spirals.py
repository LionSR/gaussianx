r"""Stationary spin spirals on the half-filled ring in Fig. 6(a,b).

At the attractions where the reported Gaussian energy exceeds the minimum,
check the four windings left by the trace inequality in the README. Use
the same published MPS denominator in every test. All energy columns are
per site with hopping one. Requires the `certify` extra.
"""

from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal, localcontext
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from flint import arb, ctx

from gaussianx import solvers
from gaussianx.experiment import read_rows, write_rows
from gaussianx.lattice import PeriodicLattice
from gaussianx.models import hubbard_fgs as hf
from gaussianx.operator import Hubbard

OUT = Path(__file__).parent
L = 60


def check_states():
    """Solve in momentum space and check the full equation in position space."""
    lattice = PeriodicLattice.hypercube((L,))
    h = lattice.hopping_matrix()
    eps = lattice.dispersion()

    def evaluate(pair):
        g, m = pair
        q = L // 2 - m
        shifted = jnp.roll(eps, q)
        b, d = (eps + shifted) / 2, (eps - shifted) / 2

        def residual(field):
            return jnp.mean(1 / jnp.hypot(d, field)) - 2 / g

        field, _, error = solvers.bracketed(residual, 1.0, 7.0)
        w = jnp.hypot(d, field)
        energy = -w.mean() + field**2 / g - g / 4
        phase = q * (2 * jnp.pi / L) * jnp.arange(L)
        rep = hf.spin_spiral_determinant(h, L, phase, field)
        att = hf.partial_particle_hole_state(rep, (L,))
        H = Hubbard(h, g)
        obs = hf.hubbard_fgs_observables(att, h, -g)
        return dict(
            field=field,
            predicted=energy,
            equation_error=jnp.abs(error),
            indirect_gap=jnp.min(b + w) - jnp.max(b - w),
            flow_residual=jnp.max(jnp.abs(rep.imaginary_time_rhs(H).Gamma_f)),
            rho_up=obs.rho_up,
            rho_dn=obs.rho_dn,
            real_space=obs.energy_per_site,
        )

    grid = jnp.indices((9, 4)).reshape(2, -1).T + jnp.array([4, 0])
    rows = jax.device_get(jax.jit(lambda: jax.lax.map(evaluate, grid))())
    assert np.min(rows["indirect_gap"]) > 0
    for name in ("equation_error", "flow_residual"):
        np.testing.assert_allclose(rows[name], 0, atol=1.0e-12)
    for name in ("rho_up", "rho_dn"):
        np.testing.assert_allclose(rows[name], 0.5, atol=1.0e-13, rtol=0)
    np.testing.assert_allclose(
        rows["predicted"], rows["real_space"], atol=1.0e-13, rtol=0
    )
    return {
        (int(g), int(m)): {k: float(v[i]) for k, v in rows.items()}
        for i, (g, m) in enumerate(np.asarray(grid))
    }


def bound(g, m, row):
    """Certify the minimum of the band expression, convex in the squared field."""
    c = [2 * (arb(2 * k) / L).cos_pi() for k in range(L)]
    d = [(c[k] - c[k - L // 2 + m]) / 2 for k in range(L)]

    def phi(s):
        return s / g - arb(g) / 4 - sum((t * t + s).sqrt() for t in d) / L

    small = arb(16) / 9
    s = arb(str(row["field"])) ** 2
    assert sum(1 / (t * t + small).sqrt() for t in d) / L > arb(2) / g
    slope = 1 / arb(g) - sum(1 / (t * t + s).sqrt() for t in d) / (2 * L)
    energy = phi(s)
    # The tangent at s is a lower bound throughout [0,g^2/4].
    center = Decimal(f"{row['predicted']:.12f}")
    lo, hi = center - Decimal("1e-11"), center + Decimal("1e-11")
    assert 0 < s < arb(g) ** 2 / 4
    assert arb(str(lo)) < energy - abs(slope) * g**2 / 4
    assert energy < arb(str(hi))
    return lo, hi, phi(small)


def main():
    with jax.enable_x64():
        states = check_states()
    data = read_rows(OUT / "2308_06700_ratios.csv")
    published = {
        -int(Decimal(r["U"])): r
        for r in data
        if r["L"] == "60" and Decimal(r["rho"]) == Decimal("0.5")
    }
    balanced = {
        -int(Decimal(r["U"])): r
        for r in read_rows(OUT / "2308_06700_bound_comparison.csv")
        if r["panel"] == "6a" and r["L"] == "60"
    }
    rows = []
    with ctx.workprec(192):
        assert arb("0.048") * (arb(1) / 15).sin_pi() ** 2 > arb("0.00207")
        for (g, m), state in states.items():
            r = published[g]
            lo, hi, small = bound(g, m, state)
            e, dr = Decimal(r["published"]), Decimal(r["reading"])
            if m == 0:
                assert small > arb(str(e + dr + Decimal("0.005")))
                assert e + dr - lo < Decimal("0.0015")
                assert lo * L <= Decimal(balanced[g]["lower"])
                assert hi * L >= Decimal(balanced[g]["upper"])
            if m >= 2:
                assert lo > e + dr
            agrees = e - dr <= lo <= hi <= e + dr
            if not agrees:
                assert hi < e - dr or lo > e + dr
            # The MPS energy is more negative than each spiral energy.
            a, h = Decimal(r["mps"]), Decimal(r["mps_reading"])
            ratio, dy = Decimal(r["ratio"]), Decimal(r["ratio_reading"])
            assert a + h < lo and hi < 0
            with localcontext() as precision:
                precision.rounding = ROUND_FLOOR
                low = (a + h - lo) / (a + h)
                precision.rounding = ROUND_CEILING
                high = (a - h - hi) / (a - h)
            excess = max(Decimal(0), low - ratio - dy, ratio - dy - high)
            rows.append(
                dict(
                    U=-g,
                    twist=m,
                    published=e,
                    reading=dr,
                    lower=lo,
                    upper=hi,
                    energy_agrees=agrees,
                    mps=a,
                    mps_reading=h,
                    ratio=ratio,
                    ratio_reading=dy,
                    ratio_lower=low,
                    ratio_upper=high,
                    ratio_gap=excess,
                    **state,
                )
            )
    assert {r["U"] for r in rows if r["twist"] == 1 and r["energy_agrees"]} == {
        -4,
        -8,
        -9,
        -11,
    }
    assert all(r["ratio_gap"] > 0 for r in rows if r["twist"] > 0)
    assert all(r["ratio_gap"] == 0 for r in rows if r["twist"] == 0)
    assert len(rows) == 36
    write_rows(OUT / "2308_06700_ring_spirals.csv", rows, lineterminator="\n")


if __name__ == "__main__":
    main()
