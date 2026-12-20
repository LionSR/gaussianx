r"""Bounds on the Gaussian minimum for the balanced data in arXiv:2308.06700v1.

Read the estimates of the gap and chemical potential from the independent
calculation. No digitized data enter the bounds. The comparison uses the
printed couplings and mean numbers. It excludes interpolated lines in the
inset and does not assume uniqueness of the free ground state.
"""

import csv
from decimal import Decimal
from pathlib import Path

from gaussianx.experiment import write_rows
from gaussianx.models.hubbard_equilibrium import attractive_gaussian_bounds

OUT = Path(__file__).parent


def read(name):
    with (OUT / name).open() as stream:
        return list(csv.DictReader(stream))


def enclose():
    results = {}
    rows = []
    for r in read("2308_06700_balanced.csv"):
        if r["converged"] != "True":
            raise ValueError(f"Unresolved input {r['run']}.")
        dim, L = int(r["dim"]), int(r["L"])
        volume = L**dim
        n = volume * Decimal(r["rho"])
        m = round(n)
        assert abs(n - m) < Decimal("1e-12")
        # The finest printed interval is 0.005. Recover its exact decimal
        # value, including intermediate abscissae of the inset checks.
        g = -Decimal(r["U"])
        assert abs(g - round(g, 3)) < Decimal("1e-12")
        g = round(g, 3)
        if g == 0:
            continue
        key = dim, L, m, g
        if key in results:
            raise ValueError(f"Duplicate point {key}.")
        bounds = attractive_gaussian_bounds(
            (L,) * dim, m, str(g), potential=r["mu"], gap=r["gap"]
        )
        results[key] = bounds, Decimal(r["mu"])
        rows.append(
            dict(
                run=r["run"],
                dim=dim,
                L=L,
                pairs=m,
                U=-g,
                mu=r["mu"],
                gap=r["gap"],
                **bounds._asdict(),
            )
        )
    write_rows(OUT / "2308_06700_gaussian_bounds.csv", rows)
    return results


def compare(results):
    rows = []
    for r in read("published_2308_06700.csv"):
        panel = r["panel"]
        g = abs(Decimal(r["U"]))
        if r["method"] != "FGS" or not g:
            continue
        if panel in ("6a", "6c") and Decimal(r["rho"]) != Decimal("0.5"):
            continue
        dim = 1 if panel in ("1a", "2a", "2b", "3a", "3b", "6a") else 2
        L = int(r["L"])
        volume = L**dim
        if panel == "6d":
            m = volume // 2
        elif panel.startswith("1"):
            m = 1
        else:
            count = Decimal(r["rho"]) * volume
            assert count == int(count)
            m = int(count)
        b, _ = results[dim, L, m, g]
        # Compare extensive energies by multiplying both ends of the
        # reading interval. This avoids rounding a quotient by the volume.
        scale = 1
        if panel.startswith("1"):
            label = "binding"
            lo, hi = -b.energy_upper - 4 * dim, -b.energy_lower - 4 * dim
        elif panel[0] in "24" or panel in ("6a", "6c"):
            label = "total energy"
            scale = volume
            lo, hi = b.energy_lower, b.energy_upper
        elif panel[0] in "35":
            label = "double occupancy"
            lo, hi = b.double_lower, b.double_upper
        elif panel == "6d":
            label = "repulsive double occupancy"
            lo, hi = Decimal("0.5") - b.double_upper, Decimal("0.5") - b.double_lower
        else:
            raise ValueError(f"Unexpected panel {panel}.")
        value = Decimal(r["published"]) * scale
        reading = Decimal(r["reading"]) * scale
        rows.append(
            dict(
                panel=panel,
                dim=dim,
                L=L,
                pairs=m,
                U=r["U"],
                quantity=label,
                scale=scale,
                published=value,
                reading=reading,
                lower=lo,
                upper=hi,
                separated_by=max(
                    Decimal(0), value - reading - hi, lo - value - reading
                ),
            )
        )
    write_rows(OUT / "2308_06700_bound_comparison.csv", rows)
    return rows


def additional_bounds(results):
    """Two auxiliary couplings chosen after reading Fig. 5.

    The interval bounds are valid for any choice of potential and gap.
    The inputs are rounded solutions of the same number and gap equations
    as in balanced.py at the auxiliary couplings.
    """
    rows = []
    for m, h, mu, gap in (
        (25, "11.6", "6.12263932", "4.73400864"),
        (10, "1.5", "2.79589847", "0.04674439"),
    ):
        key = 2, 10, m, Decimal(h)
        if key in results:
            raise ValueError(f"Auxiliary coupling already present at {key}.")
        bounds = attractive_gaussian_bounds((10, 10), m, h, potential=mu, gap=gap)
        results[key] = (bounds, Decimal(mu))
        rows.append(
            dict(
                dim=2, L=10, pairs=m, U=-Decimal(h), mu=mu, gap=gap, **bounds._asdict()
            )
        )
    write_rows(OUT / "2308_06700_auxiliary_bounds.csv", rows)


def number_error(margin, mu, g, volume):
    """Lower bound on the absolute change in the mean total particle number."""
    if margin <= 0:
        return Decimal(0)
    # If |N-2m| <= r, completing the same square at the changed
    # number lowers the energy bound by at most |mu| r + g r^2/(4 V).
    root = 2 * margin / (abs(mu) + (mu**2 + g * margin / volume).sqrt())
    scale = 10**10
    r = Decimal(int(root * scale)) / scale
    if 4 * volume * (margin - abs(mu) * r) < g * r * r:
        raise ArithmeticError("Inward rounding of the number threshold.")
    return r


def joint_checks(rows, results):
    """Test energy and double occupancy in the same state, stationary or not."""
    energies, supports = {}, {}
    for (dim, L, m, h), (bound, mu) in results.items():
        supports.setdefault((dim, L, m), []).append((h, bound.energy_lower, mu))

    def key(r):
        return r["dim"], r["L"], r["pairs"], abs(Decimal(r["U"]))

    for r in rows:
        if r["quantity"] == "total energy":
            energies.setdefault(key(r), []).append(r)
    numbers, costs, joint = [], [], []
    for r in rows:
        dim, L, m, g = key(r)
        b, mu = results[key(r)]
        volume = L**dim
        if r["quantity"] == "binding":
            margin = max(Decimal(0), r["published"] - r["reading"] - r["upper"])
            numbers.append(
                dict(
                    panel=r["panel"],
                    dim=dim,
                    L=L,
                    U=r["U"],
                    potential=mu,
                    binding_excess=margin,
                    number_change_fixed_shift=number_error(margin, mu, g, volume),
                    number_change_band_bottom=number_error(
                        margin, mu - 2 * dim, g, volume
                    ),
                )
            )
        if not r["quantity"].endswith("occupancy"):
            continue
        d = r["published"]
        if r["quantity"].startswith("repulsive"):
            d = Decimal("0.5") - d
        left, right = d - r["reading"], d + r["reading"]
        # For H(-g)=H(-h)+(h-g) sum_x n_up n_down, take the less
        # restrictive end of the occupancy interval for each h.
        lower, h, mu = max(
            (
                energy + (coupling - g) * volume * (left if coupling >= g else right),
                coupling,
                potential,
            )
            for coupling, energy, potential in supports[dim, L, m]
        )
        cost = dict(
            occupancy_panel=r["panel"],
            dim=dim,
            L=L,
            pairs=m,
            U=-g,
            double_lower=left,
            double_upper=right,
            auxiliary_attraction=h,
            auxiliary_potential=mu,
            energy_lower=lower,
            minimum_upper=b.energy_upper,
            excess_lower=max(Decimal(0), lower - b.energy_upper),
        )
        costs.append(cost)
        for e in energies.get(key(r), []):
            high = e["published"] + e["reading"]
            margin = max(Decimal(0), lower - high)
            joint.append(
                dict(
                    energy_panel=e["panel"],
                    **cost,
                    reading_upper=high,
                    separated_by=margin,
                    number_change=(
                        number_error(margin, mu, h, volume)
                        if r["quantity"] == "double occupancy"
                        else ""
                    ),
                )
            )
    write_rows(OUT / "2308_06700_binding_number.csv", numbers)
    write_rows(OUT / "2308_06700_occupancy_cost.csv", costs)
    write_rows(OUT / "2308_06700_joint_bounds.csv", joint)


if __name__ == "__main__":
    bounds = enclose()
    readings = compare(bounds)
    additional_bounds(bounds)
    joint_checks(readings, bounds)
