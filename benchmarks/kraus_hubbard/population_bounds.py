r"""Compare Table I of arXiv:1305.4577v2 with explicit trial states.

At a fixed population use the upper endpoint of the energy of a normalized
trial. Across populations compare with a chord between two such endpoints.
All comparisons use rational arithmetic after reading the decimal bounds.
"""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from gaussianx.experiment import Config, read_rows, run_cli, write_rows
from gaussianx.models import hubbard_equilibrium as eq
from gaussianx.models import kraus_hubbard as kh
from gaussianx.vqs import CollinearGeminals, QuartetGaussian

if __package__:
    from . import kraus_data as kd
    from .charge_sectors import occupied
    from .reproduce_1305_4577 import TABLE1_REF, _fig2
else:
    import kraus_data as kd
    from charge_sectors import occupied
    from reproduce_1305_4577 import TABLE1_REF, _fig2


OUT = Path(__file__).resolve().parent


class Options(Config):
    """Use the archived energies or repeat their interval evaluation."""

    verify: bool = False
    profiles: bool = False


def _directed(x, *, up):
    """Write a rational bound to ten decimal places, rounding outwards."""
    scale = 10**10
    z = -((-x * scale) // 1) if up else (x * scale) // 1
    return ("-" if z < 0 else "") + f"{abs(z) // scale}.{abs(z) % scale:010d}"


def upper(x):
    return _directed(x, up=True)


def lower(x):
    return _directed(x, up=False)


def original_trials(folder):
    """Enclose the two primary fits that already use real spin frames."""
    reference = kd.load(folder / "1305_4577_states.nc")
    for row in read_rows(folder / "1305_4577_table1.csv"):
        u = int(float(row["U"]))
        if u == 5:
            # At this coupling the primary fit mixes the two spin frames.
            # The fixed-population search has a real trial with the same
            # energy within the precision of Table I.
            continue
        n = int(row["ref_N"])
        q = QuartetGaussian(
            jnp.asarray(reference[f"O_{u}"]), jnp.asarray(reference[f"beta_{u}"])
        )
        state = CollinearGeminals.from_quartet(q, occupied(n))
        H, _ = kh.kraus_hubbard_hamiltonian((10, 10), u=u, shifted_interaction=False)
        bounds = eq.geminal_energy_bounds(
            np.asarray(H.hopping, dtype=int), str(u), state
        )
        value = Fraction(row["E_FSBS4"]) - n * Fraction(row["mu"])
        if not Fraction(bounds.lower) <= value <= Fraction(bounds.upper):
            raise ArithmeticError("Unexpected primary energy.")
        yield dict(
            U=u,
            N=n,
            run=row["FSBS4_run"],
            lower=str(bounds.lower),
            upper=str(bounds.upper),
            defect=str(bounds.defect_upper),
        )


def profile():
    """Repeat the angle and origin tests with the lower U=6, N=98 trial."""
    f = kd.load(OUT / "1305_4577_populations_U6.nc")
    (i,) = np.flatnonzero((f["U"] == 6) & (f["N"] == 98))
    flags = occupied(98)
    state = CollinearGeminals(
        jnp.asarray(f["orbitals"][i]),
        jnp.asarray(f["beta"][i][np.asarray(flags)]),
        flags,
    )
    _fig2(state.to_quartet(), np.array([0.0, 0.0, 1.0]), prefix="1305_4577_fixed")


def trials(verify=False, folder=OUT):
    rows = []
    for stem, family in (("determinant_bounds", "gHFT"), ("populations", "FSBS4")):
        tables = (
            {None: kd.load(folder / "1305_4577_determinants.nc")}
            if family == "gHFT"
            else {
                int(u): kd.load(folder / f"1305_4577_populations_U{u:g}.nc")
                for u, *_ in TABLE1_REF
            }
        )
        seen = set()
        for row in read_rows(folder / f"1305_4577_{stem}.csv"):
            if row.get("selected", "True") != "True":
                continue
            u = int(float(row.get("U") or row["u"]))
            n = int(row.get("N") or row["n"])
            key = None if family == "gHFT" else u
            files = tables[key]
            idx = (files["U"] == u) & (files["N"] == n)
            if "run" in files:
                idx &= files["run"] == row["run"]
            (i,) = np.flatnonzero(idx)
            if (key, i) in seen:
                raise ValueError(f"Duplicated trial {family}, U={u}, index {i}")
            seen.add((key, i))
            lo, hi = Fraction(row["lower"]), Fraction(row["upper"])
            if not lo <= Fraction(row["energy"]) <= hi:
                raise ArithmeticError(
                    "The direct evaluation lies outside the archived interval."
                )
            if verify:
                flags = occupied(n)
                angles = files["beta"][i]
                if not (angles[~np.asarray(flags)] == 0).all():
                    raise ValueError("Nonzero angle in an unoccupied quartet.")
                state = CollinearGeminals(
                    files["orbitals"][i], angles[np.asarray(flags)], flags
                )
                H, _ = kh.kraus_hubbard_hamiltonian(
                    (10, 10), u=u, shifted_interaction=False
                )
                result = eq.geminal_energy_bounds(
                    np.asarray(H.hopping, dtype=int), str(u), state
                )
                if Fraction(result.upper) > hi or Fraction(result.lower) < lo:
                    raise ArithmeticError(
                        f"The bounds did not reproduce at {family}, U={u}, index {i}"
                    )
            rows.append(
                dict(U=u, N=n, family=family, run=row["run"], index=int(i), upper=hi)
            )
        if len(seen) != sum(len(t["N"]) for t in tables.values()):
            raise ValueError("Some orbitals have no energy row.")
        if verify:
            print(f"Checked {len(seen)} interval evaluations for {family}.", flush=True)
    return rows


def envelope(rows, u, family):
    """Every balanced determinant here belongs to the quartet family."""
    data = {}
    for row in rows:
        if row["U"] != u or (family == "gHFT" and row["family"] != "gHFT"):
            continue
        n = row["N"]
        if n not in data or data[n]["upper"] > row["upper"]:
            data[n] = row
    return data


def chord(data, n):
    """Least interpolation at n between two other particle numbers."""
    return min(
        (((k - n) * left["upper"] + (n - j) * right["upper"]) / (k - j), j, k)
        for j, left in data.items()
        if j < n
        for k, right in data.items()
        if k > n
    )


def compare(rows):
    for interaction, mu, n, gaussian, quartet, _ in TABLE1_REF:
        u = int(interaction)
        for family, value in (("gHFT", gaussian), ("FSBS4", quartet)):
            err = Fraction(1, 2000 if u == 6 and family == "gHFT" else 20000)
            bottom = Fraction(str(value)) - err
            data = envelope(rows, u, family)
            line, j, k = chord(data, n)
            for convention in ("unshifted", "Eq84"):
                m = Fraction(str(mu))
                offset = 0
                if convention == "Eq84":
                    m -= Fraction(u, 2)
                    offset = 25 * u
                constant = n * m + offset
                high = data[n]["upper"] + constant
                best, best_n = min(
                    (v["upper"] + m * a + offset, a) for a, v in data.items()
                )
                yield dict(
                    U=u,
                    mu=mu,
                    N=n,
                    family=family,
                    convention=convention,
                    printed=value,
                    reading=float(err),
                    fixed_run=data[n]["run"],
                    fixed_upper=upper(high),
                    fixed_excess_lower=lower(bottom - high),
                    best_N=best_n,
                    best_run=data[best_n]["run"],
                    best_upper=upper(best),
                    nominal_excess_lower=lower(bottom - best),
                    left_N=j,
                    left_run=data[j]["run"],
                    left_upper=upper(data[j]["upper"]),
                    right_N=k,
                    right_run=data[k]["run"],
                    right_upper=upper(data[k]["upper"]),
                    chord_upper=upper(line + constant),
                    any_mu_excess_lower=lower(bottom - line - constant),
                )


def main(opts: Options):
    with jax.enable_x64():
        data = trials(opts.verify)
        primary = list(original_trials(OUT))
        for row in primary:
            data.append(
                dict(
                    U=row["U"],
                    N=row["N"],
                    family="FSBS4",
                    run=row["run"],
                    upper=Fraction(row["upper"]),
                )
            )
        results = list(compare(data))
        if opts.profiles:
            profile()
    write_rows(OUT / "1305_4577_collinear.csv", primary)
    write_rows(OUT / "1305_4577_population_bounds.csv", results)


if __name__ == "__main__":
    run_cli(Options, main)
