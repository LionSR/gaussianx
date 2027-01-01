r"""Compare Table I of `arXiv:1305.4577` with trial states of the same and of other numbers of particles.

A published energy above that of a trial state with the same number $n$ of particles is not the lowest one of its
class. The paper fixes the chemical potential and not the number of particles, which gives a second test. Let $B_j$
and $B_k$ be the energies, without the term $\mu N$, of two trial states with $j<n<k$ particles. For every $\lambda$

$$
\min(B_j+\lambda j,B_k+\lambda k)\le\frac{(k-n)B_j+(n-j)B_k}{k-j}+\lambda n .
$$

A state with $n$ particles and an energy above the right side is therefore not the state of lowest energy for any
chemical potential.

The energies $B$ are the upper ends of intervals that contain the energies of the stored orbitals. The script calculates
the intervals of the two states in `1305_4577_states.nc` and reads the others from the tables. With `--verify` it
calculates these again, too. The interval arithmetic needs the extra `certify`. All comparisons use rational numbers.
"""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from gaussianx.experiment import Config, read_arrays, read_rows, run_cli, write_rows
from gaussianx.lattice import rectangular_hopping
from gaussianx.models import hubbard_equilibrium as eq
from gaussianx.vqs import CollinearGeminals, QuartetGaussian

if __package__:
    from .reproduce_1305_4577 import TABLE_1
else:
    from reproduce_1305_4577 import TABLE_1


OUT = Path(__file__).resolve().parent


class Options(Config):
    """`verify` calculates the intervals of all stored orbitals again."""

    verify: bool = False


def _directed(x, *, up):
    """Write a rational bound to ten decimal places, rounding outwards."""
    scale = 10**10
    z = -((-x * scale) // 1) if up else (x * scale) // 1
    return ("-" if z < 0 else "") + f"{abs(z) // scale}.{abs(z) % scale:010d}"


def upper(x):
    return _directed(x, up=True)


def lower(x):
    return _directed(x, up=False)


def occupied(particles):
    """The spaces of four orbitals that hold a pair in the stored states: N/2 of 50, at almost equal distances."""
    flags = np.zeros(50, dtype=bool)
    flags[np.rint(np.linspace(0, 49, particles // 2)).astype(int)] = True
    return tuple(map(bool, flags))


def hopping():
    """The integer hopping matrix of the periodic square lattice."""
    return np.asarray(rectangular_hopping((10, 10), pbc=True), dtype=int)


def original_trials(folder):
    """Enclose the two primary fits that already use real spin frames."""
    reference = read_arrays(folder / "1305_4577_states.nc", as_dict=True)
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
        bounds = eq.geminal_energy_bounds(hopping(), str(u), state)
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


def trials(verify=False, folder=OUT):
    rows = []
    for stem, family in (("determinant_bounds", "gHFT"), ("populations", "FSBS4")):
        tables = (
            {None: read_arrays(folder / "1305_4577_determinants.nc", as_dict=True)}
            if family == "gHFT"
            else {
                int(u): read_arrays(folder / f"1305_4577_populations_U{u:g}.nc", as_dict=True)
                for u in TABLE_1.index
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
                result = eq.geminal_energy_bounds(hopping(), str(u), state)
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
    for interaction, mu, n, gaussian, quartet, _ in TABLE_1.itertuples():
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
    write_rows(OUT / "1305_4577_collinear.csv", primary)
    write_rows(OUT / "1305_4577_population_bounds.csv", results)


if __name__ == "__main__":
    run_cli(Options, main)
