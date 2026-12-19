"""Minimize the dressed Slater energy of one open chain from several seeds."""

from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import tyro

from . import solve

SEEDS = ("free", "cdw", "ps", "half", "random")


def orbitals(H, N_e: int, seed: str, rng) -> np.ndarray:
    """Occupied frame of a named seed, with noise that breaks its symmetries.

    free: lowest levels of the bare hopping matrix. cdw: every N/N_e-th site.
    ps: the leftmost N_e sites. half: alternate sites of the right part,
    the polarized-plus-staggered texture. random: Gaussian entries.
    """
    N = H.K.shape[-1]
    sites = {
        "cdw": np.arange(N_e) * (N // N_e),
        "ps": np.arange(N_e),
        "half": N - 2 * N_e + 2 * np.arange(N_e),
    }
    if seed == "free":
        frame = np.asarray(jnp.linalg.eigh(H.hopping)[1][:, :N_e])
    elif seed == "random":
        frame = np.zeros((N, N_e))
    else:
        frame = np.eye(N)[:, sites[seed] % N]
    scale = 1.0 if seed == "random" else 0.05
    return frame + scale * rng.normal(size=(N, N_e))


def initial_charts(H, N_e, seeds, fractions, rng, warm=None) -> dict:
    """Charts of the named Slater starts keyed by (seed, fraction), drawn from `rng` in this
    order, plus ("warm", nan) for the chart stored in the .npz `warm`."""
    starts = {
        (seed, fraction): {
            "orbitals": jnp.asarray(orbitals(H, N_e, seed, rng)),
            "lam": solve.polaron(H, fraction),
            "root": solve.vacuum_root(H),
        }
        for seed in seeds
        for fraction in fractions
    }
    if warm is not None:
        with np.load(warm) as old:
            starts["warm", np.nan] = {k: jnp.asarray(old[k]) for k in ("orbitals", "lam", "root")}
    return starts


def tag(N, N_e, xi, F_z, hopping, coefficient):
    return f"N{N}_Ne{N_e}_xi{xi:+.2f}_F{F_z:.3f}_t{hopping:g}_c{coefficient:g}"


@jax.enable_x64()
def main(
    N: int,
    N_e: int,
    xi: float,
    F_z: float,
    output: Path,
    hopping: float = solve.HOPPING,
    coefficient: float = solve.COEFFICIENT,
    seeds: tuple[str, ...] = SEEDS,
    fractions: tuple[float, ...] = (1.0, 0.5),
    warm: Path | None = None,
    paired: bool = False,
    batch: bool = False,
    gtol: float = 1e-7,
    maxiter: int = 20000,
    random_seed: int = 0,
    states: bool = True,
    resume: bool = False,
):
    """Run every seed and keep each stationary point.

    Args:
        N: number of sites.
        N_e: number of Jordan–Wigner fermions, N times the filling.
        xi: decimal logarithm of the trap parameter β.
        F_z: coupling, with 2m = 1 and ω_z = 1.
        output: directory for <tag>.csv (one row per start) and <tag>.npz
            (chart and observables of the lowest Slater energy so far).
        hopping: coefficient of c_i† P_ij c_j / |i − j|³ on each directed pair.
        coefficient: multiplies β in the stiffness; 2 is S13 as printed.
        seeds: names of the initial Slater frames.
        fractions: initial λ as a fraction of the full polaron shift.
        warm: an earlier <tag>.npz of the same size and filling to continue.
        paired: continue the lowest Slater state in the paired family at
            fixed mean number, from a random Majorana rotation of it.
        batch: minimize all Slater starts in one vmapped loop. Meant for an
            accelerator; the first files are written when the batch ends.
        gtol: largest gradient component at which L-BFGS stops.
        maxiter: L-BFGS iterations per start.
        random_seed: seed of the symmetry-breaking noise.
        states: write the .npz of the lowest states; the .csv is always written.
        resume: keep the starts already in <tag>.csv and run only the others
            (the starts are drawn in the same order, so the result is the same).
    """
    H = solve.model(N, xi, F_z, hopping=hopping, coefficient=coefficient)
    rng = np.random.default_rng(random_seed)
    starts = initial_charts(H, N_e, seeds, fractions, rng, warm)

    parameters = {
        "N": N,
        "N_e": N_e,
        "xi": xi,
        "F_z": F_z,
        "hopping": hopping,
        "coefficient": coefficient,
    }
    name = tag(N, N_e, xi, F_z, hopping, coefficient)
    path = output / f"{name}.csv"
    rows = pd.read_csv(path).to_dict("records") if resume and path.exists() else []
    if rows and paired:
        raise ValueError("resume does not restore the lowest state that the paired run continues")
    finished = {(r["seed"], r["fraction"]) for r in rows}
    starts = {key: init for key, init in starts.items() if key not in finished}
    lowest = min((r["energy"] for r in rows), default=np.inf)
    best = None

    def record(seed, fraction, solution, start, **extra):
        seen = solve.observables(H, solution.state)
        n = np.asarray(seen["density"])
        rows.append(
            parameters
            | {
                "seed": seed,
                "fraction": fraction,
                "energy": solution.energy,
                "zero_point": float(seen["zero_point"]),
                "gradient": solution.gradient,
                "velocity": solution.velocity,
                "iterations": solution.iterations,
                "converged": solution.converged,
                "cdw": float(seen["cdw"]),
                # Phase descriptors: occupied neighbors per fermion (1 in a
                # phase-separated block) and the density imbalance of the halves.
                "adjacency": float(n[:-1] @ n[1:] / n.sum()),
                "contrast": float(abs(n[: N // 2].mean() - n[N // 2 :].mean())),
                "n_coherent": float(seen["n_coherent"]),
                "n_fluctuation": float(seen["n_fluctuation"]),
                "number_variance": solve.number_variance(solution.state),
                "largest_anomalous": float(abs(seen["anomalous"]).max()),
                "seconds": perf_counter() - start,
            }
            | extra
        )
        print(rows[-1], flush=True)
        pd.DataFrame(rows).to_csv(path, index=False, lineterminator="\n")
        return seen

    def save(suffix, solution, seen):
        if not states:
            return
        reference = solution.state.reference
        np.savez(
            output / f"{name}{suffix}.npz",
            energy=solution.energy,
            Gamma_f=np.asarray(reference.fermions.Gamma_f),
            Gamma_b=np.asarray(reference.bosons.Gamma_b),
            **{k: np.asarray(v) for k, v in (solution.chart | seen).items()},
        )

    output.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    solutions = (
        solve.solve_batch(H, list(starts.values()), gtol=gtol, maxiter=maxiter)
        if batch
        else (solve.solve(H, c, gtol=gtol, maxiter=maxiter) for c in starts.values())
    )
    for (seed, fraction), solution in zip(starts, solutions):
        seen = record(seed, fraction, solution, start)
        start = start if batch else perf_counter()
        if solution.energy < lowest:
            lowest, best = solution.energy, (solution, seen)
            save("", *best)
    if paired:
        start = perf_counter()
        noise = 0.05 * rng.normal(size=(2 * N, 2 * N))
        reference, chart = solve.recenter(best[0], jnp.asarray(noise))
        solution, B, excess = solve.constrained(
            H, chart, reference, float(N_e), gtol=gtol, maxiter=maxiter
        )
        seen = record("paired", np.nan, solution, start, B=B, number_excess=excess)
        save("_paired", solution, seen)


if __name__ == "__main__":
    tyro.cli(main)
