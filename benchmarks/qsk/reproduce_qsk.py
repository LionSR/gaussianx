r"""Figures 1–6 of `arXiv:2204.02923` (P. M. Schindler, T. Guaita, T. Shi, E. Demler, J. I. Cirac) and thermal states.

The quantum Sherrington–Kirkpatrick model couples all pairs of $N$ spins along $z$ with random numbers of variance
$1/N$. It has a transverse field $g$ and, in Fig. 5, random longitudinal fields of variance $h^2$. The methods are

- `CS`: product state (coherent state) of lowest energy,
- `GCS`: the same with a phase on every pair of spins (generalized coherent state),
- `ED`: exact ground state,

and the figures show

- Fig. 1: errors of the energy, and the energy that the pair phases gain in larger systems,
- Fig. 2: spin-glass susceptibility,
- Figs. 3 and 4: Rényi-2 entropy of $L$ spins, also for random graph states, and its slope at small $L$,
- Fig. 5: susceptibility and slope with longitudinal fields,
- Fig. 6: magnetization along the transverse field,
- not in the paper: free energy, entropy and susceptibility of eight spins at finite temperature.

Run from the repository root (needs `gaussianx[benchmarks]` and `[quspin]`)::

    python benchmarks/qsk/reproduce_qsk.py --workers 4
    python benchmarks/qsk/reproduce_qsk.py --stage collect  # tables and figures

This is a small version, which writes to `runs/small/`. `--cluster` selects the sizes and the numbers of realizations of
the stored tables and figures. `--figures` selects tables, `--shard I N` computes one of N parts in a job array, and
`--stage plot` only draws the figures (`figures_qsk.py`).
"""

from argparse import ArgumentParser
from collections.abc import Iterator
from copy import replace
from functools import cache, partial
from itertools import chain, groupby
from pathlib import Path
from time import perf_counter
from typing import Any

import figures_qsk
import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.sparse.linalg import LinearOperator
from scipy.stats import sem

from gaussianx import fock, plotting
from gaussianx.ed import basis_occupations, quspin_ground_state, to_quspin_hamiltonian
from gaussianx.experiment import Config, Run, finished, sweep_cli, write_rows
from gaussianx.geometry import spin_cartan
from gaussianx.minimizers import over_starts
from gaussianx.models import qsk
from gaussianx.observable.entanglement import renyi2_purity_mc
from gaussianx.observable.thermal import level_trace
from gaussianx.operator import SpinHamiltonian

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"
ASSETS = HERE.parents[1] / "docs" / "assets" / "benchmarks" / "schindler_2022_qsk"

SEED = 2204
EXACT_FIELDS = (0.0, 0.1, 0.25, 0.5, 0.75, 1.0, 1.15, 1.3, 1.4, 1.5, 1.6, 1.75, 1.9, 2.0, 2.2, 2.4, 2.6, 2.8, 3.0)
GAIN_FIELDS = (0.1, 1.0, 1.5, 2.0, 3.0)  # inset of Fig. 1
ZOOM_FIELDS = (1.0, 1.2, 1.35, 1.45, 1.5, 1.6, 1.75, 1.9, 2.0, 2.15, 2.3)  # right panels of Fig. 2
ENTROPY_FIELDS = (0.0, 0.1, 0.5, 0.8, *ZOOM_FIELDS, 2.6, 3.0)
TEMPERATURES = (0.15, 0.25, 0.4, 0.6, 0.8, 1.0, 1.4, 2.0, 3.0)


class Samples(Config):
    """Realizations `first`, `first + 1`, ... of the couplings of `N` spins and of longitudinal fields of width `h`."""

    N: int
    first: int
    count: int
    h: float = 0.0

    def keys(self) -> jax.Array:
        """Random keys of the realizations, which do not depend on the division into blocks."""
        key = jax.random.fold_in(jax.random.PRNGKey(SEED), self.N)
        if self.h:
            key = jax.random.fold_in(key, round(100 * self.h))
        return jax.vmap(partial(jax.random.fold_in, key))(jnp.arange(self.first, self.first + self.count))

    def couplings(self) -> tuple[jax.Array, jax.Array]:
        return jax.vmap(partial(qsk.sample_qsk_couplings, N=self.N, h=self.h))(self.keys())


def lowest(results):
    """Entry of lowest energy in a batch of solver results."""
    best = jnp.argmin(results.objective)
    return jax.tree.map(lambda x: x[best], results)


def stack(*states):
    return jax.tree.map(lambda *leaves: jnp.stack(leaves), *states)


def along_x(N: int, length=1.0) -> jax.Array:
    """Equal Bloch vectors of N spins."""
    return jnp.zeros((N, 3)).at[:, 0].set(length)


def turned(m: jax.Array, order: jax.Array, key: jax.Array) -> jax.Array:
    """Unit vectors `m`, turned along z towards `order` if they have no component in this direction.

    Otherwise a minimization would keep the symmetry of its start under a flip of all spins. Without `order` they turn
    at random.
    """
    turn = jnp.where(jnp.max(jnp.abs(order)) > 0.05, 0.3 * order, 0.02 * jax.random.normal(key, order.shape))
    m = m.at[:, 2].add(jnp.where(jnp.max(jnp.abs(m[:, 2])) < 0.04, turn, 0.0))
    return m / jnp.linalg.norm(m, axis=-1, keepdims=True)


# --- Ground states ---


def subsystem_sizes(N: int) -> np.ndarray:
    return np.unique([1, 2, 3, *np.linspace(1, N // 2, 9, dtype=int)])


def entropies(key: jax.Array, phi: jax.Array, M: jax.Array, mc_samples: int) -> jax.Array:
    """Rényi-2 entropies of the first L spins in bits, for every L in `subsystem_sizes(N)`."""
    sizes = subsystem_sizes(len(phi))

    def entropy(inputs):
        key, size = inputs
        purity, error = renyi2_purity_mc(key, phi, M, jnp.arange(len(phi)) < size, n_samples=mc_samples)
        # The logarithm of a noisy estimate is biased. The second term corrects this to leading order.
        return -jnp.log2(purity) - 0.5 * (error / purity) ** 2 / jnp.log(2.0)

    return jax.lax.map(entropy, (jax.random.split(key, len(sizes)), jnp.array(sizes)))


@partial(jax.jit, static_argnames=("cs_starts", "two_starts", "mc_samples"))
def ground_states(J, h, keys, fields, max_steps, tol, *, cs_starts: int, two_starts: bool, mc_samples: int):
    """CS and GCS results for every realization (first axis) and all `fields` (second axis).

    The fields decrease from step to step. The CS is the lowest of `cs_starts` solutions from random starts and one that
    starts from the CS at the last field. The GCS starts from the GCS at the last field, or from the present CS dressed
    by the pair phases of perturbation theory. With `two_starts` the lower of both energies counts. Otherwise the CS is
    the start for g <= 0.3, and the last GCS above.
    """
    N = J.shape[-1]

    def realization(inputs):
        J, h, key = inputs

        def field(states, inputs):
            last_product, last_dressed = states
            g, key = inputs
            keys = jax.random.split(key, 4)
            H = SpinHamiltonian.transverse_ising(J, g, h)

            m = jax.random.normal(keys[0], (cs_starts, N, 3))
            m = m / jnp.linalg.norm(m, axis=-1, keepdims=True)
            m = jnp.concatenate([m, turned(qsk.spinors_to_bloch(last_product), jnp.zeros(N), keys[1])[None]])
            product = lowest(over_starts(partial(qsk.optimize_product_spin, H, max_steps=500), qsk.bloch_to_spinors(m)))

            m = qsk.spinors_to_bloch(jnp.einsum("nij,nj->ni", last_dressed.w, last_dressed.phi))
            order = qsk.spinors_to_bloch(product.value)[:, 2]
            phi = qsk.bloch_to_spinors(turned(m, order, keys[2]))
            phi = jnp.where(g <= 1.85, jnp.einsum("nji,nj->ni", last_dressed.w.conj(), phi), last_dressed.phi)
            continued = replace(last_dressed, phi=phi)  # there is no order along z above g = 1.85
            seeded = qsk.ChartBState.from_product(product.value, g / (1.0 + g**2) * J)
            solve = partial(qsk.optimize_chart_b, H, max_steps=max_steps, tol=tol)
            if two_starts:
                dressed = lowest(over_starts(solve, stack(continued, seeded)))
            else:
                dressed = solve(jax.tree.map(partial(jnp.where, g <= 0.3), seeded, continued))

            out = {"steps": dressed.steps}
            moments = {"CS": qsk.product_spin_moments(product.value), "GCS": dressed.value.moments()}
            for (method, (spins, pairs)), result in zip(moments.items(), (product, dressed)):
                out[f"E_{method}"] = result.objective
                out[f"converged_{method}"] = result.converged
                out[f"chi_{method}"] = qsk.spin_glass_susceptibility(pairs)
                out[f"Mx_{method}"] = jnp.sum(spins[:, 0])
            if mc_samples:
                out["S2"] = entropies(keys[3], dressed.value.phi, dressed.value.M, mc_samples)
            return (product.value, dressed.value), out

        product = qsk.bloch_to_spinors(along_x(N))
        start = product, qsk.ChartBState.from_product(product, J / jnp.maximum(fields[-1], 1.0))
        return jax.lax.scan(field, start, (fields, jax.random.split(key, len(fields))), reverse=True)[1]

    return over_starts(realization, (J, h, keys))


@cache
def even_sector(N: int) -> tuple[Any, np.ndarray]:
    r"""Matrix of $\sum_n \sigma^x_n$ for the states that are even under a flip of all spins, and spins of the basis."""
    sum_x = SpinHamiltonian.transverse_ising(jnp.zeros((N, N)), -1.0)
    sum_x = to_quspin_hamiltonian(sum_x, zblock=0, dtype=np.float64)
    return sum_x.tocsr(), 1.0 - 2.0 * basis_occupations(sum_x.basis)


def exact_ground_state(J: np.ndarray, g: float) -> dict[str, float]:
    """Lowest and highest energy without longitudinal fields, susceptibility and magnetization of the ground state."""
    N = len(J)
    sum_x, spins = even_sector(N)
    ising = -0.5 * np.einsum("sn,sn->s", spins @ J, spins)
    if g == 0:
        return {"E_ED": ising.min(), "highest": ising.max(), "chi_ED": N, "Mx_ED": 0.0}

    def ground_state(diagonal):  # it is even for every g > 0
        return quspin_ground_state(LinearOperator(sum_x.shape, lambda v: diagonal * v - g * (sum_x @ v), dtype=float))

    energy, psi = ground_state(ising)
    correlations = (spins.T * psi**2) @ spins
    return {
        "E_ED": energy,
        "highest": -ground_state(-ising)[0],  # a rotation by pi about z turns -H into H with the couplings -J
        "chi_ED": float(qsk.spin_glass_susceptibility(jnp.asarray(correlations))),
        "Mx_ED": psi @ (sum_x @ psi),
    }


class Sweep(Config, kw_only=True):
    """Ground states of `samples` for all `fields`, with the entropies if `mc_samples` is positive."""

    samples: Samples
    fields: tuple[float, ...]
    max_steps: int
    tol: float
    cs_starts: int = 6
    two_starts: bool = False
    mc_samples: int = 0
    exact: bool = False

    def compute(self) -> dict[str, Any]:
        J, h = self.samples.couplings()
        keys = jax.vmap(partial(jax.random.fold_in, data=1))(self.samples.keys())
        options = {"cs_starts": self.cs_starts, "two_starts": self.two_starts, "mc_samples": self.mc_samples}
        out = ground_states(J, h, keys, jnp.array(self.fields), self.max_steps, self.tol, **options)
        if self.exact:
            levels = [[exact_ground_state(couplings, g) for g in self.fields] for couplings in np.asarray(J)]
            out |= {name: np.array([[level[name] for level in row] for row in levels]) for name in levels[0][0]}
            for method in ("CS", "GCS"):
                assert np.all(out[f"E_{method}"] >= out["E_ED"] - 1e-8), f"{method} below the exact ground state"
        return out


class GraphStates(Config):
    """Spins along x dressed by random pair phases of variance `variance / N`."""

    samples: Samples
    variance: float
    mc_samples: int

    def compute(self) -> dict[str, Any]:
        phi = qsk.bloch_to_spinors(along_x(self.samples.N))

        @jax.jit
        def profiles(keys):
            def profile(key):
                key_M, key_entropy = jax.random.split(key)
                M, _ = qsk.sample_qsk_couplings(key_M, self.samples.N, J=np.sqrt(self.variance))
                return entropies(key_entropy, phi, M, self.mc_samples)

            return over_starts(profile, keys)

        return {"S2": profiles(self.samples.keys())}


# --- Thermal states ---


@partial(jax.jit, static_argnames="max_steps")
def thermal_states(J, keys, g, *, max_steps: int):
    """Free energy, entropy and susceptibility for every realization (first axis) at all TEMPERATURES (second axis).

    The temperature decreases from step to step. The CS is the lowest of six solutions, one of which starts from the CS
    at the last temperature. The GCS is the lowest of eleven: from the GCS at the last temperature, from the CS without
    pair phases, from the paramagnet with small phases, and from eight random states with phases of about three times J.
    """
    N = J.shape[-1]
    space = fock.SpinFock(N)
    spins = 1.0 - 2.0 * jnp.array(space.digits)
    temperatures = jnp.array(TEMPERATURES)

    def exact(H):
        energies, vectors = jnp.linalg.eigh(fock.to_dense(H, space))
        correlations = jnp.einsum("sl,sn,sm->lnm", jnp.abs(vectors) ** 2, spins, spins)
        diagonal = jnp.column_stack([energies, correlations.reshape(space.dim, -1)])
        log_z, moments = level_trace(energies, diagonal, 1.0 / temperatures)
        F = -temperatures * log_z
        chi = qsk.spin_glass_susceptibility(moments[:, 1:].reshape(-1, N, N))
        return {"F_ED": F, "S_ED": (moments[:, 0] - F) / temperatures, "chi_ED": chi}

    def realization(inputs):
        J, key = inputs
        H = SpinHamiltonian.transverse_ising(J, g)

        def temperature(states, inputs):
            r, state = states
            T, key = inputs
            keys = jax.random.split(key, 4)
            paramagnet = along_x(N, jnp.tanh(g / T))
            random = jax.random.uniform(keys[0], (12, N, 3), minval=-0.52, maxval=0.52)
            aligned = paramagnet.at[:, 2].set(0.05 * jnp.sign(jnp.sum(J, axis=0)))
            turned = r.at[:, 2].add(0.3 * jax.random.normal(keys[1], (N,)))
            starts = jnp.concatenate([random[:4], stack(aligned, turned)])
            starts = starts / jnp.maximum(jnp.linalg.norm(starts, axis=-1, keepdims=True) / 0.99, 1.0)
            product = lowest(over_starts(partial(qsk.optimize_thermal_product_spin, H, T=T), starts))
            pairs = jnp.fill_diagonal(jnp.outer(product.value[:, 2], product.value[:, 2]), 1.0, inplace=False)

            last = replace(state, u=state.u @ spin_cartan.exp_su2(0.05 * jax.random.normal(keys[2], (N, 3))))
            noise = jax.random.normal(keys[3], (8, N, N))
            r = jnp.concatenate([product.value[None], paramagnet[None], random[4:]])
            M = jnp.concatenate([stack(0.0 * J, g / (T * T + g * g) * J), 3.0 * J * (noise + noise.mT) / jnp.sqrt(2.0)])
            others = jax.vmap(qsk.ThermalChartBState.from_product)(r, M)
            starts = jax.tree.map(lambda a, b: jnp.concatenate([a[None], b]), last, others)
            dressed = lowest(over_starts(partial(qsk.optimize_thermal_chart_b, H, T=T, max_steps=max_steps), starts))
            return (product.value, dressed.value), {
                "F_CS": product.objective,
                "S_CS": product.aux,
                "chi_CS": qsk.spin_glass_susceptibility(pairs),
                "converged_CS": product.converged,
                "F_GCS": dressed.objective,
                "S_GCS": dressed.value.entropy(),
                "chi_GCS": qsk.spin_glass_susceptibility(dressed.value.moments()[1]),
                "converged_GCS": dressed.converged,
            }

        r = along_x(N, jnp.tanh(g / temperatures[-1]))
        start = r, qsk.ThermalChartBState.from_product(r, 0.25 * J)
        keys = jax.random.split(key, len(temperatures))
        return exact(H) | jax.lax.scan(temperature, start, (temperatures, keys), reverse=True)[1]

    return over_starts(realization, (J, keys))


class Thermal(Config):
    """Thermal states of `samples` in the transverse field `g`."""

    samples: Samples
    g: float
    max_steps: int = 2_000

    def compute(self) -> dict[str, Any]:
        keys = jax.vmap(partial(jax.random.fold_in, data=2))(self.samples.keys())
        out = thermal_states(self.samples.couplings()[0], keys, self.g, max_steps=self.max_steps)
        assert jnp.all(out["F_ED"] <= out["F_GCS"] + 1e-8), "free energy below the exact one"
        assert jnp.all(out["F_GCS"] <= out["F_CS"] + 1e-8), "the pair phases raise the free energy"
        return out


def compute(config: Sweep | GraphStates | Thermal, run: Run) -> tuple[dict[str, float], dict[str, Any]]:
    start = perf_counter()
    with jax.enable_x64():
        arrays = jax.device_get(config.compute())
    return {"seconds": perf_counter() - start}, arrays


# --- Tables ---

METHODS = ("ED", "GCS", "CS")


def joined(configs: list[Any], root: Path) -> Iterator[tuple[Any, dict[str, np.ndarray]]]:
    """Every calculation with the arrays of all its realizations, which are divided into blocks of `samples`."""
    for config, blocks in groupby(configs, lambda c: replace(c, samples=replace(c.samples, first=0, count=0))):
        arrays = [Run.of(block, root).load_arrays() for block in blocks]
        yield config, {name: np.concatenate([a[name] for a in arrays]) for name in arrays[0]}


def points(configs: list[Sweep], root: Path) -> Iterator[tuple[Sweep, dict[str, Any], dict[str, np.ndarray]]]:
    """Settings, common columns of the tables and results of all realizations for every field of the sweeps."""
    for config, arrays in joined(configs, root):
        for i, g in enumerate(config.fields):
            at = {name: array[:, i] for name, array in arrays.items()}
            columns = {"N": config.samples.N, "g": g, "n_samples": len(at["E_GCS"])}
            columns |= {f"{name.lower()}_at_cap": 1.0 - at[f"converged_{name}"].mean() for name in ("CS", "GCS")}
            yield config, columns, at


def average(**values: np.ndarray) -> dict[str, float]:
    """Mean over the realizations and its standard error."""
    return {f"{name}{tail}": f(x) for name, x in values.items() for tail, f in (("", np.mean), ("_se", sem))}


def energies(configs: list[Sweep], root: Path) -> Iterator[dict[str, Any]]:
    """Fig. 1: errors relative to the width of the spectrum, and the gain of the pair phases (inset)."""
    for config, columns, at in points(configs, root):
        N, g = columns["N"], columns["g"]
        if config.exact:
            width = at["highest"] - at["E_ED"]
            for method in METHODS:
                error = at[f"E_{method}"] - at["E_ED"]
                eps = error.mean() / width.mean()
                yield {"panel": "main", "method": method, **columns, **average(E_per_spin=at[f"E_{method}"] / N)} | {
                    "eps": eps,
                    "eps_se": sem(error - eps * width) / width.mean(),
                }
        if g in GAIN_FIELDS:
            gain = (at["E_CS"] - at["E_GCS"]) / N
            yield {"panel": "inset_scaling", "method": "CS_minus_GCS", **columns} | {
                "dE_cs_gcs_per_spin": gain.mean(),
                "dE_cs_gcs_se": sem(gain),
                "pt2_per_spin": (N - 1) / N / (8 * g),  # second-order perturbation theory in the couplings
            }


def susceptibilities(configs: list[Sweep], root: Path) -> Iterator[dict[str, Any]]:
    """Fig. 2: comparison with exact results, and larger systems near the transitions."""
    for config, columns, at in points(configs, root):
        if config.exact or columns["g"] in ZOOM_FIELDS:
            panel, methods = ("left_ed_compare", METHODS) if config.exact else ("right_zoom", METHODS[1:])
            for method in methods:
                chi = at[f"chi_{method}"]
                values = average(chi_sg=chi, chi_sg_per_N=chi / columns["N"])
                yield {"panel": panel, "method": method, **columns, **values}


def fit_profile(S2: np.ndarray, N: int) -> dict[str, float]:
    """Fit of Eq. (6) to the mean over the realizations (rows of `S2`), weighted with its standard errors."""
    sizes = subsystem_sizes(N)
    mean, error = S2.mean(axis=0), np.maximum(sem(S2), 1e-6)

    def fit(log_B):
        shape = figures_qsk.entropy_profile(sizes, N, 1.0, np.exp(log_B)[..., None]) / error
        C = shape @ (mean / error) / np.sum(shape**2, axis=-1)
        return C, np.sum((mean / error - C[..., None] * shape) ** 2, axis=-1)

    grid = np.linspace(np.log(1e-7), np.log(1e4), 256)
    best = np.clip(np.argmin(fit(grid)[1]), 1, len(grid) - 2)
    log_B = minimize_scalar(lambda x: fit(x)[1], bounds=(grid[best - 1], grid[best + 1]), method="bounded").x
    C, B = float(fit(log_B)[0]), float(np.exp(log_B))
    deviation = mean - figures_qsk.entropy_profile(sizes, N, C, B)
    return {"C": C, "A_fit": C * N / B, "B_fit": B, "fit_rmse": np.sqrt(np.mean(deviation**2))}


def slope(S2: np.ndarray, N: int) -> dict[str, float]:
    """The fit with a jackknife error of the slope C, from up to 25 groups of realizations."""
    groups = np.array_split(np.arange(len(S2)), min(len(S2), 25))
    left_out = [fit_profile(np.delete(S2, group, axis=0), N)["C"] for group in groups]
    fit = fit_profile(S2, N)
    return {"C_bits": fit.pop("C"), "C_se": np.sqrt(len(groups) - 1) * np.std(left_out), **fit}


def profiles(configs: list[Sweep | GraphStates], root: Path) -> Iterator[dict[str, Any]]:
    """Fig. 3: entropies of $L$ spins at g = 1 and for graph states. $L$ and $N - L$ spins have the same entropy."""
    names = {0.5: "WGS_GOE_1over2N", 1.0: "WGS_text_1overN"}
    for config, arrays in joined(configs, root):
        graph, N, S2 = isinstance(config, GraphStates), config.samples.N, arrays["S2"]
        S2 = S2 if graph else S2[:, config.fields.index(1.0)]
        fit = fit_profile(S2, N)
        half = {0: np.zeros(len(S2))} | dict(zip(subsystem_sizes(N).tolist(), S2.T))
        for L in sorted({*half, *(N - size for size in half)}):
            values = half[min(L, N - L)]
            yield {"ensemble": names[config.variance] if graph else "QSK_GCS_g1", "N": N, "L": L} | {
                "S2_bits": values.mean(),
                "S2_se": sem(values),
                "S2_fit": float(figures_qsk.entropy_profile(L, N, fit["C"], fit["B_fit"])),
                "C_fit": fit["C"],
                "B_fit": fit["B_fit"],
                "n_samples": len(S2),
            }


def slopes(configs: list[Sweep], root: Path) -> Iterator[dict[str, Any]]:
    """Fig. 4."""
    for _, columns, at in points(configs, root):
        mean = at["S2"].mean(axis=0)
        yield columns | slope(at["S2"], columns["N"]) | {"S2_1": mean[0], "S2_half": mean[-1]}


def longitudinal_fields(configs: list[Sweep], root: Path) -> Iterator[dict[str, Any]]:
    """Figs. 5 and 6."""
    for config, columns, at in points(configs, root):
        columns |= {"h": config.samples.h}
        if config.exact:
            for method in METHODS:
                values = average(chi_sg_per_N=at[f"chi_{method}"] / columns["N"], M_x=at[f"Mx_{method}"])
                yield {"panel": "figS1_Mx", "method": method, **columns, **values}
        else:
            values = average(chi_sg_per_N=at["chi_GCS"] / columns["N"])
            yield {"panel": "fig5_finite_h", "method": "GCS", **columns, **values, **slope(at["S2"], columns["N"])}


def thermal(configs: list[Thermal], root: Path) -> Iterator[dict[str, Any]]:
    for config, arrays in joined(configs, root):
        N = config.samples.N
        for name, method in {"ThermalED": "ED", "ThermalChartB": "GCS", "ThermalCS": "CS"}.items():
            for i, T in enumerate(TEMPERATURES):
                F, S, chi = (arrays[f"{quantity}_{method}"][:, i] for quantity in ("F", "S", "chi"))
                columns = {"N": N, "g": config.g, "T": T, "method": name, "n_samples": len(F)}
                yield columns | average(F_per_spin=F / N, S_per_spin=S / N, chi_sg=chi) | {
                    "F_minus_FED_min": np.min(F - arrays["F_ED"][:, i]) / N,
                    "n_at_step_cap": 0 if method == "ED" else np.sum(~arrays[f"converged_{method}"][:, i].astype(bool)),
                }


TABLES = {
    "fig1_energy": energies,
    "fig2_chi_sg": susceptibilities,
    "fig3_entropy": profiles,
    "fig4_C_vs_g": slopes,
    "fig5_finite_h": longitudinal_fields,
    "thermal_qsk": thermal,
}


# --- Command line ---


def blocks(N: int, count: int, size: int, h: float = 0.0) -> list[Samples]:
    """`count` realizations in blocks of `size`."""
    return [Samples(N, first, min(size, count - first), h) for first in range(0, count, size)]


def grid(large: bool) -> dict[str, list[Config]]:
    """Calculations behind every table."""
    realizations = {8: 64, 12: 64, 16: 32, 20: 32, 30: 24, 32: 24, 50: 16}

    def sweeps(sizes, fields, block=None, **options):
        solver = {"max_steps": 1000, "tol": 5e-5} | options
        return [
            Sweep(samples=samples, fields=fields, **solver)
            for N in sizes
            for samples in blocks(N, 1000 if large else realizations[N], block or 800 // N)
        ]

    converged = {"max_steps": 5000, "tol": 1e-6, "cs_starts": 8, "two_starts": True}
    exact = sweeps((8, 12, 16) if large else (8, 12), EXACT_FIELDS, exact=True, **converged)
    if large:
        exact += sweeps((22,), EXACT_FIELDS, block=2, exact=True, **converged)
    gain = sweeps((32, 64) if large else (16, 32), GAIN_FIELDS)
    zoom = sweeps((20,), ZOOM_FIELDS)
    entropy = {N: sweeps((N,), ENTROPY_FIELDS, mc_samples=16384) for N in ((30, 50, 100, 200) if large else (30, 50))}
    graphs = [
        GraphStates(samples, variance, mc_samples=8192)
        for variance in (0.5, 1.0)
        for N in (50, 100, 150, 200)
        for samples in blocks(N, 1000 if large else 24, 100 if large else 24)
    ]
    if large:  # as in Fig. 5
        N, count, widths, fields = 150, 100, range(11), tuple(i / 10 for i in range(31))
    else:
        N, count, widths, fields = 50, 8, (0, 2, 5, 10), (0.0, 0.3, 0.6, 1.0, 1.25, 1.45, 1.6, 1.8, 2.0, 2.4, 3.0)
    disordered = [
        Sweep(samples=samples, fields=fields, max_steps=1000, tol=5e-5, mc_samples=16384)
        for h in widths
        for samples in blocks(N, count, 5 if large else count, h / 10)
    ]
    every_entropy = list(chain.from_iterable(entropy.values()))
    return {
        "fig1_energy": exact + gain + entropy[100 if large else 50],
        "fig2_chi_sg": exact + zoom + [c for N, group in entropy.items() if N != 30 for c in group],
        "fig3_entropy": every_entropy + graphs,
        "fig4_C_vs_g": every_entropy,
        "fig5_finite_h": exact + disordered,
        "thermal_qsk": [Thermal(s, g) for g in (0.5, 1.2) for s in blocks(8, 64 if large else 24, 8)],
    }


def collect(calculations: dict[str, list[Config]], folder: Path, root: Path) -> None:
    for name, configs in finished(calculations, root):
        rows = list(TABLES[name](configs, root))
        write_rows(folder / f"{name}.csv", rows, columns=list(dict.fromkeys(chain.from_iterable(rows))))


@plotting.style()
def plot(folder: Path, assets: Path) -> None:
    tables = {name: pd.read_csv(path) for name in TABLES if (path := folder / f"{name}.csv").exists()}
    for name, figure in figures_qsk.draw(figures_qsk.FILES | figures_qsk.PICTURES, tables):
        pdf = folder / f"{name}.pdf" if name in figures_qsk.FILES else None
        webp = assets / f"repro_{name}.webp" if name in figures_qsk.PICTURES else None
        plotting.savefig(figure, pdf, webp=webp, close=True)


if __name__ == "__main__":
    parser = ArgumentParser(add_help=False)
    parser.add_argument("--cluster", action="store_true")
    options, others = parser.parse_known_args()
    calculations = grid(options.cluster)
    folder, assets = (HERE, ASSETS) if options.cluster else (RUNS / "small", RUNS / "small")
    collector, plotter = partial(collect, calculations, folder), partial(plot, folder, assets)
    sweep_cli(calculations, compute, collector, RUNS, plot=plotter, argv=others)
