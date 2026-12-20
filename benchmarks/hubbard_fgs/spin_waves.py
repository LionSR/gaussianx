r"""Stationary spin density waves at the fillings of Fig. 6 of 2308.06700v1.

A collinear wave with wave vector 2 k_F = 2 pi n / L may be centred
on a site or on a bond. Both calculations minimize the same variational
energy. Neither uses a published ordinate as a stopping criterion.
"""

from functools import partial
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np

from gaussianx.experiment import Config, Run, run_cli, sweep, write_rows
from gaussianx.lattice import rectangular_hopping
from gaussianx.minimizers import minimize
from gaussianx.models import hubbard_fgs as hf
from gaussianx.operator import Hubbard
from gaussianx.vqs import FermionGaussian

OUT = Path(__file__).parent


class Rings(Config):
    L: int
    n: int
    couplings: tuple[int, ...] = tuple(range(12, 0, -1))
    steps: int = 10000
    tol: float = 1.0e-9
    transverse: bool = True


class Options(Config):
    root: Path = Path("runs/hubbard_waves")
    shard: tuple[int, int] | None = None


@partial(jax.jit, static_argnames=("L", "n"))
def waves(gs, offsets, steps, tol, *, L, n):
    h = rectangular_hopping((L,), pbc=True)

    def one(g):
        H = Hubbard(h, g)

        def trial(offset):
            x = hf.repulsive_hubbard_trial(
                h, (L,), n, g, 0, ansatz="collinear", offset=offset
            )
            s = minimize(H, x, tol=tol, max_steps=steps)
            p = s.value
            z = FermionGaussian(p.Gamma_f)
            a = hf.partial_particle_hole_state(z, (L,))
            obs = hf.hubbard_fgs_observables(a, h, -g)
            # Rotate the collinear axis into the transverse plane before
            # conjugating the down spins. The magnetization becomes an
            # on-site pair field multiplied by the bipartite sign.
            b = hf.partial_particle_hole_state(hf.align_spin_sz_zero(z), (L,))
            paired = hf.hubbard_fgs_observables(b, h, -g)
            field = jnp.diag(b.pairing_matrix[:L, L:])
            spectrum = jnp.abs(jnp.fft.fft(field)) / L
            k = L // 2 - n
            down = jnp.sum(p.down**2, axis=1)
            up = jnp.sum(p.up**2, axis=1)
            return dict(
                E=obs.energy_per_site,
                d=obs.double_occupancy,
                energy_check=s.objective - g * n - obs.energy_total,
                spin_rms=jnp.sqrt(jnp.mean((up - down) ** 2)),
                density_rms=jnp.std(down + up),
                pair_q_index=k,
                pair_amplitude=spectrum[k],
                pair_peak=spectrum.max(),
                pair_rms=jnp.sqrt(jnp.mean(jnp.abs(field) ** 2)),
                rotation_d=paired.double_occupancy - obs.double_occupancy,
                rotation_E=paired.energy_total - obs.energy_total,
                residual=s.residual,
                steps=s.steps,
                converged=s.converged,
            )

        return jax.vmap(trial)(offsets)

    return jax.lax.map(one, gs)


def compute(c: Rings, run: Run):
    if not c.transverse:
        raise ValueError("Both orientations are required to compare energies.")
    start = perf_counter()
    # At half filling the bond-centred cosine vanishes identically.
    offsets = [0.0] if 2 * c.n == c.L else [0.0, 0.5]
    a = jax.device_get(
        waves(
            jnp.asarray(c.couplings, dtype=float),
            jnp.asarray(offsets),
            c.steps,
            c.tol,
            L=c.L,
            n=c.n,
        )
    )
    np.testing.assert_allclose(a["rotation_E"], 0, atol=2e-10)
    np.testing.assert_allclose(a["rotation_d"], 0, atol=2e-12)
    np.testing.assert_allclose(a["pair_rms"], a["spin_rms"] / 2, atol=2e-12)
    np.testing.assert_allclose(a["energy_check"], 0, atol=2e-10)
    if not all(np.isfinite(v).all() for v in a.values()):
        raise ArithmeticError(f"Nonfinite result for {run.id}.")
    return dict(seconds=perf_counter() - start, converged=int(a["converged"].sum())), a


def collect(results):
    rows = []
    for run in results:
        c = run.load_config(Rings)
        a = run.load_arrays()
        for i, j in np.ndindex(a["E"].shape):
            rows.append(
                dict(
                    run=run.id,
                    L=c.L,
                    N_up=c.n,
                    U=-c.couplings[i],
                    offset=0.5 * j,
                    limit=c.steps,
                    tol=c.tol,
                    **{k: v[i, j] for k, v in a.items()},
                )
            )
    write_rows(OUT / "2308_06700_waves.csv", rows, lineterminator="\n")


def main(opts: Options):
    cases = [Rings(L, n) for L, n in ((40, 5), (60, 15), (40, 15), (60, 30))]
    with jax.enable_x64():
        results = sweep(cases, compute, root=opts.root, shard=opts.shard)
    if opts.shard is None:
        collect(results)


if __name__ == "__main__":
    run_cli(Options, main)
