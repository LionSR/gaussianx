"""Recompute the twelve-site canonical traces, with a two-particle check by default."""
from collections import defaultdict
from functools import lru_cache, partial
from math import ceil, comb
from pathlib import Path
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import xarray as xr

import gaussianx as ng
from gaussianx import experiment as ex
from gaussianx.models import hubbard_subspace as hs
from gaussianx.models import hubbard_thermal as ht
from gaussianx.observable import thermal
from gaussianx.operator.contraction import hamiltonian_matrix

from compare import HERE, L, METHODS, U, measurements


class Options(ex.Config):
    """Test two particles, or run the entire calculation with --full."""
    method: Literal["tdvp", "real20", "exchange", "ed", "all"] = "all"
    """The calculation to repeat."""
    full: bool = False
    """Include all particle sectors. The largest ED blocks need a high-memory node."""
    root: Path = ex.data_root("microscope-short-range")
    shard: tuple[int, int] = (0, 1)
    output: Path | None = None
    """Optional CSV path. By default compare the results with the stored canonical traces."""


class Sector(ex.Config):
    method: str
    particles: int
    temperatures: tuple[float, ...]
    mesh: tuple[float, ...] = ()
    down: int = 0
    momenta: tuple[int, ...] = ()
    part: int = 0
    parts: int = 1
    interaction: float = U
    periods: tuple[tuple[int, int], ...] = ((2, -2), (3, 3))


def grid(options):
    """Split only the large occupation sums and momentum blocks."""
    temperatures = tuple(sorted(set(measurements()["T"]), reverse=True))
    mesh = tuple(row["T"] for row in ex.read_rows(HERE / "mesh.csv", default=float))
    if not set(temperatures).issubset(mesh):
        raise ValueError("The imaginary-time mesh must include every measured temperature.")
    methods = METHODS if options.method == "all" else (options.method,)
    for method in methods:
        maximum = 2*L if method == "tdvp" else L
        counts = range(maximum+1) if options.full else (2,)
        for n in counts:
            point = Sector(method=method, particles=n, temperatures=temperatures)
            if method == "tdvp":
                yield ex.replace(point, mesh=mesh)
                continue
            populations = (n//2,) if method == "exchange" else range(n//2+1)
            for d in populations:
                dim = comb(L, d) * comb(L, n-d)
                if method == "ed":
                    momenta = tuple(range(L//2 + 1))
                    split = dim > 6000 * L * (2 if 2*d == n else 1)
                    groups = [(k,) for k in momenta] if split else [momenta]
                    for ks in groups:
                        yield ex.replace(point, down=d, momenta=ks)
                else:
                    parts = ceil(dim / 48000)
                    for part in range(parts):
                        yield ex.replace(point, down=d, part=part, parts=parts)


@lru_cache(maxsize=1)
def cell(periods, interaction):
    lattice = ng.lattice.PeriodicLattice.from_supercell(*periods)
    if lattice.n_sites != L or lattice.translation_order((1, 0)) != L:
        raise ValueError("The axial translation should generate all twelve sites.")
    H = ng.operator.Hubbard.triangular(lattice, U=interaction, t_prime=0.)
    sites = ht.Neighborhood.create(lattice, [(1, 0), (1, 1)])
    return lattice, H, sites, ht.FockOrbits.create(lattice, H)


def imaginary_time(cfg, H, sites, orbits):
    """Eq. (13). Preserve the original intermediate times of the integration."""
    masks, sizes = orbits.canonical(cfg.particles)
    (_, steps), counts = ng.dynamics.substeps(np.r_[0., 0.5 / np.array(cfg.mesh)], 1/32)

    def evaluate(x, w, count):
        return ht.gaussian_trace(H, x, w, steps, sites, counts=counts, higher=False)

    trace = thermal.host_trace(evaluate, masks, sizes, batch_size=32)
    indices = np.searchsorted(-np.array(cfg.mesh), -np.array(cfg.temperatures))
    return thermal.Trace(trace.log_z[indices], trace.moments[indices, :2])


@partial(jax.jit, static_argnames=("down", "up"))
def real_batch(H, masks, weights, bonds, beta, *, down, up):
    """Eq. (14) with the longitudinal spin products as density-density operators."""
    # The operator convention is (1/2) n^T V n. Average over all origins
    # and displacements in the shell before taking the spin difference.
    w = jax.nn.one_hot(bonds, L).mean(axis=-2) / L
    z = jnp.array([[1., -1.], [-1., 1.]])
    couplings = jax.vmap(lambda a: jnp.kron(z, a + a.T))(w)

    def term(pair):
        occ = (pair[:, None] >> jnp.arange(L)) & 1
        x = ng.vqs.SpinSlater.from_occupations(occ, down, up, dtype=H.hopping.dtype)
        basis = thermal.trajectory_basis(H, x, real=20, imag=0, real_dt=.05, substeps=4)
        spectrum = thermal.ProjectedSpectrum.from_branches(H, basis, rtol=1e-10, chunk_size=16)
        span = ng.vqs.GaussianSum(jnp.ones(21), basis)

        def observable(V):
            product = ng.operator.fermion_density_density_word(V)
            return hamiltonian_matrix(product, span, chunk_size=16, hermitian=True)[1]

        matrices = jnp.concatenate((spectrum.gram[None], jax.vmap(observable)(couplings)))
        return spectrum.term(matrices, thermal.log_boltzmann(spectrum.energies, beta))

    # Zero-weight padding still needs a valid pair of occupation masks.
    terms = jax.lax.map(term, jnp.where(weights[:, None] > 0, masks, masks[0]))
    error = jnp.max(jnp.abs(terms.moments[..., 0] - 1))
    trace = thermal.weighted_trace(
        terms.log_z, terms.moments[..., 1:], log_measure=jnp.log(weights.astype(float))[:, None]
    )
    return trace, error


def projected(cfg, H, sites, orbits, lattice, beta):
    down, up = cfg.down, cfg.particles - cfg.down
    masks, sizes = orbits.sector(down, up)
    masks, sizes = masks[cfg.part::cfg.parts], sizes[cfg.part::cfg.parts]
    if cfg.method == "real20":
        def batch(x, w, count):
            return real_batch(H, x, w, sites.bonds, beta, down=down, up=up)

        tr, err = thermal.host_trace(batch, masks, sizes, batch_size=8, combine_aux=jnp.maximum)
        if not err < 1e-5:
            raise ArithmeticError("The projected state lost normalization.")
        return tr

    # M = 0 or 1/2. GaussianX sums the projected terms with their spin multiplicities.
    translations = ng.lattice.translation_perms(lattice)
    edges = np.argwhere(np.triu(np.asarray(H.hopping) != 0, 1)).astype(np.int32)
    tr, _, err = hs.transition_batches(
        H, masks, sizes, translations, beta, particles=cfg.particles,
        grids=(hs.SnapshotGrid(real=0, imag=10, exchange=True),),
        exchange_bonds=edges, exchange_steps=5, imag_dt=.1, substeps=4,
        rtol=1e-10, batch_size=8, chunk_size=1,
    )
    if not err < 1e-8:
        raise ArithmeticError("The spin Casimir sum rule failed.")
    c = orbits.average_displacements(tr.moments[0, :, :L], translations)
    return thermal.Trace(tr.log_z[0], c[:, sites.bonds[:, 0]].mean(axis=-1))


def exact(cfg, H, sites, lattice, beta):
    """Diagonalize QuSpin blocks with the GaussianX adapter and retain every level."""
    from gaussianx import ed

    down, up = cfg.down, cfg.particles - cfg.down
    parities = (1, -1) if down == up and down > 0 else (None,)
    traces = []
    for k in cfg.momenta:
        for parity in parities:
            block = ed.to_quspin_hamiltonian(
                H, n_particles=(down, up), kblock=(lattice.translate((1, 0)), k),
                zblock=parity, dtype=np.complex128,
            )
            if not block.Ns:
                continue
            # The diagonal products are constant along each translation and spin-flip orbit.
            dn, u = np.split(ed.basis_occupations(block.basis), 2, axis=1)
            m = u - dn
            products = (m[:, None, :, None] * m[:, np.asarray(sites.bonds)]).mean(axis=(-2, -1))
            matrix = block.tocsr()
            if np.max(abs(matrix.data.imag), initial=0.) < 1e-12:
                matrix = matrix.real
            energies, vectors = np.linalg.eigh(matrix.toarray())
            test = np.linspace(0, len(energies)-1, min(33, len(energies)), dtype=int)
            residual = matrix @ vectors[:, test] - vectors[:, test] * energies[test]
            if not np.max(np.linalg.norm(residual, axis=0)) < 1e-9:
                raise ArithmeticError("A Hamiltonian eigenvector failed the residual check.")
            np.testing.assert_allclose(energies.mean(), matrix.diagonal().mean(), atol=1e-11, rtol=0.)
            np.testing.assert_allclose(energies @ energies / len(energies),
                                       np.vdot(matrix.data, matrix.data) / len(energies),
                                       atol=1e-9, rtol=0.)
            probability = np.abs(vectors)
            del vectors
            np.square(probability, out=probability)
            np.testing.assert_allclose(probability.sum(axis=0), 1., atol=1e-10, rtol=0.)
            tr = thermal.level_trace(energies, probability.T @ products, beta)
            del probability
            multiplicity = 1 if k in (0, L//2) else 2
            traces.append(thermal.Trace(tr.log_z + np.log(multiplicity), tr.moments))
    return thermal.weighted_trace(*(np.stack(a) for a in zip(*traces, strict=True)))


def compute(cfg, run):
    lattice, H, sites, orbits = cell(cfg.periods, cfg.interaction)
    beta = 1 / np.asarray(cfg.temperatures)
    if cfg.method == "tdvp":
        tr = imaginary_time(cfg, H, sites, orbits)
    else:
        beta = np.r_[0., beta]
        if cfg.particles == 0:
            tr = thermal.Trace(np.zeros_like(beta), np.zeros((len(beta), 2)))
        elif cfg.method == "ed":
            tr = exact(cfg, H, sites, lattice, beta)
        else:
            tr = projected(cfg, H, sites, orbits, lattice, beta)
        if cfg.method != "exchange" and cfg.down * 2 != cfg.particles:
            tr = thermal.Trace(tr.log_z + np.log(2.), tr.moments)
    if not all(np.isfinite(a).all() for a in tr):
        raise ArithmeticError("Nonfinite trace.")
    data = xr.Dataset(
        data_vars={
            "log_z": ("beta", np.asarray(tr.log_z), {"units": "1"}),
            "moments": (("beta", "d2"), np.asarray(tr.moments), {"units": "1"}),
        },
        coords={"beta": ("beta", beta, {"units": "1/t"}), "d2": [1, 2]},
        attrs={"method": cfg.method, "particles": cfg.particles, "U_over_t": cfg.interaction,
               "observable": "4 times spin product, averaged over bonds in each shell"},
    )
    ex.write_arrays(run.arrays_path, data)
    return dict(count=len(tr.log_z))


def collect(runs):
    """Sum unnormalized magnetic traces and apply particle-hole symmetry."""
    groups = defaultdict(list)
    for run, row in zip(runs, ex.records(runs), strict=True):
        groups[row["method"], row["particles"], tuple(row["temperatures"])].append(run.load_arrays())
    for (method, n, temperatures), arrays in groups.items():
        tr = thermal.weighted_trace(*[np.stack([a[key] for a in arrays])
                                      for key in ("log_z", "moments")])
        log_z, values = jax.device_get(tr)
        if method != "tdvp":
            np.testing.assert_allclose(log_z[0], np.log(comb(2*L, n)), atol=1e-9, rtol=0)
            np.testing.assert_allclose(values[0], 0., atol=1e-9, rtol=0)
            log_z, values = log_z[1:], values[1:]
        for T, log, (c10, c11) in zip(temperatures, log_z, values, strict=True):
            yield dict(method=method, T=T, particles=n, log_z=log, c10=c10, c11=c11)
            if method != "tdvp" and n < L:
                yield dict(method=method, T=T, particles=2*L-n, log_z=log-U*(L-n)/T, c10=c10, c11=c11)


def main(options: Options):
    if options.output and options.shard != (0, 1):
        raise ValueError("Export complete grids from an unsharded invocation.")
    with jax.enable_x64():
        runs = ex.sweep(grid(options), compute, root=options.root, shard=options.shard)
        if options.shard != (0, 1):
            return
        data = pd.DataFrame(collect(runs))
    keys = ["method", "particles", "T"]
    if options.output:
        ex.write_rows(options.output, data.sort_values(keys))
        return
    original = pd.read_csv(HERE / "canonical.csv.gz")
    methods = METHODS if options.method == "all" else (options.method,)
    for method in methods:
        frame = data[data.method == method]
        ref = original[original.method == method]
        if not options.full:
            ref = ref[ref.particles.isin([2] if method == "tdvp" else [2, 2*L-2])]
        values = ["log_z", "c10", "c11"]
        result = frame.set_index(keys)[values].sort_index()
        expected = ref.set_index(keys)[values].sort_index()
        pd.testing.assert_index_equal(result.index, expected.index)
        error = np.max(np.abs(result.to_numpy() - expected.to_numpy()))
        print(f"{method}   maximum absolute difference {error:.3g}")
        tolerance = 2e-6 if method in ("real20", "exchange") else 1e-8
        np.testing.assert_allclose(result, expected, rtol=0., atol=tolerance)


if __name__ == "__main__":
    ex.run_cli(Options, main)
