"""Tests for `gaussianx.models.ising` (open Ising chain Gibbs & Rényi-2 exact references)."""

import os
from pathlib import Path
import tempfile

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gaussianx.gaussian import fermions
from gaussianx.models import ising


def _spin_matrices(L: int, J: float, h: float) -> dict[str, jax.Array]:
    """Dense 2^L spin-basis operators for small-L cross-checks only."""
    states = jnp.arange(2**L)[:, None]
    z = 1 - 2 * (states >> jnp.arange(L) & 1)
    mx = jnp.zeros((2**L, 2**L)).at[states, states ^ (1 << jnp.arange(L))].add(1 / L)
    zz = jnp.diag((z[:, 1:] * z[:, :-1]).mean(-1))
    return {
        "H": -h * L * mx - J * (L - 1) * zz,
        "mx": mx,
        "zz": zz,
        "parity": jnp.eye(2**L)[::-1],
    }


def _diag_expect(vectors: jax.Array, op: jax.Array) -> jax.Array:
    return jnp.einsum("in,ij,jn->n", vectors, op, vectors)


def test_open_ising_chain_pytree_validation_and_renyi_guard():
    """OpenIsingChain is a valid frozen JAX PyTree with clear L guards."""
    with jax.enable_x64():
        chain = ising.OpenIsingChain(8, J=1.2, h=0.8)
        leaves, treedef = jax.tree.flatten(chain)
        rebuilt = jax.tree.unflatten(treedef, leaves)
        assert rebuilt.L == 8
        np.testing.assert_allclose(rebuilt.J, 1.2, atol=0.0)
        np.testing.assert_allclose(rebuilt.h, 0.8, atol=0.0)

        # jit and vmap over couplings
        hs = jnp.array([0.5, 1.0, 1.5])
        batched = jax.jit(
            jax.vmap(lambda h: ising.gibbs_observables(ising.OpenIsingChain(8, 1.0, h), 1.5)["energy"])
        )(hs)
        assert batched.shape == (3,)
        assert bool(jnp.all(jnp.isfinite(batched)))

        # Equinox leaf serialization round-trip
        chain_arr = ising.OpenIsingChain(8, J=jnp.asarray(1.2), h=jnp.asarray(0.8))
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "ising.eqx")
            eqx.tree_serialise_leaves(path, chain_arr)
            restored = eqx.tree_deserialise_leaves(path, chain_arr)
            assert restored.L == 8
            np.testing.assert_allclose(restored.J, 1.2, atol=0.0)
            np.testing.assert_allclose(restored.h, 0.8, atol=0.0)

        # Validation guards
        for bad_L in (0, 1, -4, True):
            with pytest.raises(ValueError, match="L >= 2"):
                ising.OpenIsingChain(bad_L)  # type: ignore[arg-type]

        big = ising.OpenIsingChain(ising.MAX_RENYI2_L + 1)
        with pytest.raises(ValueError, match="L <= 16"):
            ising.renyi2_observables(big, 1.0)
        with pytest.raises(ValueError, match="L <= 16"):
            ising.renyi2_lbfgs_free_energy(big, 1.0)
        with pytest.raises(ValueError, match="L <= 16"):
            ising.mode_spectrum(big)


@pytest.mark.parametrize("L", [8, 16, 64])
def test_zero_ed_temperature_limits_and_critical_ground_energy(L: int):
    """Exact T=0 (bipartite_ground_state + critical closed form) and T=∞ limits with zero ED."""
    with jax.enable_x64():
        # Critical chain J = h = 1.0 (and scaled criticality J = h = 1.7)
        for J in (1.0, 1.7):
            chain = ising.OpenIsingChain(L, J=J, h=J)
            res = ising.gibbs_observables(chain, jnp.array([0.0, jnp.inf]))

            # T = ∞ (β = 0)
            np.testing.assert_allclose(res["energy"][0], 0.0, atol=1e-15)
            np.testing.assert_allclose(res["mx"][0], 0.0, atol=1e-15)
            np.testing.assert_allclose(res["zz"][0], 0.0, atol=1e-15)
            np.testing.assert_allclose(res["entropy"][0], jnp.log(2.0), atol=1e-15)
            np.testing.assert_allclose(res["renyi2"][0], jnp.log(2.0), atol=1e-15)
            np.testing.assert_allclose(res["heat_capacity"][0], 0.0, atol=1e-15)
            assert bool(jnp.isneginf(res["free_energy"][0]))

            # T = 0 (β = ∞) against bipartite_ground_state polar factor
            gamma_m = fermions.bipartite_ground_state(chain.coupling_matrix())
            cross = gamma_m[:L, L:]
            mx_polar = -jnp.diag(cross).mean()
            zz_polar = jnp.diag(cross, k=-1).mean()
            e_polar = -J * mx_polar - J * (L - 1) / L * zz_polar

            np.testing.assert_allclose(res["mx"][1], mx_polar, atol=1e-14)
            np.testing.assert_allclose(res["zz"][1], zz_polar, atol=1e-14)
            np.testing.assert_allclose(res["energy"][1], e_polar, atol=1e-14)
            np.testing.assert_allclose(res["free_energy"][1], e_polar, atol=1e-14)
            np.testing.assert_allclose(res["entropy"][1], 0.0, atol=1e-15)
            np.testing.assert_allclose(res["renyi2"][1], 0.0, atol=1e-15)
            np.testing.assert_allclose(res["heat_capacity"][1], 0.0, atol=1e-15)

            # Critical analytic ground-state energy J(1 - csc[π/(4L+2)]) / L
            e_analytic = J * (1.0 - 1.0 / jnp.sin(jnp.pi / (4 * L + 2))) / L
            np.testing.assert_allclose(
                ising.critical_ground_energy(L, J), e_analytic, atol=1e-15
            )
            np.testing.assert_allclose(res["energy"][1], e_analytic, atol=1e-14)

        # Off-critical chain polar-factor check (J != h)
        chain_off = ising.OpenIsingChain(L, J=1.0, h=0.7)
        gs = ising.gibbs_observables(chain_off, jnp.inf)
        cross_off = fermions.bipartite_ground_state(chain_off.coupling_matrix())[:L, L:]
        mx_off = -jnp.diag(cross_off).mean()
        zz_off = jnp.diag(cross_off, k=-1).mean()
        np.testing.assert_allclose(gs["mx"], mx_off, atol=1e-14)
        np.testing.assert_allclose(gs["zz"], zz_off, atol=1e-14)
        np.testing.assert_allclose(
            gs["energy"], -0.7 * mx_off - 1.0 * (L - 1) / L * zz_off, atol=1e-14
        )


@pytest.mark.parametrize("L", [8, 16, 64])
def test_thermodynamic_ad_identities(L: int):
    """Verify e(β)=∂_β(β f), c_V=-β² ∂_β e, f=e-s/β, and Hellmann–Feynman ∂f/∂(J,h) via jax.grad."""
    with jax.enable_x64():
        chain = ising.OpenIsingChain(L, J=1.1, h=0.85)
        betas = jnp.array([0.2, 0.7, 1.5, 4.0, 12.0])
        obs = ising.gibbs_observables(chain, betas)

        # 1. e(β) = ∂_β(β f(β)) via jax.grad
        e_from_bf = jax.vmap(
            jax.grad(lambda b: b * ising.gibbs_observables(chain, b)["free_energy"])
        )(betas)
        np.testing.assert_allclose(e_from_bf, obs["energy"], atol=1e-14)

        # 2. e(β) = -(1/L) ∂_β ln Z(β) via jax.grad
        e_from_logz = -jax.vmap(
            jax.grad(lambda b: ising.gibbs_log_partition(chain, b))
        )(betas) / L
        np.testing.assert_allclose(e_from_logz, obs["energy"], atol=1e-14)

        # 3. c_V(β) = -β² ∂_β e(β) via jax.grad
        de_dbeta = jax.vmap(
            jax.grad(lambda b: ising.gibbs_observables(chain, b)["energy"])
        )(betas)
        np.testing.assert_allclose(-(betas**2) * de_dbeta, obs["heat_capacity"], atol=1e-13)

        # 4. Free energy identity f = e - s / β and Hamiltonian energy identity
        np.testing.assert_allclose(
            obs["free_energy"], obs["energy"] - obs["entropy"] / betas, atol=1e-14
        )
        np.testing.assert_allclose(
            obs["energy"],
            -chain.h * obs["mx"] - chain.J * (L - 1) / L * obs["zz"],
            atol=1e-14,
        )

        # 5. Hellmann–Feynman AD w.r.t. OpenIsingChain leaves (J, h)
        def free_energy_fn(c, b):
            return ising.gibbs_observables(c, b)["free_energy"]

        grad_chain = jax.vmap(jax.grad(free_energy_fn, argnums=0), in_axes=(None, 0))(
            chain, betas
        )
        np.testing.assert_allclose(grad_chain.h, -obs["mx"], atol=1e-13)
        np.testing.assert_allclose(grad_chain.J, -((L - 1) / L) * obs["zz"], atol=1e-13)

        # 6. Entropy ordering: 0 <= s_2 <= s <= ln 2 and monotone decreasing energy
        assert bool(jnp.all(obs["renyi2"] >= 0.0))
        assert bool(jnp.all(obs["renyi2"] <= obs["entropy"] + 1e-15))
        assert bool(jnp.all(obs["entropy"] <= jnp.log(2.0) + 1e-15))
        assert bool(jnp.all(jnp.diff(obs["energy"]) < 0.0))


@pytest.mark.parametrize("L", [8, 16, 64])
def test_matched_gibbs_beta_and_gibbs_at_energy_roundtrip(L: int):
    """matched_gibbs_beta and gibbs_at_energy invert e(β) to < 1e-12 (scalar, batched, AD)."""
    with jax.enable_x64():
        chain = ising.OpenIsingChain(L, J=1.0, h=0.9)
        betas = jnp.array([0.0, 0.1, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, jnp.inf])
        ref = ising.gibbs_observables(chain, betas)

        beta_rec = ising.matched_gibbs_beta(chain, ref["energy"])
        assert float(beta_rec[0]) == 0.0
        assert bool(jnp.isposinf(beta_rec[-1]))
        np.testing.assert_allclose(beta_rec[1:-1], betas[1:-1], rtol=1e-12, atol=1e-12)

        obs_rec = ising.gibbs_at_energy(chain, ref["energy"])
        for key in ("energy", "mx", "zz", "entropy", "renyi2", "heat_capacity"):
            np.testing.assert_allclose(obs_rec[key], ref[key], rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(
            obs_rec["free_energy"][1:], ref["free_energy"][1:], rtol=1e-12, atol=1e-12
        )
        assert bool(jnp.isneginf(obs_rec["free_energy"][0]))

        # Scalar input round-trip & implicit differentiation dβ/de = 1 / (de/dβ)
        b0 = jnp.asarray(1.35)
        e0 = ising.gibbs_observables(chain, b0)["energy"]
        b_scalar = ising.matched_gibbs_beta(chain, e0)
        assert b_scalar.shape == ()
        np.testing.assert_allclose(b_scalar, b0, atol=1e-13)
        db_de = jax.grad(lambda e: ising.matched_gibbs_beta(chain, e))(e0)
        de_db = jax.grad(lambda b: ising.gibbs_observables(chain, b)["energy"])(b0)
        np.testing.assert_allclose(db_de * de_db, 1.0, atol=1e-11)

        # Out-of-range clipping vs NaN behavior
        e_gs = ref["energy"][-1]
        assert bool(jnp.isposinf(ising.matched_gibbs_beta(chain, e_gs - 1e-3, clip=True)))
        assert float(ising.matched_gibbs_beta(chain, 1e-3, clip=True)) == 0.0
        assert bool(jnp.isnan(ising.matched_gibbs_beta(chain, e_gs - 1e-3, clip=False)))
        assert bool(jnp.isnan(ising.matched_gibbs_beta(chain, 1e-3, clip=False)))


def test_full_trace_vs_even_parity_splitting():
    """Verify even-parity energy against projected 2^L spin trace (small L) and large-L stability."""
    with jax.enable_x64():
        # Small-L exact 2^L spin-matrix checks including negative h on odd L
        for L, J, h in ((4, 1.0, 1.0), (8, 1.0, 1.0), (5, 1.0, 0.7), (5, 1.0, -0.8)):
            chain = ising.OpenIsingChain(L, J=J, h=h)
            betas = jnp.array([0.2, 0.8, 1.5, 3.0, 6.0])
            ops = _spin_matrices(L, J, h)
            levels, vectors = jnp.linalg.eigh(ops["H"])
            boltzmann = jax.nn.softmax(-betas[:, None] * levels, axis=-1)

            # Full-trace Gibbs match against spin trace
            g = ising.gibbs_observables(chain, betas)
            np.testing.assert_allclose(g["energy"], (boltzmann @ levels) / L, atol=1e-14)
            np.testing.assert_allclose(
                g["mx"], boltzmann @ _diag_expect(vectors, ops["mx"]), atol=1e-14
            )
            np.testing.assert_allclose(
                g["zz"], boltzmann @ _diag_expect(vectors, ops["zz"]), atol=1e-14
            )

            # Even-parity projected spin trace match
            projected = boltzmann * (1.0 + _diag_expect(vectors, ops["parity"]))
            e_even_ed = (projected @ levels) / projected.sum(-1) / L
            e_even_mode = ising.even_parity_energy(chain, betas)
            np.testing.assert_allclose(e_even_mode, e_even_ed, atol=1e-14)

            if h > 0:
                assert bool(jnp.all(e_even_mode < g["energy"]))

        # Documented L=8, J=h=1 splitting at β=1.5 is ≈ 0.0253 below full trace
        c8 = ising.OpenIsingChain(8, 1.0, 1.0)
        split_15 = float(
            ising.gibbs_observables(c8, 1.5)["energy"] - ising.even_parity_energy(c8, 1.5)
        )
        assert abs(split_15 - 0.0253) < 2e-4

        # Large-L (L=64, zero ED) overflow-free stability up to β = 1000 and ∞
        c64 = ising.OpenIsingChain(64, 1.0, 1.0)
        betas_big = jnp.array([0.0, 0.5, 1.5, 10.0, 100.0, 1000.0, jnp.inf])
        e_full = ising.gibbs_observables(c64, betas_big)["energy"]
        e_even = ising.even_parity_energy(c64, betas_big)
        assert bool(jnp.all(jnp.isfinite(e_even)))
        np.testing.assert_allclose(e_even[0], 0.0, atol=1e-15)
        np.testing.assert_allclose(e_even[-1], e_full[-1], atol=1e-14)
        assert bool(jnp.all(e_even <= e_full + 1e-15))


@pytest.mark.parametrize("L", [4, 8])
def test_renyi2_properties_threshold_and_entropy_inequality(L: int):
    """Verify Rényi-2 exactness vs spin ED & L-BFGS, threshold β_R*, and S₂^Rényi ≥ S₂^Gibbs."""
    with jax.enable_x64():
        chain = ising.OpenIsingChain(L, J=1.0, h=1.0)
        ops = _spin_matrices(L, 1.0, 1.0)
        levels, vectors = jnp.linalg.eigh(ops["H"])

        # 1. Exact agreement with (E_c - H)_+ in the 2^L spin eigenbasis
        beta_fin = jnp.array([0.2, 0.5, 1.0, 2.0, 4.0])
        r = ising.renyi2_observables(chain, beta_fin)
        weights = jax.nn.relu(L * r["energy"][:, None] + 2.0 / beta_fin[:, None] - levels)
        weights = weights / weights.sum(-1, keepdims=True)
        np.testing.assert_allclose(r["energy"], (weights @ levels) / L, atol=1e-14)
        np.testing.assert_allclose(
            r["mx"], weights @ _diag_expect(vectors, ops["mx"]), atol=1e-14
        )
        np.testing.assert_allclose(
            r["zz"], weights @ _diag_expect(vectors, ops["zz"]), atol=1e-14
        )
        np.testing.assert_allclose(
            r["renyi2"], -jnp.log((weights**2).sum(-1)) / L, atol=1e-14
        )

        # 2. Exact agreement with unconstrained L-BFGS over all 2^L spectral weights
        checked = jnp.array([0.5, 1.0, 2.0, 4.0])
        lbfgs_res = ising.renyi2_lbfgs_free_energy(chain, checked, gtol=1e-11, max_steps=5000)
        assert bool(jnp.all(lbfgs_res.converged))
        assert float(lbfgs_res.gradient.max()) <= 1e-10
        r_checked = ising.renyi2_observables(chain, checked)
        np.testing.assert_allclose(r_checked["free_energy"], lbfgs_res.value, atol=1e-12)

        # 3. Ground-state threshold β_R* = 1 / s_min = 2 / ΔE
        beta_star = float(chain.renyi2_ground_threshold())
        np.testing.assert_allclose(2.0 / beta_star, levels[1] - levels[0], atol=1e-14)
        if L == 8:
            assert abs(beta_star - 5.418976) < 1e-5

        above = ising.renyi2_observables(chain, jnp.array([beta_star + 1e-3, jnp.inf]))
        gs = ising.gibbs_observables(chain, jnp.inf)
        assert np.array_equal(np.asarray(above["support"]), np.array([1, 1]))
        np.testing.assert_allclose(above["renyi2"], 0.0, atol=1e-15)
        np.testing.assert_allclose(above["energy"], gs["energy"], atol=1e-14)
        np.testing.assert_allclose(above["mx"], gs["mx"], atol=1e-14)
        np.testing.assert_allclose(above["zz"], gs["zz"], atol=1e-14)

        below = ising.renyi2_observables(chain, jnp.array([0.5 * beta_star, beta_star - 1e-2]))
        assert bool(jnp.all(below["support"] >= 2))
        assert bool(jnp.all(below["renyi2"] > 0.0))

        # 4. Variational inequality S₂^Rényi >= S₂^Gibbs at matched energy density
        grid = jnp.concatenate(
            (jnp.linspace(0.0, beta_star + 1.0, 61), jnp.array([jnp.inf]))
        )
        r_grid = ising.renyi2_observables(chain, grid)
        g_matched = ising.gibbs_observables(chain, r_grid["beta_gibbs"])
        np.testing.assert_allclose(r_grid["energy"], g_matched["energy"], atol=1e-13)
        assert bool(jnp.all(r_grid["renyi2"] >= r_grid["renyi2_gibbs"] - 1e-14))
        interior = (grid > 0.0) & (grid < beta_star - 1e-6)
        assert bool(jnp.all(r_grid["renyi2"][interior] > r_grid["renyi2_gibbs"][interior]))

        # 5. Scalar input consistency
        r_scalar = ising.renyi2_observables(chain, 1.0)
        assert r_scalar["energy"].shape == ()
        np.testing.assert_allclose(r_scalar["energy"], r["energy"][2], atol=1e-15)
        np.testing.assert_allclose(r_scalar["renyi2"], r["renyi2"][2], atol=1e-15)


def test_committed_benchmark_csvs_reproduced():
    """Verify exact reproduction of benchmarks/ising/gibbs.csv and renyi.csv at L=8."""
    pd = pytest.importorskip("pandas")
    bench_dir = Path(__file__).resolve().parents[2] / "benchmarks" / "ising"
    gibbs_df = pd.read_csv(bench_dir / "gibbs.csv")
    renyi_df = pd.read_csv(bench_dir / "renyi.csv")

    with jax.enable_x64():
        chain = ising.OpenIsingChain(8, J=1.0, h=1.0)
        g = ising.gibbs_observables(chain, jnp.asarray(gibbs_df["beta"].to_numpy(float)))
        for col in ("energy", "mx", "zz", "entropy", "free_energy", "renyi2"):
            a = np.asarray(g[col], dtype=float)
            b = gibbs_df[col].to_numpy(float)
            assert np.array_equal(np.isposinf(a), np.isposinf(b))
            assert np.array_equal(np.isneginf(a), np.isneginf(b))
            fin = np.isfinite(a) & np.isfinite(b)
            np.testing.assert_allclose(a[fin], b[fin], rtol=1e-11, atol=1e-11)

        r = ising.renyi2_observables(
            chain, jnp.asarray(renyi_df["beta_r"].to_numpy(float))
        )
        for col in (
            "energy",
            "mx",
            "zz",
            "renyi2",
            "free_energy",
            "support",
            "beta_gibbs",
            "mx_gibbs",
            "zz_gibbs",
            "renyi2_gibbs",
        ):
            a = np.asarray(r[col], dtype=float)
            b = renyi_df[col].to_numpy(float)
            assert np.array_equal(np.isposinf(a), np.isposinf(b))
            assert np.array_equal(np.isneginf(a), np.isneginf(b))
            fin = np.isfinite(a) & np.isfinite(b)
            np.testing.assert_allclose(a[fin], b[fin], rtol=1e-11, atol=1e-11)
