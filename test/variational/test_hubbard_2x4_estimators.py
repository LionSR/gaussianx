"""Fast (< 30s) deterministic regression tests for Issue #20 (open 2x4 Hubbard exact-entropy estimators).

Covers:
1. Independent exact Fock ED reference (`gaussianx.fock` Lanczos vs Z2^3 block
   spectrum) & Gaussian `SpinSlater` (`T = 0`) / `CanonicalSpinSlater` (`T = 1`)
   variational bounds on the open 2x4 Hubbard lattice.
2. Paired frozen-snapshot agreement across all three exact-entropy estimators
   (joint covariance & connected-ket, collapsed `full_fock`, collapsed
   `down_marginal`), lossless down-configuration deduplication identity, and
   `stale_control` / threshold negative controls for the programmatic gate.
3. Exact 4-rung moving-node qualification probe on open 2x4 Hubbard (exact node
   `alpha = pi/2`, near-node `pi/2 - 1e-2`, regular `pi/3`) + strict
   `qualify_node_support` `ValueError` gate + finite-T `CanonicalSpinSlater`
   exact-entropy estimator check.
4. End-to-end damped natural-gradient (SR) update pipeline (`execute_regime`),
   256-draw validation observables (entropy, doublons, NN `<S_i^z S_j^z>`,
   directed same-spin obstruction & opposite-spin Wick violation), and
   `gaussianx.experiment` content-addressed `Config` / `Run` / `cache_or_run`.
"""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path
import sys

import jax
import jax.numpy as jnp
from numpy.testing import assert_allclose
import pytest

from gaussianx.experiment import cache_or_run


def _load_benchmark_module():
    mod_name = "_hubbard_2x4_benchmark_estimators"
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    script_path = (
        Path(__file__).resolve().parents[2]
        / "benchmarks"
        / "hubbard_2x4"
        / "benchmark_estimators.py"
    )
    if not script_path.exists():
        pytest.skip(
            f"Benchmark script not present in checkout: {script_path}",
            allow_module_level=True,
        )
    spec = importlib.util.spec_from_file_location(mod_name, script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


bm = _load_benchmark_module()


def test_exact_fock_reference_and_gaussian_baselines():
    """Verify exact open 2x4 Hubbard ED (`gaussianx.fock` Lanczos) and Gaussian variational bounds."""
    with jax.enable_x64():
        ref = bm.exact_hubbard_2x4_reference(4.0, T=1.0, include_full_spectrum=False)
        assert ref["dim"] == 4900
        t0_ref = ref["T0"]

        assert_allclose(t0_ref["energy"], -5.0125031527, atol=1e-8)
        assert 0.0 < t0_ref["doublon_density"] < 0.25
        assert t0_ref["nn_sz_sz"] < -0.05

        H = bm.open_2x4_hubbard(4.0)
        sl_ref, g0 = bm.solve_gaussian_baseline(H, 0.0)
        assert g0["entropy"] == 0.0
        assert g0["free_energy"] > t0_ref["free_energy"]
        assert g0["cov_dn_up_onsite"] == 0.0
        assert sl_ref.down.shape == (8, 4)

        # Verify finite-T CanonicalSpinSlater exact entropy and analytical observables
        can_ref = bm.vqs.CanonicalSpinSlater.thermal_fermi_sea(H.hopping, 4, 4, beta=1.0)
        g1 = bm._gaussian_reference_observables(can_ref, H, 1.0)
        assert g1["entropy"] > 4.0
        assert g1["free_energy"] > -7.5860758794
        assert g1["cov_dn_up_onsite"] == 0.0


def test_paired_three_estimator_agreement_dedup_and_negative_controls():
    """Verify 3-estimator paired agreement, dedup identity, and stale-control / gate negative controls."""
    with jax.enable_x64():
        H = bm.open_2x4_hubbard(4.0)
        base_ref, _ = bm.solve_gaussian_baseline(H, 0.0)
        _, make_params, probe_indices = bm.build_ansatz(base_ref, 0.0)
        assert probe_indices["changed_control"] != probe_indices["layer_angle"]
        params = make_params(101, b0_scale=0.08, bk_scale=0.08, a_scale=0.04)

        rep = bm.run_paired_snapshot_benchmark(
            H,
            base_ref,
            params,
            probe_indices,
            n_paired=64,
            max_paired=64,
            n_chunks=4,
            z_tol=4.5,
            seed=101,
        )
        assert rep["gate_passed"] is True
        assert rep["rejected_moves"] == 0
        assert rep["n_paired_used"] == 64

        ests = rep["estimators"]
        for name in (
            "joint_cov",
            "joint_conn_ket",
            "collapsed_full_fock",
            "collapsed_down_marginal",
        ):
            assert ests[name]["wall_time_s"] > 0.0
            assert ests[name]["peak_mem_mb"] > 0.0
            assert ests[name]["rejected_moves"] == 0
            assert abs(ests[name]["force_changed_control"]) > 1e-3
            assert abs(ests[name]["force_layer_angle"]) > 1e-3

        assert (
            ests["collapsed_down_marginal"]["max_force_var"]
            < ests["joint_cov"]["max_force_var"]
        )

        # Verify lossless down-configuration deduplication matches raw down_marginal to machine precision
        raw_samp = bm._jit_sample_joint(
            base_ref, params, jax.random.PRNGKey(77), n_samples=64
        )
        raw_fs = bm._down_fock_samples(raw_samp)
        dedup_samp = bm.dedup_down_samples(raw_samp.s_dn_idx, max_unique=64)
        r_raw = bm._jit_eval_dm(H, base_ref, params, raw_fs, stale_control=False)
        r_ded = bm._jit_eval_dm(H, base_ref, params, dedup_samp, stale_control=False)
        assert_allclose(r_ded.energy, r_raw.energy, atol=1e-13)
        assert_allclose(r_ded.force_flat, r_raw.force_flat, atol=1e-13)
        assert_allclose(r_ded.force_var, r_raw.force_var, atol=1e-13)

        # Negative control 1: stale_control=True corrupts down_marginal_energy when B_k is active
        p_strong = make_params(202, b0_scale=0.1, bk_scale=0.35, a_scale=0.05)
        st_strong = bm.ansatz_state(base_ref, p_strong)
        d0 = raw_samp.bits_dn[0]
        e_true = float(bm.down_marginal_energy(H, st_strong, d0, stale_control=False).real)
        e_stale = float(bm.down_marginal_energy(H, st_strong, d0, stale_control=True).real)
        assert abs(e_true - e_stale) > 0.1

        # Negative control 2: impossible z_tol trips the programmatic gate without extra XLA compile
        strict_rep = bm.run_paired_snapshot_benchmark(
            H,
            base_ref,
            p_strong,
            probe_indices,
            n_paired=64,
            max_paired=64,
            n_chunks=4,
            z_tol=0.0,
            seed=202,
        )
        assert strict_rep["gate_passed"] is False


def test_open_2x4_moving_node_probe_and_thermal_estimator_agreement():
    """Verify exact moving-node failure/recovery, strict qualification gate, and finite-T exact entropy."""
    with jax.enable_x64():
        probe = bm.run_moving_node_probe(
            U=4.0, n_samples=16, seed=42, near_delta=1.0e-2, run_qualify=True
        )
        cases = probe["cases"]

        exact = cases["exact_node"]
        assert_allclose(exact["exact_energy"], 0.0, atol=1e-14)
        assert_allclose(exact["exact_force"], 16.0, atol=1e-14)
        assert abs(exact["cov_force"]) < 1e-12
        assert_allclose(exact["collapsed_ff_force"], 8.0, atol=1e-11)
        assert_allclose(exact["conn_ket_force"], 16.0, atol=1e-11)
        assert_allclose(exact["collapsed_dm_force"], 16.0, atol=1e-11)
        assert exact["qualify_passed"] is False
        assert exact["qualify_strict_raised"] is True

        near = cases["near_node"]
        assert_allclose(near["collapsed_dm_energy"], near["exact_energy"], atol=1e-11)
        assert_allclose(near["collapsed_dm_force"], near["exact_force"], atol=1e-11)
        assert near["qualify_passed"] is False

        reg = cases["regular"]
        assert_allclose(reg["collapsed_dm_energy"], reg["exact_energy"], atol=1e-11)
        assert_allclose(reg["collapsed_dm_force"], reg["exact_force"], atol=1e-11)
        assert abs(reg["cov_force"] - reg["exact_force"]) < 4.0 * math.sqrt(
            max(reg["cov_force_var"], 1e-12) / 16.0
        )

        # Finite-T (T=1) CanonicalSpinSlater exact unitary entropy preservation & finite down_marginal energy
        H = bm.open_2x4_hubbard(4.0)
        _, G_rung_j, B0_zero = bm._make_rung_probe_objects()
        can_ref = bm.vqs.CanonicalSpinSlater.thermal_fermi_sea(H.hopping, 4, 4, beta=1.0)
        st_can = bm.vqs.NonGaussian(
            can_ref, bm.SpinControlledRotation(B_k=0.35 * G_rung_j, B_0=B0_zero)
        )
        assert_allclose(st_can.reference.entropy(), can_ref.entropy(), atol=1e-15)
        d0 = jnp.array([1, 0, 1, 0, 0, 1, 0, 1], dtype=jnp.int32)
        e_dm_0 = bm.down_marginal_energy(H, st_can, d0).real
        e_dm_stale = bm.down_marginal_energy(H, st_can, d0, stale_control=True).real
        assert bool(jnp.isfinite(e_dm_0)) and abs(float(e_dm_0 - e_dm_stale)) > 1e-2


def test_damped_sr_pipeline_observables_and_experiment_store(tmp_path):
    """Verify end-to-end damped SR updates, observables, and content-addressed `gaussianx.experiment` caching."""
    with jax.enable_x64():
        cfg = bm.RegimeConfig(
            U=4.0,
            T=0.0,
            n_paired=64,
            max_paired=64,
            n_chunks=4,
            z_tol=4.5,
            n_steps=4,
            n_train_samples=256,
            n_val_samples=256,
            seeds=(42,),
        )
        calls = {"n": 0}

        def _compute(_run):
            calls["n"] += 1
            return bm.execute_regime(cfg)

        run1 = cache_or_run(cfg, _compute, root=tmp_path)
        run2 = cache_or_run(cfg, _compute, root=tmp_path)
        assert run1.complete and run2.complete
        assert run1.id == run2.id
        assert calls["n"] == 1  # Content-addressed cache hit

        ts = run1.metrics["training"]["summary"]
        fin = run1.metrics["training"]["seeds"][0]["final"]

        assert ts["max_orthonormality_err"] < 1e-12
        assert ts["max_unitarity_err"] < 1e-12
        assert ts["final_entropy_mean"] == 0.0
        assert ts["final_objective_mean"] < ts["initial_objective_mean"]
        assert ts["final_objective_mean"] > ts["exact_objective"] - 4.0 * ts["final_objective_mc_se"]
        assert abs(fin["energy_dm_minus_joint"]) <= 4.5 * max(fin["energy_dm_minus_joint_se"], 1e-9)
        assert ts["final_max_offdiag_cov_dn_dn_exact"] <= 1e-14
        assert ts["final_cov_dn_up_onsite_mean"] < -1e-3
        assert 0.0 <= ts["final_doublon_mean"] <= 0.25
        assert fin["rejected_moves"] == 0
        assert run1.load_arrays()["trajectories"].shape == (1, 4)
