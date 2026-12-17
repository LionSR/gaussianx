"""End-to-end fixed-table Slater/Pfaffian VMC chain, control-changing, backflow, and rank-crossover benchmarks.

Addresses LionSR/gaussianx#30 and LionSR/gaussianx#86 by measuring:
1. Full Metropolis-Hastings VMC chains (batch of walkers inside ``jax.lax.scan``)
   comparing full ``fermix`` recomputation vs ``lrux`` incremental updates with
   periodic refactorization under ``jax.transfer_guard("disallow")``:
   - exact signed complex ratio verification (not ``|ratio|^2``),
   - compile time, XLA temporary/argument memory, steady-state wall time,
   - accepted and rejected proposals, periodic refresh cost,
   - accumulated inverse residual ``max |A A^{-1} - I|`` and amplitude drift,
   - autocorrelation time ``tau_int`` and effective samples per second (ESS/s).
2. Spinful Hubbard ``SpinControlledRotation`` chain alternating control-preserving
   up-spin hops (rank-1 ``lrux.det_lru``) and control-changing down-spin hops
   (rank-1 ``lrux`` on spin-down + exact ``R_up(d') W_up`` refresh + phase),
   alongside the ``stale_control`` negative control.
3. Global-backflow negative control quantifying both naive rank-1 cache error
   and full-rank ``lrux`` slowdown relative to direct ``fermix.det``.
4. Rank-``k`` crossover sweep (``k / K``) for ``det_lru`` and ``pf_lru`` in
   ``float64`` and ``complex128``.

Run identically on CPU or CUDA GPU (set ``JAX_PLATFORMS=cpu`` or ``cuda``):

    JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 python -B benchmarks/pfaffian/chain_benchmark.py
"""

from __future__ import annotations

import argparse
import csv
from importlib.metadata import version
from pathlib import Path
from statistics import median
from time import perf_counter

import jax
import jax.numpy as jnp
import lrux
import numpy as np
from numpy.testing import assert_allclose

import gaussianx as ng
from gaussianx.gaussian import fock_slater, low_rank, pfaffian


# ---------------------------------------------------------------------------
# Helpers: observables, autocorrelation time, XLA memory analysis, lattices
# ---------------------------------------------------------------------------


def _memory_mb(compiled) -> tuple[float, float]:
    """Return `(temp_mb, arg_out_mb)` from XLA compiled memory analysis when supported."""
    try:
        mem = compiled.memory_analysis()
    except Exception:
        return float("nan"), float("nan")
    if mem is None:
        return float("nan"), float("nan")
    temp_mb = getattr(mem, "temp_size_in_bytes", 0) / (1024.0 * 1024.0)
    arg_out_mb = (
        getattr(mem, "argument_size_in_bytes", 0) + getattr(mem, "output_size_in_bytes", 0)
    ) / (1024.0 * 1024.0)
    return float(temp_mb), float(arg_out_mb)


def _integrated_autocorr_time(series: np.ndarray) -> float:
    """Estimate integrated autocorrelation time `tau_int >= 1` for shape `(T, B)` chains."""
    # series: (T, B)
    x = np.asarray(series, dtype=np.float64)
    T, B = x.shape
    mean = np.mean(x)
    centered = x - mean
    var = float(np.mean(centered**2))
    if var < 1e-15 or T < 8:
        return 1.0
    max_lag = min(T // 4, 200)
    tau = 1.0
    for lag in range(1, max_lag + 1):
        cov = float(np.mean(centered[:-lag] * centered[lag:]))
        rho = cov / var
        if rho <= 0.0:
            break
        tau += 2.0 * rho
    return max(1.0, tau)


def _periodic_fermion_orbitals(n_modes: int, n_occ: int, dtype) -> jax.Array:
    """Ground-state Slater orbitals of a 1D periodic chain (with Peierls flux for complex128)."""
    h = np.zeros((n_modes, n_modes), dtype=dtype)
    hop = np.exp(1j * 0.37) if np.issubdtype(dtype, np.complexfloating) else 1.0
    for i in range(n_modes):
        j = (i + 1) % n_modes
        h[i, j] = -hop
        h[j, i] = -np.conj(hop)
        # Small smooth onsite modulation breaks exact k-degeneracies so Slater minors stay nonsingular.
        h[i, i] = 0.07 * np.cos(2.0 * np.pi * i / n_modes + 0.13)
    _, evecs = np.linalg.eigh(h)
    return jnp.asarray(evecs[:, :n_occ], dtype=dtype)


def _random_pairing_table(n_modes: int, dtype, seed: int) -> jax.Array:
    """Well-conditioned skew-symmetric pairing table `F^T = -F` for even Thouless VMC."""
    rng = np.random.default_rng(seed)
    mat = rng.standard_normal((n_modes, n_modes))
    if np.issubdtype(dtype, np.complexfloating):
        mat = (mat + 1j * rng.standard_normal((n_modes, n_modes))) / np.sqrt(2.0)
    skew = (mat - mat.T) / np.sqrt(2.0 * n_modes)
    return jnp.asarray(skew, dtype=dtype)


def _propose_single_hop(occ: jax.Array, n_modes: int, key: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Uniformly propose an occupied slot `s` and an unoccupied mode `m` (crossing hops allowed)."""
    n_occ = occ.shape[0]
    k1, k2 = jax.random.split(key)
    slot = jax.random.randint(k1, (), 0, n_occ, dtype=jnp.int32)
    occ_mask = jnp.zeros((n_modes,), dtype=jnp.bool_).at[occ].set(True)
    # Branchless uniform pick among the `n_modes - n_occ` empty modes via cumsum.
    n_empty = n_modes - n_occ
    target_rank = jax.random.randint(k2, (), 0, n_empty, dtype=jnp.int32)
    empty_ranks = jnp.cumsum((~occ_mask).astype(jnp.int32)) - 1
    new_mode = jnp.argmax((~occ_mask) & (empty_ranks == target_rank)).astype(jnp.int32)
    return slot, new_mode


def _nn_density_observable(occ: jax.Array, n_modes: int) -> jax.Array:
    """Nearest-neighbor density correlation `(1/n) sum_i n_i n_{i+1}` for autocorrelation tracking."""
    bits = jnp.zeros((n_modes,), dtype=jnp.float64).at[occ].set(1.0)
    return jnp.sum(bits * jnp.roll(bits, -1)) / float(occ.shape[0])


# ---------------------------------------------------------------------------
# Part 1: End-to-end fixed-table Slater and Pfaffian Metropolis-Hastings chains
# ---------------------------------------------------------------------------


def _build_chain_runners(
    table: jax.Array,
    *,
    n_modes: int,
    n_occ: int,
    pairing: bool,
    n_steps: int,
    refresh_every: int,
):
    """Build JIT-compiled Full-Fermix and lrux-incremental batched Metropolis chains."""
    init_cache = low_rank.init_pfaffian_cache if pairing else low_rank.init_slater_cache
    hop_ratio_fn = low_rank.pfaffian_hop_ratio if pairing else low_rank.slater_hop_ratio
    residual_fn = low_rank.pfaffian_inverse_residual if pairing else low_rank.slater_inverse_residual
    raw_val = pfaffian._fermix_pf if pairing else pfaffian._fermix_det

    def eval_canonical(occ: jax.Array) -> jax.Array:
        s_occ = jnp.sort(occ)
        minor = table[s_occ[:, None], s_occ[None, :]] if pairing else table[s_occ]
        return raw_val(minor, return_inv=False)

    # --- Full Fermix baseline ---
    def run_full(occ_init: jax.Array, keys_init: jax.Array):
        amps0 = jax.vmap(eval_canonical)(occ_init)
        zeros_i = jnp.zeros((occ_init.shape[0],), dtype=jnp.int32)

        def step_fn(carry, _):
            occ, amp, keys, acc_cnt, rej_cnt = carry
            split_keys = jax.vmap(lambda k: jax.random.split(k, 3))(keys)
            next_keys, prop_keys, acc_keys = (
                split_keys[:, 0],
                split_keys[:, 1],
                split_keys[:, 2],
            )
            slots, new_modes = jax.vmap(lambda o, k: _propose_single_hop(o, n_modes, k))(
                occ, prop_keys
            )
            cand_occ = jax.vmap(lambda o, s, m: o.at[s].set(m))(occ, slots, new_modes)
            cand_amp = jax.vmap(eval_canonical)(cand_occ)
            ratios = cand_amp / amp
            u = jax.vmap(lambda k: jax.random.uniform(k, (), dtype=jnp.float64))(acc_keys)
            accept = u < jnp.minimum(1.0, jnp.abs(ratios) ** 2)
            new_occ = jnp.where(accept[:, None], cand_occ, occ)
            new_amp = jnp.where(accept, cand_amp, amp)
            obs = jax.vmap(lambda o: _nn_density_observable(o, n_modes))(new_occ)
            new_carry = (
                new_occ,
                new_amp,
                next_keys,
                acc_cnt + accept.astype(jnp.int32),
                rej_cnt + (~accept).astype(jnp.int32),
            )
            return new_carry, (ratios, accept, obs)

        (occ_f, amp_f, _, acc_f, rej_f), (ratios_seq, acc_seq, obs_seq) = jax.lax.scan(
            step_fn, (occ_init, amps0, keys_init, zeros_i, zeros_i), None, length=n_steps
        )
        return occ_f, amp_f, acc_f, rej_f, ratios_seq, acc_seq, obs_seq

    # --- lrux incremental chain with block-nested periodic refresh (zero lax.cond inside inner scan) ---
    def run_lrux(occ_init: jax.Array, keys_init: jax.Array):
        cache0 = jax.vmap(lambda o: init_cache(table, o, sort_occ=True))(occ_init)
        zeros_i = jnp.zeros((occ_init.shape[0],), dtype=jnp.int32)
        zero_f = jnp.zeros((), dtype=jnp.float64)

        def inner_step(carry, _):
            cache, keys, acc_cnt, rej_cnt = carry
            split_keys = jax.vmap(lambda k: jax.random.split(k, 3))(keys)
            next_keys, prop_keys, acc_keys = (
                split_keys[:, 0],
                split_keys[:, 1],
                split_keys[:, 2],
            )
            slots, new_modes = jax.vmap(lambda o, k: _propose_single_hop(o, n_modes, k))(
                cache.occ, prop_keys
            )
            ratios, cand_cache = jax.vmap(
                lambda c, s, m: hop_ratio_fn(table, c, s, m, return_update=True)
            )(cache, slots, new_modes)
            u = jax.vmap(lambda k: jax.random.uniform(k, (), dtype=jnp.float64))(acc_keys)
            accept = u < jnp.minimum(1.0, jnp.abs(ratios) ** 2)

            accepted_cache = jax.tree.map(
                lambda new_x, old_x: jnp.where(
                    accept.reshape((accept.shape[0],) + (1,) * (new_x.ndim - 1)), new_x, old_x
                ),
                cand_cache,
                cache,
            )
            obs = jax.vmap(lambda o: _nn_density_observable(o, n_modes))(accepted_cache.occ)
            new_carry = (
                accepted_cache,
                next_keys,
                acc_cnt + accept.astype(jnp.int32),
                rej_cnt + (~accept).astype(jnp.int32),
            )
            return new_carry, (ratios, accept, obs)

        if refresh_every <= 0 or refresh_every > n_steps:
            (cache_f, _, acc_f, rej_f), (ratios_seq, acc_seq, obs_seq) = jax.lax.scan(
                inner_step, (cache0, keys_init, zeros_i, zeros_i), None, length=n_steps
            )
            final_res = jnp.max(jax.vmap(lambda x: residual_fn(table, x))(cache_f))
            return cache_f, acc_f, rej_f, zeros_i, final_res, zero_f, ratios_seq, acc_seq, obs_seq

        n_blocks = n_steps // refresh_every
        rem_steps = n_steps - n_blocks * refresh_every

        def outer_block(carry, _):
            cache, keys, acc_cnt, rej_cnt, ref_cnt, max_res_bef, max_res_aft = carry
            (cache_b, keys_b, acc_b, rej_b), outputs_b = jax.lax.scan(
                inner_step, (cache, keys, acc_cnt, rej_cnt), None, length=refresh_every
            )
            res_bef = jnp.max(jax.vmap(lambda x: residual_fn(table, x))(cache_b))
            cache_ref = jax.vmap(lambda o: init_cache(table, o, sort_occ=False))(cache_b.occ)
            res_aft = jnp.max(jax.vmap(lambda x: residual_fn(table, x))(cache_ref))
            return (
                cache_ref,
                keys_b,
                acc_b,
                rej_b,
                ref_cnt + 1,
                jnp.maximum(max_res_bef, res_bef),
                jnp.maximum(max_res_aft, res_aft),
            ), outputs_b

        (cache_f, keys_f, acc_f, rej_f, ref_f, res_bef, res_aft), (r_blk, a_blk, o_blk) = (
            jax.lax.scan(
                outer_block,
                (cache0, keys_init, zeros_i, zeros_i, zeros_i, zero_f, zero_f),
                None,
                length=n_blocks,
            )
        )
        ratios_seq = r_blk.reshape((n_blocks * refresh_every, -1))
        acc_seq = a_blk.reshape((n_blocks * refresh_every, -1))
        obs_seq = o_blk.reshape((n_blocks * refresh_every, -1))
        if rem_steps > 0:
            (cache_f, _, acc_f, rej_f), (r_rem, a_rem, o_rem) = jax.lax.scan(
                inner_step, (cache_f, keys_f, acc_f, rej_f), None, length=rem_steps
            )
            ratios_seq = jnp.concatenate([ratios_seq, r_rem], axis=0)
            acc_seq = jnp.concatenate([acc_seq, a_rem], axis=0)
            obs_seq = jnp.concatenate([obs_seq, o_rem], axis=0)
            final_res = jnp.max(jax.vmap(lambda x: residual_fn(table, x))(cache_f))
            res_bef = jnp.maximum(res_bef, final_res)
        return cache_f, acc_f, rej_f, ref_f, res_bef, res_aft, ratios_seq, acc_seq, obs_seq

    return jax.jit(run_full), jax.jit(run_lrux)


def run_fixed_table_chains(
    *,
    orders: tuple[int, ...],
    walkers: int,
    n_steps: int,
    refresh_every: int,
    verify_steps: int = 120,
) -> list[dict]:
    """Verify exact trajectories and benchmark full vs lrux chains across sizes and dtypes."""
    rows: list[dict] = []
    print("\n=== PART 1: END-TO-END FIXED-TABLE METROPOLIS-HASTINGS VMC CHAINS ===")
    header = (
        f"{'op':3} {'dtype':10} {'n':>3} {'full_ms':>9} {'lrux_ms':>9} {'speedup':>7} "
        f"{'full_ESS/s':>11} {'lrux_ESS/s':>11} {'acc%':>5} {'ref%':>5} "
        f"{'acc_rerr':>9} {'amp_drift':>9} {'res_bef':>9}"
    )
    print(header)

    for pairing in (False, True):
        op = "Pf" if pairing else "det"
        for dtype in (np.float64, np.complex128):
            for n in orders:
                n_modes = 2 * n
                table = (
                    _random_pairing_table(n_modes, dtype, seed=1000 + n)
                    if pairing
                    else _periodic_fermion_orbitals(n_modes, n, dtype)
                )
                rng = np.random.default_rng(2026 + n + (500 if pairing else 0))
                # Initialize walkers near half-filled alternating configurations (typical |Psi|^2 support)
                # rather than exponentially suppressed bunching outliers, then burn in 64 Metropolis steps.
                occ_seed = jnp.asarray(
                    np.stack([2 * np.arange(n) + rng.integers(2, size=n) for _ in range(walkers)]),
                    dtype=jnp.int32,
                )
                burn_keys = jax.random.split(jax.random.PRNGKey(17 + n), walkers)
                burn_fn, _ = _build_chain_runners(
                    table,
                    n_modes=n_modes,
                    n_occ=n,
                    pairing=pairing,
                    n_steps=64,
                    refresh_every=0,
                )
                occ_init, _, _, _, _, _, _ = jax.block_until_ready(burn_fn(occ_seed, burn_keys))
                occ_init = jnp.sort(occ_init, axis=-1)
                keys_init = jax.random.split(jax.random.PRNGKey(77 + n), walkers)
                occ_init, keys_init = jax.device_put((occ_init, keys_init))
                jax.block_until_ready((occ_init, keys_init))

                # 1. Exact verification on matched PRNG stream (non-divisor refresh so final step tests unrefreshed drift)
                v_full, v_lrux = _build_chain_runners(
                    table,
                    n_modes=n_modes,
                    n_occ=n,
                    pairing=pairing,
                    n_steps=verify_steps,
                    refresh_every=min(50, verify_steps // 2 - 5),
                )
                occ_f, amp_f, _, _, rat_f, acc_f, _ = jax.block_until_ready(v_full(occ_init, keys_init))
                cache_l, _, _, _, res_bef_v, res_aft_v, rat_l, acc_l, _ = jax.block_until_ready(
                    v_lrux(occ_init, keys_init)
                )
                np.testing.assert_array_equal(np.asarray(acc_f), np.asarray(acc_l))
                np.testing.assert_array_equal(
                    np.sort(np.asarray(occ_f), axis=-1), np.sort(np.asarray(cache_l.occ), axis=-1)
                )
                rat_f_np, rat_l_np = np.asarray(rat_f), np.asarray(rat_l)
                acc_np = np.asarray(acc_f)
                max_ratio_abs_err = float(np.max(np.abs(rat_l_np - rat_f_np)))
                acc_mask = acc_np & (np.abs(rat_f_np) > 1e-6)
                max_acc_rel_err = (
                    float(np.max(np.abs(rat_l_np[acc_mask] - rat_f_np[acc_mask]) / np.abs(rat_f_np[acc_mask])))
                    if np.any(acc_mask)
                    else 0.0
                )
                amp_f_np, amp_l_np = np.asarray(amp_f), np.asarray(cache_l.amp)
                max_amp_drift = float(np.max(np.abs(amp_l_np - amp_f_np) / np.maximum(np.abs(amp_f_np), 1e-15)))
                assert_allclose(rat_l_np, rat_f_np, rtol=1e-7, atol=1e-7)
                assert max_acc_rel_err < 1e-7, f"Accepted ratio mismatch {max_acc_rel_err} for {op} {dtype} n={n}"
                assert max_amp_drift < 1e-7, f"Amp drift {max_amp_drift} for {op} {dtype} n={n}"

                # 2. Production timing: compile + steady-state under transfer_guard
                full_fn, lrux_fn = _build_chain_runners(
                    table,
                    n_modes=n_modes,
                    n_occ=n,
                    pairing=pairing,
                    n_steps=n_steps,
                    refresh_every=refresh_every,
                )
                _, lrux_noref_fn = _build_chain_runners(
                    table,
                    n_modes=n_modes,
                    n_occ=n,
                    pairing=pairing,
                    n_steps=n_steps,
                    refresh_every=0,
                )

                t0 = perf_counter()
                full_compiled = full_fn.lower(occ_init, keys_init).compile()
                full_compile_s = perf_counter() - t0
                full_temp_mb, full_arg_mb = _memory_mb(full_compiled)

                t0 = perf_counter()
                lrux_compiled = lrux_fn.lower(occ_init, keys_init).compile()
                lrux_compile_s = perf_counter() - t0
                lrux_temp_mb, lrux_arg_mb = _memory_mb(lrux_compiled)

                lrux_noref_compiled = lrux_noref_fn.lower(occ_init, keys_init).compile()

                # Warm-up
                full_out = jax.block_until_ready(full_compiled(occ_init, keys_init))
                lrux_out = jax.block_until_ready(lrux_compiled(occ_init, keys_init))
                jax.block_until_ready(lrux_noref_compiled(occ_init, keys_init))

                n_reps = 5 if n >= 64 and pairing else 7
                full_times = []
                lrux_times = []
                noref_times = []
                with jax.transfer_guard("disallow"):
                    for _ in range(n_reps):
                        t0 = perf_counter()
                        jax.block_until_ready(full_compiled(occ_init, keys_init))
                        full_times.append(perf_counter() - t0)
                    for _ in range(n_reps):
                        t0 = perf_counter()
                        jax.block_until_ready(lrux_compiled(occ_init, keys_init))
                        lrux_times.append(perf_counter() - t0)
                    for _ in range(n_reps):
                        t0 = perf_counter()
                        jax.block_until_ready(lrux_noref_compiled(occ_init, keys_init))
                        noref_times.append(perf_counter() - t0)

                full_s = median(full_times)
                lrux_s = median(lrux_times)
                noref_s = median(noref_times)
                refresh_overhead_pct = max(0.0, 100.0 * (lrux_s - noref_s) / max(lrux_s, 1e-12))

                _, _, acc_cnt, rej_cnt, _, _, obs_full = full_out
                cache_end, acc_l_cnt, rej_l_cnt, ref_l_cnt, res_bef, res_aft, _, _, obs_lrux = lrux_out
                total_props = int(walkers * n_steps)
                total_acc = int(np.sum(np.asarray(acc_l_cnt)))
                total_rej = int(np.sum(np.asarray(rej_l_cnt)))
                total_ref = int(np.sum(np.asarray(ref_l_cnt)))
                acc_rate = 100.0 * total_acc / total_props

                # Verify end-of-long-chain exactness & residual
                obs_f_np = np.asarray(obs_full)
                obs_l_np = np.asarray(obs_lrux)
                tau_full = _integrated_autocorr_time(obs_f_np)
                tau_lrux = _integrated_autocorr_time(obs_l_np)
                full_ess_s = (total_props / tau_full) / full_s
                lrux_ess_s = (total_props / tau_lrux) / lrux_s
                speedup = full_s / lrux_s

                row = {
                    "op": op,
                    "dtype": dtype.__name__,
                    "n": n,
                    "walkers": walkers,
                    "steps": n_steps,
                    "refresh_every": refresh_every,
                    "full_compile_s": round(full_compile_s, 4),
                    "lrux_compile_s": round(lrux_compile_s, 4),
                    "full_wall_ms": round(1000.0 * full_s, 3),
                    "lrux_wall_ms": round(1000.0 * lrux_s, 3),
                    "speedup": round(speedup, 3),
                    "tau_int": round(tau_lrux, 3),
                    "full_ess_per_s": round(full_ess_s, 1),
                    "lrux_ess_per_s": round(lrux_ess_s, 1),
                    "proposals": total_props,
                    "accepted": total_acc,
                    "rejected": total_rej,
                    "acc_pct": round(acc_rate, 2),
                    "refreshes": total_ref,
                    "refresh_overhead_pct": round(refresh_overhead_pct, 2),
                    "full_temp_mb": round(full_temp_mb, 3),
                    "lrux_temp_mb": round(lrux_temp_mb, 3),
                    "full_arg_out_mb": round(full_arg_mb, 3),
                    "lrux_arg_out_mb": round(lrux_arg_mb, 3),
                    "max_ratio_abs_err": f"{max_ratio_abs_err:.2e}",
                    "max_acc_ratio_rel_err": f"{max_acc_rel_err:.2e}",
                    "max_amp_drift": f"{max_amp_drift:.2e}",
                    "max_res_before_refresh": f"{float(res_bef):.2e}",
                    "max_res_after_refresh": f"{float(res_aft):.2e}",
                }
                rows.append(row)
                print(
                    f"{op:3} {dtype.__name__:10} {n:3d} {1000*full_s:9.2f} {1000*lrux_s:9.2f} "
                    f"{speedup:7.2f}x {full_ess_s:11.1f} {lrux_ess_s:11.1f} {acc_rate:5.1f} "
                    f"{refresh_overhead_pct:5.1f} {max_acc_rel_err:9.2e} {max_amp_drift:9.2e} "
                    f"{float(res_bef):9.2e}",
                    flush=True,
                )
    return rows


# ---------------------------------------------------------------------------
# Part 2: Control-preserving vs control-changing SpinControlledRotation chain
# ---------------------------------------------------------------------------


def run_control_changing_benchmark(
    *, sizes: tuple[tuple[int, int], ...] = ((2, 4), (4, 4)), walkers: int = 16, n_steps: int = 512
) -> list[dict]:
    """Compare full vs hybrid-lrux VMC on NonGaussian(SpinSlater, SpinControlledRotation)."""
    print("\n=== PART 2: CONTROL-PRESERVING VS CONTROL-CHANGING HUBBARD CHAIN (complex128) ===")
    rows: list[dict] = []
    for shape in sizes:
        L = shape[0] * shape[1]
        n_dn = L // 2
        n_up = L // 2
        H = ng.operator.Hubbard.square(shape, t=1.0, U=4.0, pbc=False)
        rng = np.random.default_rng(404 + L)
        W_dn = _periodic_fermion_orbitals(L, n_dn, np.complex128)
        W_up = _periodic_fermion_orbitals(L, n_up, np.complex128)
        B0 = jnp.asarray(
            (rng.standard_normal((L, L)) + 1j * rng.standard_normal((L, L))) * 0.12,
            dtype=jnp.complex128,
        )
        Bk = jnp.asarray(
            (rng.standard_normal((L, L, L)) + 1j * rng.standard_normal((L, L, L))) * 0.08,
            dtype=jnp.complex128,
        )
        chi1 = jnp.asarray(rng.standard_normal((L,)) * 0.35, dtype=jnp.float64)
        U = ng.transformations.SpinControlledRotation(B_0=B0, B_k=Bk, chi_1=chi1)
        state = ng.vqs.NonGaussian(ng.vqs.SpinSlater(down=W_dn, up=W_up), U)

        def exact_amp(sd, su):
            bd = fock_slater.indices_to_bits(sd, L)
            R = U.rotation_matrix(bd)
            ph = jnp.exp(1j * U.phase(bd))
            return (
                ph
                * pfaffian._fermix_det(W_dn[jnp.sort(sd)])
                * pfaffian._fermix_det((R @ W_up)[jnp.sort(su)])
            )

        # Full chain: even steps = control-preserving up-spin hop; odd steps = control-changing down-spin hop
        def run_full_ctrl(sd0, su0, keys0):
            amp0 = jax.vmap(exact_amp)(sd0, su0)
            zeros_i = jnp.zeros((walkers,), dtype=jnp.int32)

            def step(carry, step_idx):
                sd, su, amp, keys, acc_u, acc_d = carry
                sp = jax.vmap(lambda k: jax.random.split(k, 3))(keys)
                next_k, prop_k, acc_k = sp[:, 0], sp[:, 1], sp[:, 2]
                is_up = (step_idx & 1) == 0

                def do_up(args):
                    sd_c, su_c, amp_c, au, ad = args
                    sl, nm = jax.vmap(lambda o, k: _propose_single_hop(o, L, k))(su_c, prop_k)
                    cand_su = jax.vmap(lambda o, s, m: o.at[s].set(m))(su_c, sl, nm)
                    cand_amp = jax.vmap(exact_amp)(sd_c, cand_su)
                    r = cand_amp / amp_c
                    u = jax.vmap(lambda k: jax.random.uniform(k, (), dtype=jnp.float64))(acc_k)
                    acc = u < jnp.minimum(1.0, jnp.abs(r) ** 2)
                    return (
                        sd_c,
                        jnp.where(acc[:, None], cand_su, su_c),
                        jnp.where(acc, cand_amp, amp_c),
                        au + acc.astype(jnp.int32),
                        ad,
                        r,
                        acc,
                    )

                def do_dn(args):
                    sd_c, su_c, amp_c, au, ad = args
                    sl, nm = jax.vmap(lambda o, k: _propose_single_hop(o, L, k))(sd_c, prop_k)
                    cand_sd = jax.vmap(lambda o, s, m: o.at[s].set(m))(sd_c, sl, nm)
                    cand_amp = jax.vmap(exact_amp)(cand_sd, su_c)
                    r = cand_amp / amp_c
                    u = jax.vmap(lambda k: jax.random.uniform(k, (), dtype=jnp.float64))(acc_k)
                    acc = u < jnp.minimum(1.0, jnp.abs(r) ** 2)
                    return (
                        jnp.where(acc[:, None], cand_sd, sd_c),
                        su_c,
                        jnp.where(acc, cand_amp, amp_c),
                        au,
                        ad + acc.astype(jnp.int32),
                        r,
                        acc,
                    )

                sd_n, su_n, amp_n, au_n, ad_n, r, acc = jax.lax.cond(
                    is_up, do_up, do_dn, (sd, su, amp, acc_u, acc_d)
                )
                return (sd_n, su_n, amp_n, next_k, au_n, ad_n), (r, acc)

            out, (r_seq, acc_seq) = jax.lax.scan(
                step, (sd0, su0, amp0, keys0, zeros_i, zeros_i), jnp.arange(n_steps, dtype=jnp.int32)
            )
            return out, r_seq, acc_seq

        # Hybrid lrux chain: up-spin hops use O(n^2) lrux.det_lru on cached R_up(d) W_up;
        # down-spin hops use lrux.det_lru on W_dn AND refresh R_up(d') W_up + phase!
        def run_lrux_ctrl(sd0, su0, keys0):
            cd0 = jax.vmap(lambda o: low_rank.init_slater_cache(W_dn, o, sort_occ=True))(sd0)
            bd0 = jax.vmap(lambda o: fock_slater.indices_to_bits(o, L))(sd0)
            Wup_eff0 = jax.vmap(lambda b: U.rotation_matrix(b) @ W_up)(bd0)
            cu0 = jax.vmap(lambda W_e, o: low_rank.init_slater_cache(W_e, o, sort_occ=True))(
                Wup_eff0, su0
            )
            ph0 = jax.vmap(lambda b: jnp.exp(1j * U.phase(b)))(bd0)
            zeros_i = jnp.zeros((walkers,), dtype=jnp.int32)

            def step(carry, step_idx):
                cd, cu, Wup_e, ph, keys, acc_u, acc_d = carry
                sp = jax.vmap(lambda k: jax.random.split(k, 3))(keys)
                next_k, prop_k, acc_k = sp[:, 0], sp[:, 1], sp[:, 2]
                is_up = (step_idx & 1) == 0

                def do_up(args):
                    cd_c, cu_c, We_c, ph_c, au, ad = args
                    sl, nm = jax.vmap(lambda o, k: _propose_single_hop(o, L, k))(cu_c.occ, prop_k)
                    r, cand_cu = jax.vmap(
                        lambda W_e, c, s, m: low_rank.slater_hop_ratio(
                            W_e, c, s, m, return_update=True
                        )
                    )(We_c, cu_c, sl, nm)
                    u = jax.vmap(lambda k: jax.random.uniform(k, (), dtype=jnp.float64))(acc_k)
                    acc = u < jnp.minimum(1.0, jnp.abs(r) ** 2)
                    cu_n = jax.tree.map(
                        lambda nx, ox: jnp.where(
                            acc.reshape((walkers,) + (1,) * (nx.ndim - 1)), nx, ox
                        ),
                        cand_cu,
                        cu_c,
                    )
                    return cd_c, cu_n, We_c, ph_c, au + acc.astype(jnp.int32), ad, r, acc

                def do_dn(args):
                    cd_c, cu_c, We_c, ph_c, au, ad = args
                    sl, nm = jax.vmap(lambda o, k: _propose_single_hop(o, L, k))(cd_c.occ, prop_k)
                    r_dn, cand_cd = jax.vmap(
                        lambda c, s, m: low_rank.slater_hop_ratio(W_dn, c, s, m, return_update=True)
                    )(cd_c, sl, nm)
                    bd_new = jax.vmap(lambda o: fock_slater.indices_to_bits(o, L))(cand_cd.occ)
                    We_new = jax.vmap(lambda b: U.rotation_matrix(b) @ W_up)(bd_new)
                    cu_new = jax.vmap(
                        lambda W_e, o: low_rank.init_slater_cache(W_e, o, sort_occ=False)
                    )(We_new, cu_c.occ)
                    ph_new = jax.vmap(lambda b: jnp.exp(1j * U.phase(b)))(bd_new)
                    r = (ph_new / ph_c) * r_dn * (cu_new.amp / cu_c.amp)
                    u = jax.vmap(lambda k: jax.random.uniform(k, (), dtype=jnp.float64))(acc_k)
                    acc = u < jnp.minimum(1.0, jnp.abs(r) ** 2)
                    cd_n = jax.tree.map(
                        lambda nx, ox: jnp.where(
                            acc.reshape((walkers,) + (1,) * (nx.ndim - 1)), nx, ox
                        ),
                        cand_cd,
                        cd_c,
                    )
                    cu_n = jax.tree.map(
                        lambda nx, ox: jnp.where(
                            acc.reshape((walkers,) + (1,) * (nx.ndim - 1)), nx, ox
                        ),
                        cu_new,
                        cu_c,
                    )
                    We_n = jnp.where(acc[:, None, None], We_new, We_c)
                    ph_n = jnp.where(acc, ph_new, ph_c)
                    return cd_n, cu_n, We_n, ph_n, au, ad + acc.astype(jnp.int32), r, acc

                cd_n, cu_n, We_n, ph_n, au_n, ad_n, r, acc = jax.lax.cond(
                    is_up, do_up, do_dn, (cd, cu, Wup_e, ph, acc_u, acc_d)
                )
                return (cd_n, cu_n, We_n, ph_n, next_k, au_n, ad_n), (r, acc)

            out, (r_seq, acc_seq) = jax.lax.scan(
                step,
                (cd0, cu0, Wup_eff0, ph0, keys0, zeros_i, zeros_i),
                jnp.arange(n_steps, dtype=jnp.int32),
            )
            return out, r_seq, acc_seq

        sd0 = jnp.asarray(
            np.stack([np.sort(rng.choice(L, size=n_dn, replace=False)) for _ in range(walkers)]),
            dtype=jnp.int32,
        )
        su0 = jnp.asarray(
            np.stack([np.sort(rng.choice(L, size=n_up, replace=False)) for _ in range(walkers)]),
            dtype=jnp.int32,
        )
        keys0 = jax.random.split(jax.random.PRNGKey(808 + L), walkers)
        sd0, su0, keys0 = jax.block_until_ready(jax.device_put((sd0, su0, keys0)))

        full_c = jax.jit(run_full_ctrl).lower(sd0, su0, keys0).compile()
        lrux_c = jax.jit(run_lrux_ctrl).lower(sd0, su0, keys0).compile()

        (sd_f, su_f, amp_f, _, au_f, ad_f), rf, af = jax.block_until_ready(full_c(sd0, su0, keys0))
        (cd_l, cu_l, _, ph_l, _, au_l, ad_l), rl, al = jax.block_until_ready(lrux_c(sd0, su0, keys0))

        np.testing.assert_array_equal(np.asarray(af), np.asarray(al))
        rf_np, rl_np = np.asarray(rf), np.asarray(rl)
        max_up_err = float(np.max(np.abs(rl_np[0::2] - rf_np[0::2]) / np.maximum(np.abs(rf_np[0::2]), 1e-15)))
        max_dn_err = float(np.max(np.abs(rl_np[1::2] - rf_np[1::2]) / np.maximum(np.abs(rf_np[1::2]), 1e-15)))
        assert max_up_err < 1e-10 and max_dn_err < 1e-10

        # Local energy cross-check + stale_control negative control
        eloc_exact = ng.operator.fock_hubbard.local_energy(
            H, state, jnp.sort(cd_l.occ, axis=-1), jnp.sort(cu_l.occ, axis=-1)
        )
        eloc_stale = ng.operator.fock_hubbard.local_energy(
            H, state, jnp.sort(cd_l.occ, axis=-1), jnp.sort(cu_l.occ, axis=-1), stale_control=True
        )
        stale_eloc_err = float(jnp.max(jnp.abs(eloc_exact - eloc_stale)))
        assert stale_eloc_err > 1e-2

        full_ts, lrux_ts = [], []
        with jax.transfer_guard("disallow"):
            for _ in range(5):
                t0 = perf_counter()
                jax.block_until_ready(full_c(sd0, su0, keys0))
                full_ts.append(perf_counter() - t0)
            for _ in range(5):
                t0 = perf_counter()
                jax.block_until_ready(lrux_c(sd0, su0, keys0))
                lrux_ts.append(perf_counter() - t0)

        full_ms = 1000.0 * median(full_ts)
        lrux_ms = 1000.0 * median(lrux_ts)
        row = {
            "lattice": f"{shape[0]}x{shape[1]}",
            "L": L,
            "n_dn": n_dn,
            "n_up": n_up,
            "steps": n_steps,
            "full_wall_ms": round(full_ms, 3),
            "lrux_wall_ms": round(lrux_ms, 3),
            "speedup": round(full_ms / lrux_ms, 3),
            "up_ratio_err": f"{max_up_err:.2e}",
            "dn_ratio_err": f"{max_dn_err:.2e}",
            "stale_eloc_bias": round(stale_eloc_err, 4),
        }
        rows.append(row)
        print(
            f"Hubbard {shape[0]}x{shape[1]} (L={L:2d}) | full={full_ms:7.2f} ms | "
            f"hybrid-lrux={lrux_ms:7.2f} ms ({full_ms/lrux_ms:.2f}x) | "
            f"up_err={max_up_err:.2e} | dn_err={max_dn_err:.2e} | "
            f"stale_control |dE_loc|={stale_eloc_err:.4f}",
            flush=True,
        )
    return rows


# ---------------------------------------------------------------------------
# Part 3: Global-backflow negative control
# ---------------------------------------------------------------------------


def run_global_backflow_negative_control(
    *, orders: tuple[int, ...] = (16, 32), batch: int = 16
) -> list[dict]:
    """Demonstrate why global backflow invalidates rank-1 lrux and makes full-rank lrux slower."""
    print("\n=== PART 3: GLOBAL-BACKFLOW NEGATIVE CONTROL (complex128) ===")
    rows: list[dict] = []
    for n in orders:
        L = 2 * n
        rng = np.random.default_rng(909 + n)
        W = _periodic_fermion_orbitals(L, n, np.complex128)
        M_bf = jnp.asarray(
            (rng.standard_normal((L, n, L)) + 1j * rng.standard_normal((L, n, L))) * (0.25 / np.sqrt(L)),
            dtype=jnp.complex128,
        )
        alpha = 0.2

        def bf_table(occ_idx):
            bits = fock_slater.indices_to_bits(occ_idx, L).astype(jnp.float64)
            shift = jnp.einsum("ijk,k->ij", M_bf, bits)
            return W + alpha * (jnp.tanh(shift.real) + 1j * jnp.tanh(shift.imag))

        occ0 = jnp.asarray(
            np.stack([np.sort(rng.choice(L, size=n, replace=False)) for _ in range(batch)]),
            dtype=jnp.int32,
        )
        keys = jax.random.split(jax.random.PRNGKey(999 + n), batch)
        slots, new_modes = jax.vmap(lambda o, k: _propose_single_hop(o, L, k))(occ0, keys)
        occ1 = jax.vmap(lambda o, s, m: o.at[s].set(m))(occ0, slots, new_modes)
        W0 = jax.vmap(bf_table)(occ0)
        W1 = jax.vmap(bf_table)(occ1)
        A0 = jax.vmap(lambda wt, o: wt[o])(W0, occ0)
        A1 = jax.vmap(lambda wt, o: wt[o])(W1, occ1)
        det0, inv0 = jax.vmap(lambda a: pfaffian._fermix_det(a, return_inv=True))(A0)
        parities = jax.vmap(low_rank.single_hop_parity)(occ0, slots, new_modes)

        # Direct full recomputation
        direct_fn = jax.jit(
            lambda a1, d0, p: p * jax.vmap(lambda a: pfaffian._fermix_det(a, return_inv=False))(a1) / d0
        )
        # Naive rank-1 lrux ignoring global orbital shift (WRONG)
        naive_lru_fn = jax.jit(
            lambda w0, inv, o0, s, m, p: p
            * jax.vmap(lambda wt, iv, o, sl, nm: lrux.det_lru(iv, wt[nm] - wt[o[sl]], sl, return_update=False))(
                w0, inv, o0, s, m
            )
        )
        # Exact rank-n lrux update A1 - A0 = I @ (A1 - A0)^T (EXACT but O(n^3) + overhead)
        row_idx = jnp.arange(n, dtype=jnp.int32)
        fullrank_lru_fn = jax.jit(
            lambda inv, a0, a1, p: p
            * jax.vmap(lambda iv, x0, x1: lrux.det_lru(iv, (x1 - x0).T, row_idx, return_update=False))(
                inv, a0, a1
            )
        )

        r_direct = jax.block_until_ready(direct_fn(A1, det0, parities))
        r_naive = jax.block_until_ready(naive_lru_fn(W0, inv0, occ0, slots, new_modes, parities))
        r_fullrank = jax.block_until_ready(fullrank_lru_fn(inv0, A0, A1, parities))

        naive_err = float(jnp.max(jnp.abs(r_naive - r_direct) / jnp.abs(r_direct)))
        fullrank_err = float(jnp.max(jnp.abs(r_fullrank - r_direct) / jnp.abs(r_direct)))
        assert naive_err > 1e-2, f"Expected global backflow naive error > 1e-2, got {naive_err}"
        assert fullrank_err < 1e-11, f"Full-rank lrux should match direct, got {fullrank_err}"

        t_dir, t_fr = [], []
        with jax.transfer_guard("disallow"):
            for _ in range(9):
                t0 = perf_counter()
                jax.block_until_ready(direct_fn(A1, det0, parities))
                t_dir.append(1000.0 * (perf_counter() - t0))
            for _ in range(9):
                t0 = perf_counter()
                jax.block_until_ready(fullrank_lru_fn(inv0, A0, A1, parities))
                t_fr.append(1000.0 * (perf_counter() - t0))

        dir_ms, fr_ms = median(t_dir), median(t_fr)
        row = {
            "n": n,
            "batch": batch,
            "naive_rank1_rel_err": round(naive_err, 4),
            "fullrank_lrux_rel_err": f"{fullrank_err:.2e}",
            "direct_fermix_ms": round(dir_ms, 4),
            "fullrank_lrux_ms": round(fr_ms, 4),
            "fullrank_slowdown_x": round(fr_ms / dir_ms, 2),
        }
        rows.append(row)
        print(
            f"Backflow n={n:2d} (B={batch}) | naive rank-1 err={naive_err:.4f} (INVALID!) | "
            f"exact rank-n err={fullrank_err:.2e} | direct={dir_ms:.4f} ms vs full-rank lrux={fr_ms:.4f} ms "
            f"({fr_ms/dir_ms:.2f}x SLOWER)",
            flush=True,
        )
    return rows


# ---------------------------------------------------------------------------
# Part 4: Crossover rank k/K sweep (#86 acceptance criterion 3)
# ---------------------------------------------------------------------------


def run_crossover_rank_sweep(*, batch: int = 16) -> list[dict]:
    """Measure crossover rank fraction k/K where lrux beats full batched fermix."""
    print("\n=== PART 4: CROSSOVER RANK k/K SWEEP (lrux vs full batched fermix) ===")
    print(f"{'op':3} {'dtype':10} {'K':>3} {'k':>3} {'k/K':>6} {'full_ms':>9} {'ratio_ms':>9} {'upd_ms':>9} {'ratio_x':>8} {'upd_x':>8} {'rel_err':>9}")
    rows: list[dict] = []
    for pairing in (False, True):
        op = "Pf" if pairing else "det"
        for dtype in (np.float64, np.complex128):
            for K in (32, 64):
                L = 2 * K
                table = (
                    _random_pairing_table(L, dtype, seed=3000 + K)
                    if pairing
                    else _periodic_fermion_orbitals(L, K, dtype)
                )
                rng = np.random.default_rng(4000 + K + (100 if pairing else 0))
                occ0 = jnp.asarray(
                    np.stack([2 * np.arange(K) + rng.integers(2, size=K) for _ in range(batch)]),
                    dtype=jnp.int32,
                )
                init_c = low_rank.init_pfaffian_cache if pairing else low_rank.init_slater_cache
                k_hop = low_rank.pfaffian_k_hop_ratio if pairing else low_rank.slater_k_hop_ratio
                raw_v = pfaffian._fermix_pf if pairing else pfaffian._fermix_det
                caches0 = jax.block_until_ready(jax.vmap(lambda o: init_c(table, o))(occ0))

                def full_eval(occ_new, base_amps):
                    def one(o):
                        s = jnp.sort(o)
                        m = table[s[:, None], s[None, :]] if pairing else table[s]
                        return raw_v(m, return_inv=False)

                    return jax.vmap(one)(occ_new) / base_amps

                full_jit = jax.jit(full_eval)
                ks = [1, 2, 4, 8, 12, 16, 24, 32]
                max_k = K // 2 if pairing else K
                for k in ks:
                    if k > max_k:
                        continue
                    slots_list, modes_list = [], []
                    for b in range(batch):
                        occ_b = np.asarray(occ0[b])
                        occ_set = set(occ_b.tolist())
                        unocc = np.array([m for m in range(L) if m not in occ_set], dtype=np.int32)
                        slots_list.append(rng.choice(K, size=k, replace=False).astype(np.int32))
                        modes_list.append(rng.choice(unocc, size=k, replace=False).astype(np.int32))
                    slots = jnp.asarray(np.stack(slots_list), dtype=jnp.int32)
                    modes = jnp.asarray(np.stack(modes_list), dtype=jnp.int32)
                    occ1 = jax.vmap(lambda o, s, m: o.at[s].set(m))(occ0, slots, modes)
                    slots, modes, occ1 = jax.block_until_ready(jax.device_put((slots, modes, occ1)))

                    ratio_jit = jax.jit(
                        lambda c, s, m: jax.vmap(lambda ci, si, mi: k_hop(table, ci, si, mi, return_update=False))(
                            c, s, m
                        )
                    )
                    upd_jit = jax.jit(
                        lambda c, s, m: jax.vmap(lambda ci, si, mi: k_hop(table, ci, si, mi, return_update=True))(
                            c, s, m
                        )
                    )

                    ref_r = jax.block_until_ready(full_jit(occ1, caches0.amp))
                    lru_r = jax.block_until_ready(ratio_jit(caches0, slots, modes))
                    lru_ru, _ = jax.block_until_ready(upd_jit(caches0, slots, modes))
                    rel_err = float(
                        jnp.max(
                            jnp.maximum(jnp.abs(lru_r - ref_r), jnp.abs(lru_ru - ref_r))
                            / jnp.maximum(jnp.abs(ref_r), 1e-15)
                        )
                    )
                    assert_allclose(rel_err, 0.0, atol=1e-9)

                    tf, tr, tu = [], [], []
                    with jax.transfer_guard("disallow"):
                        for _ in range(9):
                            t0 = perf_counter()
                            jax.block_until_ready(full_jit(occ1, caches0.amp))
                            tf.append(1000.0 * (perf_counter() - t0))
                        for _ in range(9):
                            t0 = perf_counter()
                            jax.block_until_ready(ratio_jit(caches0, slots, modes))
                            tr.append(1000.0 * (perf_counter() - t0))
                        for _ in range(9):
                            t0 = perf_counter()
                            jax.block_until_ready(upd_jit(caches0, slots, modes))
                            tu.append(1000.0 * (perf_counter() - t0))

                    f_ms, r_ms, u_ms = median(tf), median(tr), median(tu)
                    row = {
                        "op": op,
                        "dtype": dtype.__name__,
                        "K": K,
                        "k": k,
                        "k_over_K": round(k / K, 4),
                        "full_ms": round(f_ms, 4),
                        "lrux_ratio_ms": round(r_ms, 4),
                        "lrux_update_ms": round(u_ms, 4),
                        "ratio_speedup": round(f_ms / r_ms, 3),
                        "update_speedup": round(f_ms / u_ms, 3),
                        "rel_err": f"{rel_err:.2e}",
                    }
                    rows.append(row)
                    print(
                        f"{op:3} {dtype.__name__:10} {K:3d} {k:3d} {k/K:6.3f} {f_ms:9.4f} "
                        f"{r_ms:9.4f} {u_ms:9.4f} {f_ms/r_ms:7.2f}x {f_ms/u_ms:7.2f}x {rel_err:9.2e}",
                        flush=True,
                    )
    return rows


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--walkers", type=int, default=16)
    parser.add_argument("--steps", type=int, default=512)
    parser.add_argument("--refresh-every", type=int, default=128)
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()

    jax.config.update("jax_enable_x64", True)
    print(
        f"device={jax.devices()[0]} | lrux={version('lrux')} | fermix={version('fermix')} | "
        f"jax={version('jax')} | numpy={version('numpy')}",
        flush=True,
    )

    chain_rows = run_fixed_table_chains(
        orders=(8, 16, 32, 64),
        walkers=args.walkers,
        n_steps=args.steps,
        refresh_every=args.refresh_every,
    )
    ctrl_rows = run_control_changing_benchmark(walkers=args.walkers, n_steps=args.steps)
    bf_rows = run_global_backflow_negative_control(batch=args.walkers)
    cross_rows = run_crossover_rank_sweep(batch=args.walkers)

    _write_csv(args.out_dir / "chain_results.csv", chain_rows)
    _write_csv(args.out_dir / "control_changing_results.csv", ctrl_rows)
    _write_csv(args.out_dir / "backflow_negative_control.csv", bf_rows)
    _write_csv(args.out_dir / "crossover_rank.csv", cross_rows)
    print(f"\nSaved CSV summaries to {args.out_dir}")


if __name__ == "__main__":
    main()
