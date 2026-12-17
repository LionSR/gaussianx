"""Tests for optional `lrux` low-rank Slater/Pfaffian updates and fermionic signs."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import gaussianx as ng
from gaussianx.gaussian import fock_slater, low_rank, pfaffian


def _random_orbitals(seed: int, n_modes: int, n_occ: int, dtype):
    rng = np.random.default_rng(seed)
    mat = rng.standard_normal((n_modes, n_occ))
    if np.issubdtype(dtype, np.complexfloating):
        mat = (mat + 1j * rng.standard_normal((n_modes, n_occ))) / np.sqrt(2.0)
    return jnp.asarray(mat / np.sqrt(n_occ), dtype=dtype)


def _random_skew(seed: int, n_modes: int, dtype):
    rng = np.random.default_rng(seed)
    mat = rng.standard_normal((n_modes, n_modes))
    if np.issubdtype(dtype, np.complexfloating):
        mat = (mat + 1j * rng.standard_normal((n_modes, n_modes))) / np.sqrt(2.0)
    skew = (mat - mat.T) / np.sqrt(2.0 * n_modes)
    return jnp.asarray(skew, dtype=dtype)


def test_canonical_permutation_and_hop_parities():
    """Verify single- and multi-hop parities against sorted determinant signs for unsorted slots."""
    with jax.enable_x64():
        rng = np.random.default_rng(42)
        n_modes, n_occ = 12, 6
        W = _random_orbitals(7, n_modes, n_occ, np.complex128)
        occ = jnp.asarray([9, 1, 7, 3, 11, 4], dtype=jnp.int32)

        def canonical_det(indices):
            return jnp.linalg.det(W[jnp.sort(indices)])

        # Check permutation_parity
        raw_det = jnp.linalg.det(W[occ])
        sign = low_rank.permutation_parity(occ)
        np.testing.assert_allclose(sign * raw_det, canonical_det(occ), rtol=1e-13, atol=1e-13)

        # Check arbitrary single hops crossing 0..5 occupied modes
        cur = occ
        for _ in range(25):
            slot = int(rng.integers(n_occ))
            unocc = [m for m in range(n_modes) if m not in set(np.asarray(cur).tolist())]
            new_mode = int(rng.choice(unocc))
            p_single = float(low_rank.single_hop_parity(cur, slot, new_mode))
            nxt = cur.at[slot].set(new_mode)
            ratio_raw = jnp.linalg.det(W[nxt]) / jnp.linalg.det(W[cur])
            ratio_can = canonical_det(nxt) / canonical_det(cur)
            np.testing.assert_allclose(p_single * ratio_raw, ratio_can, rtol=1e-12, atol=1e-12)
            cur = nxt

        # Check multi-hop parity for k=2, 3
        for k in (2, 3):
            slots = jnp.asarray(rng.choice(n_occ, size=k, replace=False), dtype=jnp.int32)
            unocc = [m for m in range(n_modes) if m not in set(np.asarray(cur).tolist())]
            new_modes = jnp.asarray(rng.choice(unocc, size=k, replace=False), dtype=jnp.int32)
            p_multi = float(low_rank.multi_hop_parity(cur, slots, new_modes))
            nxt = cur.at[slots].set(new_modes)
            ratio_raw = jnp.linalg.det(W[nxt]) / jnp.linalg.det(W[cur])
            ratio_can = canonical_det(nxt) / canonical_det(cur)
            np.testing.assert_allclose(p_multi * ratio_raw, ratio_can, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
def test_slater_lrux_chain_with_crossing_hops(dtype):
    """Multi-step Slater chain with long-range crossing hops matches exact canonical `fermix.det`."""
    pytest.importorskip("lrux")
    with jax.enable_x64():
        rng = np.random.default_rng(101)
        n_modes, n_occ = 16, 8
        W = _random_orbitals(11, n_modes, n_occ, dtype)
        occ0 = jnp.asarray(rng.choice(n_modes, size=n_occ, replace=False), dtype=jnp.int32)
        cache = low_rank.init_slater_cache(W, occ0)

        ref0 = pfaffian._fermix_det(W[jnp.sort(occ0)])
        np.testing.assert_allclose(cache.amp, ref0, rtol=1e-12, atol=1e-12)

        hop_ratio_jit = jax.jit(
            lambda c, s, m: low_rank.slater_hop_ratio(W, c, s, m, return_update=False)
        )
        hop_update_jit = jax.jit(
            lambda c, s, m: low_rank.slater_hop_ratio(W, c, s, m, return_update=True)
        )

        cur_ref = ref0
        for _ in range(30):
            slot = int(rng.integers(n_occ))
            occ_set = set(np.asarray(cache.occ).tolist())
            unocc = [m for m in range(n_modes) if m not in occ_set]
            new_mode = int(rng.choice(unocc))

            r_only = hop_ratio_jit(cache, slot, new_mode)
            r_upd, next_cache = hop_update_jit(cache, slot, new_mode)
            next_ref = pfaffian._fermix_det(W[jnp.sort(next_cache.occ)])
            expected_ratio = next_ref / cur_ref

            np.testing.assert_allclose(r_only, expected_ratio, rtol=1e-11, atol=1e-11)
            np.testing.assert_allclose(r_upd, expected_ratio, rtol=1e-11, atol=1e-11)
            np.testing.assert_allclose(next_cache.amp, next_ref, rtol=1e-10, atol=1e-10)
            assert float(low_rank.slater_inverse_residual(W, next_cache)) < 1e-10
            cache = next_cache
            cur_ref = next_ref


@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
@pytest.mark.parametrize("k", [1, 2, 3, 4])
def test_slater_and_pfaffian_k_hop_ratios(dtype, k):
    """Simultaneous rank-k Slater and rank-2k Pfaffian hops match exact sorted `fermix` ratios."""
    pytest.importorskip("lrux")
    with jax.enable_x64():
        rng = np.random.default_rng(200 + k)
        n_modes, n_occ = 20, 10
        W = _random_orbitals(21 + k, n_modes, n_occ, dtype)
        F = _random_skew(31 + k, n_modes, dtype)

        occ0 = jnp.asarray(rng.choice(n_modes, size=n_occ, replace=False), dtype=jnp.int32)
        slots = jnp.asarray(rng.choice(n_occ, size=k, replace=False), dtype=jnp.int32)
        occ_set = set(np.asarray(occ0).tolist())
        unocc = [m for m in range(n_modes) if m not in occ_set]
        new_modes = jnp.asarray(rng.choice(unocc, size=k, replace=False), dtype=jnp.int32)

        # Slater
        sc = low_rank.init_slater_cache(W, occ0)
        sr, sc_new = low_rank.slater_k_hop_ratio(W, sc, slots, new_modes, return_update=True)
        s_ref0 = pfaffian._fermix_det(W[jnp.sort(occ0)])
        s_ref1 = pfaffian._fermix_det(W[jnp.sort(sc_new.occ)])
        np.testing.assert_allclose(sr, s_ref1 / s_ref0, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(sc_new.amp, s_ref1, rtol=1e-11, atol=1e-11)
        assert float(low_rank.slater_inverse_residual(W, sc_new)) < 1e-11

        # Pfaffian
        pc = low_rank.init_pfaffian_cache(F, occ0)
        pr, pc_new = low_rank.pfaffian_k_hop_ratio(F, pc, slots, new_modes, return_update=True)
        s0 = jnp.sort(occ0)
        s1 = jnp.sort(pc_new.occ)
        p_ref0 = pfaffian._fermix_pf(F[s0[:, None], s0[None, :]])
        p_ref1 = pfaffian._fermix_pf(F[s1[:, None], s1[None, :]])
        np.testing.assert_allclose(pr, p_ref1 / p_ref0, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(pc_new.amp, p_ref1, rtol=1e-11, atol=1e-11)
        assert float(low_rank.pfaffian_inverse_residual(F, pc_new)) < 1e-11


@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
def test_pfaffian_lrux_chain_and_delayed_slater(dtype):
    """Verify multi-step Pfaffian chain and delayed Slater updates with merge cycles."""
    pytest.importorskip("lrux")
    with jax.enable_x64():
        rng = np.random.default_rng(303)
        n_modes, n_occ = 16, 8
        F = _random_skew(41, n_modes, dtype)
        W = _random_orbitals(42, n_modes, n_occ, dtype)
        occ0 = jnp.asarray(rng.choice(n_modes, size=n_occ, replace=False), dtype=jnp.int32)

        # Pfaffian 20-step chain
        pc = low_rank.init_pfaffian_cache(F, occ0)
        s0 = jnp.sort(occ0)
        cur_pf = pfaffian._fermix_pf(F[s0[:, None], s0[None, :]])
        for _ in range(20):
            slot = int(rng.integers(n_occ))
            occ_set = set(np.asarray(pc.occ).tolist())
            unocc = [m for m in range(n_modes) if m not in occ_set]
            new_mode = int(rng.choice(unocc))
            r, pc = low_rank.pfaffian_hop_ratio(F, pc, slot, new_mode, return_update=True)
            s_new = jnp.sort(pc.occ)
            nxt_pf = pfaffian._fermix_pf(F[s_new[:, None], s_new[None, :]])
            np.testing.assert_allclose(r, nxt_pf / cur_pf, rtol=1e-11, atol=1e-11)
            assert float(low_rank.pfaffian_inverse_residual(F, pc)) < 1e-10
            cur_pf = nxt_pf

        # Delayed Slater updates over 2 full merge cycles
        max_delay = 4
        carrier, cur_amp, _ = low_rank.init_slater_delayed_carrier(
            W, occ0, max_delay=max_delay, max_rank=1
        )
        cur_occ = occ0
        for step in range(2 * max_delay):
            slot = int(rng.integers(n_occ))
            occ_set = set(np.asarray(cur_occ).tolist())
            unocc = [m for m in range(n_modes) if m not in occ_set]
            new_mode = int(rng.choice(unocc))
            d_idx = step % max_delay
            r, carrier, cur_occ = low_rank.slater_delayed_hop_ratio(
                W, cur_occ, carrier, slot, new_mode, return_update=True, current_delay=d_idx
            )
            nxt_ref = pfaffian._fermix_det(W[jnp.sort(cur_occ)])
            np.testing.assert_allclose(r, nxt_ref / cur_amp, rtol=1e-11, atol=1e-11)
            cur_amp = nxt_ref
            if d_idx == max_delay - 1:
                carrier = low_rank.merge_slater_delayed_carrier(carrier)


def test_control_changing_move_and_global_backflow_negative_control():
    """Verify SpinControlledRotation control-preserving vs control-changing moves and backflow failure."""
    pytest.importorskip("lrux")
    with jax.enable_x64():
        rng = np.random.default_rng(505)
        L, n_dn, n_up = 8, 4, 4
        W_dn = _random_orbitals(51, L, n_dn, np.complex128)
        W_up = _random_orbitals(52, L, n_up, np.complex128)
        B0 = jnp.asarray(
            (rng.standard_normal((L, L)) + 1j * rng.standard_normal((L, L))) * 0.15,
            dtype=jnp.complex128,
        )
        Bk = jnp.asarray(
            (rng.standard_normal((L, L, L)) + 1j * rng.standard_normal((L, L, L))) * 0.12,
            dtype=jnp.complex128,
        )
        chi1 = jnp.asarray(rng.standard_normal((L,)) * 0.4, dtype=jnp.float64)
        U = ng.transformations.SpinControlledRotation(B_0=B0, B_k=Bk, chi_1=chi1)

        s_dn = jnp.asarray([0, 2, 5, 7], dtype=jnp.int32)
        s_up = jnp.asarray([1, 3, 4, 6], dtype=jnp.int32)
        bits_dn = fock_slater.indices_to_bits(s_dn, L)
        R0 = U.rotation_matrix(bits_dn)
        W_up_eff0 = R0 @ W_up
        phase0 = jnp.exp(1j * U.phase(bits_dn))

        def exact_amp(sd, su):
            bd = fock_slater.indices_to_bits(sd, L)
            R = U.rotation_matrix(bd)
            ph = jnp.exp(1j * U.phase(bd))
            return (
                ph
                * fock_slater.slater_fock_amplitude(W_dn, jnp.sort(sd))
                * fock_slater.slater_fock_amplitude(R @ W_up, jnp.sort(su))
            )

        psi0 = exact_amp(s_dn, s_up)
        cache_dn = low_rank.init_slater_cache(W_dn, s_dn)
        cache_up = low_rank.init_slater_cache(W_up_eff0, s_up)
        np.testing.assert_allclose(phase0 * cache_dn.amp * cache_up.amp, psi0, rtol=1e-12)

        # 1. Control-preserving up-spin hop (s_up[1]: 3 -> 5, crossing occupied mode 4)
        r_up, cache_up_1 = low_rank.slater_hop_ratio(
            W_up_eff0, cache_up, 1, 5, return_update=True
        )
        psi_up_exact = exact_amp(s_dn, cache_up_1.occ)
        np.testing.assert_allclose(r_up, psi_up_exact / psi0, rtol=1e-12, atol=1e-12)

        # 2. Control-changing down-spin hop (s_dn[0]: 0 -> 4, crossing 2):
        #    down-spin uses rank-1 lrux, up-spin MUST refresh R_up(d') W_up and include phase delta.
        r_dn, cache_dn_1 = low_rank.slater_hop_ratio(W_dn, cache_dn, 0, 4, return_update=True)
        bits_dn_1 = fock_slater.indices_to_bits(cache_dn_1.occ, L)
        W_up_eff1 = U.rotation_matrix(bits_dn_1) @ W_up
        cache_up_refreshed = low_rank.init_slater_cache(W_up_eff1, cache_up_1.occ)
        phase1 = jnp.exp(1j * U.phase(bits_dn_1))
        r_ctrl_exact = (
            (phase1 / phase0) * r_dn * (cache_up_refreshed.amp / cache_up_1.amp)
        )
        psi_dn_exact = exact_amp(cache_dn_1.occ, cache_up_1.occ)
        np.testing.assert_allclose(r_ctrl_exact, psi_dn_exact / psi_up_exact, rtol=1e-12)

        # Stale-control negative control MUST fail substantially:
        assert abs(r_dn - psi_dn_exact / psi_up_exact) > 1e-2

        # 3. Global-backflow negative control: W_bf(I) shifts all rows on any hop
        M_bf = jnp.asarray(rng.standard_normal((L, n_up, L)) * 0.25, dtype=jnp.float64)

        def backflow_orbitals(occ_idx):
            bits = fock_slater.indices_to_bits(occ_idx, L).astype(jnp.float64)
            return W_up + 0.2 * jnp.tanh(jnp.einsum("ijk,k->ij", M_bf, bits))

        W_bf0 = backflow_orbitals(s_up)
        bf_cache = low_rank.init_slater_cache(W_bf0, s_up)
        s_up_hop = s_up.at[1].set(5)
        W_bf1 = backflow_orbitals(s_up_hop)
        true_bf_ratio = pfaffian._fermix_det(W_bf1[jnp.sort(s_up_hop)]) / pfaffian._fermix_det(
            W_bf0[jnp.sort(s_up)]
        )
        stale_lru_ratio = low_rank.slater_hop_ratio(W_bf0, bf_cache, 1, 5, return_update=False)
        assert abs(stale_lru_ratio - true_bf_ratio) / abs(true_bf_ratio) > 1e-2
