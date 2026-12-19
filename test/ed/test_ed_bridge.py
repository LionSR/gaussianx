"""Comprehensive test suite for optional external ED bridges (`gaussianx.ed`)."""

from __future__ import annotations

import builtins
import inspect
import os
import subprocess
import sys
import types
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gaussianx import fock
from gaussianx.ed import (
    NetKetEDBackend,
    NetKetEDConfig,
    NetKetOperatorIR,
    QuSpinEDBackend,
    QuSpinEDConfig,
    QuSpinOperatorSpec,
    build_netket_hilbert,
    build_quspin_basis,
    has_netket,
    has_quspin,
    netket_lanczos_ground_state,
    operator_sum_to_netket_terms,
    operator_sum_to_quspin_spec,
    operator_sum_to_quspin_static,
    quspin_ground_state,
    to_netket_operator,
    to_quspin_hamiltonian,
)
from gaussianx.ed.quspin_bridge import _normalize_quspin_blocks
from gaussianx.lattice import PeriodicLattice
from gaussianx.operator import (
    Hubbard,
    OperatorWord,
    QuadraticFermion,
    Schwinger1D,
    SpinHamiltonian,
    boson_quadratic_word,
    factor_word,
    fermion_density_density_word,
    fermion_quadratic_word,
    fermion_spin_exchange_word,
    local_spin_word,
)
from gaussianx.vqs.matter_backend import (
    EffectiveHubbardHamiltonian,
    ExactMatterBackend,
    MatterBackend,
)

SRC_DIR = Path(__file__).resolve().parents[2] / "src"


# ---------------------------------------------------------------------------
# Exact Fock-space matrix reconstructors from pure-Python IR
# ---------------------------------------------------------------------------


def _reconstruct_netket_fermion_dense(ir: NetKetOperatorIR) -> np.ndarray:
    """Reconstruct exact `(2**N, 2**N)` dense matrix from `NetKetOperatorIR` fermion strings."""
    assert ir.kind == "fermion"
    space = fock.FermionFock(ir.n_modes, spinful=ir.spinful)
    c_ops, cd_ops = space.fermion_ops(dtype=jnp.complex128)
    c_np = [np.asarray(x, dtype=np.complex128) for x in c_ops]
    cd_np = [np.asarray(x, dtype=np.complex128) for x in cd_ops]
    dim = space.dim
    H = complex(ir.constant) * np.eye(dim, dtype=np.complex128)
    for term_str, coeff in ir.terms:
        prod = np.eye(dim, dtype=np.complex128)
        for tok in term_str.split():
            if tok.endswith("^"):
                prod = prod @ cd_np[int(tok[:-1])]
            else:
                prod = prod @ c_np[int(tok)]
        H = H + complex(coeff) * prod
    return H


def _reconstruct_netket_spin_dense(ir: NetKetOperatorIR) -> np.ndarray:
    """Reconstruct exact `(d**N, d**N)` dense matrix from `NetKetOperatorIR` spin local terms."""
    assert ir.kind == "spin"
    assert ir.spin is not None
    N = ir.n_sites
    d = round(2.0 * ir.spin + 1.0)
    dim = d**N
    H = complex(ir.constant) * np.eye(dim, dtype=np.complex128)
    for sites, op_mat, coeff in ir.terms:
        k = len(sites)
        rest = tuple(s for s in range(N) if s not in sites)
        perm = tuple(sites) + rest
        inv_perm = np.argsort(perm)
        op_full = np.kron(np.asarray(op_mat, dtype=np.complex128), np.eye(d ** (N - k), dtype=np.complex128))
        # Reshape into (d,)*N row and (d,)*N col, undo site permutation
        t = op_full.reshape((d,) * (2 * N))
        axes = tuple(inv_perm) + tuple(N + p for p in inv_perm)
        H = H + complex(coeff) * np.transpose(t, axes).reshape(dim, dim)
    return H


def _reconstruct_quspin_fermion_dense(spec: QuSpinOperatorSpec) -> np.ndarray:
    """Reconstruct exact `(2**N, 2**N)` dense matrix from QuSpin static fermion list."""
    assert spec.kind == "fermion"
    space = fock.FermionFock(spec.n_modes, spinful=spec.spinful)
    c_ops, cd_ops = space.fermion_ops(dtype=jnp.complex128)
    c_np = [np.asarray(x, dtype=np.complex128) for x in c_ops]
    cd_np = [np.asarray(x, dtype=np.complex128) for x in cd_ops]
    n_np = [cd_np[m] @ c_np[m] for m in range(spec.n_modes)]
    eye = np.eye(space.dim, dtype=np.complex128)

    def _single_char(ch: str, mode: int) -> np.ndarray:
        if ch == "I":
            return eye
        if ch == "+":
            return cd_np[mode]
        if ch == "-":
            return c_np[mode]
        if ch == "n":
            return n_np[mode]
        raise AssertionError(f"Unexpected QuSpin fermion op char {ch!r}")

    H = np.zeros((space.dim, space.dim), dtype=np.complex128)
    L = spec.n_sites
    for opstr, rows in spec.static:
        if spec.spinful:
            assert "|" in opstr, f"Spinful QuSpin opstr must contain '|', got {opstr!r}"
            up_str, dn_str = opstr.split("|", 1)
            n_up_ops = len(up_str)
            n_dn_ops = len(dn_str)
            for row in rows:
                coeff = complex(row[0])
                sites = [int(s) for s in row[1:]]
                assert len(sites) == n_up_ops + n_dn_ops
                prod = eye.copy()
                # Left of '|' is spin-up (gaussianx modes L..2L-1)
                for ch, s in zip(up_str, sites[:n_up_ops], strict=True):
                    prod = prod @ _single_char(ch, L + s)
                # Right of '|' is spin-down (gaussianx modes 0..L-1)
                for ch, s in zip(dn_str, sites[n_up_ops:], strict=True):
                    prod = prod @ _single_char(ch, s)
                H = H + coeff * prod
        else:
            assert "|" not in opstr
            for row in rows:
                coeff = complex(row[0])
                sites = [int(s) for s in row[1:]]
                assert len(sites) == len(opstr)
                prod = eye.copy()
                for ch, s in zip(opstr, sites, strict=True):
                    prod = prod @ _single_char(ch, s)
                H = H + coeff * prod
    return H


def _reconstruct_quspin_spin_dense(spec: QuSpinOperatorSpec) -> np.ndarray:
    """Reconstruct exact `(d**N, d**N)` dense matrix from QuSpin static spin list."""
    assert spec.kind == "spin"
    assert spec.spin is not None
    N = spec.n_sites
    space = fock.SpinFock(N, spin=spec.spin)
    d = int(space.local_dim)
    ox, oy, oz = space.local_spin_ops(pauli=spec.pauli, dtype=jnp.complex128)
    ox_np = np.asarray(ox, dtype=np.complex128)
    oy_np = np.asarray(oy, dtype=np.complex128)
    oz_np = np.asarray(oz, dtype=np.complex128)
    # QuSpin '+' and '-' on higher spins (pauli=False) are S+ = Sx + i Sy, S- = Sx - i Sy.
    sx_s, sy_s, _ = space.local_spin_ops(pauli=False, dtype=jnp.complex128)
    sp_np = np.asarray(sx_s, dtype=np.complex128) + 1.0j * np.asarray(sy_s, dtype=np.complex128)
    sm_np = np.asarray(sx_s, dtype=np.complex128) - 1.0j * np.asarray(sy_s, dtype=np.complex128)
    eye_d = np.eye(d, dtype=np.complex128)
    char_map = {
        "I": eye_d,
        "x": ox_np,
        "y": oy_np,
        "z": oz_np,
        "+": sp_np,
        "-": sm_np,
    }
    dim = d**N
    H = np.zeros((dim, dim), dtype=np.complex128)
    for opstr, rows in spec.static:
        for row in rows:
            coeff = complex(row[0])
            sites = [int(s) for s in row[1:]]
            assert len(sites) == len(opstr)
            local_factors = [eye_d.copy() for _ in range(N)]
            for ch, s in zip(opstr, sites, strict=True):
                local_factors[s] = local_factors[s] @ char_map[ch]
            term = local_factors[0]
            for fac in local_factors[1:]:
                term = np.kron(term, fac)
            H = H + coeff * term
    return H


# ---------------------------------------------------------------------------
# 1. Cold import & availability probe tests
# ---------------------------------------------------------------------------


def test_cold_import_does_not_load_ed_netket_or_quspin():
    """Core `import gaussianx` never loads `gaussianx.ed`, `netket`, or `quspin`."""
    env = os.environ.copy()
    env["PYTHONPATH"] = str(SRC_DIR)
    script = (
        "import sys, gaussianx; "
        "assert 'gaussianx.ed' not in sys.modules; "
        "assert 'netket' not in sys.modules; "
        "assert 'quspin' not in sys.modules; "
        "import gaussianx.ed as gx_ed; "
        "assert isinstance(gx_ed.has_netket(), bool); "
        "assert isinstance(gx_ed.has_quspin(), bool); "
        "assert 'netket' not in sys.modules; "
        "assert 'quspin' not in sys.modules; "
        "print('OK')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.stdout.strip().endswith("OK")


# ---------------------------------------------------------------------------
# 2. Pure-Python IR exact equivalence vs gaussianx.fock.to_dense (< 1e-13)
# ---------------------------------------------------------------------------


def test_hubbard_complex_peierls_and_effective_hubbard_ir_match_fock():
    """Hubbard (with complex Peierls hoppings + site U) & EffectiveHubbardHamiltonian match fock.to_dense < 1e-13."""
    with jax.enable_x64():
        L = 3
        lat = PeriodicLattice.chain(L)
        t_peierls = lat.hopping_matrix(t=1.2, A_vec=jnp.array([0.37]))
        t_peierls = t_peierls + jnp.diag(jnp.array([-0.3, 0.25, -0.1]))
        U_vec = jnp.array([2.4, 3.1, 1.7])
        H_hub = Hubbard(t_peierls, U_vec)

        sp = fock.FermionFock(2 * L, spinful=True)
        H_ref = np.asarray(fock.to_dense(H_hub, sp), dtype=np.complex128)

        nk_ir = operator_sum_to_netket_terms(H_hub)
        assert nk_ir.kind == "fermion" and nk_ir.spinful and nk_ir.n_sites == L and nk_ir.n_modes == 2 * L
        np.testing.assert_allclose(_reconstruct_netket_fermion_dense(nk_ir), H_ref, atol=1e-13)

        qs_spec = operator_sum_to_quspin_spec(H_hub)
        qs_static = operator_sum_to_quspin_static(H_hub)
        assert qs_spec.spinful and qs_spec.n_sites == L and qs_static == qs_spec.static
        np.testing.assert_allclose(_reconstruct_quspin_fermion_dense(qs_spec), H_ref, atol=1e-13)

        # EffectiveHubbardHamiltonian with complex t_mat, U, h_n, V_nn, const_shift, and zero peierls_omega
        V_nn = jnp.array([[0.4, -0.25, 0.1], [-0.25, 0.3, 0.2], [0.1, 0.2, -0.15]])
        h_n = jnp.array([0.15, -0.4, 0.22])
        H_eff = EffectiveHubbardHamiltonian(
            t_mat=t_peierls,
            U=U_vec,
            h_n=h_n,
            V_nn=V_nn,
            const_shift=jnp.asarray(-1.35),
            peierls_omega=jnp.zeros((L, L)),
        )
        H_eff_ref = np.asarray(fock.to_dense(H_eff, sp), dtype=np.complex128)
        np.testing.assert_allclose(
            _reconstruct_netket_fermion_dense(operator_sum_to_netket_terms(H_eff)),
            H_eff_ref,
            atol=1e-13,
        )
        np.testing.assert_allclose(
            _reconstruct_quspin_fermion_dense(operator_sum_to_quspin_spec(H_eff)),
            H_eff_ref,
            atol=1e-13,
        )

        # Nonzero peierls_omega must fail loudly rather than silently dropping density-dependent phases
        H_eff_omega = EffectiveHubbardHamiltonian(
            t_mat=t_peierls,
            U=U_vec,
            h_n=h_n,
            V_nn=V_nn,
            const_shift=jnp.asarray(0.0),
            peierls_omega=jnp.array([[0.0, 0.2, 0.0], [-0.2, 0.0, 0.1], [0.0, -0.1, 0.0]]),
        )
        with pytest.raises(NotImplementedError, match="peierls_omega"):
            operator_sum_to_netket_terms(H_eff_omega)
        with pytest.raises(NotImplementedError, match="peierls_omega"):
            operator_sum_to_quspin_static(H_eff_omega)


def test_quadratic_fermion_bdg_spinless_and_spinful_ir_match_fock():
    """QuadraticFermion (complex BdG with pairing & spin-flipping) matches fock.to_dense < 1e-13."""
    with jax.enable_x64():
        rng = np.random.default_rng(7)
        N = 4
        A = rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N))
        h11 = 0.5 * (A + A.conj().T)
        B = rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N))
        Delta = 0.5 * (B - B.T)
        H_f = np.block([[h11, Delta], [Delta.conj().T, -h11.T]])
        H_qf = QuadraticFermion(jnp.asarray(H_f), constant=0.73)

        # Spinless N=4
        sp_sl = fock.FermionFock(N, spinful=False)
        H_ref_sl = np.asarray(fock.to_dense(H_qf, sp_sl), dtype=np.complex128)
        np.testing.assert_allclose(
            _reconstruct_netket_fermion_dense(operator_sum_to_netket_terms(H_qf)),
            H_ref_sl,
            atol=1e-13,
        )
        np.testing.assert_allclose(
            _reconstruct_quspin_fermion_dense(operator_sum_to_quspin_spec(H_qf)),
            H_ref_sl,
            atol=1e-13,
        )

        # Spinful L=2 (N=4): exercises cross-spin hopping (+|-, -|+) AND cross-spin pairing (+|+, -|-)!
        sp_sf = fock.FermionFock(N, spinful=True)
        H_ref_sf = np.asarray(fock.to_dense(H_qf, sp_sf), dtype=np.complex128)
        np.testing.assert_allclose(
            _reconstruct_netket_fermion_dense(operator_sum_to_netket_terms(H_qf, spinful=True)),
            H_ref_sf,
            atol=1e-13,
        )
        qs_sf = operator_sum_to_quspin_spec(H_qf, spinful=True)
        assert qs_sf.spinful and qs_sf.n_sites == 2
        opstrs = {entry[0] for entry in qs_sf.static}
        assert {"+|-", "-|+", "+|+", "-|-"} <= opstrs
        np.testing.assert_allclose(_reconstruct_quspin_fermion_dense(qs_sf), H_ref_sf, atol=1e-13)


def test_general_fermion_operator_sum_all_word_kinds_match_fock():
    """Combined OperatorSum (hopping, pairing, density-density w/ offset, spin-exchange, 2-body, factor) matches fock."""
    with jax.enable_x64():
        rng = np.random.default_rng(19)
        L = 2
        N = 2 * L

        # Complex hopping with spin-flip terms
        A = rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N))
        M_hop = 0.5 * (A + A.conj().T)
        # Complex pairing
        P = rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N))
        Delta = 0.3 * (P - P.T)
        # Mode-level density-density with offset
        V_mode = rng.normal(size=(N, N))
        V_mode = 0.5 * (V_mode + V_mode.T)
        off_mode = rng.normal(size=(N,))
        # Site-summed density-density with offset
        V_site = np.array([[0.6, -0.35], [-0.35, 0.45]])
        off_site = np.array([0.2, -0.5])
        # Spin exchange with both onsite J_ii and bond J_ij
        J_ex = np.array([[0.4, 0.85], [0.85, -0.3]])
        # General complex 2-body tensor (Hermitianized: V_{ijkl} = V_{klij}^*)
        T_raw = 0.15 * (rng.normal(size=(N, N, N, N)) + 1j * rng.normal(size=(N, N, N, N)))
        V_2b = 0.5 * (T_raw + np.transpose(T_raw.conj(), (2, 3, 0, 1)))

        H = (
            fermion_quadratic_word(jnp.asarray(M_hop))
            + fermion_quadratic_word(jnp.asarray(Delta), kind="fermion_pairing")
            + fermion_density_density_word(jnp.asarray(V_mode), offset=jnp.asarray(off_mode))
            + fermion_density_density_word(jnp.asarray(V_site), offset=jnp.asarray(off_site))
            + OperatorWord(kind="hubbard_onsite", sector="fermion", coeff=jnp.array([1.3, -0.7]))
            + fermion_spin_exchange_word(jnp.asarray(J_ex))
            + OperatorWord(kind="fermion_2body_general", sector="fermion", coeff=jnp.asarray(V_2b))
            + 0.42
        )

        sp = fock.FermionFock(N, spinful=True)
        H_ref = np.asarray(fock.to_dense(H, sp), dtype=np.complex128)

        nk_ir = operator_sum_to_netket_terms(H, spinful=True)
        np.testing.assert_allclose(_reconstruct_netket_fermion_dense(nk_ir), H_ref, atol=1e-13)

        qs_spec = operator_sum_to_quspin_spec(H, spinful=True)
        np.testing.assert_allclose(_reconstruct_quspin_fermion_dense(qs_spec), H_ref, atol=1e-13)

        # factor_word wrapping a single-sector term unwraps cleanly with exact scaling
        H_wrapped = H + factor_word(0, fermion_quadratic_word(0.25 * jnp.eye(L)), sector="fermion")
        H_unwrapped = H + fermion_quadratic_word(0.25 * jnp.eye(L))
        H_wrap_ref = np.asarray(fock.to_dense(H_unwrapped, sp), dtype=np.complex128)
        np.testing.assert_allclose(
            _reconstruct_netket_fermion_dense(operator_sum_to_netket_terms(H_wrapped, spinful=True)),
            H_wrap_ref,
            atol=1e-13,
        )
        np.testing.assert_allclose(
            _reconstruct_quspin_fermion_dense(operator_sum_to_quspin_spec(H_wrapped, spinful=True)),
            H_wrap_ref,
            atol=1e-13,
        )

        # Also check spinless Schwinger1D (with staggered offset + electric-field density-density)
        H_schw = Schwinger1D(
            N=4,
            eps=jnp.asarray(1.2),
            mass=jnp.asarray(0.4),
            g=jnp.asarray(0.9),
            E0=jnp.asarray(0.35),
        )
        sp_schw = fock.FermionFock(4, spinful=False)
        H_schw_ref = np.asarray(fock.to_dense(H_schw, sp_schw), dtype=np.complex128)
        np.testing.assert_allclose(
            _reconstruct_netket_fermion_dense(operator_sum_to_netket_terms(H_schw)),
            H_schw_ref,
            atol=1e-13,
        )
        np.testing.assert_allclose(
            _reconstruct_quspin_fermion_dense(operator_sum_to_quspin_spec(H_schw)),
            H_schw_ref,
            atol=1e-13,
        )


def test_spin_hamiltonian_and_local_product_ir_match_fock():
    """SpinHamiltonian (S=1/2 pauli=True/False and S=1) and general local_product match fock.to_dense < 1e-13."""
    with jax.enable_x64():
        rng = np.random.default_rng(31)
        N = 4
        # General anisotropic spin-1/2 SpinHamiltonian with all 9 J^{ab} components and 3D field
        J_raw = rng.normal(size=(N, N, 3, 3))
        J_sym = 0.5 * (J_raw + np.swapaxes(np.swapaxes(J_raw, 0, 1), 2, 3))
        for i in range(N):
            J_sym[i, i] = 0.0
        h_field = rng.normal(size=(N, 3))

        for pauli_flag in (True, False):
            H_sp = SpinHamiltonian(jnp.asarray(J_sym), jnp.asarray(h_field), pauli=pauli_flag)
            sp = fock.SpinFock(N, spin=0.5)
            H_ref = np.asarray(fock.to_dense(H_sp, sp), dtype=np.complex128)

            nk_ir = operator_sum_to_netket_terms(H_sp)
            assert nk_ir.kind == "spin" and nk_ir.n_sites == N and nk_ir.spin == 0.5
            np.testing.assert_allclose(_reconstruct_netket_spin_dense(nk_ir), H_ref, atol=1e-13)

            qs_spec = operator_sum_to_quspin_spec(H_sp)
            assert qs_spec.pauli is pauli_flag
            np.testing.assert_allclose(_reconstruct_quspin_spin_dense(qs_spec), H_ref, atol=1e-13)

            # Explicit pauli override on QuSpin still reproduces the identical physical Hamiltonian!
            qs_override = operator_sum_to_quspin_spec(H_sp, pauli=not pauli_flag)
            assert qs_override.pauli is (not pauli_flag)
            np.testing.assert_allclose(_reconstruct_quspin_spin_dense(qs_override), H_ref, atol=1e-13)

        # Higher spin S=1 SpinHamiltonian (N=3 -> 27-dim space)
        N_s1 = 3
        H_s1 = SpinHamiltonian(
            jnp.asarray(J_sym[:N_s1, :N_s1]), jnp.asarray(h_field[:N_s1]), pauli=False
        )
        sp_s1 = fock.SpinFock(N_s1, spin=1.0)
        H_s1_ref = np.asarray(fock.to_dense(H_s1, sp_s1), dtype=np.complex128)
        np.testing.assert_allclose(
            _reconstruct_netket_spin_dense(operator_sum_to_netket_terms(H_s1, spin=1.0)),
            H_s1_ref,
            atol=1e-13,
        )
        qs_s1 = operator_sum_to_quspin_spec(H_s1, spin=1.0)
        assert qs_s1.pauli is False
        assert all("x" not in opstr and "y" not in opstr for opstr, _ in qs_s1.static)
        np.testing.assert_allclose(_reconstruct_quspin_spin_dense(qs_s1), H_s1_ref, atol=1e-13)

        # General spin-1/2 local_product with complex matrices, unsorted & repeated sites, and 3-body terms
        M1 = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
        M2 = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
        M3 = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
        M4 = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
        H_loc = (
            local_spin_word(
                jnp.array([[2, 0, 2], [1, 3, 0]]),
                jnp.array([[M1, M2, M3], [M2, M4, M1]]),
                jnp.array([0.7 - 0.2j, -0.4 + 0.5j]),
            )
            + local_spin_word(
                jnp.array([[1]]),
                jnp.array([[M3]]),
                jnp.array([1.1]),
            )
            + (0.3 - 0.1j)
        )
        sp_loc = fock.SpinFock(4, spin=0.5)
        H_loc_ref = np.asarray(fock.to_dense(H_loc, sp_loc), dtype=np.complex128)
        np.testing.assert_allclose(
            _reconstruct_netket_spin_dense(operator_sum_to_netket_terms(H_loc, n_sites=4)),
            H_loc_ref,
            atol=1e-13,
        )
        np.testing.assert_allclose(
            _reconstruct_quspin_spin_dense(operator_sum_to_quspin_spec(H_loc, n_sites=4)),
            H_loc_ref,
            atol=1e-13,
        )

        # Higher-spin S=1 local_product with (S^z)^2: NetKet IR handles it; QuSpin raises clearly
        _, _, sz1 = sp_s1.local_spin_ops(pauli=False, dtype=jnp.complex128)
        H_quad_s1 = local_spin_word(
            jnp.array([[0], [1]]),
            jnp.stack([sz1 @ sz1, sz1 @ sz1], axis=0)[:, None, :, :],
            jnp.array([0.5, -0.3]),
        )
        H_quad_ref = np.asarray(fock.to_dense(H_quad_s1, sp_s1), dtype=np.complex128)
        np.testing.assert_allclose(
            _reconstruct_netket_spin_dense(operator_sum_to_netket_terms(H_quad_s1, n_sites=3)),
            H_quad_ref,
            atol=1e-13,
        )
        with pytest.raises(ValueError, match="span\\{I, S\\+, S-, Sz\\}"):
            operator_sum_to_quspin_static(H_quad_s1, n_sites=3)


def test_validation_and_quspin_symmetry_block_normalization():
    """Unsupported words (twisted, bosonic, mixed) fail loudly; QuSpin block shorthands normalize cleanly."""
    with jax.enable_x64():
        t = jnp.array([[0.0, -1.0], [-1.0, 0.0]])
        twisted = fermion_quadratic_word(t, twist=jnp.array([0.1, -0.2]))
        with pytest.raises(ValueError, match="Twisted"):
            operator_sum_to_netket_terms(twisted)
        with pytest.raises(ValueError, match="Twisted"):
            operator_sum_to_quspin_static(twisted)

        bos_op = boson_quadratic_word(t)
        with pytest.raises(ValueError, match="Unsupported OperatorWord"):
            operator_sum_to_netket_terms(bos_op)

        mixed = fermion_quadratic_word(t) + local_spin_word(
            jnp.array([[0]]), jnp.array([[[[1.0, 0.0], [0.0, -1.0]]]]), jnp.array([1.0])
        )
        with pytest.raises(ValueError, match="Mixed"):
            operator_sum_to_quspin_static(mixed)

        # Symmetry block normalization (1D integer shorthands & explicit 2D tuples)
        b_1d = _normalize_quspin_blocks(4, kblock=1, pblock=-1, zblock=1)
        np.testing.assert_array_equal(b_1d["kblock"][0], np.array([1, 2, 3, 0]))
        assert b_1d["kblock"][1] == 1
        np.testing.assert_array_equal(b_1d["pblock"][0], np.array([3, 2, 1, 0]))
        assert b_1d["pblock"][1] == 1
        np.testing.assert_array_equal(b_1d["zblock"][0], np.array([-1, -2, -3, -4]))
        assert b_1d["zblock"][1] == 0

        tx = np.array([1, 0, 3, 2])
        ty = np.array([2, 3, 0, 1])
        b_2d = _normalize_quspin_blocks(4, blocks={"kxblock": (tx, 0), "kyblock": (ty, 1)})
        np.testing.assert_array_equal(b_2d["kxblock"][0], tx)
        assert b_2d["kyblock"][1] == 1


# ---------------------------------------------------------------------------
# 3. Clean ImportError instructions when optional packages are absent
# ---------------------------------------------------------------------------


def _block_import(monkeypatch, pkg_name: str) -> None:
    """Force `import <pkg_name>` to raise `ImportError` even if installed in the environment."""
    real_import = builtins.__import__

    def fake_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == pkg_name or name.startswith(pkg_name + "."):
            raise ImportError(f"Simulated missing optional package {pkg_name!r}")
        return real_import(name, globals, locals, fromlist, level)

    for key in list(sys.modules):
        if key == pkg_name or key.startswith(pkg_name + "."):
            monkeypatch.delitem(sys.modules, key, raising=False)
    monkeypatch.setattr(builtins, "__import__", fake_import)


def test_missing_netket_raises_clear_install_hint(monkeypatch):
    """Missing `netket` raises `ImportError` pointing to `uv pip install -e '.[ed]'`."""
    _block_import(monkeypatch, "netket")
    H_hub = Hubbard(jnp.array([[0.0, -1.0], [-1.0, 0.0]]), 2.0)

    for call in (
        lambda: build_netket_hilbert(H_hub, n_particles=(1, 1)),
        lambda: to_netket_operator(H_hub, n_particles=(1, 1)),
        lambda: netket_lanczos_ground_state(H_hub, n_particles=(1, 1)),
        lambda: NetKetEDBackend(2, 1, 1),
    ):
        with pytest.raises(ImportError, match=r"uv pip install -e '\.\[ed\]'"):
            call()


def test_missing_quspin_raises_clear_install_hint(monkeypatch):
    """Missing `quspin` raises `ImportError` pointing to `uv pip install -e '.[quspin]'`."""
    _block_import(monkeypatch, "quspin")
    H_hub = Hubbard(jnp.array([[0.0, -1.0], [-1.0, 0.0]]), 2.0)

    for call in (
        lambda: build_quspin_basis(H_hub, n_particles=(1, 1)),
        lambda: to_quspin_hamiltonian(H_hub, n_particles=(1, 1)),
        lambda: quspin_ground_state(H_hub, n_particles=(1, 1)),
        lambda: QuSpinEDBackend(2, 1, 1),
    ):
        with pytest.raises(ImportError, match=r"uv pip install -e '\.\[quspin\]'"):
            call()


# ---------------------------------------------------------------------------
# 4. MatterBackend protocol conformance & mocked end-to-end backend tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backend_cls", [NetKetEDBackend, QuSpinEDBackend])
def test_ed_backends_conform_to_matter_backend_protocol(backend_cls):
    """Both `NetKetEDBackend` and `QuSpinEDBackend` satisfy `MatterBackend` runtime & signature contracts."""
    stub = object.__new__(backend_cls)
    assert isinstance(stub, MatterBackend)

    required_methods = (
        "solve_ground",
        "step_real_time",
        "moments",
        "density_density_time_derivative",
        "pair_correlations",
        "expect_operator",
    )
    for name in required_methods:
        proto_sig = inspect.signature(getattr(MatterBackend, name))
        impl_sig = inspect.signature(getattr(backend_cls, name))
        assert list(impl_sig.parameters.keys()) == list(proto_sig.parameters.keys()), (
            f"{backend_cls.__name__}.{name} signature mismatch: {impl_sig} vs {proto_sig}"
        )


def _install_fake_netket(monkeypatch, *, down_first: bool):
    """Install a faithful in-memory fake `netket` module backed by `scipy.sparse` & `gaussianx.fock`."""
    from scipy import sparse
    from scipy.sparse import linalg as spla

    class FakeSpinOrbitalFermions:
        def __init__(self, n_orbitals, s=None, n_fermions=None, n_fermions_per_spin=None):
            self.n_orbitals = int(n_orbitals)
            self.spin = s
            self.n_spin_subsectors = 1 if s is None else round(2 * s + 1)
            self.size = self.n_orbitals * self.n_spin_subsectors
            full_sp = fock.FermionFock(self.size)
            occ = np.asarray(full_sp.occupations, dtype=np.int64)
            if s is not None and n_fermions_per_spin is not None:
                n0, n1 = int(n_fermions_per_spin[0]), int(n_fermions_per_spin[1])
                mask = (np.sum(occ[:, : self.n_orbitals], axis=1) == n0) & (
                    np.sum(occ[:, self.n_orbitals :], axis=1) == n1
                )
            elif n_fermions is not None:
                mask = np.sum(occ, axis=1) == int(n_fermions)
            else:
                mask = np.ones((full_sp.dim,), dtype=bool)
            self._full_indices = np.nonzero(mask)[0]
            self._states = occ[mask].astype(np.float64)
            self.n_states = int(self._states.shape[0])

        def _get_index(self, site: int, sz: int) -> int:
            if down_first:
                block = 0 if sz == -1 else 1
            else:
                block = 1 if sz == -1 else 0
            return block * self.n_orbitals + int(site)

        def all_states(self):
            return self._states.copy()

    class FakeSpin:
        def __init__(self, s=0.5, N=1, total_sz=None):
            self.s = float(s)
            self.N = int(N)
            self.total_sz = total_sz
            self.n_states = round(2 * self.s + 1) ** self.N

    class FakeAbstractOperator:
        pass

    class FakeFermionOperator2nd(FakeAbstractOperator):
        def __init__(self, hilbert, terms=None, weights=None, constant=0.0, cutoff=1e-10, dtype=None):
            self.hilbert = hilbert
            self.terms = list(terms or [])
            self.weights = list(weights or [])
            self.constant = constant
            self.dtype = np.dtype(np.complex128 if dtype is None else dtype)
            ir = NetKetOperatorIR(
                kind="fermion",
                n_modes=hilbert.size,
                terms=tuple(zip(self.terms, self.weights, strict=True)),
                constant=constant,
                spinful=hilbert.spin is not None,
            )
            full_mat = _reconstruct_netket_fermion_dense(ir)
            idx = hilbert._full_indices
            sub = full_mat[np.ix_(idx, idx)]
            if not np.issubdtype(self.dtype, np.complexfloating):
                sub = np.real(sub)
            self._mat = sub.astype(self.dtype, copy=False)

        def to_sparse(self):
            return sparse.csr_matrix(self._mat)

    class FakeLocalOperator(FakeAbstractOperator):
        def __init__(self, hilbert, operators=None, acting_on=None, constant=0.0, dtype=None):
            self.hilbert = hilbert
            self.dtype = np.dtype(np.complex128 if dtype is None else dtype)
            ir = NetKetOperatorIR(
                kind="spin",
                n_modes=hilbert.N,
                terms=tuple((tuple(s), np.asarray(m), 1.0) for s, m in zip(acting_on or [], operators or [], strict=True)),
                constant=constant,
                spin=hilbert.s,
            )
            dense = _reconstruct_netket_spin_dense(ir)
            if not np.issubdtype(self.dtype, np.complexfloating):
                dense = np.real(dense)
            self._mat = dense.astype(self.dtype, copy=False)

        def to_sparse(self):
            return sparse.csr_matrix(self._mat)

    def fake_full_ed(op, compute_eigenvectors=False):
        w, v = np.linalg.eigh(op._mat)
        return (w, v) if compute_eigenvectors else w

    def fake_lanczos_ed(op, *, k=1, compute_eigenvectors=False, matrix_free=False, scipy_args=None):
        del matrix_free
        kw = {} if scipy_args is None else dict(scipy_args)
        w, v = spla.eigsh(op.to_sparse(), k=k, which="SA", **kw)
        order = np.argsort(w)
        w, v = w[order], v[:, order]
        return (w, v) if compute_eigenvectors else w

    nk_mod = types.ModuleType("netket")
    hilbert_mod = types.ModuleType("netket.hilbert")
    hilbert_mod.SpinOrbitalFermions = FakeSpinOrbitalFermions
    hilbert_mod.Spin = FakeSpin
    op_mod = types.ModuleType("netket.operator")
    op_mod.AbstractOperator = FakeAbstractOperator
    op_mod.FermionOperator2nd = FakeFermionOperator2nd
    op_mod.LocalOperator = FakeLocalOperator
    exact_mod = types.ModuleType("netket.exact")
    exact_mod.full_ed = fake_full_ed
    exact_mod.lanczos_ed = fake_lanczos_ed
    nk_mod.hilbert = hilbert_mod
    nk_mod.operator = op_mod
    nk_mod.exact = exact_mod

    monkeypatch.setitem(sys.modules, "netket", nk_mod)
    monkeypatch.setitem(sys.modules, "netket.hilbert", hilbert_mod)
    monkeypatch.setitem(sys.modules, "netket.operator", op_mod)
    monkeypatch.setitem(sys.modules, "netket.exact", exact_mod)


def _install_fake_quspin(monkeypatch):
    """Install a faithful in-memory fake `quspin` module backed by `scipy.sparse` & `gaussianx.fock`."""
    from scipy.linalg import expm
    from scipy.sparse import csr_matrix
    from scipy.sparse.linalg import eigsh

    class FakeSpinfulBasis:
        def __init__(self, N, Nf=None, double_occupancy=True, **blocks):
            self.N = int(N)
            self.Nf = Nf
            self.double_occupancy = double_occupancy
            self.blocks = blocks
            full_sp = fock.FermionFock(2 * self.N, spinful=True)
            occ = np.asarray(full_sp.occupations, dtype=np.int64)
            # In gaussianx: 0..N-1 is dn, N..2N-1 is up. QuSpin Nf = (N_up, N_dn).
            if isinstance(Nf, tuple):
                n_up, n_dn = int(Nf[0]), int(Nf[1])
                mask = (np.sum(occ[:, : self.N], axis=1) == n_dn) & (
                    np.sum(occ[:, self.N :], axis=1) == n_up
                )
            elif isinstance(Nf, list):
                mask = np.zeros((full_sp.dim,), dtype=bool)
                for n_up, n_dn in Nf:
                    mask |= (np.sum(occ[:, : self.N], axis=1) == int(n_dn)) & (
                        np.sum(occ[:, self.N :], axis=1) == int(n_up)
                    )
            else:
                mask = np.ones((full_sp.dim,), dtype=bool)
            self._full_indices = np.nonzero(mask)[0]
            self.Ns = int(self._full_indices.shape[0])

        def project_from(self, v, sparse=False):
            del sparse
            return np.asarray(v, dtype=np.complex128)

    class FakeSpinlessBasis:
        def __init__(self, N, Nf=None, **blocks):
            self.N = int(N)
            self.Nf = Nf
            self.blocks = blocks
            full_sp = fock.FermionFock(self.N, spinful=False)
            occ = np.asarray(full_sp.occupations, dtype=np.int64)
            mask = np.ones((full_sp.dim,), dtype=bool) if Nf is None else (np.sum(occ, axis=1) == int(Nf))
            self._full_indices = np.nonzero(mask)[0]
            self.Ns = int(self._full_indices.shape[0])

    class FakeSpinBasis:
        def __init__(self, N, S="1/2", pauli=True, Nup=None, **blocks):
            self.N = int(N)
            self.S = S
            self.spin = float(int(S.split("/")[0]) / 2.0) if "/" in S else float(S)
            self.pauli = bool(pauli)
            self.Nup = Nup
            self.blocks = blocks
            self.Ns = round(2 * self.spin + 1) ** self.N

    class FakeHamiltonian:
        def __init__(self, static, dynamic, basis, dtype=np.float64, **kwargs):
            del dynamic, kwargs
            self.basis = basis
            self.dtype = np.dtype(dtype)
            self.Ns = int(basis.Ns)
            if isinstance(basis, FakeSpinfulBasis):
                spec = QuSpinOperatorSpec("fermion", basis.N, 2 * basis.N, True, None, False, static)
                full_mat = _reconstruct_quspin_fermion_dense(spec)
                idx = basis._full_indices
                sub = full_mat[np.ix_(idx, idx)]
            elif isinstance(basis, FakeSpinlessBasis):
                spec = QuSpinOperatorSpec("fermion", basis.N, basis.N, False, None, False, static)
                full_mat = _reconstruct_quspin_fermion_dense(spec)
                idx = basis._full_indices
                sub = full_mat[np.ix_(idx, idx)]
            else:
                spec = QuSpinOperatorSpec("spin", basis.N, basis.N, False, basis.spin, basis.pauli, static)
                sub = _reconstruct_quspin_spin_dense(spec)
            if not np.issubdtype(self.dtype, np.complexfloating):
                sub = np.real(sub)
            self._mat = sub.astype(self.dtype, copy=False)

        def eigh(self):
            return np.linalg.eigh(self._mat)

        def eigsh(self, k=1, which="SA", **kwargs):
            return eigsh(csr_matrix(self._mat), k=k, which=which, **kwargs)

        def dot(self, v):
            return self._mat @ np.asarray(v)

        def expt_value(self, v):
            v_arr = np.asarray(v)
            return np.vdot(v_arr, self._mat @ v_arr)

        def evolve(self, v0, t0, times):
            dt = float(times) - float(t0)
            return expm(-1.0j * dt * self._mat) @ np.asarray(v0, dtype=np.complex128)

    class FakeExpOp:
        def __init__(self, H, a=1.0):
            self._mat = expm(complex(a) * H._mat)

        def dot(self, v):
            return self._mat @ np.asarray(v, dtype=np.complex128)

    qs_mod = types.ModuleType("quspin")
    basis_mod = types.ModuleType("quspin.basis")
    basis_mod.spinful_fermion_basis_general = FakeSpinfulBasis
    basis_mod.spinless_fermion_basis_general = FakeSpinlessBasis
    basis_mod.spin_basis_general = FakeSpinBasis
    ops_mod = types.ModuleType("quspin.operators")
    ops_mod.hamiltonian = FakeHamiltonian
    ops_mod.exp_op = FakeExpOp
    qs_mod.basis = basis_mod
    qs_mod.operators = ops_mod

    monkeypatch.setitem(sys.modules, "quspin", qs_mod)
    monkeypatch.setitem(sys.modules, "quspin.basis", basis_mod)
    monkeypatch.setitem(sys.modules, "quspin.operators", ops_mod)


@pytest.mark.parametrize("down_first", [True, False])
def test_netket_ed_backend_matches_exact_matter_backend_via_mock(monkeypatch, down_first):
    """`NetKetEDBackend` matches `ExactMatterBackend` on ground state, moments, real time, dC/dt, and pairing."""
    _install_fake_netket(monkeypatch, down_first=down_first)
    with jax.enable_x64():
        L = 3
        lat = PeriodicLattice.chain(L)
        t_mat = lat.hopping_matrix(t=1.0, A_vec=jnp.array([0.23])) + jnp.diag(
            jnp.array([-0.2, 0.15, 0.05])
        )
        H_eff = EffectiveHubbardHamiltonian(
            t_mat=t_mat,
            U=jnp.array([2.5, 1.8, 3.0]),
            h_n=jnp.array([0.1, -0.3, 0.2]),
            V_nn=jnp.array([[0.3, -0.4, 0.15], [-0.4, 0.2, -0.25], [0.15, -0.25, 0.1]]),
            const_shift=jnp.asarray(-0.75),
        )
        # Asymmetric electron counts (n_dn=1, n_up=2) explicitly verify spin-block ordering!
        ref_be = ExactMatterBackend.from_sector(L, 1, 2)
        nk_be = NetKetEDBackend(L, 1, 2, config=NetKetEDConfig(tol=1e-13))
        assert isinstance(nk_be, MatterBackend)

        st_ref, mom_ref = ref_be.solve_ground(H_eff, tol=1e-13)
        st_nk, mom_nk = nk_be.solve_ground(H_eff, tol=1e-13)

        np.testing.assert_allclose(mom_nk.energy, mom_ref.energy, atol=1e-11)
        np.testing.assert_allclose(mom_nk.density, mom_ref.density, atol=1e-11)
        np.testing.assert_allclose(mom_nk.one_rdm_dn, mom_ref.one_rdm_dn, atol=1e-11)
        np.testing.assert_allclose(mom_nk.one_rdm_up, mom_ref.one_rdm_up, atol=1e-11)
        np.testing.assert_allclose(mom_nk.nn_dd, mom_ref.nn_dd, atol=1e-11)
        np.testing.assert_allclose(mom_nk.nn_uu, mom_ref.nn_uu, atol=1e-11)
        np.testing.assert_allclose(mom_nk.nn_du, mom_ref.nn_du, atol=1e-11)

        bonds = [(0, 1), (1, 2), (0, 2)]
        p_ref = ref_be.pair_correlations(st_ref, bonds=bonds)
        p_nk = nk_be.pair_correlations(st_nk, bonds=bonds)
        np.testing.assert_allclose(p_nk.P_s_ij, p_ref.P_s_ij, atol=1e-11)
        np.testing.assert_allclose(p_nk.P_bond, p_ref.P_bond, atol=1e-11)

        # Quench with shifted potential and verify real-time step + dC/dt!
        H_quench = EffectiveHubbardHamiltonian(
            t_mat=t_mat,
            U=H_eff.U,
            h_n=jnp.array([-0.5, 0.4, 0.1]),
            V_nn=H_eff.V_nn,
            const_shift=H_eff.const_shift,
        )
        st_ref_t, mom_ref_t = ref_be.step_real_time(st_ref, H_quench, dt=0.35)
        st_nk_t, mom_nk_t = nk_be.step_real_time(st_nk, H_quench, dt=0.35)
        np.testing.assert_allclose(mom_nk_t.energy, mom_ref_t.energy, atol=1e-11)
        np.testing.assert_allclose(mom_nk_t.density, mom_ref_t.density, atol=1e-11)
        np.testing.assert_allclose(mom_nk_t.one_rdm_dn, mom_ref_t.one_rdm_dn, atol=1e-11)
        np.testing.assert_allclose(mom_nk_t.one_rdm_up, mom_ref_t.one_rdm_up, atol=1e-11)

        dC_ref = ref_be.density_density_time_derivative(st_ref_t, H_quench)
        dC_nk = nk_be.density_density_time_derivative(st_nk_t, H_quench)
        np.testing.assert_allclose(dC_nk, dC_ref, atol=1e-11)

        # Also test netket_lanczos_ground_state on a SpinHamiltonian
        H_tfim = SpinHamiltonian.tfim_chain(4, J=1.0, g=0.8)
        e0_ref, _ = fock.ground_state(fock.compile_operator(H_tfim, fock.SpinFock(4)))
        e0_nk, _ = netket_lanczos_ground_state(H_tfim)
        np.testing.assert_allclose(e0_nk, e0_ref, atol=1e-11)


def test_quspin_ed_backend_matches_exact_matter_backend_via_mock(monkeypatch):
    """`QuSpinEDBackend` matches `ExactMatterBackend` on ground state, moments, real time, dC/dt, and pairing."""
    _install_fake_quspin(monkeypatch)
    with jax.enable_x64():
        L = 3
        lat = PeriodicLattice.chain(L)
        t_mat = lat.hopping_matrix(t=1.0, A_vec=jnp.array([0.23])) + jnp.diag(
            jnp.array([-0.2, 0.15, 0.05])
        )
        H_eff = EffectiveHubbardHamiltonian(
            t_mat=t_mat,
            U=jnp.array([2.5, 1.8, 3.0]),
            h_n=jnp.array([0.1, -0.3, 0.2]),
            V_nn=jnp.array([[0.3, -0.4, 0.15], [-0.4, 0.2, -0.25], [0.15, -0.25, 0.1]]),
            const_shift=jnp.asarray(-0.75),
        )
        # Asymmetric electron counts (n_dn=1, n_up=2) explicitly verify Nf=(n_up, n_dn) translation!
        ref_be = ExactMatterBackend.from_sector(L, 1, 2)
        qs_be = QuSpinEDBackend(L, 1, 2, config=QuSpinEDConfig(dense_threshold=4, tol=1e-13))
        assert isinstance(qs_be, MatterBackend)
        assert qs_be.basis.Nf == (2, 1)

        st_ref, mom_ref = ref_be.solve_ground(H_eff, tol=1e-13)
        st_qs, mom_qs = qs_be.solve_ground(H_eff, tol=1e-13)

        np.testing.assert_allclose(mom_qs.energy, mom_ref.energy, atol=1e-11)
        np.testing.assert_allclose(mom_qs.density, mom_ref.density, atol=1e-11)
        np.testing.assert_allclose(mom_qs.one_rdm_dn, mom_ref.one_rdm_dn, atol=1e-11)
        np.testing.assert_allclose(mom_qs.one_rdm_up, mom_ref.one_rdm_up, atol=1e-11)
        np.testing.assert_allclose(mom_qs.nn_dd, mom_ref.nn_dd, atol=1e-11)
        np.testing.assert_allclose(mom_qs.nn_uu, mom_ref.nn_uu, atol=1e-11)
        np.testing.assert_allclose(mom_qs.nn_du, mom_ref.nn_du, atol=1e-11)

        bonds = [(0, 1), (1, 2), (0, 2)]
        p_ref = ref_be.pair_correlations(st_ref, bonds=bonds)
        p_qs = qs_be.pair_correlations(st_qs, bonds=bonds)
        np.testing.assert_allclose(p_qs.P_s_ij, p_ref.P_s_ij, atol=1e-11)
        np.testing.assert_allclose(p_qs.P_bond, p_ref.P_bond, atol=1e-11)

        H_quench = EffectiveHubbardHamiltonian(
            t_mat=t_mat,
            U=H_eff.U,
            h_n=jnp.array([-0.5, 0.4, 0.1]),
            V_nn=H_eff.V_nn,
            const_shift=H_eff.const_shift,
        )
        st_ref_t, mom_ref_t = ref_be.step_real_time(st_ref, H_quench, dt=0.35)
        st_qs_t, mom_qs_t = qs_be.step_real_time(st_qs, H_quench, dt=0.35)
        np.testing.assert_allclose(mom_qs_t.energy, mom_ref_t.energy, atol=1e-11)
        np.testing.assert_allclose(mom_qs_t.density, mom_ref_t.density, atol=1e-11)
        np.testing.assert_allclose(mom_qs_t.one_rdm_dn, mom_ref_t.one_rdm_dn, atol=1e-11)
        np.testing.assert_allclose(mom_qs_t.one_rdm_up, mom_ref_t.one_rdm_up, atol=1e-11)

        dC_ref = ref_be.density_density_time_derivative(st_ref_t, H_quench)
        dC_qs = qs_be.density_density_time_derivative(st_qs_t, H_quench)
        np.testing.assert_allclose(dC_qs, dC_ref, atol=1e-11)

        # Also test quspin_ground_state on a SpinHamiltonian with kblock/pblock/zblock passed
        H_tfim = SpinHamiltonian.tfim_chain(4, J=1.0, g=0.8)
        e0_ref, _ = fock.ground_state(fock.compile_operator(H_tfim, fock.SpinFock(4)))
        e0_qs, _ = quspin_ground_state(H_tfim, kblock=0, pblock=1, zblock=1)
        np.testing.assert_allclose(e0_qs, e0_ref, atol=1e-11)


# ---------------------------------------------------------------------------
# 5. Live optional integration tests (executed when netket / quspin installed)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not has_netket(), reason="optional netket extra not installed")
def test_live_netket_hubbard_and_spin_match_fock():
    """Live NetKet integration test matching `gaussianx.fock` to < 1e-10."""
    with jax.enable_x64():
        H_hub = Hubbard(PeriodicLattice.chain(4).hopping_matrix(t=1.0), U=3.0)
        e_ref, _ = fock.ground_state(
            fock.compile_operator(H_hub, fock.FermionFock(8, (2, 2)))
        )
        e_nk, _ = netket_lanczos_ground_state(H_hub, n_particles=(2, 2))
        np.testing.assert_allclose(e_nk, e_ref, atol=1e-10)

        H_tfim = SpinHamiltonian.tfim_chain(4, J=1.0, g=0.9)
        e_s_ref, _ = fock.ground_state(fock.compile_operator(H_tfim, fock.SpinFock(4)))
        e_s_nk, _ = netket_lanczos_ground_state(H_tfim)
        np.testing.assert_allclose(e_s_nk, e_s_ref, atol=1e-10)


@pytest.mark.skipif(not has_quspin(), reason="optional quspin extra not installed")
def test_live_quspin_hubbard_and_spin_match_fock():
    """Live QuSpin integration test (with symmetry blocks) matching `gaussianx.fock` to < 1e-10."""
    with jax.enable_x64():
        H_hub = Hubbard(PeriodicLattice.chain(4).hopping_matrix(t=1.0), U=3.0)
        e_ref, _ = fock.ground_state(
            fock.compile_operator(H_hub, fock.FermionFock(8, (2, 2)))
        )
        # The half-filled four-site ring is an open shell: its ground state has momentum pi (kblock=2).
        sectors = [quspin_ground_state(H_hub, n_particles=(2, 2), kblock=k)[0] for k in range(4)]
        assert int(np.argmin(sectors)) == 2
        np.testing.assert_allclose(sectors[2], e_ref, atol=1e-10)

        H_tfim = SpinHamiltonian.tfim_chain(4, J=1.0, g=0.9)
        e_s_ref, _ = fock.ground_state(fock.compile_operator(H_tfim, fock.SpinFock(4)))
        e_s_qs, _ = quspin_ground_state(H_tfim, kblock=0, pblock=1, zblock=1)
        np.testing.assert_allclose(e_s_qs, e_s_ref, atol=1e-10)
