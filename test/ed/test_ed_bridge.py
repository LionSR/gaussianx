"""QuSpin exact-diagonalization bridge (`gaussianx.ed`)."""

from __future__ import annotations

import builtins
import copy
import inspect
import os
import subprocess
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gaussianx import fock
from gaussianx.ed import (
    QuSpinEDBackend,
    QuSpinEDConfig,
    QuSpinOperatorSpec,
    build_quspin_basis,
    has_quspin,
    operator_sum_to_quspin_spec,
    operator_sum_to_quspin_static,
    plan,
    quspin_ground_state,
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
from gaussianx.vqs.exact_sector import SpinSectorSpace
from gaussianx.vqs.matter_backend import (
    EffectiveHubbardHamiltonian,
    MatterBackend,
)

SRC_DIR = Path(__file__).resolve().parents[2] / "src"


# ---------------------------------------------------------------------------
# Exact Fock-space matrices of QuSpin operator lists
# ---------------------------------------------------------------------------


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
            _reconstruct_quspin_fermion_dense(operator_sum_to_quspin_spec(H_qf)),
            H_ref_sl,
            atol=1e-13,
        )

        # Spinful L=2 (N=4): exercises cross-spin hopping (+|-, -|+) AND cross-spin pairing (+|+, -|-)!
        sp_sf = fock.FermionFock(N, spinful=True)
        H_ref_sf = np.asarray(fock.to_dense(H_qf, sp_sf), dtype=np.complex128)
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

        qs_spec = operator_sum_to_quspin_spec(H, spinful=True)
        np.testing.assert_allclose(_reconstruct_quspin_fermion_dense(qs_spec), H_ref, atol=1e-13)

        # factor_word wrapping a single-sector term unwraps cleanly with exact scaling
        H_wrapped = H + factor_word(0, fermion_quadratic_word(0.25 * jnp.eye(L)), sector="fermion")
        H_unwrapped = H + fermion_quadratic_word(0.25 * jnp.eye(L))
        H_wrap_ref = np.asarray(fock.to_dense(H_unwrapped, sp), dtype=np.complex128)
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
            _reconstruct_quspin_spin_dense(operator_sum_to_quspin_spec(H_loc, n_sites=4)),
            H_loc_ref,
            atol=1e-13,
        )

        # Higher-spin S=1 local_product with (S^z)^2 lies outside QuSpin's operator strings
        _, _, sz1 = sp_s1.local_spin_ops(pauli=False, dtype=jnp.complex128)
        H_quad_s1 = local_spin_word(
            jnp.array([[0], [1]]),
            jnp.stack([sz1 @ sz1, sz1 @ sz1], axis=0)[:, None, :, :],
            jnp.array([0.5, -0.3]),
        )
        with pytest.raises(ValueError, match="span\\{I, S\\+, S-, Sz\\}"):
            operator_sum_to_quspin_static(H_quad_s1, n_sites=3)


def test_validation_and_quspin_symmetry_block_normalization():
    """Unsupported words (twisted, bosonic, mixed) fail loudly; QuSpin block shorthands normalize cleanly."""
    with jax.enable_x64():
        t = jnp.array([[0.0, -1.0], [-1.0, 0.0]])
        twisted = fermion_quadratic_word(t, twist=jnp.array([0.1, -0.2]))
        with pytest.raises(ValueError, match="Twisted"):
            operator_sum_to_quspin_static(twisted)

        bos_op = boson_quadratic_word(t)
        with pytest.raises(ValueError, match="Unsupported OperatorWord"):
            operator_sum_to_quspin_static(bos_op)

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
    """`plan` without `netket` raises `ImportError` pointing to `uv pip install -e '.[quspin]'`."""
    _block_import(monkeypatch, "netket")
    with jax.enable_x64():
        lattice = PeriodicLattice.chain(4)
        H = EffectiveHubbardHamiltonian.from_hopping(lattice.hopping_matrix(), U=4.0)
        with pytest.raises(ImportError, match=r"uv pip install -e '\.\[quspin\]'"):
            plan(H, lattice=lattice, n_particles=(2, 2))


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
# 4. MatterBackend protocol conformance
# ---------------------------------------------------------------------------


def test_ed_backend_conforms_to_matter_backend_protocol():
    """`QuSpinEDBackend` has the method signatures of `MatterBackend`."""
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
        impl_sig = inspect.signature(getattr(QuSpinEDBackend, name))
        assert list(impl_sig.parameters.keys()) == list(proto_sig.parameters.keys()), (
            f"QuSpinEDBackend.{name} signature mismatch: {impl_sig} vs {proto_sig}"
        )


# ---------------------------------------------------------------------------
# 5. Live integration tests (executed when quspin is installed)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not has_quspin(), reason="optional quspin extra not installed")
def test_live_quspin_backend_matches_fock():
    """`QuSpinEDBackend` matches `gaussianx.fock` on the ground state, its densities, a real-time step and dC/dt."""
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
        H_quench = copy.replace(H_eff, h_n=jnp.array([-0.5, 0.4, 0.1]))
        # Asymmetric electron counts (n_dn=1, n_up=2) check the order of the spin blocks
        space = SpinSectorSpace.create(L, 1, 2)
        qs_be = QuSpinEDBackend(L, 1, 2, config=QuSpinEDConfig(dense_threshold=4, tol=1e-13))
        assert isinstance(qs_be, MatterBackend)

        def densities(psi):
            p = np.abs(np.asarray(psi).reshape(space.shape)) ** 2
            od, ou = np.asarray(space.occ_dn), np.asarray(space.occ_up)
            p_dn, p_up = p.sum(axis=1), p.sum(axis=0)
            return p_dn @ od + p_up @ ou, ((od * p_dn[:, None]).T @ od, (ou * p_up[:, None]).T @ ou, od.T @ p @ ou)

        def overlap(state, psi):
            ref = qs_be.sector_state(np.asarray(psi).reshape(space.shape), space.occ_dn, space.occ_up).psi
            return abs(np.vdot(ref, state.psi)) / (np.linalg.norm(ref) * np.linalg.norm(state.psi))

        e_fock, psi_fock = fock.ground_state(fock.compile_operator(H_eff, space))
        st_qs, mom_qs = qs_be.solve_ground(H_eff, tol=1e-13)
        np.testing.assert_allclose(mom_qs.energy, e_fock, atol=1e-11)
        np.testing.assert_allclose(overlap(st_qs, psi_fock), 1.0, atol=1e-10)
        n_ref, nn_ref = densities(psi_fock)
        np.testing.assert_allclose(mom_qs.density, n_ref, atol=1e-10)
        for got, ref in zip((mom_qs.nn_dd, mom_qs.nn_uu, mom_qs.nn_du), nn_ref, strict=True):
            np.testing.assert_allclose(got, ref, atol=1e-10)

        # Align the global phase, then quench
        st_ref = qs_be.sector_state(np.asarray(psi_fock).reshape(space.shape), space.occ_dn, space.occ_up)
        H_q = fock.compile_operator(H_quench, space)
        psi_t = fock.expm_step(H_q, psi_fock, 0.35)
        st_qs_t, mom_qs_t = qs_be.step_real_time(st_ref, H_quench, dt=0.35)
        np.testing.assert_allclose(overlap(st_qs_t, psi_t), 1.0, atol=1e-10)
        np.testing.assert_allclose(mom_qs_t.density, densities(psi_t)[0], atol=1e-10)

        # dC/dt against a central difference of the spin-summed <n_i n_j> along the quench
        def nn(psi):
            n_dd, n_uu, n_du = densities(psi)[1]
            return n_dd + n_uu + n_du + n_du.T

        h = 1e-4
        dC_ref = (nn(fock.expm_step(H_q, psi_t, h)) - nn(fock.expm_step(H_q, psi_t, -h))) / (2 * h)
        np.testing.assert_allclose(qs_be.density_density_time_derivative(st_qs_t, H_quench), dC_ref, atol=1e-7)


@pytest.mark.skipif(not has_quspin(), reason="optional quspin extra not installed")
def test_symmetry_sectors_reproduce_the_full_space():
    """The sectors cover the full space, and the lowest one, here a triplet odd under inversion, has its ground state."""
    with jax.enable_x64():
        N, n = 6, 2
        lat = PeriodicLattice.chain(N)
        q = np.asarray(lat.q_grid)[:, 0]
        wave = np.exp(1j * np.outer(q, lat.coords[:, 0]))
        V = jnp.asarray(np.real(wave.conj().T @ np.diag(1.1 * np.cos(q) - 1.1) @ wave) / N)
        H = EffectiveHubbardHamiltonian(
            t_mat=lat.hopping_matrix(1.0), U=jnp.asarray(5.0), h_n=jnp.full(N, -0.3), V_nn=V, const_shift=jnp.asarray(1.7)
        )
        sectors = plan(H, lattice=lat, n_particles=(n, n))
        by_sector = QuSpinEDBackend(N, n, n, sectors=sectors)
        full = QuSpinEDBackend(N, n, n)

        def spectrum(backend, sector):
            operator, coefficients = backend.sector_operators(sector).hamiltonian(H)
            return np.repeat(np.linalg.eigvalsh(operator.toarray(coefficients)), sector.multiplicity)

        union = np.sort(np.concatenate([spectrum(by_sector, s) for s in sectors]))
        np.testing.assert_allclose(union, spectrum(full, full.sectors[0]), atol=1e-11)
        np.testing.assert_allclose(by_sector.lowest_levels(H), union[:2] + float(H.const_shift), atol=1e-10)
        # two electrons of one spin and one of the other: the ground states at k and -k are degenerate
        for sectors_3 in (None, plan(H, lattice=lat, n_particles=(1, 2))):
            e0, e1 = QuSpinEDBackend(N, 1, 2, sectors=sectors_3).lowest_levels(H)
            np.testing.assert_allclose(e0, e1, atol=1e-10)

        state, mom = by_sector.solve_ground(H)
        state_full, mom_full = full.solve_ground(H)
        assert state.sector.name == "k=(0)pi p=- S odd" and not state.degenerate
        assert by_sector.total_spin(state) == full.total_spin(state_full) == 1.0
        assert len(state.energies) == len(sectors)
        np.testing.assert_allclose(mom.energy, mom_full.energy, atol=1e-11)
        hops = np.asarray(H.t_mat) != 0  # kinetic energy
        np.testing.assert_allclose(np.asarray(mom.one_rdm)[hops], np.asarray(mom_full.one_rdm)[hops], atol=1e-10)
        for a, b in ((mom.density_density, mom_full.density_density), (mom.spin_spin, mom_full.spin_spin)):
            np.testing.assert_allclose(lat.real_to_momentum_corr(a), lat.real_to_momentum_corr(b), atol=1e-10)
        bonds = [(i, (i + 1) % N) for i in range(N)]
        for a, b in zip(
            by_sector.pair_correlations(state, bonds), full.pair_correlations(state_full, bonds), strict=True
        ):
            np.testing.assert_allclose(a, b, atol=1e-10)

        with pytest.raises(ValueError, match="symmetry that the hopping lacks"):
            by_sector.solve_ground(copy.replace(H, t_mat=lat.hopping_matrix(1.0, A_vec=jnp.array([0.2]))))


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
    with jax.enable_x64(False):  # the result does not pass through single precision
        np.testing.assert_allclose(quspin_ground_state(H_tfim)[0], e_s_ref, atol=1e-10)


def test_sector_state_keeps_the_energy_of_an_exact_ket():
    """Reordering into the QuSpin basis keeps every relative sign: all-to-all complex hopping gives the same energy."""
    pytest.importorskip("quspin")
    from gaussianx.ed import QuSpinEDBackend
    from gaussianx.vqs import EffectiveHubbardHamiltonian, SpinSectorSpace

    rng = np.random.default_rng(3)
    for n, n_dn, n_up in [(4, 2, 1), (5, 3, 2), (6, 3, 3)]:
        a = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
        v = rng.normal(size=(n, n))
        v = v + v.T - 2 * np.diag(np.diag(v))
        H = EffectiveHubbardHamiltonian(
            t_mat=jnp.asarray(a + a.conj().T),
            U=jnp.asarray(2.3),
            h_n=jnp.asarray(rng.normal(size=n)),
            V_nn=jnp.asarray(v),
            const_shift=jnp.asarray(0.0),
        )
        space = SpinSectorSpace.create(n, n_dn, n_up)
        psi = rng.normal(size=space.shape) + 1j * rng.normal(size=space.shape)
        psi /= np.linalg.norm(psi)
        H_psi = space.hubbard_holstein_matvec(H.t_mat, U=H.U, h_n=H.h_n, V_nn=H.V_nn)(jnp.asarray(psi))
        backend = QuSpinEDBackend(n, n_dn, n_up)
        state = backend.sector_state(psi, space.occ_dn, space.occ_up)
        np.testing.assert_allclose(backend.expect_operator(state, H), np.vdot(psi, H_psi).real, atol=1e-12)

    small = SpinSectorSpace.create(4, 2, 1)
    with pytest.raises(ValueError, match="do not span"):
        QuSpinEDBackend(4, 2, 1).sector_state(np.ones((2, 4)), small.occ_dn[:2], small.occ_up)
