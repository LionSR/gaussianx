"""Tests for Issue #19: SpinSymmetricControlLayer and generalized pre-layer Wick contractions."""

import copy
import itertools
import math
import os
import tempfile

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose

from gaussianx import operator, vqs
from gaussianx.gaussian import canonical, fock_slater
from gaussianx.operator import fock_hubbard
from gaussianx.transformations import FastPathCertificate, SpinSymmetricControlLayer


# ---------------------------------------------------------------------------
# Independent small-Fock dense oracles (zero shared code with pre-layer engine)
# ---------------------------------------------------------------------------


def _all_sector_indices(n_sites: int, n_occ: int) -> jnp.ndarray:
    combs = list(itertools.combinations(range(n_sites), n_occ))
    if n_occ == 0:
        return jnp.empty((1, 0), dtype=jnp.int32)
    return jnp.asarray(combs, dtype=jnp.int32)


def _random_unitary(rng: np.random.Generator, n: int, *, complex_entries: bool = True) -> jnp.ndarray:
    mat = rng.normal(size=(n, n))
    if complex_entries:
        mat = mat + 1j * rng.normal(size=(n, n))
    q, r = np.linalg.qr(mat)
    diag = np.diag(r)
    phase = np.where(np.abs(diag) > 0, diag / np.where(np.abs(diag) > 0, np.abs(diag), 1.0), 1.0)
    return jnp.asarray(q * phase[None, :])


def _sector_basis(L: int, n_dn: int, n_up: int):
    dn_all = list(itertools.combinations(range(L), n_dn))
    up_all = list(itertools.combinations(range(L), n_up))
    dn_pos = {c: i for i, c in enumerate(dn_all)}
    up_pos = {c: i for i, c in enumerate(up_all)}
    return dn_all, up_all, dn_pos, up_pos


def _dense_hubbard_matrix(H: operator.Hubbard, n_dn: int, n_up: int) -> np.ndarray:
    h = np.asarray(H.hopping)
    L = h.shape[0]
    U_arr = np.broadcast_to(np.asarray(H.U), (L,))
    dn_all, up_all, dn_pos, up_pos = _sector_basis(L, n_dn, n_up)
    dim = len(dn_all) * len(up_all)
    mat = np.zeros((dim, dim), dtype=np.complex128)

    for idn, d_comb in enumerate(dn_all):
        d_bits = np.zeros(L, dtype=np.int32)
        d_bits[list(d_comb)] = 1
        for iup, u_comb in enumerate(up_all):
            u_bits = np.zeros(L, dtype=np.int32)
            u_bits[list(u_comb)] = 1
            row = idn * len(up_all) + iup
            mat[row, row] += np.sum(np.diag(h).real * (d_bits + u_bits)) + np.sum(U_arr * d_bits * u_bits)
            for i in range(L):
                for j in range(L):
                    if i == j or abs(h[i, j]) == 0.0:
                        continue
                    if d_bits[i] == 1 and d_bits[j] == 0:
                        lo, hi = min(i, j), max(i, j)
                        sgn = -1.0 if (np.sum(d_bits[lo + 1 : hi]) % 2) else 1.0
                        dp = tuple(sorted((set(d_comb) - {i}) | {j}))
                        col = dn_pos[dp] * len(up_all) + iup
                        mat[row, col] += h[i, j] * sgn
                    if u_bits[i] == 1 and u_bits[j] == 0:
                        lo, hi = min(i, j), max(i, j)
                        sgn = -1.0 if (np.sum(u_bits[lo + 1 : hi]) % 2) else 1.0
                        up = tuple(sorted((set(u_comb) - {i}) | {j}))
                        col = idn * len(up_all) + up_pos[up]
                        mat[row, col] += h[i, j] * sgn
    return mat


def _dense_one_body_op(L: int, n_dn: int, n_up: int, p: int, q: int, spin: str) -> np.ndarray:
    """Exact dense matrix of c_{p, spin}^dag c_{q, spin} in down-then-up Fock basis."""
    dn_all, up_all, dn_pos, up_pos = _sector_basis(L, n_dn, n_up)
    dim = len(dn_all) * len(up_all)
    mat = np.zeros((dim, dim), dtype=np.complex128)

    for idn, d_comb in enumerate(dn_all):
        d_bits = np.zeros(L, dtype=np.int32)
        d_bits[list(d_comb)] = 1
        for iup, u_comb in enumerate(up_all):
            u_bits = np.zeros(L, dtype=np.int32)
            u_bits[list(u_comb)] = 1
            col = idn * len(up_all) + iup
            bits = d_bits if spin == "dn" else u_bits
            comb = d_comb if spin == "dn" else u_comb
            if p == q:
                if bits[p] == 1:
                    mat[col, col] = 1.0
            else:
                if bits[q] == 1 and bits[p] == 0:
                    lo, hi = min(p, q), max(p, q)
                    sgn = -1.0 if (np.sum(bits[lo + 1 : hi]) % 2) else 1.0
                    new_comb = tuple(sorted((set(comb) - {q}) | {p}))
                    if spin == "dn":
                        row = dn_pos[new_comb] * len(up_all) + iup
                    else:
                        row = idn * len(up_all) + up_pos[new_comb]
                    mat[row, col] = sgn
    return mat


def _dense_total_spin_squared_matrix(L: int, n_dn: int, n_up: int) -> np.ndarray:
    """Exact dense many-body S^2 = S^z (S^z + 1) + S^- S^+ in down-then-up ordering."""
    dn_all, up_all, _, _ = _sector_basis(L, n_dn, n_up)
    dim = len(dn_all) * len(up_all)
    sz = 0.5 * (n_up - n_dn)
    mat = sz * (sz + 1.0) * np.eye(dim, dtype=np.complex128)

    # S^+ maps (n_dn, n_up) -> (n_dn - 1, n_up + 1): S^+ = sum_i c_{i,up}^dag c_{i,dn}
    if n_dn > 0 and n_up < L:
        dn_m, up_p, dn_m_pos, up_p_pos = _sector_basis(L, n_dn - 1, n_up + 1)
        S_plus = np.zeros((len(dn_m) * len(up_p), dim), dtype=np.complex128)
        for idn, d_comb in enumerate(dn_all):
            d_bits = np.zeros(L, dtype=np.int32)
            d_bits[list(d_comb)] = 1
            for iup, u_comb in enumerate(up_all):
                u_bits = np.zeros(L, dtype=np.int32)
                u_bits[list(u_comb)] = 1
                col = idn * len(up_all) + iup
                for site in range(L):
                    if d_bits[site] == 1 and u_bits[site] == 0:
                        # Down-then-up ordering: modes 0..L-1 are down, L..2L-1 are up.
                        # c_{site, up}^dag c_{site, dn} moves across down sites > site and up sites < site.
                        n_between = int(np.sum(d_bits[site + 1 :]) + np.sum(u_bits[:site]))
                        sgn = -1.0 if (n_between % 2) else 1.0
                        new_d = tuple(sorted(set(d_comb) - {site}))
                        new_u = tuple(sorted(set(u_comb) | {site}))
                        row = dn_m_pos[new_d] * len(up_p) + up_p_pos[new_u]
                        S_plus[row, col] += sgn
        mat = mat + S_plus.conj().T @ S_plus

    return mat


@jax.jit
def _jitted_collapsed_density(U, ref, s1, s2, t1, t2):
    return U.collapsed_density_element(ref, s1, s2, t1, t2)


@jax.jit
def _jitted_amplitude(U, ref, s1, s2):
    return U.amplitude(ref, s1, s2)


_hamiltonian_action = jax.jit(fock_hubbard.hamiltonian_action)
_local_energy = jax.jit(fock_hubbard.local_energy)


@jax.jit
def _observables(H, state):
    """Energy by terms, 1-RDMs, density covariances, and S^2."""
    return (
        fock_hubbard.prelayer_hubbard_expectation(H, state, return_breakdown=True),
        fock_hubbard.prelayer_one_body_density(state),
        fock_hubbard.prelayer_density_correlations(state),
        fock_hubbard.total_spin_squared(state),
    )


def _dense_state_rho(state) -> tuple[np.ndarray, jnp.ndarray, jnp.ndarray, int, int, int]:
    """Build exact dense Fock density matrix rho = U rho_0 U^dag via amplitude / collapsed_density_element."""
    ref = state.reference if isinstance(state, vqs.NonGaussian) else state
    U = state.transformation if isinstance(state, vqs.NonGaussian) else None
    if isinstance(ref, vqs.SpinSlater):
        L, n_dn, n_up = ref.down.shape[0], ref.down.shape[1], ref.up.shape[1]
    else:
        L, n_dn, n_up = ref.n_sites, ref.n_dn, ref.n_up

    dn_all = _all_sector_indices(L, n_dn)
    up_all = _all_sector_indices(L, n_up)
    n_d, n_u = dn_all.shape[0], up_all.shape[0]
    sd = jnp.repeat(dn_all, n_u, axis=0)
    su = jnp.tile(up_all, (n_d, 1))
    dim = n_d * n_u

    if U is None:
        U = SpinSymmetricControlLayer(n_sites=L, control_sites=(), target_sites=())

    if isinstance(ref, vqs.SpinSlater):
        psi = np.asarray(_jitted_amplitude(U, ref, sd, su))
        rho = np.outer(psi, psi.conj())
        return rho, sd, su, L, n_dn, n_up

    sd_2d = jnp.broadcast_to(sd[:, None, :], (dim, dim, n_dn))
    su_2d = jnp.broadcast_to(su[:, None, :], (dim, dim, n_up))
    td_2d = jnp.broadcast_to(sd[None, :, :], (dim, dim, n_dn))
    tu_2d = jnp.broadcast_to(su[None, :, :], (dim, dim, n_up))
    rho = np.asarray(_jitted_collapsed_density(U, ref, sd_2d, su_2d, td_2d, tu_2d))
    return rho, sd, su, L, n_dn, n_up


def _dense_1rdm_and_covs(rho: np.ndarray, sd: jnp.ndarray, su: jnp.ndarray, L: int, n_dn: int, n_up: int):
    """Exact 1-RDMs and density covariances directly from dense Fock rho."""
    P_dn = np.zeros((L, L), dtype=np.complex128)
    P_up = np.zeros((L, L), dtype=np.complex128)
    for i in range(L):
        for j in range(L):
            op_dn = _dense_one_body_op(L, n_dn, n_up, i, j, "dn")
            op_up = _dense_one_body_op(L, n_dn, n_up, i, j, "up")
            P_dn[j, i] = np.trace(rho @ op_dn)
            P_up[j, i] = np.trace(rho @ op_up)

    probs = np.real(np.diag(rho))
    d_bits = np.asarray(fock_slater.indices_to_bits(sd, L), dtype=np.float64)
    u_bits = np.asarray(fock_slater.indices_to_bits(su, L), dtype=np.float64)
    mean_d = probs @ d_bits
    mean_u = probs @ u_bits
    cd = d_bits - mean_d[None, :]
    cu = u_bits - mean_u[None, :]
    cov_dn = (cd * probs[:, None]).T @ cd
    cov_up = (cu * probs[:, None]).T @ cu
    cov_dn_up = (cd * probs[:, None]).T @ cu
    return P_dn, P_up, cov_dn, cov_up, cov_dn_up


def _random_layer(rng, control, target, mode, *, n_sites=4):
    """A complex controlled rotation with control-dependent and constant generators and phases."""
    nc, nt = len(control), len(target)
    B_k, B_0 = (
        jnp.asarray(scale * (rng.normal(size=shape) + 1j * rng.normal(size=shape)))
        for scale, shape in ((0.6, (nc, nt, nt)), (0.4, (nt, nt)))
    )
    return SpinSymmetricControlLayer(
        B_k=B_k,
        B_0=B_0,
        chi_1=jnp.asarray(rng.normal(scale=0.5, size=nc)),
        chi_0=jnp.asarray(0.23),
        control_sites=control,
        target_sites=target,
        n_sites=n_sites,
        control_mode=mode,
    )


def _peierls_hubbard(phi):
    """Four-site ring with complex nearest and next-nearest hops, so that every Jordan-Wigner sign matters."""
    nearest, diagonal = -jnp.exp(1j * phi), -0.35 * jnp.exp(-0.5j * phi)
    h = jnp.diag(jnp.array([0.25, -0.35, 0.45, -0.15], dtype=jnp.complex128))
    for i, j, t in ((0, 1, nearest), (1, 2, nearest), (2, 3, nearest), (3, 0, nearest), (0, 2, diagonal), (3, 1, diagonal)):
        h = h.at[i, j].add(t).at[j, i].add(jnp.conj(t))
    return operator.Hubbard(h, jnp.array([2.4, 3.1, 1.7, 2.8]))


def _references(n_dn, n_up):
    """A pure and a thermal state with independent complex orbitals for both spins."""
    rng = np.random.default_rng(1904)
    V_dn, V_up = _random_unitary(rng, 4), _random_unitary(rng, 4)
    thermal = vqs.CanonicalSpinSlater(
        V_dn=V_dn,
        V_up=V_up,
        x_dn=jnp.array([-1.1, -0.2, 0.5, 1.4]),
        x_up=jnp.array([-0.7, 0.1, 0.6, 1.6]),
        n_dn=n_dn,
        n_up=n_up,
    )
    return {"pure": vqs.SpinSlater(down=V_dn[:, :n_dn], up=V_up[:, :n_up]), "thermal": thermal}


def _dense_terms(H, control, target, n_dn, n_up):
    """Dense matrices of the terms that `prelayer_hubbard_expectation` reports separately."""
    h, U = np.asarray(H.hopping), np.asarray(H.U)
    site = np.arange(len(h))
    c, t = np.isin(site, control), np.isin(site, target)
    diagonal = np.eye(len(h), dtype=bool)
    masks = {
        "total": (np.ones_like(diagonal), np.ones_like(c)),
        "onsite_control": (diagonal & c, 0),
        "target_hops_and_onsite": (np.outer(~c, ~c), 0),
        "control_control_hops": (np.outer(c, c) & ~diagonal, 0),
        "control_target_hops": (np.outer(c, ~c) | np.outer(~c, c), 0),
        "doublons_control": (0 * diagonal, ~t),
        "doublons_target": (0 * diagonal, t),
    }
    return {
        name: _dense_hubbard_matrix(operator.Hubbard(h * hops, U * sites), n_dn, n_up)
        for name, (hops, sites) in masks.items()
    }


# ---------------------------------------------------------------------------
# The four-site singlet, unitarity, spin symmetry, and sampling
# ---------------------------------------------------------------------------


def test_singlet_witness_has_positive_same_spin_covariance():
    """The controlled rotation of two bonding dimers gives Cov(n_0, n_2) = -sin(4 theta)/8 for equal spins.

    A Slater determinant allows only negative values. The state stays a singlet, and its 1-RDM is not idempotent.
    """
    with jax.enable_x64():
        dimers = jnp.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]]) / math.sqrt(2.0)
        reference = vqs.SpinSlater(down=dimers, up=dimers)

        @jax.jit
        def covariances(theta):
            state = vqs.NonGaussian(reference, SpinSymmetricControlLayer.singlet_witness(theta=theta))
            return fock_hubbard.prelayer_density_correlations(state)

        for theta in (-math.pi / 8.0, 0.27):
            same_dn, same_up, opposite = covariances(theta)
            assert_allclose(same_dn[0, 2], -0.125 * math.sin(4.0 * theta), atol=1e-13)
            assert_allclose(same_dn, same_up, atol=1e-14)
            for cov in (same_dn, opposite):
                assert_allclose(jnp.sum(cov, axis=-1), 0.0, atol=1e-13)
        slope = jax.jit(jax.grad(lambda theta: covariances(theta)[0][0, 2]))(0.27)
        assert_allclose(slope, -0.5 * math.cos(4.0 * 0.27), atol=1e-12)

        state = vqs.NonGaussian(reference, SpinSymmetricControlLayer.singlet_witness(theta=-math.pi / 8.0))
        balance = jax.jit(fock_hubbard.spin_balance_diagnostics)(state)
        assert_allclose([balance.n_dn, balance.n_up], 2.0, atol=1e-13)
        assert_allclose([balance.sz, balance.spin_imbalance, balance.total_spin_squared], 0.0, atol=1e-13)
        # Natural occupations 1/4, 1/4, 3/4, 3/4
        assert_allclose(balance.one_rdm_idempotency_defect_dn, 0.75, atol=1e-13)


def test_layer_is_unitary_and_keeps_the_entropy():
    """The layer maps the complete set of Fock states to an orthonormal set, so the thermal entropy is unchanged."""
    with jax.enable_x64():
        U = _random_layer(np.random.default_rng(1), (2, 0), (3, 1), "charge")
        reference = _references(2, 2)["thermal"]
        pairs = _all_sector_indices(4, 2)
        sd, su = jnp.repeat(pairs, 6, axis=0), jnp.tile(pairs, (6, 1))
        grid = [jnp.broadcast_to(x[:, None], (36, 36, 2)) for x in (sd, su)]
        psi = jax.jit(U.amplitude)(reference, *grid, *(jnp.swapaxes(x, 0, 1) for x in grid))
        assert_allclose(psi.conj().T @ psi, jnp.eye(36), atol=1e-13)
        state = vqs.NonGaussian(reference, U)
        weights = np.linalg.eigvalsh(_dense_state_rho(state)[0])
        assert_allclose(state.entropy(), -np.sum(weights * np.log(weights)), atol=1e-12)


def test_charge_control_preserves_total_spin_and_opposite_spin_control_does_not():
    """Charge control commutes with SU(2) rotations; opposite-spin control keeps only the exchange of both spins."""
    with jax.enable_x64():
        rng = np.random.default_rng(1901)
        orbitals = _random_unitary(rng, 4)
        singlet = vqs.SpinSlater(down=orbitals[:, :2], up=orbitals[:, :2])
        spin_squared = jax.jit(fock_hubbard.total_spin_squared)
        charge = _random_layer(rng, (0, 1), (2, 3), "charge")
        opposite = copy.replace(charge, control_mode="opposite_spin")
        thermal = _references(2, 2)["thermal"]
        assert_allclose(spin_squared(vqs.NonGaussian(thermal, charge)), spin_squared(thermal), atol=1e-12)

        state = vqs.NonGaussian(singlet, opposite)
        P_dn, P_up = jax.jit(fock_hubbard.prelayer_one_body_density)(state)
        assert_allclose(P_dn, P_up, atol=1e-13)
        assert spin_squared(state) > 1e-3


@pytest.mark.parametrize("kind, mode", [("pure", "opposite_spin"), ("thermal", "charge")])
def test_joint_sampler_follows_the_born_distribution(kind, mode):
    """Reported log-probabilities are exact, and configuration frequencies match the diagonal of the density matrix."""
    with jax.enable_x64():
        reference = _references(2, 2)[kind]
        U = _random_layer(np.random.default_rng(3), (0, 1), (2, 3), mode)
        n_samples = 20_000
        draws = jax.jit(lambda key: U.sample_joint(key, reference, n_samples=n_samples))(jax.random.key(1903))
        labels = (draws.s_dn_idx, draws.s_up_idx)
        log_label = 0.0
        if kind == "thermal":
            labels += (draws.a_dn_idx, draws.a_up_idx)
            for occupied, x in zip(labels[2:], (reference.x_dn, reference.x_up), strict=True):
                log_label += -(fock_slater.indices_to_bits(occupied, 4) @ x) - canonical.canonical_log_partition(x, 2)
        amplitude = jax.jit(U.amplitude)(reference, *labels)
        assert_allclose(draws.log_prob, log_label + 2.0 * jnp.log(jnp.abs(amplitude)), atol=1e-11)

        rho, sd, su, *_ = _dense_state_rho(vqs.NonGaussian(reference, U))
        powers = 4 ** np.arange(4)
        code = np.concatenate([draws.s_dn_idx, draws.s_up_idx], axis=-1) @ powers
        counts = np.array([np.sum(code == c) for c in np.concatenate([sd, su], axis=-1) @ powers])
        assert counts.sum() == n_samples
        assert_allclose(counts / n_samples, np.diag(rho).real, atol=0.015)


def test_layer_pytree_contract():
    """A layered state survives serialization, and rotation matrices can be batched over layers."""
    with jax.enable_x64():
        U = _random_layer(np.random.default_rng(4), (0, 1), (2, 3), "charge")
        state = vqs.NonGaussian(_references(2, 2)["thermal"], U)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "layer.eqx")
            eqx.tree_serialise_leaves(path, state)
            restored = eqx.tree_deserialise_leaves(path, state)
        assert eqx.tree_equal(state, restored)
        charges = jnp.array([1, 2])
        batch = jax.tree.map(lambda x: jnp.stack([x, 0.5 * x]), U)
        rotations = jax.vmap(lambda u: u.rotation_matrix(charges))(batch)
        assert_allclose(rotations[0], U.rotation_matrix(charges), atol=1e-14)


# ---------------------------------------------------------------------------
# Energies and observables against dense Fock space
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kind, control, target, mode, n_dn, n_up",
    [
        ("pure", (2, 0), (3, 1), "charge", 2, 1),  # interleaved and unsorted supports
        ("thermal", (2, 0), (3, 1), "opposite_spin", 2, 2),
        ("thermal", (1,), (0, 3), "charge", 1, 2),  # site 2 is a spectator
        ("pure", (0, 1), (2, 3), "charge", 0, 2),  # empty down sector
        ("thermal", (0, 1), (2, 3), "charge", 4, 2),  # full down sector
    ],
)
def test_observables_match_dense_fock(kind, control, target, mode, n_dn, n_up):
    """Each energy term, the 1-RDMs, the density covariances, and S^2 match dense Fock space."""
    with jax.enable_x64():
        H = _peierls_hubbard(0.58)
        U = _random_layer(np.random.default_rng(5), control, target, mode)
        state = vqs.NonGaussian(_references(n_dn, n_up)[kind], U)
        rho, sd, su, *_ = _dense_state_rho(state)
        energies, densities, covariances, s2 = _observables(H, state)
        for name, matrix in _dense_terms(H, control, target, n_dn, n_up).items():
            assert_allclose(getattr(energies, name), np.trace(rho @ matrix).real, atol=1e-12, err_msg=name)
        dense = _dense_1rdm_and_covs(rho, sd, su, 4, n_dn, n_up)
        for got, exact in zip((*densities, *covariances), dense, strict=True):
            assert_allclose(got, exact, atol=1e-12)
        assert_allclose(s2, np.trace(rho @ _dense_total_spin_squared_matrix(4, n_dn, n_up)).real, atol=1e-12)


def test_hamiltonian_action_and_local_energy_match_dense_fock():
    """The action on amplitudes equals the dense Hamiltonian times the state, for pure states and thermal labels."""
    with jax.enable_x64():
        H = _peierls_hubbard(0.58)
        H_dense = _dense_hubbard_matrix(H, 2, 1)
        U = _random_layer(np.random.default_rng(6), (2, 0), (3, 1), "charge")
        references = _references(2, 1)
        sd = jnp.repeat(_all_sector_indices(4, 2), 4, axis=0)
        su = jnp.tile(_all_sector_indices(4, 1), (6, 1))

        pure = vqs.NonGaussian(references["pure"], U)
        psi, H_psi = _hamiltonian_action(H, pure, sd, su)
        assert_allclose(H_psi, H_dense @ psi, atol=1e-12)
        assert_allclose(_local_energy(H, pure, sd, su) * psi, H_psi, atol=1e-12)

        thermal = vqs.NonGaussian(references["thermal"], U)
        label = (jnp.broadcast_to(a[5], a.shape) for a in (sd, su))
        psi, H_psi = _hamiltonian_action(H, thermal, sd, su, *label)
        assert_allclose(jnp.vdot(psi, psi), 1.0, atol=1e-12)
        assert_allclose(H_psi, H_dense @ psi, atol=1e-12)


def test_conditional_and_independent_contractions():
    """Averaging the rotation over the control charge is exact only when the rotation does not depend on it."""
    with jax.enable_x64():
        H = _peierls_hubbard(0.58)
        compare = jax.jit(fock_hubbard.compare_conditional_vs_independent)
        active = _random_layer(np.random.default_rng(7), (2, 0), (3, 1), "charge")
        constant = copy.replace(active, B_k=0.0 * active.B_k, chi_1=0.0 * active.chi_1)
        reference = _references(2, 2)["thermal"]
        assert_allclose(compare(H, vqs.NonGaussian(reference, constant)).difference, 0.0, atol=1e-13)

        state = vqs.NonGaussian(reference, active)
        result = compare(H, state)
        exact = np.trace(_dense_state_rho(state)[0] @ _dense_hubbard_matrix(H, 2, 2)).real
        assert_allclose(result.conditional.total, exact, atol=1e-12)
        assert_allclose(result.difference.total, result.independent.total - result.conditional.total, atol=1e-13)


def test_energy_gradient_matches_finite_differences():
    """The energy is differentiable in the Peierls phase and in the strength of the controlled rotation."""
    with jax.enable_x64():
        layer = _random_layer(np.random.default_rng(8), (1,), (0, 3), "charge")
        reference = _references(1, 2)["thermal"]

        @jax.jit
        def energy(x):
            U = copy.replace(layer, B_k=x[1] * layer.B_k, chi_1=x[1] * layer.chi_1)
            return fock_hubbard.prelayer_hubbard_expectation(_peierls_hubbard(x[0]), vqs.NonGaussian(reference, U))

        x, step = jnp.array([0.58, 0.7]), 1e-5
        gradient = jax.jit(jax.grad(energy))(x)
        differences = [(energy(x + d) - energy(x - d)) / (2.0 * step) for d in step * jnp.eye(2)]
        assert_allclose(gradient, differences, atol=1e-7)


@pytest.mark.slow
def test_seven_site_chain_identities():
    """On seven sites a zero layer gives the Slater energy, and a controlled singlet keeps its conservation laws."""
    with jax.enable_x64():
        L, control, target = 7, (0, 1), tuple(range(2, 7))
        h = -jnp.exp(0.25j) * jnp.eye(L, k=1) - jnp.exp(-0.25j) * jnp.eye(L, k=-1)
        H = operator.Hubbard(h, 4.0)
        orbitals = jnp.linalg.eigh(h)[1][:, :3]
        singlet = vqs.SpinSlater(down=orbitals, up=orbitals)
        hops = 0.55 * jnp.exp(0.15j * jnp.arange(4))
        B = jnp.diag(hops, k=1) - jnp.diag(jnp.conj(hops), k=-1)
        layer = SpinSymmetricControlLayer(
            B_k=jnp.stack([B, -B]),
            B_0=jnp.zeros((5, 5), dtype=jnp.complex128),
            chi_1=jnp.array([0.2, -0.2]),
            chi_0=jnp.asarray(0.0),
            control_sites=control,
            target_sites=target,
            n_sites=L,
        )
        identity = jax.tree.map(jnp.zeros_like, layer)
        energies, *_ = _observables(H, vqs.NonGaussian(singlet, identity))
        assert_allclose(energies.total, singlet.expect(H), atol=1e-12)

        energies, (P_dn, P_up), (cov_dn, cov_up, cov_dn_up), s2 = _observables(H, vqs.NonGaussian(singlet, layer))
        assert_allclose(jnp.trace(P_dn), 3.0, atol=1e-12)
        assert_allclose(P_dn, P_up, atol=1e-13)
        assert_allclose(s2, 0.0, atol=1e-12)
        assert_allclose(cov_dn, cov_up, atol=1e-13)
        for cov in (cov_dn, cov_dn_up):
            assert_allclose(jnp.sum(cov, axis=-1), 0.0, atol=1e-12)
        one_body = energies.total - energies.doublons_control - energies.doublons_target
        assert_allclose(jnp.sum(h * (P_dn + P_up).mT).real, one_body, atol=1e-12)
        # Positive same-spin covariance, which no Slater determinant has
        assert jnp.max(cov_dn - jnp.diag(jnp.diag(cov_dn))) > 0.01


# ---------------------------------------------------------------------------
# Argument checks and the certificate
# ---------------------------------------------------------------------------


def test_invalid_supports_and_shapes_raise():
    with jax.enable_x64():
        with pytest.raises(ValueError, match="strictly disjoint"):
            SpinSymmetricControlLayer(n_sites=4, control_sites=(0, 1), target_sites=(1, 2))
        with pytest.raises(ValueError, match="duplicate"):
            SpinSymmetricControlLayer(n_sites=4, control_sites=(0, 0), target_sites=(2, 3))
        with pytest.raises(ValueError, match="duplicate"):
            SpinSymmetricControlLayer(n_sites=4, control_sites=(0, 1), target_sites=(2, 2))
        with pytest.raises(ValueError, match="out of range"):
            SpinSymmetricControlLayer(n_sites=4, control_sites=(0, 4), target_sites=(2, 3))
        with pytest.raises(ValueError, match="out of range"):
            SpinSymmetricControlLayer(n_sites=4, control_sites=(0, 1), target_sites=(-1, 3))
        with pytest.raises(ValueError, match="control_mode"):
            SpinSymmetricControlLayer(
                n_sites=4, control_sites=(0, 1), target_sites=(2, 3), control_mode="invalid"
            )
        with pytest.raises(ValueError, match="B_k must have trailing shape"):
            SpinSymmetricControlLayer(
                B_k=jnp.zeros((2, 3, 3)), n_sites=4, control_sites=(0, 1), target_sites=(2, 3)
            ).target_rotation_matrix(jnp.array([1, 0]))
        with pytest.raises(ValueError, match="B_0 must have trailing shape"):
            SpinSymmetricControlLayer(
                B_0=jnp.zeros((3, 3)), n_sites=4, control_sites=(0, 1), target_sites=(2, 3)
            ).target_rotation_matrix(jnp.array([1, 0]))
        with pytest.raises(ValueError, match="chi_1 must have trailing axis"):
            SpinSymmetricControlLayer(
                chi_1=jnp.zeros((3,)), n_sites=4, control_sites=(0, 1), target_sites=(2, 3)
            ).phase_from_control(jnp.array([1, 0]), jnp.array([0, 1]))

        # Misuse guardrails: directed-only routines reject SpinSymmetricControlLayer; large |A| guard fires!
        W4 = jnp.eye(4, 2, dtype=jnp.float64)
        st4 = vqs.NonGaussian(vqs.SpinSlater(W4, W4), SpinSymmetricControlLayer.singlet_witness())
        H4 = operator.Hubbard(jnp.zeros((4, 4)), 1.0)
        with pytest.raises(TypeError, match="prelayer_hubbard_expectation"):
            fock_hubbard.down_marginal_energy(H4, st4, jnp.array([1, 1, 0, 0]))
        with pytest.raises(TypeError, match="prelayer_density_correlations"):
            fock_hubbard.exact_density_correlations_down(st4)
        with pytest.raises(ValueError, match="max_exact_control_sites"):
            fock_hubbard.prelayer_hubbard_expectation(H4, st4, max_exact_control_sites=1)


def test_fast_path_certificate():
    """The certificate reports supports, generator ranks, and the symmetries of each control mode."""
    with jax.enable_x64():
        U_z = SpinSymmetricControlLayer.zero(6, control_sites=(0, 1), target_sites=(2, 3, 4))
        cert_z = U_z.fast_path_certificate()
        assert isinstance(cert_z, FastPathCertificate)
        assert cert_z.control_sites == (0, 1)
        assert cert_z.target_sites == (2, 3, 4)
        assert cert_z.spectator_sites == (5,)
        assert cert_z.disjoint_supports is True
        assert cert_z.control_mode == "charge"
        assert cert_z.n_sites == 6 and cert_z.n_control == 2 and cert_z.n_target == 3
        assert cert_z.generator_rank == 0
        assert cert_z.control_coupling_rank == 0
        assert cert_z.is_unitary is True
        assert cert_z.preserves_entropy is True
        assert cert_z.preserves_particle_numbers is True
        assert cert_z.preserves_spin_exchange is True
        assert cert_z.preserves_su2_spin is True
        assert cert_z.post_layer_is_single_determinant is False
        assert cert_z.supports_exact_prelayer_pullback is True
        assert cert_z.supports_exact_joint_sampling is True

        cert_wit = SpinSymmetricControlLayer.singlet_witness().fast_path_certificate()
        assert cert_wit.generator_rank == 2
        assert cert_wit.control_coupling_rank == 1
        assert cert_wit.preserves_su2_spin is True
        assert cert_wit.post_layer_is_single_determinant is False

        cert_opp = SpinSymmetricControlLayer.singlet_witness(
            control_mode="opposite_spin"
        ).fast_path_certificate()
        assert cert_opp.preserves_spin_exchange is True
        assert cert_opp.preserves_su2_spin is False
        assert cert_opp.post_layer_is_single_determinant is False
