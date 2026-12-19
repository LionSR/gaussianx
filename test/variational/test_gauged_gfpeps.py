"""Tests for globally and locally U(1)-gauge-invariant GfPEPS (arXiv:1507.08837)."""

from __future__ import annotations

from collections import defaultdict
import itertools
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gaussianx.geometry.krylov import lanczos_extremal_eigs
from gaussianx.models import gauged_gfpeps as gpeps
from gaussianx.vqs import GaussianFPEPS


# ---------------------------------------------------------------------------
# Part I — globally U(1)-invariant matter GfPEPS
# ---------------------------------------------------------------------------


def test_u1_matter_gfpeps_purity_bloch_and_c4_symmetry():
    """The GaussianFPEPS built from T(t, y, z) reproduces the closed form of Statement 6 and its C4 rules."""
    with jax.enable_x64():
        t, y, z = 0.2785, 0.5469, 0.9575
        state = gpeps.u1_matter_gfpeps(t, y, z, reg=1e-14)
        assert isinstance(state, GaussianFPEPS)
        assert state.n_phys == 1 and state.chi == 4 and state.dim == 2 and state.pure
        assert float(state.purity_error()) < 1e-13

        k1 = jnp.linspace(-jnp.pi, jnp.pi, 17, endpoint=False)
        kx, ky = jnp.meshgrid(k1, k1, indexing="ij")
        R_gp, P_gp, I_gp = gpeps.u1_bloch_components(state, kx, ky)

        E_k, R0, P0, I0 = gpeps.u1_parent_dispersion(t, y, z, kx, ky)
        np.testing.assert_allclose(R_gp, R0 / E_k, atol=1e-13)
        np.testing.assert_allclose(P_gp, P0 / E_k, atol=1e-13)
        np.testing.assert_allclose(I_gp, I0 / E_k, atol=1e-13)

        # R^2 + P^2 + I^2 = 1 and the rotation Lambda(k1, k2) = (-k2, k1) of Eqs. (71), (75)
        np.testing.assert_allclose(R_gp**2 + P_gp**2 + I_gp**2, 1.0, atol=1e-13)
        R_rot, P_rot, I_rot = gpeps.u1_bloch_components(state, -ky, kx)
        np.testing.assert_allclose(R_rot, R_gp, atol=1e-13)
        np.testing.assert_allclose(I_rot, P_gp, atol=1e-13)
        np.testing.assert_allclose(P_rot, -I_gp, atol=1e-13)


def test_u1_magic_point_closed_form_and_realspace_correlators():
    """At y=1, z=sqrt(2): alpha = 16 and beta = 16 (2 - sqrt 2) t^2 (sin k1 - i sin k2) (Eq. 97)."""
    with jax.enable_x64():
        t, N = 0.6324, 20
        k1 = 2.0 * jnp.pi * jnp.arange(N) / N
        kx, ky = jnp.meshgrid(k1, k1, indexing="ij")
        alpha, beta = gpeps.u1_bcs_amplitudes(t, 1.0, math.sqrt(2.0), kx, ky)
        np.testing.assert_allclose(alpha, 16.0, atol=1e-12)
        np.testing.assert_allclose(
            beta, 16.0 * (2.0 - math.sqrt(2.0)) * t**2 * (jnp.sin(kx) - 1.0j * jnp.sin(ky)), atol=1e-12
        )

        state = gpeps.u1_matter_gfpeps(t, 1.0, math.sqrt(2.0), reg=1e-15)
        corr_n, corr_p = gpeps.u1_realspace_correlators(state, N, N, bc="PBC")
        # Eqs. (65)-(66) evaluated from the closed form on the same momentum grid
        E_k, R0, P0, I0 = gpeps.u1_parent_dispersion(t, 1.0, math.sqrt(2.0), kx, ky)
        R_hat = jnp.fft.ifft2(R0 / E_k).real
        delta = np.zeros((N, N))
        delta[0, 0] = 1.0
        np.testing.assert_allclose(corr_n, 0.5 * (delta - R_hat), atol=1e-13)
        np.testing.assert_allclose(
            jnp.abs(corr_p), 0.5 * jnp.abs(jnp.fft.ifft2((P0 - 1.0j * I0) / E_k)), atol=1e-13
        )

        # Staggered charge conservation: each correlator vanishes on one sublattice
        xs, ys = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
        odd = ((xs + ys) % 2) == 1
        assert float(jnp.max(jnp.abs(corr_n[odd]))) < 1e-13
        assert float(jnp.max(jnp.abs(corr_p[~odd]))) < 1e-13
        # Exponential decay along an axis
        c2, c6, c10 = (float(jnp.abs(corr_n[d, 0])) for d in (2, 6, 10))
        assert c2 > c6 > c10 > 0.0 and c10 < 1e-6 * c2


def test_u1_gapless_phase_boundaries_and_chern_numbers():
    """The gap closes on the lines (A)-(E) of Sec. III B 2 with Chern numbers (0, -2, +2, -2, 0)."""
    with jax.enable_x64():
        t = 0.7
        assert set(gpeps.u1_gapless_phase_boundaries()) == {"A", "B", "C", "D", "E"}
        cases = [
            ("gapped", 0.3, 0.4, False, False, 0),
            ("A", 0.6, 1.6, True, False, 0),  # z = y + 1
            ("B", 0.4, 0.6, True, False, -2),  # z = -y + 1
            ("C", 1.5, math.sqrt(1.25), False, True, 2),  # y^2 - z^2 = 1
            ("D", 0.0, 1.0, True, False, -2),
            ("E", 1.0, 0.0, True, True, 0),
        ]
        k0 = jnp.array([0.0, math.pi])
        for name, y, z, close_0, close_pi, expected_c in cases:
            e0 = gpeps.u1_parent_dispersion(t, y, z, k0, k0)[0]
            epi = gpeps.u1_parent_dispersion(t, y, z, k0, k0[::-1])[0]
            for e, closes, where in ((e0, close_0, "(0,0),(pi,pi)"), (epi, close_pi, "(0,pi),(pi,0)")):
                if closes:
                    assert float(jnp.max(jnp.abs(e))) < 1e-13, f"{name} should close at {where}"
                else:
                    assert float(jnp.min(e)) > 1e-3, f"{name} should be gapped at {where}"
            chern = float(gpeps.u1_chern_number_bcs(t, y, z, n_grid=48, bc="APBC"))
            assert abs(chern - expected_c) < 1e-6, f"{name}: got C={chern}, expected {expected_c}"


# ---------------------------------------------------------------------------
# Part II — operator-level reference contraction on small cylinders
# ---------------------------------------------------------------------------
#
# The reference below shares only the site tensors with the library. Bond projections and
# physical operators act as fermionic operators with Jordan-Wigner signs in one global mode
# order, so it checks every sign rule of the double-layer row MPOs.

_LP, _LM, _PSI, _DP, _DM, _UP, _UM, _RP, _RM = range(9)  # creation order of gauged_site_tensors


def _mode(L1, x1, x2, m):
    return 9 * (x2 * L1 + x1) + m


def _flip(bits, j, occupied):
    """Apply c_j (`occupied=True`) or c_j^dagger; returns `(sign, bits)` or `None`."""
    if bool((bits >> j) & 1) != occupied:
        return None
    return (-1.0) ** bin(bits & ((1 << j) - 1)).count("1"), bits ^ (1 << j)


def _project_bond(state, a_plus, a_minus, b_plus, b_minus):
    """Apply <Omega|(1 + a_+ b_+)(1 + a_- b_-), the bond state of Eq. (5), with a at x and b at x + e."""
    new = defaultdict(complex)
    for (bits, bos), amp in state.items():
        occ = [(bits >> a) & 1 for a in (a_minus, a_plus)]
        if occ != [(bits >> b) & 1 for b in (b_minus, b_plus)]:
            continue
        for a, b, n in ((a_minus, b_minus, occ[0]), (a_plus, b_plus, occ[1])):
            if n:
                s1, bits = _flip(bits, b, True)
                s2, bits = _flip(bits, a, True)
                amp = amp * s1 * s2
        new[(bits, bos)] += amp
    return new


def _reference_state(t, y, z, L1, L2):
    """|psi_b> as {(fermion bits, link fluxes (s..., t...)): amplitude} with vacuum boundaries below and above."""
    tensors = [np.asarray(A) for A in gpeps.gauged_site_tensors(t, y, z)]
    n_link = L1 * L2
    state = {(0, (0,) * (2 * n_link)): 1.0 + 0.0j}
    for x2, x1 in itertools.product(range(L2), range(L1)):
        A, idx = tensors[(x1 + x2) % 2], x2 * L1 + x1
        terms = []
        for p, l, r, u, d in zip(*(ax.tolist() for ax in np.nonzero(A))):
            if (x2 == 0 and d) or (x2 == L2 - 1 and u):
                continue
            occ = {_LP: l >> 1, _LM: l & 1, _PSI: p, _DP: d >> 1, _DM: d & 1,
                   _UP: u >> 1, _UM: u & 1, _RP: r >> 1, _RM: r & 1}
            site_bits = sum(n << _mode(L1, x1, x2, m) for m, n in occ.items())
            terms.append((site_bits, occ[_RP] - occ[_RM], occ[_UP] - occ[_UM], A[p, l, r, u, d]))
        new = defaultdict(complex)
        for (bits, bos), amp in state.items():
            for site_bits, e_r, e_u, a in terms:
                links = list(bos)
                links[idx], links[n_link + idx] = e_r, e_u
                new[(bits | site_bits, tuple(links))] += amp * a
        state = new
        bonds = []
        if x1 > 0:
            bonds.append(((x1 - 1, x2, _RP, _RM), (x1, x2, _LP, _LM)))
        if x1 == L1 - 1:
            bonds.append(((x1, x2, _RP, _RM), (0, x2, _LP, _LM)))
        if x2 > 0:
            bonds.append(((x1, x2 - 1, _UP, _UM), (x1, x2, _DP, _DM)))
        for (ax, ay, ap, am), (bx, by, bp, bm) in bonds:
            state = _project_bond(
                state, _mode(L1, ax, ay, ap), _mode(L1, ax, ay, am), _mode(L1, bx, by, bp), _mode(L1, bx, by, bm)
            )
    return dict(state)


def _expect(state, L1, L2, *, shifts=(), create=(), phases=None):
    """<psi_b| prod psi^dag(create) prod Sigma(shifts) exp(i q sum Q) |psi_b> / <psi_b|psi_b>.

    `shifts` maps links `("s"|"t", x1, x2)` to a flux shift, `create` lists matter creation
    sites with the rightmost acting first, and `phases = (q, sites)`.
    """
    n_link, num = L1 * L2, 0.0j
    for (bits, bos), amp in state.items():
        coeff, links = 1.0 + 0.0j, list(bos)
        if phases is not None:
            q, sites = phases
            charge = sum((-1) ** (x1 + x2) * ((bits >> _mode(L1, x1, x2, _PSI)) & 1) for x1, x2 in sites)
            coeff *= np.exp(1.0j * q * charge)
        for x1, x2 in reversed(create):
            hit = _flip(bits, _mode(L1, x1, x2, _PSI), False)
            if hit is None:
                break
            coeff, bits = coeff * hit[0], hit[1]
        else:
            for (kind, x1, x2), d in dict(shifts).items():
                links[(kind == "t") * n_link + x2 * L1 + x1] += d
            if max(abs(e) for e in links) <= 1:
                num += np.conj(state.get((bits, tuple(links)), 0.0)) * coeff * amp
    return num / sum(abs(v) ** 2 for v in state.values())


def _gauss_violation(state, L1, L2):
    """Largest amplitude of a configuration violating G_x = 0 (Eq. 124) at some vertex."""
    n_link, worst = L1 * L2, 0.0
    for (bits, bos), amp in state.items():
        for x2, x1 in itertools.product(range(L2), range(L1)):
            g = bos[x2 * L1 + x1] + bos[n_link + x2 * L1 + x1] - bos[x2 * L1 + (x1 - 1) % L1]
            g -= bos[n_link + (x2 - 1) * L1 + x1] if x2 > 0 else 0
            g -= (-1) ** (x1 + x2) * ((bits >> _mode(L1, x1, x2, _PSI)) & 1)
            if g != 0:
                worst = max(worst, abs(amp))
    return worst


def _finite_cylinder(L1):
    """Vacuum boundary vectors: the library observables then span a finite cylinder exactly."""
    v = jnp.zeros((6,) * L1, dtype=jnp.complex128).at[(0,) * L1].set(1.0)
    return v, v, 1.0


def _loop_shifts(L1, l1, l2):
    shifts = defaultdict(int)
    for x in range(l1):
        shifts[("s", x, 0)] -= 1
        shifts[("s", x, l2)] += 1
    for r in range(l2):
        shifts[("t", 0, r)] += 1
        shifts[("t", l1 % L1, r)] -= 1
    return shifts


@pytest.mark.parametrize(
    ("t", "L1", "L2"),
    [(0.85, 2, 2), pytest.param(0.85, 2, 4, marks=pytest.mark.slow), (0.85, 4, 2), (0.0, 3, 2), (0.0, 4, 2)],
)
def test_row_mpo_observables_match_operator_level_contraction(t, L1, L2):
    """Gauss law, Wilson, 't Hooft, meson and horseshoe values agree with the reference to 1e-12."""
    with jax.enable_x64():
        y, z = 0.7, 1.3
        ref = _reference_state(t, y, z, L1, L2)
        assert _gauss_violation(ref, L1, L2) == 0.0
        if t == 0.0:
            assert all(bits == 0 for bits, _ in ref)  # no matter in the pure gauge state

        fp, l2 = _finite_cylinder(L1), L2 - 1
        norm = gpeps.thooft_loop_expectation(t, y, z, L1, 1, L2, q=0.0, fixed_point=fp)
        np.testing.assert_allclose(norm.real, sum(abs(v) ** 2 for v in ref.values()), rtol=1e-12)

        for l1 in range(1, L1):
            wilson = gpeps.rectangular_wilson_loop(t, y, z, L1, l1, [l2], fixed_point=fp)[0] / norm
            np.testing.assert_allclose(wilson, _expect(ref, L1, L2, shifts=_loop_shifts(L1, l1, l2)), atol=1e-12)
            sites = [(x, r) for x in range(l1) for r in range(L2)]
            thooft = gpeps.thooft_loop_expectation(t, y, z, L1, l1, L2, q=0.7, fixed_point=fp) / norm
            np.testing.assert_allclose(thooft, _expect(ref, L1, L2, phases=(0.7, sites)), atol=1e-12)

        # Non-contractible Wilson loops on the first and last row, and the squared loop
        A = gpeps.gauged_site_tensors(t, y, z)
        zeros = [0] * L1
        for rows in ({0: +1}, {0: +1, l2: +1}, {0: +2}):
            v = fp[0]
            for r in range(L2):
                sites = [A[(x + r) % 2] for x in range(L1)]
                v = gpeps.apply_gauged_row_mpo(
                    gpeps.build_gauged_row_mpo(sites, zeros, zeros, [rows.get(r, 0)] * L1), v
                )
            shifts = {("s", x, r): d for r, d in rows.items() for x in range(L1)}
            np.testing.assert_allclose(v[(0,) * L1] / norm, _expect(ref, L1, L2, shifts=shifts), atol=1e-12)

        if t > 0.0:
            meson = gpeps.meson_string_expectation(t, y, z, L1, [l2], fixed_point=fp)[0] / norm
            exact = _expect(
                ref, L1, L2, create=[(0, l2), (0, 0)], shifts={("t", 0, r): +1 for r in range(l2)}
            )
            assert abs(exact) > 1e-3
            np.testing.assert_allclose(meson, exact, atol=1e-12)
        if t > 0.0 and L1 == 4:
            half, _, _ = gpeps.fredenhagen_marcu_horseshoe(t, y, z, L1, [l2], width=2, fixed_point=fp)
            shifts = {("s", 1, 0): -1, ("s", 1, l2): +1, **{("t", 1, r): +1 for r in range(l2)}}
            exact = _expect(ref, L1, L2, create=[(2, l2), (2, 0)], shifts=shifts)
            assert abs(exact) > 1e-3
            np.testing.assert_allclose(half[0] / norm, exact, atol=1e-12)


def test_loop_correlator_matches_dense_transfer_matrices():
    """Connected correlator of non-contractible loops on the infinite cylinder from dense row matrices."""
    with jax.enable_x64():
        L1, l2_max = 2, 5
        zeros = [0] * L1
        basis = jnp.eye(6**L1, dtype=jnp.complex128).reshape((-1,) + (6,) * L1)
        for t, y, z in [(0.7, 0.8, 0.6), (0.0, 1.32, 1.77)]:
            A = gpeps.gauged_site_tensors(t, y, z)
            plain, loop = (
                [
                    jax.vmap(lambda v, Ws=Ws: gpeps.apply_gauged_row_mpo(Ws, v))(basis).reshape(6**L1, -1).T
                    for Ws in (
                        gpeps.build_gauged_row_mpo([A[(x + r) % 2] for x in range(L1)], zeros, zeros, shift)
                        for r in (0, 1)
                    )
                ]
                for shift in (zeros, [1] * L1)
            )
            lam, vecs = jnp.linalg.eigh(plain[1] @ plain[0])
            right = vecs[:, -1]
            # Left boundary above a row of parity r: T_even right above an even row, right above an odd one
            left = [plain[0] @ right / jnp.sqrt(lam[-1]), right]
            w_dense = jnp.vdot(left[0], loop[0] @ right) / jnp.sqrt(lam[-1])
            dense = []
            cur = loop[0] @ right / jnp.sqrt(lam[-1])
            for l2 in range(1, l2_max + 1):
                dense.append(jnp.vdot(left[l2 % 2], loop[l2 % 2] @ cur) / jnp.sqrt(lam[-1]) - w_dense**2)
                cur = plain[l2 % 2] @ cur / jnp.sqrt(lam[-1])

            w, corr = gpeps.wilson_loop_correlator(t, y, z, L1, l2_max)
            np.testing.assert_allclose(w, w_dense, rtol=1e-9)
            np.testing.assert_allclose(corr[1:], jnp.stack(dense), rtol=1e-6, atol=1e-13 * abs(complex(dense[0])))
            assert abs(complex(dense[-1])) < abs(complex(dense[0]))


def test_degenerate_leading_eigenvalue_is_detected_by_two_starts():
    """At (y, z) = (1, 0) the leading eigenvalue is degenerate: one Krylov pass misses it, two starts expose it."""
    with jax.enable_x64():
        L1, m = 2, 20
        basis = jnp.eye(6**L1, dtype=jnp.complex128).reshape((-1,) + (6,) * L1)
        for t, y, z, degenerate in [(1.0, 1.0, 0.0, True), (0.0, 1.0, 0.0, True), (1.0, 1.0, 0.05, False)]:
            T_even, T_odd = (
                jax.vmap(lambda v, Ws=Ws: gpeps.apply_gauged_row_mpo(Ws, v))(basis).reshape(6**L1, -1).T
                for Ws in gpeps._plain_rows(gpeps.gauged_site_tensors(t, y, z), L1)
            )
            dense = np.linalg.eigvalsh(np.asarray(T_odd @ T_even))[::-1]
            assert (dense[0] - dense[1] < 1e-10 * dense[0]) == degenerate
            deficit = float(gpeps.gauged_leading_degeneracy(t, y, z, L1, krylov_m=m))
            res = gpeps.gauged_transfer_spectrum(t, y, z, L1, krylov_m=m)
            if degenerate:
                assert deficit > 1e-2
                # The single pass returns the next distinct eigenvalue, or a zero gap if there is none
                distinct = dense[dense < dense[0] * (1.0 - 1e-8)]
                expected = distinct[0] if distinct.size else dense[0]
                np.testing.assert_allclose(res.lam2, expected, rtol=1e-8, atol=1e-10 * float(dense[0]))
                assert float(res.residual) < 1e-9
            else:
                assert deficit < 1e-8
                np.testing.assert_allclose(res.gap, 1.0 - dense[1] / dense[0], atol=1e-9)


def test_transfer_operator_hermiticity_and_spectrum():
    """T_odd = T_even^dagger, and Lanczos eigenvalues of T_2 match dense diagonalization."""
    with jax.enable_x64():
        rng = np.random.default_rng(123)
        M = rng.normal(size=(16, 16)) + 1.0j * rng.normal(size=(16, 16))
        H = jnp.asarray(M + M.conj().T)
        v0 = jnp.asarray(rng.normal(size=(16,)) + 1.0j * rng.normal(size=(16,)))
        exact = jnp.linalg.eigvalsh(H)
        targets = {"LA": exact[::-1][:2], "SA": exact[:2], "LM": exact[jnp.argsort(-jnp.abs(exact))][:2]}
        for which, target in targets.items():
            evals, vecs = lanczos_extremal_eigs(lambda x: H @ x, v0, k=2, m=16, which=which)
            np.testing.assert_allclose(evals, target, atol=1e-12)
            np.testing.assert_allclose(H @ vecs[0], evals[0] * vecs[0], atol=1e-12)

        L1, m = 2, 20
        zeros = [0] * L1
        basis = jnp.eye(6**L1, dtype=jnp.complex128).reshape((-1,) + (6,) * L1)
        for t, y, z in [(1.0, 0.65, 1.5), (0.0, 1.32, 1.77), (0.0, 0.1, 0.1), (1.0, 5.0, 0.1)]:
            A = gpeps.gauged_site_tensors(t, y, z)
            rows = [
                gpeps.build_gauged_row_mpo([A[(x + r) % 2] for x in range(L1)], zeros, zeros, zeros)
                for r in (0, 1)
            ]
            T_even, T_odd = (
                jax.vmap(lambda v, Ws=Ws: gpeps.apply_gauged_row_mpo(Ws, v))(basis).reshape(6**L1, -1).T
                for Ws in rows
            )
            np.testing.assert_allclose(T_odd, T_even.conj().T, atol=1e-13 * float(jnp.max(jnp.abs(T_even))))
            dense = jnp.linalg.eigvalsh(T_odd @ T_even)[::-1]

            res = gpeps.gauged_transfer_spectrum(t, y, z, L1, krylov_m=m)
            assert float(res.residual) < 1e-9
            np.testing.assert_allclose(res.lam1, dense[0], rtol=1e-10)
            np.testing.assert_allclose(res.lam2, dense[1], rtol=1e-8, atol=1e-10 * float(dense[0]))
            np.testing.assert_allclose(res.gap, 1.0 - dense[1] / dense[0], atol=1e-9)
            # The zero-flux boundary converges to the leading eigenvector
            _, _, scale = gpeps.gauged_cylinder_fixed_point(t, y, z, L1)
            np.testing.assert_allclose(scale**2, dense[0], rtol=1e-10)

        # (y, z) -> (-y, -z) is a virtual symmetry
        r_pos = gpeps.gauged_transfer_spectrum(1.0, 0.65, 1.5, L1, krylov_m=m)
        r_neg = gpeps.gauged_transfer_spectrum(1.0, -0.65, -1.5, L1, krylov_m=m)
        np.testing.assert_allclose(r_pos.gap, r_neg.gap, atol=1e-10)
        # In the pure gauge state the signs of y and z are separately irrelevant
        gaps = [
            float(gpeps.gauged_transfer_spectrum(0.0, sy * 0.8, sz * 0.45, L1, krylov_m=m).gap)
            for sy in (1, -1)
            for sz in (1, -1)
        ]
        np.testing.assert_allclose(gaps, gaps[0], atol=1e-10)
        # With matter only the joint sign flip is a symmetry
        r_mixed = gpeps.gauged_transfer_spectrum(1.0, -0.65, 1.5, L1, krylov_m=m)
        assert abs(float(r_mixed.gap) - float(r_pos.gap)) > 1e-3


@pytest.mark.parametrize(("L1", "y"), [(4, 0.7), (5, 1.3), (6, 0.4)])
def test_decoupled_limit_cat_state_wilson_loop(L1, y):
    """At t = z = 0 each row is the cat state of Eq. (150), which fixes |<W^NC>| in closed form."""
    with jax.enable_x64():
        w, _ = gpeps.wilson_loop_correlator(0.0, y, 0.0, L1, 1)
        a, b = 1.0 + y ** (2 * L1), y**L1
        np.testing.assert_allclose(jnp.abs(w), 2.0 * a * b / (a * a + 2.0 * b * b), rtol=1e-12)
        # Rows and columns decouple: a finite Wilson line violates the Gauss law of its 1D state
        loops = gpeps.rectangular_wilson_loop(0.0, y, 0.0, L1, 2, [1, 2])
        np.testing.assert_allclose(loops, 0.0, atol=1e-14)


def test_pure_gauge_wilson_area_vs_perimeter_and_thooft_unity():
    """At t=0, L1=6: area law with chi = 0.67 in phase B (paper value), perimeter law in C and D."""
    with jax.enable_x64():
        L1 = 6
        fp_B = gpeps.gauged_cylinder_fixed_point(0.0, 1.32, 1.77, L1)
        W_B = jnp.stack(
            [gpeps.rectangular_wilson_loop(0.0, 1.32, 1.77, L1, l1, [1, 2, 3, 4], fixed_point=fp_B) for l1 in [1, 2, 3]]
        )
        # Rotation invariance W(l1, l2) = W(l2, l1), up to the finite-circumference wrap
        np.testing.assert_allclose(W_B[:, :3], W_B[:, :3].T, rtol=1e-7)
        assert abs(float(gpeps.creutz_ratio(W_B)[-1, -1]) - 0.67) < 0.01

        for y, z, chi_tol in [(0.1, 0.1, 1e-4), (5.0, 0.1, 1e-6)]:
            fp = gpeps.gauged_cylinder_fixed_point(0.0, y, z, L1)
            W = jnp.stack(
                [gpeps.rectangular_wilson_loop(0.0, y, z, L1, l1, [1, 2, 3, 4], fixed_point=fp) for l1 in [1, 2, 3]]
            )
            assert abs(float(gpeps.creutz_ratio(W)[-1, -1])) < chi_tol

        th0 = gpeps.thooft_loop_expectation(0.0, 1.32, 1.77, L1, l1=2, l2=3, q=1.0, fixed_point=fp_B)
        np.testing.assert_allclose(th0, 1.0, atol=1e-13)


def test_dynamical_matter_meson_decay_and_horseshoe_screening():
    """At t=1, L1=6: mesons decay, rho(l) decays in phase B and saturates in phase C."""
    with jax.enable_x64():
        L1, lengths = 6, [1, 3, 5]
        fp_B = gpeps.gauged_cylinder_fixed_point(1.0, 1.32, 1.77, L1)
        m_B = jnp.abs(gpeps.meson_string_expectation(1.0, 1.32, 1.77, L1, lengths, fixed_point=fp_B))
        assert float(m_B[0]) > float(m_B[1]) > float(m_B[2]) > 0.0
        _, _, rho_B = gpeps.fredenhagen_marcu_horseshoe(1.0, 1.32, 1.77, L1, lengths, width=4, fixed_point=fp_B)
        assert float(rho_B[0]) > 5.0 * float(rho_B[1]) > 20.0 * float(rho_B[2])

        _, _, rho_C = gpeps.fredenhagen_marcu_horseshoe(1.0, 0.1, 0.1, L1, lengths, width=4)
        assert abs(float(jnp.log(rho_C[1])) - float(jnp.log(rho_C[2]))) < 0.02
        assert -1.2 < float(jnp.log(rho_C[2])) < -0.9

        # Matter charges fluctuate inside the block, so the 't Hooft loop drops below one
        th = gpeps.thooft_loop_expectation(1.0, 1.32, 1.77, L1, 2, 3, q=1.0, fixed_point=fp_B)
        assert abs(complex(th).imag) < 1e-12 and 0.1 < complex(th).real < 0.999
