"""Matrix functions and their derivatives, projected flows of variational states, and linear response."""

from dataclasses import dataclass
from functools import partial
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gaussianx import driver, fock
from gaussianx.gaussian import bosons, fermions, overlap
from gaussianx.geometry import (
    TangentGeometry,
    eigh,
    expm,
    masked_symplectic_solve,
    project_flow,
    safe_svd,
    so_matrix_log,
    symmetric_function,
)
from gaussianx.observable import tangent as obs_tangent
from gaussianx.operator import Harmonic
from gaussianx.vqs import BosonGaussian, Coherent


def test_svd_qr_retry_and_batched_tangent(monkeypatch):
    """A failed member must leave a finite, oriented SVD of the whole batch."""
    svd = jnp.linalg.svd

    def failed(a, **kwargs):
        u, s, vh = svd(a, **kwargs)
        return u, s.at[1, 0].set(jnp.nan), vh

    with jax.enable_x64():
        a = jnp.array([[[1., 0.], [0., 1.], [0., 0.]],
                       [[2., -1.], [.5, 1.], [0., .1]]], dtype=jnp.complex128)
        a = a.at[1, 1, 0].add(.3j)
        monkeypatch.setattr(jnp.linalg, "svd", failed)
        u, s, vh = jax.jit(lambda x: safe_svd(x))(a)
        np.testing.assert_allclose((u * s[:, None]) @ vh, a, rtol=0, atol=2.e-14)
        # The squared Frobenius norm is smooth even at the repeated pair.
        tangent = jax.grad(lambda x: jnp.sum(safe_svd(x)[1]**2))(a)
        np.testing.assert_allclose(tangent, 2*a.conj(), rtol=0, atol=2.e-13)


def test_eigh_of_a_zero_matrix(monkeypatch):
    """Zero matrices never reach the solver, which on a GPU can return NaN for them."""
    solver = jnp.linalg.eigh

    def failing(a):
        values, vectors = solver(a)
        return jnp.where(jnp.any(a != 0, axis=(-2, -1))[..., None], values, jnp.nan), vectors

    with jax.enable_x64():
        monkeypatch.setattr(jnp.linalg, "eigh", failing)
        monkeypatch.setattr(jnp.linalg, "eigvalsh", lambda a: failing(a)[0])
        n = 5
        A = jnp.stack((jnp.zeros((n, n)), jnp.diag(jnp.array([3.0, 0.0, -1.0, 2.0, 0.0])))).astype(complex)
        values, vectors = jax.jit(eigh)(A)
        np.testing.assert_array_equal(values, [[0.0] * n, [-1.0, 0.0, 0.0, 2.0, 3.0]])
        np.testing.assert_allclose((vectors * values[:, None]) @ vectors.conj().mT, A, atol=1e-15)
        np.testing.assert_allclose(jax.grad(lambda a: eigh(a)[0].sum())(A[0].real), np.eye(n), atol=1e-15)
        # Functions with a zero eigenproblem at a physical point.
        zero, eye = jnp.zeros((2 * n, 2 * n)), jnp.eye(2 * n)
        np.testing.assert_allclose(fermions.thermal_covariance(zero), eye / 2, atol=1e-15)
        np.testing.assert_allclose(bosons.pure_squeezing_gf(zero), jnp.zeros((2, 2 * n, 2 * n)), atol=1e-15)
        np.testing.assert_allclose(overlap.continuous_logdet(eye), 0.0, atol=1e-15)
        np.testing.assert_allclose(so_matrix_log(eye), zero, atol=1e-15)


def test_eigh_of_two_levels():
    """The closed form has the values, the order and the derivatives of the general solver."""
    with jax.enable_x64():
        A, dA = np.random.default_rng(1).normal(size=(2, 40, 2, 2))
        A, dA = A + A.mT, dA + dA.mT
        A[:4] = np.diag([2, 1]), np.diag([1, 2]), 3 * np.eye(2), np.zeros((2, 2))
        values, vectors = eigh(A)
        np.testing.assert_allclose(values, np.linalg.eigvalsh(A), atol=1e-14)
        np.testing.assert_allclose((vectors * values[:, None]) @ vectors.mT, A, atol=1e-14)
        np.testing.assert_allclose(vectors.mT @ vectors, np.broadcast_to(np.eye(2), A.shape), atol=1e-15)

        def levels(solve, a):
            values, vectors = solve(a)
            return values, vectors[..., :1] @ vectors[..., :1].mT  # independent of the signs of the vectors

        split = np.r_[0, 1, 4:40]
        ours, reference = (
            jax.jvp(partial(levels, solve), (A[split],), (dA[split],))[1] for solve in (eigh, jnp.linalg.eigh)
        )
        for found, expected in zip(ours, reference, strict=True):
            np.testing.assert_allclose(found, expected, rtol=1e-9, atol=1e-12)


def test_eigh_repeats_matrices_that_fail(monkeypatch):
    """In single precision a GPU returns a few matrices as NaN. Derivatives must not touch that attempt."""
    solver = jnp.linalg.eigh

    def failing(a):
        values, vectors = solver(a)
        factor = jnp.where(a[..., 0, 0] == 2, jnp.nan, 1)  # in the derivatives as well
        return factor[..., None] * values, factor[..., None, None] * vectors

    monkeypatch.setattr(jax, "default_backend", lambda: "gpu")
    assert eigh(jnp.zeros((2, 0, 0), jnp.float32))[0].shape == (2, 0)
    monkeypatch.setattr(jnp.linalg, "eigh", failing)
    A, V, W = np.random.default_rng(0).normal(size=(3, 3, 4, 4)).astype(np.float32)
    A, V, W = (x + x.mT for x in (A, V, W))
    A[1, 0, 0] = 2

    def cube(a):
        values, vectors = eigh(a)
        return (vectors * values[..., None, :] ** 3) @ vectors.mT

    def derivatives(f):
        gradient = jax.grad(lambda a: jnp.sum(W * f(a)))
        return f(A), gradient(A), jax.jvp(gradient, (A,), (V,))[1]

    expected = derivatives(lambda a: a @ a @ a)
    for f in (cube, jax.vmap(cube)):
        for x, y in zip(derivatives(f), expected, strict=True):
            np.testing.assert_allclose(x, y, atol=1e-5 * np.abs(y).max())


def test_exponentials_of_a_batch():
    """Matrices of any norm agree with their eigendecomposition, alone and in a common batch."""
    rng = np.random.default_rng(5)
    norms = np.array([0, 0.01, 0.2, 0.7, 1.7, 4, 10.6, 300])[:, None, None]
    with jax.enable_x64():
        H, E, W = (x + 1j * y for x, y in rng.normal(size=(3, 2, len(norms), 4, 4)))
        H = H + H.conj().mT
        H = H * norms / np.linalg.norm(H, 1, axis=(1, 2), keepdims=True)
        energies, vectors = np.linalg.eigh(H)
        exact = (vectors * np.exp(-1j * energies)[:, None]) @ vectors.conj().mT
        X = jnp.asarray(-1j * H)
        error = np.finfo(float).eps * (20 + 4 * norms)
        for result in (expm(X), jax.vmap(expm)(X), jnp.stack([expm(x) for x in X])):
            np.testing.assert_array_less(np.abs(result - exact), np.broadcast_to(error, exact.shape))

        # The upper-right block of exp([[X, E], [0, X]]) is the derivative of exp(X) in the direction E.
        block = expm(jnp.block([[X, E], [jnp.zeros_like(X), X]]))[:, :4, 4:]
        np.testing.assert_allclose(jax.jvp(expm, (X,), (jnp.asarray(E),))[1], block, atol=1e-12)
        cotangent = jax.vjp(expm, X)[1](jnp.asarray(W))[0]
        np.testing.assert_allclose(jnp.sum(cotangent * E), jnp.sum(W * block), rtol=1e-12)
        assert jnp.isnan(expm(1e6 * jnp.eye(2))).all()


# ---------------------------------------------------------------------------
# Projected flows
# ---------------------------------------------------------------------------

# Displacements (x1, x2, p1, p2) of the coherent states of 2004.01015, Example 20, with r = 0.35.
PLANE = np.array(
    [[math.cosh(0.35), 0.0], [math.sinh(0.35), 0.0], [0.0, math.cosh(0.35)], [0.0, -math.sinh(0.35)]]
)


@jax.tree_util.register_dataclass
@dataclass(frozen=True, eq=False)
class PlanarCoherent:
    """Coherent states with displacements in a plane, which form no Kähler manifold."""

    z: jax.Array
    sector = "boson"

    @property
    def Delta_R(self):
        return PLANE @ self.z

    @property
    def Gamma_b(self):
        return jnp.eye(4)

    def tangent_geometry(self):
        return Coherent(self.Delta_R).tangent_geometry().pullback(PLANE)

    def berry_connection(self):
        return PLANE.T @ Coherent(self.Delta_R).berry_connection()

    def imaginary_force(self, H):
        """2 Im <V|H|psi>, the overlaps of the exact velocity with the tangent vectors in the metric."""
        full = Coherent(self.Delta_R)
        return PLANE.T @ full.tangent_geometry().metric @ full.real_time_rhs(H).Delta_R


def _two_modes():
    """Normal-ordered Hamiltonian of two coupled modes, under which coherent states stay coherent."""
    h = jnp.array([[1.1, -0.3], [-0.3, 1.9]])
    return Harmonic(jnp.kron(jnp.eye(2), h), constant=-0.5 * jnp.trace(h))


def test_kahler_defect_does_not_depend_on_the_coordinates():
    """The Bloch sphere is a Kähler manifold. The coherent states of `PLANE` (r = 0.35) have the defect tanh²(2r)."""
    theta = 1.1
    sphere = TangentGeometry(
        0.5 * jnp.diag(jnp.array([1.0, jnp.sin(theta) ** 2])),
        0.5 * jnp.sin(theta) * jnp.array([[0.0, 1.0], [-1.0, 0.0]]),
    )
    J = sphere.complex_structure()
    np.testing.assert_allclose(J @ J, -jnp.eye(2), atol=1e-14)
    plane = PlanarCoherent(jnp.zeros(2)).tangent_geometry()
    mixed = jnp.array([[1.7, -0.6], [0.4, 0.85]])
    for geometry, defect in ((sphere, 0.0), (plane, math.tanh(0.7) ** 2)):
        np.testing.assert_allclose(geometry.kahler_defect(), defect, atol=1e-14)
        np.testing.assert_allclose(geometry.pullback(mixed).kahler_defect(), defect, atol=1e-14)


def test_projected_flows_match_fock_space():
    """The velocities of all principles follow from the tangent vectors in Fock space (2004.01015, Sec. IV)."""
    H, state = _two_modes(), PlanarCoherent(jnp.array([1.1, -0.7]))
    space = fock.BosonFock(2, 14, total_cutoff=True)

    def ket(z):
        return fock.state_vector(Coherent(PLANE @ z), space)

    psi, dpsi = ket(state.z), jax.jacfwd(ket)(state.z)
    connection = psi.conj() @ dpsi
    V = dpsi - jnp.outer(psi, connection)
    geometry = state.tangent_geometry()
    np.testing.assert_allclose(connection, 1j * state.berry_connection(), atol=1e-12)
    np.testing.assert_allclose(2 * V.conj().T @ V, geometry.metric + 1j * geometry.symplectic, atol=1e-12)

    E, dE = jax.value_and_grad(lambda z: H.energy(PlanarCoherent(z)))(state.z)
    drive = fock.to_dense(H, space) @ psi - E * psi
    np.testing.assert_allclose(psi.conj() @ drive, 0.0, atol=1e-12)

    def nearest(target, tangents=V):
        """Real coefficients of the combination of tangent vectors with the smallest distance from `target`."""
        real = [jnp.concatenate((x.real, x.imag)) for x in (tangents, target)]
        return jnp.linalg.lstsq(*real)[0]

    level = jnp.array([[-dE[1]], [dE[0]]])  # the direction of constant energy
    for expected, options in (
        (jnp.linalg.solve((1j * V.conj().T @ V).real, (V.conj().T @ drive).real), {"principle": "lagrangian"}),
        (nearest(-1j * drive), {"principle": "mclachlan"}),
        (level @ nearest(-1j * drive, V @ level), {"principle": "mclachlan", "constraints": dE}),
        (nearest(-drive), {"principle": "imaginary_time"}),
        (jnp.zeros(2), {"principle": "kahlerized"}),
    ):
        velocity = project_flow(geometry, dE, f_im=state.imaginary_force(H), **options)
        np.testing.assert_allclose(velocity, expected, atol=1e-11, err_msg=str(options))


def test_projected_flows_with_conserved_quantities():
    """A constraint gives the nearest velocity that conserves it, and the Lagrangian flow keeps the energy as well."""
    rng = np.random.default_rng(2)
    a, b, dE, force, dA = (jnp.asarray(x) for x in (*rng.normal(size=(2, 4, 4)), *rng.normal(size=(3, 4))))
    geometry = TangentGeometry(a.T @ a + 0.5 * jnp.eye(4), 0.2 * (b - b.T))
    for principle, target in (("mclachlan", force), ("imaginary_time", -dE)):
        # Minimize (v - v0)ᵀ g (v - v0) / 2 with a Lagrange multiplier for dAᵀ v = 0, where g v0 = target.
        system = jnp.block([[geometry.metric, dA[:, None]], [dA[None], jnp.zeros((1, 1))]])
        expected = jnp.linalg.solve(system, jnp.append(target, 0.0))[:4]
        velocity = project_flow(geometry, dE, principle=principle, f_im=force, constraints=dA)
        np.testing.assert_allclose(velocity, expected, atol=1e-13)
    velocity = project_flow(geometry, dE, constraints=dA)
    np.testing.assert_allclose(jnp.stack((dA, dE)) @ velocity, jnp.zeros(2), atol=1e-13)
    assert jnp.linalg.norm(velocity) > 0.1


def test_conservation_laws_of_the_projected_flows():
    """The Lagrangian flow keeps the energy, the McLachlan flow the particle number, and the Kählerized flow stands."""
    H, start = _two_modes(), PlanarCoherent(jnp.array([1.0, 0.4]))

    def drift(**options):
        end = driver.RealTime(H, start, dt=0.02, integrator="gl4", **options).run(50)
        energy = H.energy(end) - H.energy(start)
        number = (end.Delta_R @ end.Delta_R - start.Delta_R @ start.Delta_R) / 4
        return np.array([energy, number]), end.z - start.z

    for options, conserved, moves in (
        ({"principle": "lagrangian"}, [True, False], True),
        ({"principle": "mclachlan"}, [False, True], True),
        ({"principle": "mclachlan", "conserve": (H,)}, [True, False], True),
        ({"principle": "kahlerized"}, [True, True], False),
    ):
        change, step = drift(**options)
        np.testing.assert_array_equal(np.abs(change) < 1e-12, conserved, err_msg=str((options, change)))
        assert (jnp.linalg.norm(step) > 0.1) == moves

    with pytest.raises(TypeError, match="imaginary"):
        driver.RealTime(H, Coherent(start.Delta_R), principle="mclachlan")
    with pytest.raises(TypeError, match="imaginary"):
        project_flow(start.tangent_geometry(), start.z, principle="mclachlan")


@pytest.mark.parametrize("principle", ["auto", "lagrangian"])
def test_tracked_phase_of_a_driven_oscillator(principle):
    """A coherent state in a displaced well stays coherent, and the tracked phase completes the exact ket."""
    H = Harmonic(1.3 * jnp.eye(2), jnp.array([0.4, -0.3]), constant=0.2)
    start, space = Coherent(jnp.array([0.6, -0.2])), fock.BosonFock(1, 30)
    end = driver.RealTime(H, start, dt=0.02, principle=principle, track_phase=True, integrator="gl4").run(60)
    ket = jnp.exp(1j * end.phase) * fock.state_vector(end.state, space)
    exact = fock.evolve(fock.compile_operator(H, space), fock.state_vector(start, space), [1.2])[0]
    np.testing.assert_allclose(ket, exact, atol=1e-10)


def test_degenerate_omega_and_safe_svd_golub_pereyra_ad():
    """Golden Test #3: Degenerate ω (c=1e-4, dE ∉ im ω) + paired skew-SV jacfwd/grad (zero NaN)."""
    # Build 3D degenerate ω (rank 2, ker ω = 1D) with non-orthogonal metric g and c = 1e-4,
    # and embed into 4D with a 1D ker(g) redundant direction
    c_val = 1e-4
    # In orthonormal basis, omega_tilde has singular values (c_val, c_val, 0).
    w_orth = jnp.array([[0.0, c_val, 0.0], [-c_val, 0.0, 0.0], [0.0, 0.0, 0.0]])
    # Non-orthogonal metric transformation B ∈ GL(3) coupling T_bar and ker(omega):
    B = jnp.array([[1.2, 0.4, -0.5], [0.1, 0.9, 0.6], [-0.3, 0.2, 1.1]])
    g3 = B.T @ B
    w3 = B.T @ w_orth @ B
    # Choose dE with a large component along ker(omega) (dE ∉ im ω)
    dE3 = jnp.array([0.7, -1.1, 2.3])

    geom3 = TangentGeometry(g3, w3)
    x_svd = geom3.solve_symplectic(-dE3)
    # In the orthonormal frame y = B x the solution is pinv(w_orth) acting on B^-T (-dE).
    x_ref = np.linalg.solve(B, np.linalg.pinv(w_orth) @ np.linalg.solve(B.T, -dE3))
    np.testing.assert_allclose(x_svd, x_ref, rtol=1e-11, atol=1e-12)
    # Exact energy conservation (conditioning-aware scaled residual) even when dE ∉ im ω:
    assert abs(float(dE3 @ x_svd)) < 1e-14 * float(jnp.linalg.norm(dE3) * jnp.linalg.norm(x_svd))
    # Coordinate invariance under GL(3):
    Q_gl = jnp.array([[0.8, 0.5, -0.2], [-0.3, 1.3, 0.4], [0.6, -0.4, 0.9]])
    x_gl = TangentGeometry(Q_gl.T @ g3 @ Q_gl, Q_gl.T @ w3 @ Q_gl).solve_symplectic(-(Q_gl.T @ dE3))
    np.testing.assert_allclose(Q_gl @ x_gl, x_svd, rtol=1e-11, atol=1e-12)

    # Redundant 4D chart with ker(g) ≠ 0:
    E_emb = jnp.array([[1.0, 0.0, 0.0, 0.5], [0.0, 1.0, 0.0, -0.3], [0.0, 0.0, 1.0, 0.2]])
    g4 = E_emb.T @ g3 @ E_emb
    w4 = E_emb.T @ w3 @ E_emb
    dE4 = E_emb.T @ dE3
    x4 = TangentGeometry(g4, w4).solve_symplectic(-dE4)
    np.testing.assert_allclose(E_emb @ x4, x_svd, rtol=1e-11, atol=1e-12)

    # Critical AD TEST: paired skew singular values (s1 == s2 == c_val) + zero SV under jacfwd & grad
    def skew_from_t(t):
        # 4x4 skew matrix with paired singular values (1 + 0.3 t, 1 + 0.3 t, 0.4 - 0.1 t, 0.4 - 0.1 t)
        a = 1.0 + 0.3 * t
        b = 0.4 - 0.1 * t
        return jnp.array(
            [[0.0, a, 0.2 * t, 0.0], [-a, 0.0, 0.0, 0.2 * t], [-0.2 * t, 0.0, 0.0, b], [0.0, -0.2 * t, -b, 0.0]]
        )

    # 1. safe_svd forward + reverse AD on exact paired skew SVs (raw jnp.linalg.svd NaNs here).
    _, dS_fwd = jax.jvp(lambda t: safe_svd(skew_from_t(t))[1], (0.0,), (1.0,))
    g_svd_rev = jax.grad(lambda t: jnp.sum(safe_svd(skew_from_t(t))[1] ** 2))(jnp.asarray(0.0))
    assert jnp.all(jnp.isfinite(dS_fwd)) and jnp.isfinite(g_svd_rev)
    np.testing.assert_allclose(dS_fwd, jnp.array([0.3, 0.3, -0.1, -0.1]), rtol=1e-10, atol=1e-11)

    # 2. Golub–Pereyra masked_symplectic_solve jacfwd & grad (with both g(t) and w(t) varying and ker(w) != 0).
    def symp_fn(t):
        gt = g3 + 0.15 * t * jnp.array([[1.0, -0.2, 0.3], [-0.2, 0.7, 0.1], [0.3, 0.1, 1.3]])
        wt = (1.0 + 0.4 * t) * w3
        bt = -dE3 + t * jnp.array([0.2, -0.3, 0.5])
        return masked_symplectic_solve(gt, wt, bt, 1e-12, 1e-12)

    dx_fwd = jax.jacfwd(symp_fn)(jnp.asarray(0.0))
    g_rev = jax.grad(lambda t: jnp.sum(symp_fn(t) * jnp.array([0.3, -0.7, 0.5])))(jnp.asarray(0.0))
    eps = 1e-6
    dx_fd = (symp_fn(eps) - symp_fn(-eps)) / (2.0 * eps)
    assert jnp.all(jnp.isfinite(dx_fwd)) and jnp.isfinite(g_rev)
    np.testing.assert_allclose(dx_fwd, dx_fd, rtol=1e-7, atol=1e-7)
    np.testing.assert_allclose(g_rev, jnp.dot(dx_fwd, jnp.array([0.3, -0.7, 0.5])), rtol=1e-10)

    # 3. Also test jit + vmap with zero host syncs
    batch_fn = jax.jit(jax.vmap(symp_fn))
    out_batch = batch_fn(jnp.array([0.0, 0.1, -0.2]))
    assert out_batch.shape == (3, 3) and jnp.all(jnp.isfinite(out_batch))


def test_fixed_ancilla_flow_of_a_mixed_qubit():
    """For rho = (1 + r Z) / 2 and H = X / 2, rotations of the purification give dr_x/dtau = -r^2 and not -1."""
    r = 0.6
    g_fix = jnp.array([[0.5]])
    dE_th = jnp.array([0.5 * r])
    th_dot_fix = project_flow(TangentGeometry(g_fix, jnp.zeros((1, 1))), dE_th, principle="imaginary_time")
    r_dot_x_fix = r * th_dot_fix[0]
    np.testing.assert_allclose(r_dot_x_fix, -(r**2), atol=1e-14)


def test_matrix_function_derivative_at_degenerate_eigenvalues():
    """The derivative of -A log A at A = 1 / 2 is -(1 + log(1 / 2)) times the perturbation."""

    def neg_xlogx(p):
        return -p * jnp.log(p)

    A0 = 0.5 * jnp.eye(4)
    D1 = jnp.array(
        [[0.1, 0.2, -0.1, 0.0], [0.2, -0.1, 0.3, 0.05], [-0.1, 0.3, 0.0, -0.2], [0.0, 0.05, -0.2, 0.1]]
    )
    val_dk, d1_dk = jax.jvp(
        lambda t: jnp.trace(symmetric_function(neg_xlogx, A0 + t * D1)[1]), (0.0,), (1.0,)
    )
    np.testing.assert_allclose(d1_dk, -(np.log(0.5) + 1.0) * jnp.trace(D1), rtol=1e-13)
    g_dk = jax.grad(lambda A: jnp.trace(symmetric_function(neg_xlogx, A)[1]))(A0)
    assert jnp.all(jnp.isfinite(g_dk))
    np.testing.assert_allclose(g_dk, -(np.log(0.5) + 1.0) * jnp.eye(4), rtol=1e-13)
    _, dM_dk = jax.jvp(lambda A: symmetric_function(neg_xlogx, A)[1], (A0,), (D1,))
    np.testing.assert_allclose(dM_dk, -(np.log(0.5) + 1.0) * D1, rtol=1e-13)


def test_matrix_function_derivative_with_degenerate_levels_at_zero():
    """The four-site ring has two zero modes, which `eigh` returns as unequal rounding errors."""
    with jax.enable_x64():
        ring = jnp.roll(jnp.eye(4), 1, 0) + jnp.roll(jnp.eye(4), -1, 0)
        noise = np.random.default_rng(8).normal(size=(4, 4))
        step = jnp.asarray(noise + noise.T)
        value = lambda e: symmetric_function(lambda x: jnp.exp(-x), ring + e * step)[1]
        derivative = jax.jvp(value, (0.0,), (1.0,))[1]
        np.testing.assert_allclose(derivative, (value(1e-5) - value(-1e-5)) / 2e-5, atol=1e-7)


def test_a_distant_level_does_not_merge_resolved_ones():
    """The gap of 20 stays resolved in single precision next to a level at 1e7."""
    e = jnp.array([-10, 10, 1e7], jnp.float32)
    step = jnp.zeros((3, 3), jnp.float32).at[0, 1].set(1).at[1, 0].set(1)
    f = lambda A: symmetric_function(lambda x: jax.nn.sigmoid(-x), A)[1]
    derivative = jax.jvp(f, (jnp.diag(e),), (step,))[1][0, 1]
    np.testing.assert_allclose(derivative, -np.tanh(5) / 20, rtol=1e-4)


def test_susceptibility_of_degenerate_oscillators():
    """The response of x to a kick of x has the Laplace transform and the spectral sum of the linearized flow."""
    omega0 = 1.5
    H_harm = Harmonic(omega0 * jnp.eye(4))
    gs = BosonGaussian.vacuum(2)
    lin = obs_tangent.linearize(H_harm, gs)
    modes = lin.modes()
    cov_x0 = BosonGaussian(jnp.array([1.0, 0.0, 0.0, 0.0]), jnp.zeros((4, 4)))
    w_resp = lin.response_weights(modes, cov_x0)
    z_grid = jnp.array([0.7 + 0.25j, 1.5 + 0.3j, 2.4 + 0.2j])
    chi_freq = lin.susceptibility(cov_x0, cov_x0, z_grid)
    dt_k = 0.002
    eps_k = 1e-6
    kick_dir = gs.real_time_rhs(
        type("_Kick", (), {"sector": "boson", "energy": lambda self, s: s.Delta_R[0]})()
    )
    st_kicked = BosonGaussian(gs.Delta_R + eps_k * kick_dir.Delta_R, gs.Gamma_b)
    n_k = 4000
    _, x0_t = driver.RealTime(H_harm, st_kicked, dt=dt_k).trajectory(
        n_k, lambda s, H, s0: (s.Delta_R[0] - gs.Delta_R[0]) / eps_k
    )
    ts = jnp.arange(n_k + 1) * dt_k
    # Trapezoidal transform of the kicked trajectory; Im z makes the cut at t = 8 negligible.
    z_check = 1.1 + 1.8j
    integrand = jnp.exp(1j * z_check * ts) * x0_t
    chi_time = dt_k * (jnp.sum(integrand) - 0.5 * (integrand[0] + integrand[-1]))
    chi_direct = lin.susceptibility(cov_x0, cov_x0, z_check)
    np.testing.assert_allclose(chi_direct, chi_time, rtol=1e-4, atol=1e-4)
    # chi(z) = sum_n 2 omega_n W_n / (z^2 - omega_n^2)
    chi_spectral = jnp.sum(
        (2.0 * modes.frequencies.real * w_resp)[:, None]
        / (z_grid[None, :] ** 2 - modes.frequencies.real[:, None] ** 2),
        axis=0,
    )
    np.testing.assert_allclose(chi_freq, chi_spectral, rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(jnp.sum(w_resp), 1.0, rtol=1e-12)


def test_so_matrix_log_preserves_near_pi_and_mixed_pi_rotations():
    """Near-pi rotations retain their skew part while exact -1 eigenspaces pair into pi blocks."""
    from jax.scipy.linalg import expm

    def rot2(theta: float) -> np.ndarray:
        c, s = np.cos(theta), np.sin(theta)
        return np.array([[c, -s], [s, c]], dtype=np.float64)

    for eps in (1e-6, 1e-9, 1e-12, 0.0):
        O2 = jnp.asarray(rot2(np.pi - eps))
        L2 = so_matrix_log(O2)
        np.testing.assert_allclose(L2 + L2.T, 0.0, atol=1e-14)
        np.testing.assert_allclose(expm(L2), O2, atol=1e-13)

    rng = np.random.default_rng(17)
    Q, _ = np.linalg.qr(rng.normal(size=(6, 6)))
    if np.linalg.det(Q) < 0:
        Q[:, 0] *= -1
    blk = np.zeros((6, 6))
    blk[0:2, 0:2] = rot2(np.pi)
    blk[2:4, 2:4] = rot2(np.pi - 1e-9)
    blk[4:6, 4:6] = rot2(0.7)
    O6 = jnp.asarray(Q @ blk @ Q.T)
    L6 = so_matrix_log(O6)
    np.testing.assert_allclose(L6 + L6.T, 0.0, atol=1e-14)
    np.testing.assert_allclose(expm(L6), O6, atol=1e-13)

    # Integer rotation matrix promotes to floating point instead of truncating pi to 3.
    L_int = so_matrix_log(jnp.array([[-1, 0], [0, -1]], dtype=jnp.int32))
    assert jnp.issubdtype(L_int.dtype, jnp.floating)
    np.testing.assert_allclose(expm(L_int), -jnp.eye(2), atol=1e-14)
