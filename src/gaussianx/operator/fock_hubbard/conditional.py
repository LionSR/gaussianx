r"""Single-spin trace kernels conditioned on the occupations of a set of control sites.

Holds the jit-compiled traces over one spin species of a `SpinSlater` or
`CanonicalSpinSlater` reference that the pre-layer contractions in
`prelayer` are assembled from: the unconditioned trace of a one-body
unitary, the probability and one-body density matrix at fixed control
occupations, and the generalized trace of a one-body unitary with projectors
and a hopping insertion on the control sites.
"""

import functools

import jax
import jax.numpy as jnp
from jax import Array

from ...gaussian import canonical, pfaffian
from ...transformations.fock_unitary import _scaled_canonical_matrix
from ...vqs.slater import CanonicalSpinSlater, SpinSlater


def _make_spin_reps(
    ref: SpinSlater | CanonicalSpinSlater, L: int, n_dn: int, n_up: int
) -> tuple[tuple[str, Array, int, int], tuple[str, Array, int, int]]:
    """Build unified single-spin representations handling n=0 and n=L cleanly."""
    if isinstance(ref, SpinSlater):
        return ("slater", ref.down, n_dn, L), ("slater", ref.up, n_up, L)

    def _can_rep(V: Array, x: Array, n: int) -> tuple[str, Array, int, int]:
        if n == 0:
            return ("slater", jnp.zeros((L, 0), dtype=V.dtype), 0, L)
        if n == L:
            return ("slater", jnp.eye(L, dtype=V.dtype), L, L)
        return ("canonical", _scaled_canonical_matrix(V, x, n), n, L)

    return _can_rep(ref.V_dn, ref.x_dn, n_dn), _can_rep(ref.V_up, ref.x_up, n_up)


@functools.partial(jax.jit, static_argnums=(0, 2, 3))
def _unconditioned_unitary_trace_jit(kind: str, obj: Array, n: int, L: int, M: Array) -> Array:
    dt = jnp.result_type(obj, M)
    if n == 0:
        return jnp.ones(M.shape[:-2], dtype=dt)
    if kind == "slater":
        W = obj.astype(dt)
        return pfaffian.det_smooth(jnp.matmul(jnp.matmul(W.conj().T, M.astype(dt)), W))
    if n == L:
        return pfaffian.det_smooth(M.astype(dt))
    return canonical.exterior_trace_fourier(jnp.matmul(M.astype(dt), obj.astype(dt)), n)


def _unconditioned_unitary_trace(spin_rep: tuple[str, Array, int, int], M: Array) -> Array:
    r"""Exact $\mathrm{Tr}_\sigma[\rho_{0\sigma} \mathcal{D}(M)]$ without control conditioning."""
    kind, obj, n, L = spin_rep
    return _unconditioned_unitary_trace_jit(kind, obj, n, L, M)


@functools.partial(jax.jit, static_argnums=(0, 2, 3, 4))
def _conditional_prob_and_1rdm_jit(
    kind: str,
    obj: Array,
    n: int,
    m1: int,
    m_bar: int,
    a1_idx: Array,
    non_ctrl_idx: Array,
) -> tuple[Array, Array]:
    dt = obj.dtype
    rdt = obj.real.dtype
    r = n - m1

    if r < 0 or r > m_bar:
        return jnp.asarray(0.0, dtype=rdt), jnp.zeros((m_bar, m_bar), dtype=dt)

    if kind == "slater":
        W = obj
        if n == 0:
            return jnp.asarray(1.0, dtype=rdt), jnp.zeros((m_bar, m_bar), dtype=dt)
        W_bar = W[non_ctrl_idx, :]
        X = W_bar.conj().T @ W_bar
        if m1 == 0:
            B = X
        else:
            W_1 = W[a1_idx, :]
            top = jnp.concatenate((X, W_1.conj().T), axis=-1)
            bot = jnp.concatenate((-W_1, jnp.zeros((m1, m1), dtype=dt)), axis=-1)
            B = jnp.concatenate((top, bot), axis=-2)
        det_B, adj_B = pfaffian.det_and_adjugate(B)
        p0 = det_B.real
        G_bar = W_bar @ adj_B[:n, :n] @ W_bar.conj().T if m_bar > 0 else jnp.zeros((0, 0), dtype=dt)
        return p0, G_bar

    # CanonicalSpinSlater (0 < n < L)
    A_tilde = obj

    if r == 0:
        p0 = (
            jnp.asarray(1.0, dtype=rdt)
            if m1 == 0
            else pfaffian.det_smooth(A_tilde[a1_idx[:, None], a1_idx[None, :]]).real
        )
        return p0, jnp.zeros((m_bar, m_bar), dtype=dt)

    if r == m_bar:
        occ_idx = jnp.concatenate((a1_idx, non_ctrl_idx)) if m1 > 0 else non_ctrl_idx
        p0 = pfaffian.det_smooth(A_tilde[occ_idx[:, None], occ_idx[None, :]]).real
        G_bar = p0.astype(dt) * jnp.eye(m_bar, dtype=dt)
        return p0, G_bar

    A_bb = A_tilde[non_ctrl_idx[:, None], non_ctrl_idx[None, :]]
    m_fft = m_bar + 1 + (m_bar % 2)
    cdtype = jnp.result_type(dt, jnp.complex64)
    s = canonical._auto_tilt(A_bb, r)
    k = jnp.arange(m_fft, dtype=rdt)
    angles = jnp.asarray(2.0 * jnp.pi / m_fft, dtype=rdt) * k
    im = jnp.asarray(1j, dtype=cdtype)
    w = jnp.exp(im * angles)
    w_inv_r = jnp.exp(-im * (jnp.asarray(r, dtype=rdt) * angles))
    ws = w * s
    weights = w_inv_r * (
        jnp.exp(-jnp.asarray(r, dtype=rdt) * jnp.log(s)) / jnp.asarray(m_fft, dtype=rdt)
    )

    eye_bar = jnp.eye(m_bar, dtype=cdtype)
    A_bb_c = A_bb.astype(cdtype)
    if m1 == 0:
        C = eye_bar[None, :, :] + ws[:, None, None] * A_bb_c[None, :, :]
        dets, adjs = pfaffian.det_and_adjugate(C)
        p0 = jnp.sum(weights * dets).real.astype(rdt)
        K2_w = jnp.einsum("f,fij->ij", weights * ws, adjs)
        G_c = A_bb_c @ K2_w
    else:
        A_11 = A_tilde[a1_idx[:, None], a1_idx[None, :]].astype(cdtype)
        A_1b = A_tilde[a1_idx[:, None], non_ctrl_idx[None, :]].astype(cdtype)
        A_b1 = A_tilde[non_ctrl_idx[:, None], a1_idx[None, :]].astype(cdtype)
        A_11_b = jnp.broadcast_to(A_11, (m_fft, m1, m1))
        A_b1_b = jnp.broadcast_to(A_b1, (m_fft, m_bar, m1))
        top = jnp.concatenate((A_11_b, ws[:, None, None] * A_1b[None, :, :]), axis=-1)
        bot = jnp.concatenate(
            (A_b1_b, eye_bar[None, :, :] + ws[:, None, None] * A_bb_c[None, :, :]), axis=-1
        )
        C = jnp.concatenate((top, bot), axis=-2)
        dets, adjs = pfaffian.det_and_adjugate(C)
        p0 = jnp.sum(weights * dets).real.astype(rdt)
        K1_w = jnp.einsum("f,fij->ij", weights, adjs[:, :m1, m1:])
        K2_w = jnp.einsum("f,fij->ij", weights * ws, adjs[:, m1:, m1:])
        G_c = A_b1 @ K1_w + A_bb_c @ K2_w

    G_bar = G_c.astype(dt) if jnp.iscomplexobj(A_tilde) else G_c.real.astype(dt)
    return p0, G_bar


def _conditional_prob_and_1rdm(
    spin_rep: tuple[str, Array, int, int],
    ctrl_sites: tuple[int, ...],
    non_ctrl_sites: tuple[int, ...],
    bits_ctrl: tuple[int, ...],
) -> tuple[Array, Array]:
    r"""Exact unnormalized $(p_0(b_A),\; G(b_A)_{\bar{A}\bar{A}})$ with $[G(b_A)]_{sr} = \mathrm{Tr}(\rho_0 P_{b_A} c_r^\dagger c_s)$."""
    kind, obj, n, _ = spin_rep
    a1 = tuple(site for site, bit in zip(ctrl_sites, bits_ctrl, strict=True) if bit == 1)
    a1_idx = jnp.asarray(a1, dtype=jnp.int32)
    non_ctrl_idx = jnp.asarray(non_ctrl_sites, dtype=jnp.int32)
    return _conditional_prob_and_1rdm_jit(
        kind, obj, n, len(a1), len(non_ctrl_sites), a1_idx, non_ctrl_idx
    )


@functools.partial(jax.jit, static_argnums=(0, 2, 3, 4))
def _conditional_generalized_trace_jit(
    kind: str,
    obj: Array,
    n: int,
    k: int,
    m_bar: int,
    non_ctrl_idx: Array,
    E_ket: Array,
    E_bra: Array,
    M: Array,
) -> Array:
    r = n - k

    batch = jnp.broadcast_shapes(E_ket.shape[:-2], E_bra.shape[:-2], M.shape[:-2])
    out_dt = jnp.result_type(obj, E_ket, E_bra, M)

    if r < 0 or r > m_bar:
        return jnp.zeros(batch, dtype=out_dt)

    if kind == "slater":
        W = obj.astype(out_dt)
        if n == 0:
            return jnp.ones(batch, dtype=out_dt)
        W_bar = W[non_ctrl_idx, :]
        M_c = M.astype(out_dt)
        if m_bar > 0:
            M_bar = M_c[..., non_ctrl_idx[:, None], non_ctrl_idx[None, :]]
            X = jnp.matmul(jnp.matmul(W_bar.conj().T, M_bar), W_bar)
        else:
            X = jnp.zeros(batch + (n, n), dtype=out_dt)
        if k == 0:
            return pfaffian.det_smooth(jnp.broadcast_to(X, batch + (n, n)))
        X_b = jnp.broadcast_to(X, batch + (n, n))
        U_m = jnp.broadcast_to(jnp.matmul(E_bra.astype(out_dt), W), batch + (k, n))
        V_m = jnp.broadcast_to(jnp.matmul(E_ket.astype(out_dt), W), batch + (k, n))
        zeros_kk = jnp.zeros(batch + (k, k), dtype=out_dt)
        top = jnp.concatenate((X_b, U_m.conj().mT), axis=-1)
        bot = jnp.concatenate((-V_m, zeros_kk), axis=-1)
        B = jnp.concatenate((top, bot), axis=-2)
        return pfaffian.det_smooth(B)

    # CanonicalSpinSlater (0 < n < L)
    A_tilde = obj.astype(out_dt)
    Ek = E_ket.astype(out_dt)
    Eb = E_bra.astype(out_dt)
    Mc = M.astype(out_dt)

    B00 = jnp.matmul(jnp.matmul(Ek, A_tilde), Eb.conj().mT)
    if r == 0:
        if k == 0:
            return jnp.ones(batch, dtype=out_dt)
        return pfaffian.det_smooth(jnp.broadcast_to(B00, batch + (k, k)))

    A_bar_cols = A_tilde[:, non_ctrl_idx]
    MA = jnp.matmul(Mc, A_tilde)
    MA_bar_rows = MA[..., non_ctrl_idx, :]
    B11 = MA_bar_rows[..., :, non_ctrl_idx]

    if k == 0:
        if r == m_bar:
            return pfaffian.det_smooth(jnp.broadcast_to(B11, batch + (m_bar, m_bar)))
        return canonical.exterior_trace_fourier(jnp.broadcast_to(B11, batch + (m_bar, m_bar)), r)

    B01 = jnp.matmul(Ek, A_bar_cols)
    B10 = jnp.matmul(MA_bar_rows, Eb.conj().mT)
    B00_b = jnp.broadcast_to(B00, batch + (k, k))
    B01_b = jnp.broadcast_to(B01, batch + (k, m_bar))
    B10_b = jnp.broadcast_to(B10, batch + (m_bar, k))
    B11_b = jnp.broadcast_to(B11, batch + (m_bar, m_bar))

    if r == m_bar:
        top = jnp.concatenate((B00_b, B01_b), axis=-1)
        bot = jnp.concatenate((B10_b, B11_b), axis=-1)
        return pfaffian.det_smooth(jnp.concatenate((top, bot), axis=-2))

    m_fft = m_bar + 1 + (m_bar % 2)
    rdt = jnp.zeros((), dtype=out_dt).real.dtype
    cdtype = jnp.result_type(out_dt, jnp.complex64)
    s = canonical._auto_tilt(B11_b, r)
    idx_f = jnp.arange(m_fft, dtype=rdt)
    angles = jnp.asarray(2.0 * jnp.pi / m_fft, dtype=rdt) * idx_f
    im = jnp.asarray(1j, dtype=cdtype)
    w = jnp.exp(im * angles)
    w_inv_r = jnp.exp(-im * (jnp.asarray(r, dtype=rdt) * angles))
    ws = w * s[..., None]

    eye_bar = jnp.eye(m_bar, dtype=cdtype)
    B00_c = jnp.broadcast_to(B00_b.astype(cdtype)[..., None, :, :], batch + (m_fft, k, k))
    B10_c = jnp.broadcast_to(B10_b.astype(cdtype)[..., None, :, :], batch + (m_fft, m_bar, k))
    B01_c = ws[..., None, None] * B01_b.astype(cdtype)[..., None, :, :]
    B11_c = eye_bar + ws[..., None, None] * B11_b.astype(cdtype)[..., None, :, :]
    C = jnp.concatenate(
        (jnp.concatenate((B00_c, B01_c), axis=-1), jnp.concatenate((B10_c, B11_c), axis=-1)),
        axis=-2,
    )
    dets = pfaffian.det_smooth(C)
    raw = jnp.sum(w_inv_r * dets, axis=-1) / jnp.asarray(m_fft, dtype=rdt)
    res = raw * jnp.exp(-jnp.asarray(r, dtype=rdt) * jnp.log(s))
    if jnp.iscomplexobj(jnp.zeros((), dtype=out_dt)):
        return res.astype(out_dt)
    return res.real.astype(out_dt)


def _conditional_generalized_trace(
    spin_rep: tuple[str, Array, int, int],
    non_ctrl_sites: tuple[int, ...],
    E_ket: Array,
    E_bra: Array,
    M: Array,
) -> Array:
    r"""Exact conditional overlap / control-changing transition trace (pure Slater & canonical thermal)."""
    kind, obj, n, _ = spin_rep
    non_ctrl_idx = jnp.asarray(non_ctrl_sites, dtype=jnp.int32)
    return _conditional_generalized_trace_jit(
        kind, obj, n, int(E_ket.shape[-2]), len(non_ctrl_sites), non_ctrl_idx, E_ket, E_bra, M
    )
