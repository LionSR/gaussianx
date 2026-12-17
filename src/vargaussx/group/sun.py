r"""Direct fundamental $\mathrm{SU}(d)^N$ and partitioned `ClusterProduct` twisted contractions.

Covers:

1. **Fundamental $\mathrm{SU}(d)^N$ coherent and Cartan–Gibbs states (`2012.12162`):**
   the Cartan projectors $P_p = |p\rangle\langle p|$ generate both rank-1 Gutzwiller–Jastrow
   phases and general $Nd\times Nd$ Cartan entanglers $V(M) = \exp(-\tfrac{i}{2} P^{\mathsf{T}} M P)$.
2. **Partitioned entangled local clusters** (e.g., spin pairs $d_c = 4$): each cluster $c$
   carries a local normalized state $|\phi_c\rangle \in \mathbb{C}^{d_c}$ (or thermal density
   matrix), diagonal Cartan charges $Q_{c,\alpha}$ (eigenvalues $q_{c,\alpha}$), and couples
   across clusters via the same Cartan entangler $V(M)$.
"""

import jax
import jax.numpy as jnp
from jax import Array


def sud_single_site_twisted(
    u2: Array,
    theta: Array,
    lam: Array | None = None,
    op_mat: Array | None = None,
) -> Array:
    r"""Exact single-site expectation $\operatorname{Tr}\!\bigl(\rho_{\mathrm{ref}} \exp(i \sum_p \theta_p |p\rangle\langle p|)\, O\bigr)$ for $\mathrm{SU}(d)$.

    Parameters
    ----------
    u2 : Array
        Unitary matrix of shape `(..., d, d)`; pure reference is $u_2 |0\rangle$.
    theta : Array
        Real Cartan twist angles of shape `(..., d)`.
    lam : Array or None, optional
        Real Cartan–Gibbs logits of shape `(..., d)`. `None` selects pure
        $|0\rangle\langle 0|$.
    op_mat : Array or None, optional
        Local operator matrix of shape `(..., d, d)`. `None` selects the identity.
    """
    cdtype = jnp.result_type(u2, theta, 1j)
    u2 = jnp.asarray(u2, dtype=cdtype)
    e_it = jnp.exp(1j * jnp.asarray(theta, dtype=cdtype))
    # Pure state |ψ⟩ = u2[:, 0]: ⟨ψ| diag(e^{iθ}) O |ψ⟩ directly in O(d^2) without LU!
    if lam is None:
        psi = u2[..., :, 0]  # (..., d)
        bra = psi.conj() * e_it
        if op_mat is None:
            return jnp.sum(bra * psi, axis=-1)
        ket = jnp.einsum("...ij,...j->...i", jnp.asarray(op_mat, dtype=cdtype), psi)
        return jnp.sum(bra * ket, axis=-1)

    # Thermal Cartan–Gibbs: ρ_ref = u2 diag(w) u2†, w = softmax(lam)
    w = jax.nn.softmax(jnp.asarray(lam), axis=-1).astype(cdtype)
    # Tr(u2 diag(w) u2† diag(e^{iθ}) O) = ∑_p w_p ⟨u_p| diag(e^{iθ}) O |u_p⟩
    # Columns of u2 are |u_p⟩: u2[..., i, p].
    uh = jnp.swapaxes(u2.conj(), -1, -2)  # (..., p, i)
    if op_mat is None:
        diag_g = jnp.einsum("...pi,...i,...ip->...p", uh, e_it, u2)
    else:
        O_u = jnp.einsum("...ij,...jp->...ip", jnp.asarray(op_mat, dtype=cdtype), u2)
        diag_g = jnp.einsum("...pi,...i,...ip->...p", uh, e_it, O_u)
    return jnp.sum(w * diag_g, axis=-1)


def sud_entropy_and_moments(lam: Array) -> tuple[Array, Array]:
    r"""Return `(entropy_total, weights)` for Cartan–Gibbs $\mathrm{SU}(d)^N$ logits `lam` of shape `(N, d)`."""
    lse = jax.scipy.special.logsumexp(lam, axis=-1)
    w = jnp.exp(lam - lse[..., None])
    mean_lam = jnp.sum(w * lam, axis=-1)
    return jnp.sum(lse - mean_lam), w


def sud_entropy(lam: Array) -> Array:
    r"""Exact von Neumann entropy (in nats) of a Cartan–Gibbs $\mathrm{SU}(d)^N$ reference."""
    return sud_entropy_and_moments(lam)[0]


def sud_cartan_expect(
    M: Array,
    u2: Array,
    sites: tuple[int, ...],
    ops: tuple[Array, ...],
    *,
    u1: Array | None = None,
    lam: Array | None = None,
) -> Array:
    r"""Compute $\langle O_1^{(s_1)} O_2^{(s_2)} \rangle$ on $U(u_1) \exp(-\tfrac{i}{2} P^{\mathsf{T}} M P) U(u_2) \rho_0(\lambda) U^{\dagger}$.

    `M` is symmetric of shape `(N * d, N * d)`, `u2` has shape `(N, d, d)`, and
    optional `u1` has shape `(N, d, d)`. Supports 1-body (`len(sites) == 1`) and
    2-body (`len(sites) == 2`) products, including same-site products $s_1 = s_2$.
    """
    N, d, _ = u2.shape
    cdtype = jnp.result_type(u2, M, 1j)
    M4 = jnp.asarray(M, dtype=jnp.result_type(M, 0.0)).reshape(N, d, N, d)

    def pull_outer(site, O):
        O_c = jnp.asarray(O, dtype=cdtype)
        if u1 is None:
            return O_c
        u = jnp.asarray(u1[site], dtype=cdtype)
        return u.conj().T @ O_c @ u

    if len(sites) == 1:
        s1 = int(sites[0])
        A1 = pull_outer(s1, ops[0])  # (d, d)

        def eval_pq(p, q):
            # Root η = e_{s1,p} - e_{s1,q}; θ = M η has shape (N, d)
            theta = M4[s1, p] - M4[s1, q]
            eta_M_eta = theta[s1, p] - theta[s1, q]
            phase = jnp.exp(-0.5j * eta_M_eta)
            # Site factors for all l != s1 have op_mat = None
            site_vals = sud_single_site_twisted(u2, theta, lam, op_mat=None)
            # Replace site s1 factor with op_mat = |p⟩⟨q|
            Epq = jnp.zeros((d, d), dtype=cdtype).at[p, q].set(1.0)
            lam_s1 = None if lam is None else lam[s1]
            v_s1 = sud_single_site_twisted(u2[s1], theta[s1], lam_s1, op_mat=Epq)
            site_vals = site_vals.at[s1].set(v_s1)
            return A1[p, q] * phase * jnp.prod(site_vals)

        ps = jnp.arange(d)
        grid = jax.vmap(lambda p: jax.vmap(lambda q: eval_pq(p, q))(ps))(ps)
        return jnp.sum(grid)

    if len(sites) == 2:
        s1, s2 = int(sites[0]), int(sites[1])
        A1 = pull_outer(s1, ops[0])
        A2 = pull_outer(s2, ops[1])
        if s1 == s2:
            # Same-site product collapses to a single operator A1 @ A2!
            return sud_cartan_expect(M, u2, (s1,), (A1 @ A2,), u1=None, lam=lam)

        def eval_pqrs(p1, q1, p2, q2):
            theta = M4[s1, p1] - M4[s1, q1] + M4[s2, p2] - M4[s2, q2]
            eta_M_eta = (
                theta[s1, p1] - theta[s1, q1] + theta[s2, p2] - theta[s2, q2]
            )
            phase = jnp.exp(-0.5j * eta_M_eta)
            site_vals = sud_single_site_twisted(u2, theta, lam, op_mat=None)
            Ep1q1 = jnp.zeros((d, d), dtype=cdtype).at[p1, q1].set(1.0)
            Ep2q2 = jnp.zeros((d, d), dtype=cdtype).at[p2, q2].set(1.0)
            lam_s1 = None if lam is None else lam[s1]
            lam_s2 = None if lam is None else lam[s2]
            v1 = sud_single_site_twisted(u2[s1], theta[s1], lam_s1, op_mat=Ep1q1)
            v2 = sud_single_site_twisted(u2[s2], theta[s2], lam_s2, op_mat=Ep2q2)
            site_vals = site_vals.at[s1].set(v1).at[s2].set(v2)
            return A1[p1, q1] * A2[p2, q2] * phase * jnp.prod(site_vals)

        idx = jnp.arange(d)
        # Vectorize over (p1, q1, p2, q2) in d^4 (tiny for d <= 4, e.g. 81 or 256).
        p1g, q1g, p2g, q2g = jnp.meshgrid(idx, idx, idx, idx, indexing="ij")
        vals = jax.vmap(eval_pqrs)(
            p1g.ravel(), q1g.ravel(), p2g.ravel(), q2g.ravel()
        )
        return jnp.sum(vals)

    raise ValueError("sud_cartan_expect supports 1-body and 2-body products.")


def cluster_cartan_expect(
    psi: Array,
    charges: Array,
    M: Array,
    clusters: tuple[int, ...],
    ops: tuple[Array, ...],
    *,
    outer: Array | None = None,
) -> Array:
    r"""Exact expectation on a Cartan-entangled product of local clusters (PRD Study B).

    Each cluster $c \in \{0, \dots, N_c - 1\}$ carries a local normalized state
    `psi[c]` $\in \mathbb{C}^{d_c}$ and $k_c$ diagonal Cartan charges $q_{c, a}(m)$
    stored in `charges` of shape `(N_c, k_c, d_c)`. The Cartan unitary is
    $V(M) = \exp(-\tfrac{i}{2} Q^{\mathsf{T}} M Q)$ with $Q$ flattened over $(c, a)$
    and symmetric `M` of shape `(N_c * k_c, N_c * k_c)`. Optional `outer` of shape
    `(N_c, d_c, d_c)` specifies local cluster unitaries applied after $V(M)$.

    Because every diagonal basis state $|m\rangle$ of cluster $c$ is an eigenstate
    of all $Q_{c, a}$ with eigenvalue $q_{c, a}(m)$, the matrix element
    $|m\rangle\langle n|$ on cluster $c$ has exact root vector
    $\eta_{c, a} = q_{c, a}(m) - q_{c, a}(n)$.
    """
    N_c, k_c, d_c = charges.shape
    cdtype = jnp.result_type(psi, M, 1j)
    psi_c = jnp.asarray(psi, dtype=cdtype)
    q_c = jnp.asarray(charges, dtype=jnp.result_type(charges, 0.0))
    M_4 = jnp.asarray(M, dtype=jnp.result_type(M, 0.0)).reshape(N_c, k_c, N_c, k_c)
    # Precompute cluster basis-state twists: for each (c, m), phase weights over all (l, n):
    # W[c, m, l, n] = ∑_{a,b} q_c[c, a, m] M_4[c, a, l, b] q_c[l, b, n]
    W = jnp.einsum("cam,calb,lbn->cmln", q_c, M_4, q_c)

    def pull_outer(c, O):
        O_c = jnp.asarray(O, dtype=cdtype)
        if outer is None:
            return O_c
        u = jnp.asarray(outer[c], dtype=cdtype)
        return u.conj().T @ O_c @ u

    def prod_spectators(theta_ln, skip: tuple[int, ...]):
        # theta_ln: (N_c, d_c); cluster expectation <psi_l| diag(e^{i theta_l}) |psi_l>
        vals = jnp.sum((psi_c.conj() * psi_c) * jnp.exp(1j * theta_ln), axis=-1)
        for s in skip:
            vals = vals.at[s].set(1.0 + 0.0j)
        return jnp.prod(vals)

    if len(clusters) == 1:
        c1 = int(clusters[0])
        A1 = pull_outer(c1, ops[0])

        def eval_mn(m, n):
            theta = W[c1, m] - W[c1, n]  # (N_c, d_c)
            eta_M_eta = theta[c1, m] - theta[c1, n]
            phase = jnp.exp(-0.5j * eta_M_eta)
            # <psi_{c1}| e^{i theta_{c1}} |m><n| |psi_{c1}>
            loc = psi_c[c1, m].conj() * jnp.exp(1j * theta[c1, m]) * psi_c[c1, n]
            return A1[m, n] * phase * loc * prod_spectators(theta, (c1,))

        idx = jnp.arange(d_c)
        mg, ng = jnp.meshgrid(idx, idx, indexing="ij")
        return jnp.sum(jax.vmap(eval_mn)(mg.ravel(), ng.ravel()))

    if len(clusters) == 2:
        c1, c2 = int(clusters[0]), int(clusters[1])
        A1 = pull_outer(c1, ops[0])
        A2 = pull_outer(c2, ops[1])
        if c1 == c2:
            return cluster_cartan_expect(psi_c, q_c, M, (c1,), (A1 @ A2,), outer=None)

        def eval_m1n1m2n2(m1, n1, m2, n2):
            theta = W[c1, m1] - W[c1, n1] + W[c2, m2] - W[c2, n2]
            eta_M_eta = (
                theta[c1, m1] - theta[c1, n1] + theta[c2, m2] - theta[c2, n2]
            )
            phase = jnp.exp(-0.5j * eta_M_eta)
            loc1 = psi_c[c1, m1].conj() * jnp.exp(1j * theta[c1, m1]) * psi_c[c1, n1]
            loc2 = psi_c[c2, m2].conj() * jnp.exp(1j * theta[c2, m2]) * psi_c[c2, n2]
            return (
                A1[m1, n1]
                * A2[m2, n2]
                * phase
                * loc1
                * loc2
                * prod_spectators(theta, (c1, c2))
            )

        idx = jnp.arange(d_c)
        g = jnp.meshgrid(idx, idx, idx, idx, indexing="ij")
        return jnp.sum(jax.vmap(eval_m1n1m2n2)(*(x.ravel() for x in g)))

    raise ValueError("cluster_cartan_expect supports 1-body and 2-body cluster operators.")


def cluster_cartan_expect_pair_tensor(
    psi: Array,
    charges: Array,
    M: Array,
    c1: int,
    c2: int,
    H12: Array,
    *,
    outer: Array | None = None,
) -> Array:
    r"""Exact expectation of a general two-cluster operator `H12[m1, m2, n1, n2]` in a single pass.

    Eliminates $36\times$ redundant Cartan contractions when summing cross-pair spin exchanges.
    """
    N_c, k_c, d_c = charges.shape
    cdtype = jnp.result_type(psi, M, 1j)
    psi_c = jnp.asarray(psi, dtype=cdtype)
    q_c = jnp.asarray(charges, dtype=jnp.result_type(charges, 0.0))
    M_4 = jnp.asarray(M, dtype=jnp.result_type(M, 0.0)).reshape(N_c, k_c, N_c, k_c)
    W = jnp.einsum("cam,calb,lbn->cmln", q_c, M_4, q_c)

    A12 = jnp.asarray(H12, dtype=cdtype)
    if outer is not None:
        u1 = jnp.asarray(outer[c1], dtype=cdtype)
        u2 = jnp.asarray(outer[c2], dtype=cdtype)
        A12 = jnp.einsum("im,jn,ijab,ak,bl->mnkl", u1.conj(), u2.conj(), A12, u1, u2)

    def eval_m1n1m2n2(m1, n1, m2, n2):
        theta = W[c1, m1] - W[c1, n1] + W[c2, m2] - W[c2, n2]
        eta_M_eta = theta[c1, m1] - theta[c1, n1] + theta[c2, m2] - theta[c2, n2]
        phase = jnp.exp(-0.5j * eta_M_eta)
        loc1 = psi_c[c1, m1].conj() * jnp.exp(1j * theta[c1, m1]) * psi_c[c1, n1]
        loc2 = psi_c[c2, m2].conj() * jnp.exp(1j * theta[c2, m2]) * psi_c[c2, n2]
        vals = jnp.sum((psi_c.conj() * psi_c) * jnp.exp(1j * theta), axis=-1)
        vals = vals.at[c1].set(1.0 + 0.0j).at[c2].set(1.0 + 0.0j)
        return A12[m1, m2, n1, n2] * phase * loc1 * loc2 * jnp.prod(vals)

    idx = jnp.arange(d_c)
    g = jnp.meshgrid(idx, idx, idx, idx, indexing="ij")
    return jnp.sum(jax.vmap(eval_m1n1m2n2)(*(x.ravel() for x in g)))
