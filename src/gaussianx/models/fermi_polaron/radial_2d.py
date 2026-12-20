"""2D Lee–Low–Pines Fermi polaron in angular-momentum radial channels (arXiv:2209.10998)."""

from dataclasses import dataclass, field
import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import Array
import numpy as np

from copy import replace

from ... import dynamics, minimizers
from ...gaussian import fermion_overlap, fermions
from ...geometry.manifolds import GrassmannManifold
from ._common import _orbital_scaling, ramsey_spectrum, residue, rpa_frequencies


# 2. 2D LLP Fermi Polaron — Radial Angular-Momentum Reduction (arXiv:2209.10998)
# ---------------------------------------------------------------------------


def coupling_2d_radial(p_grid: Array, dp: float, E_B: float, m_r: float) -> float:
    r"""Exact 2D radial Lippmann–Schwinger renormalized coupling $g$.

    Satisfies $1/g = -(\delta_p / 2\pi) \sum_{p < k_\Lambda} p / \big(E_B + p^2 / (2 m_r)\big)$,
    guaranteeing that the 2-body $s$-wave Hamiltonian has exact bound eigenvalue $-E_B$.
    """
    p = np.asarray(p_grid, dtype=np.float64)
    inv_g = -(dp / (2.0 * math.pi)) * float(np.sum(p / (E_B + p**2 / (2.0 * m_r))))
    return 1.0 / inv_g


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class FermiPolaron2DRadial:
    r"""2D LLP Fermi polaron at $\mathbf{K}_0 = 0$ in angular-momentum channels (`arXiv:2209.10998`).

    Active channels are $n \in \{-n_\Lambda, \dots, +n_\Lambda\}$, with $|n| > n_\Lambda$ frozen at the
    unperturbed Fermi sea $\Gamma^n_{pp'} = \delta_{pp'} \theta(k_F - p)$ (Eqs. 18–24).
    Uses the exact minus sign $-1/(2 m_{\mathrm{imp}})$ on the inter-channel exchange term
    in $E_0$ so $\partial E_0 / \partial \Gamma^n_{pp'} = H^n_{pp'}$ identically.
    """

    p: Array
    dp: float = field(metadata={"static": True})
    m_b: float = field(metadata={"static": True})
    m_imp: float = field(metadata={"static": True})
    k_F: float = field(metadata={"static": True})
    n_lam: int = field(metadata={"static": True})
    N_F: int = field(metadata={"static": True})
    g: Array | float
    E_B: Array | float

    @classmethod
    def from_scattering(
        cls,
        inv_kFa: float,
        *,
        m_imp: float = 1.0,
        m_b: float = 1.0,
        k_F: float = 1.0,
        dp_over_kF: float = 1.0 / 20.0,
        k_lam_over_kF: float = 20.0,
        n_lam: int = 8,
    ) -> "FermiPolaron2DRadial":
        r"""Build 2D radial model from dimensionless $(k_F a_{\mathrm{2D}})^{-1}$ on midpoint grid."""
        m_r = m_b * m_imp / (m_b + m_imp)
        dp = dp_over_kF * k_F
        N_p = int(round(k_lam_over_kF / dp_over_kF))
        p_np = (np.arange(N_p, dtype=np.float64) + 0.5) * dp
        N_F = int(np.sum(p_np < k_F))
        E_B = (inv_kFa * k_F) ** 2 / (2.0 * m_r)
        g = coupling_2d_radial(p_np, dp, E_B, m_r)
        return cls(
            p=jnp.asarray(p_np, dtype=jnp.float64),
            dp=float(dp),
            m_b=float(m_b),
            m_imp=float(m_imp),
            k_F=float(k_F),
            n_lam=int(n_lam),
            N_F=int(N_F),
            g=float(g),
            E_B=float(E_B),
        )

    def with_scattering(self, inv_kFa: float) -> "FermiPolaron2DRadial":
        r"""Return a copy at a new $(k_F a_{\mathrm{2D}})^{-1}$ reusing the exact radial grid."""
        E_B = (inv_kFa * self.k_F) ** 2 / (2.0 * self.m_r)
        g = coupling_2d_radial(self.p, self.dp, E_B, self.m_r)
        return replace(self, g=float(g), E_B=float(E_B))

    @property
    def n_p(self) -> int:
        return int(self.p.shape[0])

    @property
    def m_r(self) -> float:
        return self.m_b * self.m_imp / (self.m_b + self.m_imp)

    @property
    def E_F(self) -> float:
        return self.k_F**2 / (2.0 * self.m_b)

    @property
    def E_FS_ref(self) -> float:
        r"""Exact active-region Fermi-sea reference energy $E_0^{(g=0)}[\Gamma_{\mathrm{FS}}]$."""
        p_occ = np.asarray(self.p)[: self.N_F]
        E_kin = (2 * self.n_lam + 1) * float(np.sum(p_occ**2 / (2.0 * self.m_r)))
        E_ex = -(2 * self.n_lam + 2) / (2.0 * self.m_imp) * float(np.sum(p_occ**2))
        return E_kin + E_ex

    def fermi_sea_orbitals(self, extra_n0: int = 0, *, dtype=jnp.float64) -> tuple[Array, Array]:
        r"""Return `(X0, X_rest)` with $N_F + \text{extra\_n0}$ modes in $n = 0$ and $N_F$ in $n = 1, \dots, n_\Lambda$."""
        N_p, N_F = self.n_p, self.N_F
        X_fs = jnp.zeros((N_p, N_F), dtype=dtype).at[
            jnp.arange(N_F), jnp.arange(N_F)
        ].set(1.0)
        X0 = jnp.zeros((N_p, N_F + extra_n0), dtype=dtype).at[
            jnp.arange(N_F + extra_n0), jnp.arange(N_F + extra_n0)
        ].set(1.0)
        Xr = jnp.broadcast_to(X_fs[None], (self.n_lam, N_p, N_F))
        return X0, Xr

    def energy(self, Gammas: Array) -> Array:
        r"""Full active-channel energy functional $E_0$ ([arXiv:2209.10998, Eq. (24)](https://arxiv.org/html/2209.10998v1#S2.E24)).

        `Gammas` has shape `(2 * n_lam + 1, N_p, N_p)` indexed by `idx = n + n_lam`.
        Boundary channels $\pm(n_\Lambda + 1)$ are frozen at $\Gamma_{\mathrm{FS}} = \mathrm{diag}(\mathbf{1}_{p < k_F})$.
        """
        n_lam = self.n_lam
        diag_kin = self.p**2 / (2.0 * self.m_r)
        sqrt_p = jnp.sqrt(self.p)
        pp = self.p[:, None] * self.p[None, :]
        G_fs = jnp.diag(
            jnp.where(jnp.arange(self.n_p) < self.N_F, 1.0, 0.0).astype(Gammas.dtype)
        )
        E_kin = jnp.sum(diag_kin[None, :] * jnp.diagonal(Gammas, axis1=1, axis2=2))
        E_int = (self.g * self.dp / (2.0 * math.pi)) * jnp.sum(
            (sqrt_p[:, None] * sqrt_p[None, :]) * Gammas[n_lam]
        )
        # All 2*n_lam + 2 bonds touching active channels:
        E_ex = -(0.5 / self.m_imp) * jnp.sum(pp * G_fs * Gammas[0].T)
        E_ex = E_ex - (0.5 / self.m_imp) * jnp.sum(
            pp[None, :, :] * Gammas[:-1] * jnp.swapaxes(Gammas[1:], -1, -2)
        )
        E_ex = E_ex - (0.5 / self.m_imp) * jnp.sum(pp * Gammas[-1] * G_fs.T)
        return (E_kin + E_int + E_ex).real

    def hartree_fock(self, Gammas: Array) -> Array:
        r"""Channel mean-field Hamiltonians $H^n_{pp'}$ ([arXiv:2209.10998, Eq. (21)](https://arxiv.org/html/2209.10998v1#S2.E21)).

        Returns shape `(2 * n_lam + 1, N_p, N_p)` satisfying
        $H^n_{pp'} = \partial E_0 / \partial \Gamma^n_{pp'}$ identically.
        """
        n_lam = self.n_lam
        diag_kin = self.p**2 / (2.0 * self.m_r)
        sqrt_p = jnp.sqrt(self.p)
        pp = self.p[:, None] * self.p[None, :]
        G_fs = jnp.diag(
            jnp.where(jnp.arange(self.n_p) < self.N_F, 1.0, 0.0).astype(Gammas.dtype)
        )
        # Pad left and right with G_fs
        padded = jnp.concatenate([G_fs[None], Gammas, G_fs[None]], axis=0)
        neighbors = padded[:-2] + padded[2:]  # Γ^{n-1} + Γ^{n+1}
        H = jnp.broadcast_to(jnp.diag(diag_kin)[None], Gammas.shape) - (
            0.5 / self.m_imp
        ) * pp[None, :, :] * jnp.swapaxes(neighbors, -1, -2)
        contact = (self.g * self.dp / (2.0 * math.pi)) * (
            sqrt_p[:, None] * sqrt_p[None, :]
        )
        return H.at[n_lam].add(contact)

    def energy_orbitals(self, X0: Array, Xr: Array) -> Array:
        r"""$O(n_\Lambda N_p N_F^2)$ energy on symmetric radial orbitals $(X_0, X_{1\dots n_\Lambda})$."""
        diag_kin = self.p**2 / (2.0 * self.m_r)
        sqrt_p = jnp.sqrt(self.p)
        n0 = jnp.sum(jnp.abs(X0) ** 2, axis=1)
        nr = jnp.sum(jnp.abs(Xr) ** 2, axis=2)
        E_kin = jnp.sum(diag_kin * n0) + 2.0 * jnp.sum(diag_kin[None, :] * nr)
        v0 = jnp.sum(sqrt_p[:, None] * X0, axis=0)
        E_int = (self.g * self.dp / (2.0 * math.pi)) * jnp.sum(jnp.abs(v0) ** 2)

        pXr = self.p[None, :, None] * Xr
        A01 = pXr[0].conj().T @ X0
        E_ex = -(1.0 / self.m_imp) * jnp.sum(jnp.abs(A01) ** 2)
        if self.n_lam > 1:
            A_int = jnp.einsum("nji,njk->nik", pXr[1:].conj(), Xr[:-1])
            E_ex = E_ex - (1.0 / self.m_imp) * jnp.sum(jnp.abs(A_int) ** 2)
        Ab = self.p[: self.N_F, None] * Xr[-1, : self.N_F, :]
        E_ex = E_ex - (1.0 / self.m_imp) * jnp.sum(jnp.abs(Ab) ** 2)
        return (E_kin + E_int + E_ex).real


class Polaron2DRadialSolution(NamedTuple):
    """Converged 2D radial polaronic or molecular ground state."""

    X0: Array
    Xr: Array
    energy: float
    E_shift: float
    E_shifted_plus_EB_over_EF: float
    residual: float
    iters: int


def _energy_2d_radial(U: tuple[Array, Array], H: FermiPolaron2DRadial) -> Array:
    return H.energy_orbitals(U[0], U[1])


def _precond_2d_radial(
    U: tuple[Array, Array], H: FermiPolaron2DRadial
):
    """Canonical orbital scaling for 2D radial LLP polaron."""
    X0, Xr = U
    p = H.p
    m_r = H.m_r
    m_imp = H.m_imp
    EF = H.E_F
    n_lam = H.n_lam
    N_F = H.N_F
    diag_kin = p**2 / (2.0 * m_r)
    sqrt_p = jnp.sqrt(p)
    c_g = H.g * H.dp / (2.0 * math.pi)
    d_eff = diag_kin - jnp.where(p < H.k_F, p**2 / m_imp, 0.0)

    v0 = jnp.sum(sqrt_p[:, None] * X0, axis=0)
    pXr = p[None, :, None] * Xr
    M01 = X0.conj().T @ pXr[0]
    S0 = (
        X0.conj().T @ (diag_kin[:, None] * X0)
        + c_g * jnp.outer(v0.conj(), v0)
        - (1.0 / m_imp) * (M01 @ M01.conj().T)
    )
    Mb = p[:N_F, None] * Xr[-1, :N_F, :]
    right_S_last = Mb.conj().T @ Mb
    if n_lam > 1:
        M_int = jnp.einsum("nji,njk->nik", Xr[:-1].conj(), pXr[1:])
        left_S = jnp.concatenate(
            [(M01.conj().T @ M01)[None], jnp.einsum("nji,njk->nik", M_int.conj(), M_int)],
            axis=0,
        )
        right_S = jnp.concatenate(
            [jnp.einsum("nij,nkj->nik", M_int, M_int.conj()), right_S_last[None]],
            axis=0,
        )
    else:
        left_S = (M01.conj().T @ M01)[None]
        right_S = right_S_last[None]
    Sr = jnp.einsum("nji,j,njk->nik", Xr.conj(), diag_kin, Xr) - (0.5 / m_imp) * (
        left_S + right_S
    )

    scale0 = _orbital_scaling(d_eff, S0, 0.15 * EF)
    # Each nonzero angular momentum represents a pair of opposite signs.
    scale_r = _orbital_scaling(d_eff, Sr, 0.15 * EF, weight=2.0)
    return lambda v: (scale0(v[0]), scale_r(v[1]))


@jax.jit
def _solve_2d_radial_kernel(
    H: FermiPolaron2DRadial,
    X0_init: Array,
    Xr_init: Array,
    tol: float,
    max_iter: int,
) -> minimizers.SolveResult:
    """Minimize on the Grassmann manifold in scaled orbital coordinates."""
    problem = minimizers.ManifoldProblem.from_manifold(
        GrassmannManifold(weights=(1.0, 2.0)), _energy_2d_radial, H
    )
    solver = minimizers.LBFGS(
        gtol=2.0 * tol, max_steps=max_iter, preconditioner=lambda U: _precond_2d_radial(U, H)
    )
    return solver.minimize(problem, (X0_init, Xr_init))


def solve_2d_radial(
    H: FermiPolaron2DRadial,
    extra_n0: int = 0,
    *,
    X0_init: Array | None = None,
    Xr_init: Array | None = None,
    tol: float = 1e-9,
    max_iter: int = 250,
) -> Polaron2DRadialSolution:
    """Solve 2D radial polaronic (`extra_n0=0`) or molecular (`extra_n0=1`) ground state."""
    if X0_init is None or Xr_init is None:
        X0_d, Xr_d = H.fermi_sea_orbitals(extra_n0=extra_n0, dtype=jnp.float64)
        X0_init = X0_d if X0_init is None else X0_init
        Xr_init = Xr_d if Xr_init is None else Xr_init

    sol_m = _solve_2d_radial_kernel(
        H,
        jnp.asarray(X0_init, dtype=jnp.float64),
        jnp.asarray(Xr_init, dtype=jnp.float64),
        float(tol),
        int(max_iter),
    )
    X0s, Xrs = sol_m.value
    res = 0.5 * float(sol_m.residual)
    E_val = float(sol_m.objective)
    E_shift = E_val - H.E_FS_ref - extra_n0 * H.E_F
    return Polaron2DRadialSolution(
        X0=X0s,
        Xr=Xrs,
        energy=E_val,
        E_shift=E_shift,
        E_shifted_plus_EB_over_EF=(E_shift + float(H.E_B)) / H.E_F,
        residual=res,
        iters=int(sol_m.steps),
    )


def molecular_wavefunction_radial(
    H: FermiPolaron2DRadial,
    *,
    kind: str = "B",
    inv_kFa_X: float = 4.0,
    inv_kFa: float | None = None,
) -> tuple[Array, Array]:
    r"""Build radial Gaussian molecular reference $|\bar{\Psi}_B\rangle$ or Yosida $|\bar{\Psi}_M\rangle$ (Eqs. 32–34).

    Returns orthonormal orbital frames `(X0_ref, Xr_ref)` with $N_F + 1$
    orbitals in $n = 0$ (the Fermi sea plus the radial $s$-wave pair orbital
    supported on $p > k_F$) and $N_F$ Fermi-sea orbitals in $n = 1, \dots, n_\Lambda$.
    """
    p_np = np.asarray(H.p, dtype=np.float64)
    out_mask = np.arange(H.n_p) >= H.N_F
    if kind == "B":
        aX_inv = inv_kFa_X * H.k_F
        raw = np.where(out_mask, np.sqrt(p_np) / (aX_inv**2 + p_np**2), 0.0)
    elif kind == "M":
        if inv_kFa is None:
            a2d_inv = math.sqrt(2.0 * H.m_r * float(H.E_B))
        else:
            a2d_inv = inv_kFa * H.k_F
        denom = p_np**2 + a2d_inv**2 - H.k_F**2
        # Guard against denominator touching zero for very small (k_F a_2D)^{-1} < 1
        raw = np.where(out_mask, np.sqrt(p_np) / np.maximum(denom, 1e-12), 0.0)
    else:
        raise ValueError(f"Unknown molecular wavefunction kind {kind!r}; use 'B' or 'M'.")
    psi = raw / np.linalg.norm(raw)
    X_fs, Xr_fs = H.fermi_sea_orbitals(extra_n0=0, dtype=jnp.float64)
    X0_ref = jnp.asarray(np.column_stack([np.asarray(X_fs), psi]), dtype=jnp.float64)
    return X0_ref, Xr_fs


def residue_radial(X0: Array, Xr: Array, X0_ref: Array, Xr_ref: Array) -> float:
    r"""Overlap squared $|\langle\mathrm{ref}|\mathrm{state}\rangle|^2$ across all radial channels $|n| \le n_\Lambda$."""
    z0 = residue(X0, X0_ref)
    # Channels n = 1..n_lam each appear twice (±n)
    zr = jnp.prod(jnp.abs(fermion_overlap.slater_overlap(Xr_ref, Xr)) ** 4)
    return float(z0 * zr)


def rpa_collective_modes_2d_radial(
    H: FermiPolaron2DRadial,
    X0_or_sol: Array | Polaron2DRadialSolution,
    Xr: Array | None = None,
    *,
    max_empty: int | None = None,
    return_sectors: bool = False,
) -> np.ndarray | dict[str, np.ndarray]:
    r"""Exact linearized collective-mode RPA spectrum in the 2D $\mathbf{K}_0 = 0$ radial sector (`arXiv:2209.10998`, Eqs. 28–31).

    Exploits angular-momentum reflection symmetry $n \leftrightarrow -n$ to decouple
    Gaussian fluctuations into even ($n = 0, 1, \dots, n_\Lambda$, with $\sqrt{2}$ bond
    coupling on $(0, 1)$) and odd ($n = 1, \dots, n_\Lambda$) parity sectors, diagonalizing
    each symplectic RPA pair $(M_+, M_-)$ via Layer-0 `bosons.harmonic_modes`.

    Parameters
    ----------
    H : FermiPolaron2DRadial
        2D radial LLP Fermi polaron model.
    X0_or_sol : Array or Polaron2DRadialSolution
        Either the $n = 0$ orbital frame `X0` (paired with `Xr`) or a `Polaron2DRadialSolution`.
    Xr : Array or None, optional
        Orbitals for channels $n = 1, \dots, n_\Lambda$ of shape `(n_lam, N_p, N_F)` when
        passing `X0` directly.
    max_empty : int or None, optional
        Optional truncation on the number of lowest empty Hartree–Fock orbitals per channel.
    return_sectors : bool, optional
        If `False` (default), return ascending combined collective-mode frequencies `np.ndarray`.
        If `True`, return `{"all": ..., "even": ..., "odd": ...}`.
    """
    if isinstance(X0_or_sol, Polaron2DRadialSolution):
        X0_arr = np.asarray(X0_or_sol.X0, dtype=np.float64)
        Xr_arr = np.asarray(X0_or_sol.Xr, dtype=np.float64)
    else:
        if Xr is None:
            raise ValueError("Pass both (X0, Xr) or a Polaron2DRadialSolution.")
        X0_arr = np.asarray(X0_or_sol, dtype=np.float64)
        Xr_arr = np.asarray(Xr, dtype=np.float64)

    p = np.asarray(H.p, dtype=np.float64)
    n_lam = H.n_lam
    inv_m = 1.0 / float(H.m_imp)

    G_list = [None] * (2 * n_lam + 1)
    G_list[n_lam] = X0_arr @ X0_arr.T
    for m_ch in range(1, n_lam + 1):
        Gm = Xr_arr[m_ch - 1] @ Xr_arr[m_ch - 1].T
        G_list[n_lam + m_ch] = Gm
        G_list[n_lam - m_ch] = Gm
    Hs = np.asarray(H.hartree_fock(jnp.asarray(np.stack(G_list, axis=0))), dtype=np.float64)

    Uos, Ues, diags = [], [], []
    for n in range(n_lam + 1):
        hn = 0.5 * (Hs[n_lam + n] + Hs[n_lam + n].T)
        ev, U = np.linalg.eigh(hn)
        occ_w = np.einsum("ij,jk,ik->i", U.T, G_list[n_lam + n], U.T)
        occ = np.where(occ_w > 0.5)[0]
        emp = np.where(occ_w <= 0.5)[0]
        if max_empty is not None and len(emp) > int(max_empty):
            emp = emp[: int(max_empty)]
        Uos.append(U[:, occ])
        Ues.append(U[:, emp])
        diags.append((ev[emp][:, None] - ev[occ][None, :]).ravel())

    def _solve_sector(n_start: int) -> np.ndarray:
        ns = list(range(n_start, n_lam + 1))
        if not ns:
            return np.zeros((0,), dtype=np.float64)
        offs = [0]
        for n in ns:
            offs.append(offs[-1] + len(diags[n]))
        dim = offs[-1]
        if dim == 0:
            return np.zeros((0,), dtype=np.float64)
        A = np.zeros((dim, dim), dtype=np.float64)
        B = np.zeros((dim, dim), dtype=np.float64)
        for idx, n in enumerate(ns):
            s0, s1 = offs[idx], offs[idx + 1]
            A[s0:s1, s0:s1] = np.diag(diags[n])
        for idx in range(len(ns) - 1):
            n, m_ch = ns[idx], ns[idx + 1]
            fac = -0.5 * inv_m * (math.sqrt(2.0) if n == 0 else 1.0)
            Ue_n, Uo_n = Ues[n], Uos[n]
            Ue_m, Uo_m = Ues[m_ch], Uos[m_ch]
            Pee = Ue_n.T @ (p[:, None] * Ue_m)
            Poo = Uo_n.T @ (p[:, None] * Uo_m)
            Peo = Ue_n.T @ (p[:, None] * Uo_m)
            Poe = Uo_n.T @ (p[:, None] * Ue_m)
            dim_n, dim_m = len(diags[n]), len(diags[m_ch])
            blkA = fac * np.einsum("ac,bd->abcd", Pee, Poo).reshape(dim_n, dim_m)
            blkB = fac * np.einsum("ad,bc->abcd", Peo, Poe).reshape(dim_n, dim_m)
            sn0, sn1 = offs[idx], offs[idx + 1]
            sm0, sm1 = offs[idx + 1], offs[idx + 2]
            A[sn0:sn1, sm0:sm1] = blkA
            A[sm0:sm1, sn0:sn1] = blkA.T
            B[sn0:sn1, sm0:sm1] = blkB
            B[sm0:sm1, sn0:sn1] = blkB.T

        return rpa_frequencies(A + B, A - B)

    w_even = _solve_sector(0)
    w_odd = _solve_sector(1)
    w_all = np.sort(np.concatenate([w_even, w_odd]))
    if return_sectors:
        return {"all": w_all, "even": w_even, "odd": w_odd}
    return w_all


def rpa_2d_radial_L0(
    H: FermiPolaron2DRadial,
    X0: Array,
    Xr: Array,
    *,
    max_empty: int = 45,
) -> np.ndarray:
    r"""Linearized collective-mode RPA spectrum in the $\mathbf{K}_0 = 0$ radial sector (`arXiv:2209.10998`, Eqs. 28–31).

    Convenience entry point to `rpa_collective_modes_2d_radial` with `max_empty=45`,
    using `rpa_frequencies` (`bosons.harmonic_modes`) for symplectic diagonalization.
    """
    return rpa_collective_modes_2d_radial(H, X0, Xr, max_empty=max_empty, return_sectors=False)  # type: ignore[return-value]


class Ramsey2DRadialResult(NamedTuple):
    """Real-time 2D radial Ramsey / molecular RF evolution result."""

    t: np.ndarray
    S: np.ndarray
    X0_final: Array
    Xr_final: Array
    energy_start: float
    energy_end: float
    energy_drift: float
    unitarity_error: float
    density_r: np.ndarray | None = None


@jax.jit(static_argnames=("n_steps", "n_fp", "n_lam", "compute_rho"))
def _evolve_2d_radial_ramsey_kernel(
    p_j: Array,
    eps0_j: Array,
    U0_j: Array,
    pU0_j: Array,
    diag_r: Array,
    inv_m_imp: float,
    X0_i: Array,
    Xr_i: Array,
    sub_dts: Array,
    J0_eig: Array,
    Jr_j: Array,
    *,
    n_steps: int,
    n_fp: int,
    n_lam: int,
    compute_rho: bool,
):
    """Module-level JIT kernel for 2D radial average-density Woodbury evolution.

    Records the phase, the overlap and (with `compute_rho`) the density at $t = 0$ and
    after every step.
    """
    N0 = X0_i.shape[1]
    N_F = Xr_i.shape[2]
    eye_N0 = jnp.eye(N0, dtype=jnp.complex128)
    eye_NF = jnp.eye(N_F, dtype=jnp.complex128)

    def dth_and_energy(X0_e, Xr):
        pXr = p_j[None, :, None] * Xr
        Q1 = U0_j.T @ pXr[0]
        A01 = Q1.conj().T @ X0_e
        E_ex_int = -inv_m_imp * jnp.sum(jnp.abs(A01) ** 2)
        if n_lam > 1:
            A_int = jnp.einsum("nji,njk->nik", pXr[1:].conj(), Xr[:-1])
            E_ex_int = E_ex_int - inv_m_imp * jnp.sum(jnp.abs(A_int) ** 2)
        E0_stat = jnp.sum(eps0_j[:, None] * (jnp.abs(X0_e) ** 2))
        Er_stat = 2.0 * jnp.sum(diag_r[:, :, None] * (jnp.abs(Xr) ** 2))
        return (-E_ex_int).real, (E0_stat + Er_stat + E_ex_int).real

    def substep(X0, Xr, th, h):
        # Precompute current-step half-density factors once across all n_fp iterations
        pXr_a = p_j[None, :, None] * Xr
        Q1_a = U0_j.T @ pXr_a[0]
        pX0_a = pU0_j @ X0

        def update(pair):
            X0_b, Xr_b = pair
            pXr_b = p_j[None, :, None] * Xr_b
            Q1 = jnp.concatenate([Q1_a, U0_j.T @ pXr_b[0]], axis=1)
            X0_new = fermions.cayley_woodbury(eps0_j, Q1, -0.5 * inv_m_imp, h, X0)
            pX0_b = pU0_j @ X0_b
            if n_lam == 1:
                W1 = jnp.concatenate([pX0_a, pX0_b], axis=1)
                X1_new = fermions.cayley_woodbury(diag_r[0], W1, -0.25 * inv_m_imp, h, Xr[0])
                return X0_new, X1_new[None]
            W1 = jnp.concatenate([pX0_a, pX0_b, pXr_a[1], pXr_b[1]], axis=1)
            X1_new = fermions.cayley_woodbury(diag_r[0], W1, -0.25 * inv_m_imp, h, Xr[0])
            if n_lam > 2:
                W_mid = jnp.concatenate(
                    [pXr_a[:-2], pXr_b[:-2], pXr_a[2:], pXr_b[2:]], axis=2
                )
                X_mid_new = jax.vmap(
                    lambda d, W, X: fermions.cayley_woodbury(d, W, -0.25 * inv_m_imp, h, X)
                )(diag_r[1:-1], W_mid, Xr[1:-1])
            else:
                X_mid_new = Xr[1:1]
            W_last = jnp.concatenate([pXr_a[-2], pXr_b[-2]], axis=1)
            X_last_new = fermions.cayley_woodbury(
                diag_r[-1], W_last, -0.25 * inv_m_imp, h, Xr[-1]
            )
            Xr_new = jnp.concatenate([X1_new[None], X_mid_new, X_last_new[None]], axis=0)
            return X0_new, Xr_new

        X0_n, Xr_n = dynamics.fixed_point_step(update, (X0, Xr), fixed_iters=n_fp + 1)
        dth_0, _ = dth_and_energy(X0, Xr)
        dth_1, _ = dth_and_energy(X0_n, Xr_n)
        return X0_n, Xr_n, th + 0.5 * h * (dth_0 + dth_1)

    def step(carry, _):
        return jax.lax.fori_loop(0, sub_dts.shape[0], lambda j, st: substep(*st, sub_dts[j]), carry)

    def sample(carry):
        X0, Xr, th = carry
        d0 = fermion_overlap.slater_overlap(X0_i, X0)
        dr = jnp.prod(fermion_overlap.slater_overlap(Xr_i, Xr) ** 2)
        if compute_rho:
            amp0 = J0_eig @ X0
            ampr = jnp.einsum("nrp,npa->nra", Jr_j, Xr)
            rho = jnp.sum(jnp.abs(amp0) ** 2, axis=1) + 2.0 * jnp.sum(
                jnp.abs(ampr) ** 2, axis=(0, 2)
            )
        else:
            rho = jnp.zeros((), dtype=jnp.float64)
        return th, d0 * dr, rho

    (X0f, Xrf, _), (ths, dets, rhos) = dynamics.record_steps(
        step,
        (X0_i, Xr_i, jnp.asarray(0.0, dtype=jnp.float64)),
        dynamics.strided(n_steps)[0],
        sample,
    )
    _, Es = dth_and_energy(X0_i, Xr_i)
    _, Ee = dth_and_energy(X0f, Xrf)
    u0 = jnp.max(jnp.abs(X0f.conj().T @ X0f - eye_N0))
    ur = jnp.max(
        jnp.abs(jnp.einsum("nji,njk->nik", Xrf.conj(), Xrf) - eye_NF[None])
    )
    return ths, dets, rhos, X0f, Xrf, Es, Ee, jnp.maximum(u0, ur)


def evolve_2d_radial_ramsey(
    H: FermiPolaron2DRadial,
    X0_init: Array,
    Xr_init: Array,
    dt: float,
    n_steps: int,
    *,
    extra_n0: int = 0,
    order: int = 4,
    n_fp: int = 6,
    r_grid: Array | None = None,
    density_stride: int = 1,
) -> Ramsey2DRadialResult:
    r"""Unitary real-time 2D radial evolution via coupled Woodbury midpoint (order 2 or 4).

    Works in the exact eigenbasis of the static two-body $s$-wave operator
    $H_0^{\mathrm{stat}} = \mathrm{diag}(p^2/(2 m_r)) + (g \delta_p / 2\pi) \sqrt{\mathbf{p}}\sqrt{\mathbf{p}}^{\mathsf{T}}$
    so the tightly bound molecular pole at $-E_B$ and high-momentum kinetic tail
    $k_\Lambda^2 / (2 m_r)$ are treated simultaneously with the inter-channel exchange
    via exact low-rank Woodbury Cayley solves. Preserves unitarity to $\sim 10^{-13}$
    and energy to $< 10^{-9}$.
    """
    p_np = np.asarray(H.p, dtype=np.float64)
    N_p, N_F, n_lam = H.n_p, H.N_F, H.n_lam
    m_r, m_imp = H.m_r, H.m_imp
    c_g = float(H.g) * H.dp / (2.0 * math.pi)

    diag_kin_np = p_np**2 / (2.0 * m_r)
    H0_stat = np.diag(diag_kin_np) + c_g * np.outer(np.sqrt(p_np), np.sqrt(p_np))
    eps0_stat, U0_stat = np.linalg.eigh(H0_stat)
    diag_last_np = diag_kin_np - np.where(np.arange(N_p) < N_F, p_np**2 / (2.0 * m_imp), 0.0)

    p_j = H.p
    U0_j = jnp.asarray(U0_stat, dtype=jnp.float64)
    eps0_j = jnp.asarray(eps0_stat, dtype=jnp.float64)
    pU0_j = jnp.asarray(p_np[:, None] * U0_stat, dtype=jnp.float64)
    diag_r = jnp.broadcast_to(
        jnp.asarray(diag_kin_np, dtype=jnp.float64)[None, :], (n_lam, N_p)
    ).at[-1].set(jnp.asarray(diag_last_np, dtype=jnp.float64))

    X0_e_init = U0_j.T @ jnp.asarray(X0_init, dtype=jnp.complex128)
    Xr_c_init = jnp.asarray(Xr_init, dtype=jnp.complex128)

    if order == 4:
        sub_dts = jnp.asarray(dynamics.yoshida4_weights(dt), dtype=jnp.float64)
    elif order == 2:
        sub_dts = jnp.asarray([dt], dtype=jnp.float64)
    else:
        raise ValueError("order must be 2 or 4.")

    compute_rho = r_grid is not None
    if compute_rho:
        r_np = np.asarray(r_grid, dtype=np.float64)
        th_q = (np.arange(64, dtype=np.float64) + 0.5) * (math.pi / 64.0)
        sin_th = np.sin(th_q)
        z = r_np[:, None] * p_np[None, :]
        pref = np.sqrt(p_np * H.dp / (2.0 * math.pi))
        J_all = np.empty((n_lam + 1, len(r_np), N_p), dtype=np.float64)
        for n in range(n_lam + 1):
            J_n = np.mean(
                np.cos(n * th_q[None, None, :] - z[:, :, None] * sin_th[None, None, :]),
                axis=-1,
            )
            J_all[n] = J_n * pref[None, :]
        J0_eig = jnp.asarray(J_all[0] @ U0_stat, dtype=jnp.float64)
        Jr_j = jnp.asarray(J_all[1:], dtype=jnp.float64)
    else:
        J0_eig = jnp.zeros((1, 1), dtype=jnp.float64)
        Jr_j = jnp.zeros((1, 1, 1), dtype=jnp.float64)

    ths, dets, rhos, X0f_e, Xrf, Es, Ee, uerr = _evolve_2d_radial_ramsey_kernel(
        p_j,
        eps0_j,
        U0_j,
        pU0_j,
        diag_r,
        1.0 / m_imp,
        X0_e_init,
        Xr_c_init,
        sub_dts,
        J0_eig,
        Jr_j,
        n_steps=int(n_steps),
        n_fp=int(n_fp),
        n_lam=int(n_lam),
        compute_rho=bool(compute_rho),
    )
    E_ref = H.E_FS_ref + extra_n0 * H.E_F
    ts = np.arange(1, n_steps + 1, dtype=np.float64) * dt
    S_pos = np.exp(-1j * (np.asarray(ths[1:]) - E_ref * ts)) * np.asarray(dets[1:])
    S = np.concatenate([[1.0 + 0.0j], S_pos])
    t_full = np.concatenate([[0.0], ts])

    density_out = np.asarray(rhos)[::density_stride] if compute_rho else None

    return Ramsey2DRadialResult(
        t=t_full,
        S=S,
        X0_final=U0_j @ X0f_e,
        Xr_final=Xrf,
        energy_start=float(Es),
        energy_end=float(Ee),
        energy_drift=abs(float(Ee) - float(Es)),
        unitarity_error=float(uerr),
        density_r=density_out,
    )

