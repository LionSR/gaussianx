"""2D Lee–Low–Pines Fermi polaron on a Cartesian periodic box at finite total momentum K_0."""

from dataclasses import dataclass, field
import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import Array
import numpy as np

from ... import minimizers
from ..._compat import replace
from ...gaussian import fermions
from ...geometry.manifolds import GrassmannManifold
from ...vqs.gaussian import FermionGaussian
from ._common import _as_orbitals_or_density, residue


# 3. 2D LLP Fermi Polaron — Cartesian Finite-K_0 Solver (arXiv:2209.10998)
# ---------------------------------------------------------------------------


def coupling_2d_cartesian(k2_grid: Array, L: float, E_B: float, m_r: float) -> float:
    r"""2D Cartesian Lippmann–Schwinger coupling $1/g = -L^{-2} \sum_{|\mathbf{k}| < k_\Lambda} \big(E_B + k^2/(2 m_r)\big)^{-1}$."""
    k2 = np.asarray(k2_grid, dtype=np.float64)
    inv_g = -(1.0 / (L * L)) * float(np.sum(1.0 / (E_B + k2 / (2.0 * m_r))))
    return 1.0 / inv_g


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class FermiPolaron2DCartesian:
    r"""2D LLP Fermi polaron on a periodic square box at arbitrary total momentum $\mathbf{K}_0$."""

    kx: Array
    ky: Array
    L: Array | float
    m_b: Array | float
    inv_M: Array | float
    g: Array | float
    K0x: Array | float
    K0y: Array | float
    E_B: Array | float
    N_F: int = field(metadata={"static": True})
    sector: str = field(default="fermion", metadata={"static": True})

    @classmethod
    def box(
        cls,
        inv_kFa: float,
        *,
        m_imp: float = 5.0,
        m_b: float = 1.0,
        k_F: float = 1.0,
        dp_over_kF: float = 1.0 / 6.0,
        k_lam_over_kF: float = 4.5,
        K0: tuple[float, float] = (0.0, 0.0),
    ) -> "FermiPolaron2DCartesian":
        r"""Build 2D Cartesian disk $|\mathbf{k}| < k_\Lambda$ with momentum spacing $\delta_p = 2\pi/L$."""
        dp = dp_over_kF * k_F
        L = 2.0 * math.pi / dp
        k_lam = k_lam_over_kF * k_F
        n_max = int(math.floor(k_lam / dp + 1e-12))
        ns = np.arange(-n_max, n_max + 1, dtype=np.float64) * dp
        KX, KY = np.meshgrid(ns, ns, indexing="ij")
        K2 = KX**2 + KY**2
        mask = K2 < k_lam**2 - 1e-12
        kx = KX[mask]
        ky = KY[mask]
        k2 = K2[mask]
        N_F = int(np.sum(k2 <= k_F**2 + 1e-12))
        inv_M = 0.0 if math.isinf(m_imp) else 1.0 / m_imp
        m_r = m_b if inv_M == 0.0 else m_b * m_imp / (m_b + m_imp)
        E_B = (inv_kFa * k_F) ** 2 / (2.0 * m_r)
        g = coupling_2d_cartesian(k2, L, E_B, m_r)
        return cls(
            kx=jnp.asarray(kx, dtype=jnp.float64),
            ky=jnp.asarray(ky, dtype=jnp.float64),
            L=float(L),
            m_b=float(m_b),
            inv_M=float(inv_M),
            g=float(g),
            K0x=float(K0[0]),
            K0y=float(K0[1]),
            E_B=float(E_B),
            N_F=int(N_F),
        )

    def with_params(
        self, *, inv_kFa: float | None = None, K0: tuple[float, float] | None = None
    ) -> "FermiPolaron2DCartesian":
        """Return a copy with updated scattering strength and/or total momentum."""
        K0x = self.K0x if K0 is None else float(K0[0])
        K0y = self.K0y if K0 is None else float(K0[1])
        if inv_kFa is None:
            g, E_B = self.g, self.E_B
        else:
            k2 = np.asarray(self.kx) ** 2 + np.asarray(self.ky) ** 2
            m_r = 1.0 / (1.0 / float(self.m_b) + float(self.inv_M))
            E_B = (inv_kFa * self.k_F_grid) ** 2 / (2.0 * m_r)
            g = coupling_2d_cartesian(k2, float(self.L), E_B, m_r)
        return replace(self, g=float(g), K0x=K0x, K0y=K0y, E_B=float(E_B))

    @property
    def n_modes(self) -> int:
        return int(self.kx.shape[0])

    @property
    def k2(self) -> Array:
        return self.kx**2 + self.ky**2

    @property
    def k_F_grid(self) -> float:
        r"""Nominal Fermi wavevector $\sqrt{4\pi N_F / L^2}$ (matches $k_F$ in continuum)."""
        # Recover exact disk k_F from max occupied |k|
        k2_np = np.asarray(self.k2)
        return float(np.sqrt(np.sort(k2_np)[self.N_F - 1]))

    @property
    def E_F(self) -> float:
        return self.k_F_grid**2 / (2.0 * float(self.m_b))

    @property
    def fermi_sea_indices(self) -> np.ndarray:
        k2_np = np.asarray(self.k2)
        return np.sort(np.argsort(k2_np)[: self.N_F])

    def fermi_sea_orbitals(self, *, dtype=jnp.float64) -> Array:
        idx = self.fermi_sea_indices
        return jnp.zeros((self.n_modes, self.N_F), dtype=dtype).at[
            idx, jnp.arange(self.N_F)
        ].set(1.0)

    def energy(self, state_or_Gamma) -> Array:
        r"""Exact Wick energy $\langle H_{\mathrm{LLP}}\rangle$ on `FermionGaussian` or density matrix $\Gamma$."""
        k2 = self.k2
        if isinstance(state_or_Gamma, FermionGaussian):
            G = state_or_Gamma.Gamma_f
            rho = state_or_Gamma.density_matrix
            n, D = fermions.density_correlations(G)
            Px = jnp.dot(self.kx, n)
            Py = jnp.dot(self.ky, n)
            E_kin = jnp.sum((k2 / (2.0 * self.m_b)) * n)
            E_int = (self.g / (self.L * self.L)) * jnp.sum(rho).real
            E_rec = 0.5 * self.inv_M * (
                (self.K0x - Px) ** 2
                + (self.K0y - Py) ** 2
                + self.kx @ D @ self.kx
                + self.ky @ D @ self.ky
            )
            return E_kin + E_int + E_rec

        Gamma = jnp.asarray(state_or_Gamma)
        n = jnp.diag(Gamma).real
        Px = jnp.dot(self.kx, n)
        Py = jnp.dot(self.ky, n)
        diag_e = (
            k2 / (2.0 * self.m_b)
            + 0.5 * self.inv_M * k2
            - self.inv_M * (self.K0x * self.kx + self.K0y * self.ky)
        )
        E_one = jnp.sum(diag_e * n) + (self.g / (self.L * self.L)) * jnp.sum(Gamma).real
        kdot = self.kx[:, None] * self.kx[None, :] + self.ky[:, None] * self.ky[None, :]
        E_ex = -0.5 * self.inv_M * jnp.sum(kdot * Gamma * Gamma.T).real
        return (
            E_one
            + E_ex
            + 0.5 * self.inv_M * (Px**2 + Py**2 + self.K0x**2 + self.K0y**2)
        )

    def energy_orbitals(self, X: Array) -> Array:
        r"""$O(N_{\mathrm{modes}} N_F^2)$ energy on orthonormal `(N_modes, N_F)` orbitals $X$."""
        k2 = self.k2
        n = jnp.sum((X.conj() * X).real, axis=1)
        Px = jnp.dot(self.kx, n)
        Py = jnp.dot(self.ky, n)
        sumX = jnp.sum(X, axis=0)
        diag_e = (
            k2 / (2.0 * self.m_b)
            + 0.5 * self.inv_M * k2
            - self.inv_M * (self.K0x * self.kx + self.K0y * self.ky)
        )
        Mx = X.conj().T @ (self.kx[:, None] * X)
        My = X.conj().T @ (self.ky[:, None] * X)
        return (
            jnp.sum(diag_e * n)
            + (self.g / (self.L * self.L)) * jnp.sum((sumX.conj() * sumX).real)
            - 0.5
            * self.inv_M
            * (jnp.sum((Mx.conj() * Mx).real) + jnp.sum((My.conj() * My).real))
            + 0.5 * self.inv_M * (Px**2 + Py**2 + self.K0x**2 + self.K0y**2)
        ).real

    def hartree_fock(self, Gamma: Array) -> Array:
        r"""Mean-field Hamiltonian $h_{kk'} = \partial E / \partial \Gamma_{k'k}$."""
        n = jnp.diag(Gamma).real
        Px = jnp.dot(self.kx, n)
        Py = jnp.dot(self.ky, n)
        diag = (
            self.k2 / (2.0 * self.m_b)
            + 0.5 * self.inv_M * self.k2
            + self.inv_M * ((Px - self.K0x) * self.kx + (Py - self.K0y) * self.ky)
        )
        kdot = self.kx[:, None] * self.kx[None, :] + self.ky[:, None] * self.ky[None, :]
        return jnp.diag(diag) + (self.g / (self.L * self.L)) - self.inv_M * kdot * Gamma


class Polaron2DCartesianSolution(NamedTuple):
    """Converged 2D Cartesian finite-momentum ground state."""

    X: Array
    energy: float
    P_b: tuple[float, float]
    residue: float
    residual: float
    iters: int


def _energy_2d_cart(U: Array, H: FermiPolaron2DCartesian) -> Array:
    return H.energy_orbitals(U)


def _precond_2d_cart(U: Array, G_R: Array, H: FermiPolaron2DCartesian) -> Array:
    """Canonical-basis eigenspace inverse-Hessian preconditioner for 2D Cartesian polaron."""
    k2 = H.k2
    inv_mr = 1.0 / H.m_b + H.inv_M
    d_eff = 0.5 * inv_mr * k2
    n = jnp.sum((U.conj() * U).real, axis=-1)
    Px = jnp.dot(H.kx, n)
    Py = jnp.dot(H.ky, n)
    sumU = jnp.sum(U, axis=-2)
    diag_h = d_eff + H.inv_M * ((Px - H.K0x) * H.kx + (Py - H.K0y) * H.ky)
    Mx = U.conj().mT @ (H.kx[:, None] * U)
    My = U.conj().mT @ (H.ky[:, None] * U)
    g_over_L2 = H.g / (H.L * H.L)
    S = (
        U.conj().mT @ (diag_h[:, None] * U)
        + g_over_L2 * jnp.outer(sumU.conj(), sumU)
        - H.inv_M * (Mx @ Mx + My @ My)
    )
    S = 0.5 * (S + S.conj().mT)
    eps, V = jnp.linalg.eigh(S)
    Gv = G_R @ V
    PGv = Gv / (2.0 * jnp.maximum(d_eff[:, None] - eps[None, :], 0.15))
    return PGv @ V.conj().mT


@jax.jit
def _solve_2d_cart_kernel(
    H: FermiPolaron2DCartesian,
    starts: Array,
    tol: float,
    max_iter: int,
) -> minimizers.SolveResult:
    """Lowest canonical-preconditioned Grassmannian RCG endpoint over stacked orbitals `starts`."""
    problem = minimizers.ManifoldProblem.from_manifold(
        GrassmannManifold(retraction="cholesky"), _energy_2d_cart, H
    )
    solver = minimizers.RiemannianCG(
        gtol=2.0 * tol,
        max_steps=max_iter,
        preconditioner=lambda U, G_R: _precond_2d_cart(U, G_R, H),
    )
    return minimizers.minimize_multistart(problem, starts, solver)


def solve_2d_cartesian(
    H: FermiPolaron2DCartesian,
    *,
    X_init: Array | None = None,
    try_molecular_seed: bool = True,
    tol: float = 1e-9,
    max_iter: int = 300,
) -> Polaron2DCartesianSolution:
    """Solve 2D Cartesian LLP Fermi polaron at arbitrary $(K_{0x}, K_{0y})$."""
    X_fs = H.fermi_sea_orbitals(dtype=jnp.float64)
    seeds = [X_fs if X_init is None else jnp.asarray(X_init, dtype=jnp.float64)]

    K0_norm = math.hypot(float(H.K0x), float(H.K0y))
    if X_init is None and try_molecular_seed and K0_norm > 0.35 * H.k_F_grid:
        # Molecular seed: remove fermion near -K0 on Fermi surface and occupy s-wave bound orbital outside FS
        kx_np = np.asarray(H.kx)
        ky_np = np.asarray(H.ky)
        k2_np = kx_np**2 + ky_np**2
        idx_fs = H.fermi_sea_indices
        ux, uy = float(H.K0x) / K0_norm, float(H.K0y) / K0_norm
        hole_pos = int(
            np.argmin(
                (kx_np[idx_fs] + H.k_F_grid * ux) ** 2
                + (ky_np[idx_fs] + H.k_F_grid * uy) ** 2
            )
        )
        out_mask = np.ones(H.n_modes, dtype=bool)
        out_mask[idx_fs] = False
        out_idx = np.where(out_mask)[0]
        m_r = 1.0 / (1.0 / float(H.m_b) + float(H.inv_M))
        psi_b = 1.0 / (float(H.E_B) + k2_np[out_idx] / (2.0 * m_r))
        psi_b = psi_b / np.linalg.norm(psi_b)
        X_mol = np.asarray(X_fs).copy()
        X_mol[:, hole_pos] = 0.0
        X_mol[out_idx, hole_pos] = psi_b
        seeds.append(jnp.asarray(X_mol, dtype=jnp.float64))

    sol = _solve_2d_cart_kernel(H, jnp.stack(seeds), float(tol), int(max_iter))
    Xs = sol.value
    n = jnp.sum(Xs * Xs, axis=1)
    Px = float(jnp.dot(H.kx, n))
    Py = float(jnp.dot(H.ky, n))
    Z = float(residue(Xs, X_fs))
    return Polaron2DCartesianSolution(
        X=Xs,
        energy=float(sol.objective),
        P_b=(Px, Py),
        residue=Z,
        residual=0.5 * float(sol.residual),
        iters=int(sol.steps),
    )

