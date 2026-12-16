"""1+1D U(1) Schwinger & SU(2) Lattice Gauge Theory Hamiltonians (1805.05190, 1811.04899)."""

from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ..transformations.gauge_1d import (
    bare_coulomb_kernel,
    electric_flux_obc,
    neutral_symmetric_kernel,
    obc_boundary_flux_terms,
    obc_electric_kernel,
    staggered_background_charge,
    su2_static_self_energy,
)


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class Schwinger1D:
    """Gauss-law-eliminated 1+1D Kogut–Susskind U(1) Schwinger Hamiltonian (OBC).

    H = ε ∑_{j=0}^{N-2} (c_j† c_{j+1} + h.c.) + m ∑_{j=0}^{N-1} (-1)^{j+1} n_j
        + ½ g² ∑_{i,j} K_{ij} Q_i Q_j + g² E_0 ∑_j (N - 1 - j) Q_j + ½ g² (N - 1) E_0²

    where Q_j = n_j - (1 - (-1)^{j+1})/2 + q_ext[j].

    - `kernel="obc"` (default): exact K_OBC[i,j] = N - 1 - max(i,j), valid on ALL charge sectors
      and with arbitrary boundary electric flux `E0`.
    - `kernel="neutral_sym"`: PSD reflection-symmetric K_sym[i,j] = (N-1)/2 - |i-j|/2, valid
      ONLY on the neutral charge sector ∑_j Q_j = 0 with E_0 = 0.
    """

    N: int = field(metadata={"static": True})
    eps: Array
    mass: Array
    g: Array
    E0: Array = field(default_factory=lambda: jnp.asarray(0.0))
    q_ext: Array | None = None
    kernel: str = field(default="obc", metadata={"static": True})
    sector = "fermion"

    def electric_kernel(self, dtype=jnp.float64) -> Array:
        if self.kernel == "obc":
            return obc_electric_kernel(self.N, dtype=dtype)
        if self.kernel == "neutral_sym":
            return neutral_symmetric_kernel(self.N, dtype=dtype)
        if self.kernel == "bare_coulomb":
            return bare_coulomb_kernel(self.N, dtype=dtype)
        raise ValueError(f"Unknown Schwinger1D kernel {self.kernel!r}.")

    def _charge_offsets(self, dtype) -> Array:
        s = staggered_background_charge(self.N, dtype=dtype)
        if self.q_ext is None:
            return -s
        return jnp.asarray(self.q_ext, dtype=dtype) - s

    def energy(self, state) -> Array:
        """Exact Gaussian expectation ⟨H⟩ for pure or thermal `FermionGaussian` (paired or normal)."""
        Gamma_f = state.Gamma_f
        N = self.N
        rdtype = jnp.finfo(Gamma_f.dtype).dtype if jnp.iscomplexobj(Gamma_f) else Gamma_f.dtype

        rho = Gamma_f[N:, N:]  # ⟨c_i† c_j⟩
        n_vec = jnp.real(jnp.diagonal(rho))

        # Kinetic hopping: ε ∑_{j=0}^{N-2} (⟨c_j† c_{j+1}⟩ + ⟨c_{j+1}† c_j⟩)
        E_kin = self.eps * jnp.sum(jnp.diagonal(rho, 1) + jnp.diagonal(rho, -1))
        # Staggered mass: m ∑_j (-1)^{j+1} n_j
        signs = ((-1.0) ** jnp.arange(1, N + 1)).astype(rdtype)
        E_mass = self.mass * jnp.sum(signs * n_vec)

        # Exact Wick charge correlation ⟨Q_i Q_j⟩ for ALL i, j (pure, thermal & paired!):
        q_off = self._charge_offsets(rdtype)
        Q_mean = n_vec + q_off
        QQ = (
            jnp.outer(Q_mean, Q_mean)
            + rho * Gamma_f[:N, :N]
            - Gamma_f[N:, :N] * Gamma_f[:N, N:]
        )
        K = self.electric_kernel(dtype=rdtype)
        E_coul = 0.5 * (self.g * self.g) * jnp.sum(K * QQ)

        lin_E0, const_E0 = obc_boundary_flux_terms(N, self.E0, self.g, dtype=rdtype)
        E_flux = jnp.sum(lin_E0 * Q_mean) + const_E0
        return jnp.real(E_kin + E_mass + E_coul + E_flux)

    def electric_flux(self, state) -> Array:
        """Expectation value of link electric fluxes ⟨E_ℓ⟩ = E_0 + ∑_{j ≤ ℓ} ⟨Q_j⟩ (ℓ = 0..N-2)."""
        Gamma_f = state.Gamma_f
        N = self.N
        rdtype = jnp.finfo(Gamma_f.dtype).dtype if jnp.iscomplexobj(Gamma_f) else Gamma_f.dtype
        n_vec = jnp.real(jnp.diagonal(Gamma_f[N:, N:]))
        Q_mean = n_vec + self._charge_offsets(rdtype)
        return electric_flux_obc(Q_mean, self.E0)

    def to_dense_matrix(self) -> np.ndarray:
        """Build exact 2^N × 2^N Fock-space matrix for small-N verification."""
        N = self.N
        dim = 1 << N
        c_ops, cd_ops = _dense_fermion_ops(N)
        n_ops = [cd_ops[j] @ c_ops[j] for j in range(N)]
        I_m = np.eye(dim, dtype=np.complex128)
        q_off = np.asarray(self._charge_offsets(jnp.float64))
        Q_ops = [n_ops[j] + float(q_off[j]) * I_m for j in range(N)]

        H = np.zeros((dim, dim), dtype=np.complex128)
        eps_v = float(self.eps)
        m_v = float(self.mass)
        g_v = float(self.g)
        E0_v = float(self.E0)
        for j in range(N - 1):
            H += eps_v * (cd_ops[j] @ c_ops[j + 1] + cd_ops[j + 1] @ c_ops[j])
        for j in range(N):
            H += m_v * ((-1) ** (j + 1)) * n_ops[j]
        K = np.asarray(self.electric_kernel(jnp.float64))
        for i in range(N):
            for j in range(N):
                if K[i, j] != 0.0:
                    H += 0.5 * (g_v * g_v) * K[i, j] * (Q_ops[i] @ Q_ops[j])
        lin_E0, const_E0 = obc_boundary_flux_terms(N, E0_v, g_v, dtype=jnp.float64)
        for j in range(N):
            H += float(lin_E0[j]) * Q_ops[j]
        H += float(const_E0) * I_m
        return H


def _dense_fermion_ops(n_modes: int) -> tuple[list[np.ndarray], list[np.ndarray]]:
    dim = 1 << n_modes
    c_list, cd_list = [], []
    for m in range(n_modes):
        c = np.zeros((dim, dim), dtype=np.complex128)
        bit = 1 << m
        mask = bit - 1
        for s in range(dim):
            if s & bit:
                sign = -1.0 if (bin(s & mask).count("1") % 2) else 1.0
                c[s ^ bit, s] = sign
        c_list.append(c)
        cd_list.append(c.conj().T)
    return c_list, cd_list


def _expm_herm(H: np.ndarray, coeff: complex = 1.0) -> np.ndarray:
    w, V = np.linalg.eigh(H)
    return (V * np.exp(coeff * w)) @ V.conj().T


def su2_two_charge_dense_check(
    N: int,
    K: np.ndarray,
    *,
    eps: float = 1.0,
    mass: float = 0.7,
    g: float = 1.15,
    n1: int = 0,
    n2: int = 1,
) -> dict[str, np.ndarray]:
    """Construct exact dense 1+1D SU(2) LGT with 2 static charges at (n1, n2) and V_2 V_1 decoupled form.

    Retains exact static self-energies (3 g² / 8)(K[n1, n1] + K[n2, n2]) and exact i^N
    factor in the analytic decoupled Hamiltonian H_2(σ_1^x, σ_2^z) on the even-N subspace!
    """
    c, cd = _dense_fermion_ops(2 * N)
    c_r, cd_r = c[:N], cd[:N]
    c_g, cd_g = c[N:], cd[N:]
    dim_f = 1 << (2 * N)
    I_f = np.eye(dim_f, dtype=np.complex128)

    Qx = [0.5 * (cd_r[n] @ c_g[n] + cd_g[n] @ c_r[n]) for n in range(N)]
    Qy = [0.5 * (-1j * cd_r[n] @ c_g[n] + 1j * cd_g[n] @ c_r[n]) for n in range(N)]
    Qz = [0.5 * (cd_r[n] @ c_r[n] - cd_g[n] @ c_g[n]) for n in range(N)]
    Q_vec = [Qx, Qy, Qz]

    SX = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    SY = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
    SZ = np.array([[1, 0], [0, -1]], dtype=np.complex128)
    I2 = np.eye(2, dtype=np.complex128)
    I4 = np.eye(4, dtype=np.complex128)
    s1 = [np.kron(SX, I2), np.kron(SY, I2), np.kron(SZ, I2)]
    s2 = [np.kron(I2, SX), np.kron(I2, SY), np.kron(I2, SZ)]

    g2 = g * g
    H_kin_mass = np.zeros((dim_f, dim_f), dtype=np.complex128)
    for n in range(N - 1):
        H_kin_mass += eps * (
            cd_r[n] @ c_r[n + 1] + cd_r[n + 1] @ c_r[n] + cd_g[n] @ c_g[n + 1] + cd_g[n + 1] @ c_g[n]
        )
    for n in range(N):
        H_kin_mass += mass * ((-1) ** (n + 1)) * (cd_r[n] @ c_r[n] + cd_g[n] @ c_g[n])

    # Full H_Theta = H_kin_mass + ½ g² ∑_{a,n,m} K_{nm} (Q_n^a + q_n^a)(Q_m^a + q_m^a)
    H_full = np.kron(I4, H_kin_mass)
    for a in range(3):
        Qtot = []
        for n in range(N):
            op = np.kron(I4, Q_vec[a][n])
            if n == n1:
                op = op + 0.5 * np.kron(s1[a], I_f)
            if n == n2:
                op = op + 0.5 * np.kron(s2[a], I_f)
            Qtot.append(op)
        for n in range(N):
            for m in range(N):
                if K[n, m] != 0.0:
                    H_full += 0.5 * g2 * K[n, m] * (Qtot[n] @ Qtot[m])

    # Exact parity decoupling unitaries: V1† V2† order (V_1 = (I + i s1^y s2^z P_z)/√2, V_2 = (I + i s2^y P_x)/√2)
    # Wait: U_dec = V_1^\dagger V_2^\dagger with V_2^\dagger = (I - i s2^y P_x)/√2, V_1^\dagger = (I - i s1^y s2^z P_z)/√2
    # applies V_2^\dagger AFTER V_1^\dagger: (V_2^\dagger V_1^\dagger) H_full (V_1 V_2)!
    N_op = sum(cd_r[n] @ c_r[n] + cd_g[n] @ c_g[n] for n in range(N))
    Pz = _expm_herm(2.0 * sum(Qz) + N_op, 0.5j * np.pi)
    Px = _expm_herm(2.0 * sum(Qx) + N_op, 0.5j * np.pi)
    Py = _expm_herm(2.0 * sum(Qy) + N_op, 0.5j * np.pi)
    iN_op = _expm_herm(N_op, 0.5j * np.pi)

    W1_dag = (np.kron(I4, I_f) - 1j * np.kron(s1[1] @ s2[2], Pz)) / np.sqrt(2.0)
    W2_dag = (np.kron(I4, I_f) - 1j * np.kron(s2[1], Px)) / np.sqrt(2.0)
    U_dag = W2_dag @ W1_dag
    H_transformed = U_dag @ H_full @ U_dag.conj().T

    # Analytic decoupled formula H_dec(s1^x, s2^z) INCLUDING exact static self-energies (3g²/8)(K[n1,n1] + K[n2,n2])!
    H_e_dyn = sum(
        K[n, m] * (Q_vec[a][n] @ Q_vec[a][m])
        for a in range(3)
        for n in range(N)
        for m in range(N)
        if K[n, m] != 0.0
    )
    self_energy = float(su2_static_self_energy(jnp.asarray(K), g, n1, n2))
    H_dec = np.kron(I4, H_kin_mass + 0.5 * g2 * H_e_dyn + self_energy * I_f)
    H_dec += 0.25 * g2 * K[n1, n2] * (
        -np.kron(s1[0] @ s2[2], Px)
        + np.kron(s2[2], iN_op @ Py)
        + np.kron(s1[0], Pz)
    )
    for m in range(N):
        if K[n1, m] != 0.0:
            H_dec += 0.5 * g2 * K[n1, m] * (
                np.kron(s1[0], Qx[m])
                - 1j * np.kron(s2[2], Pz @ Qy[m])
                + np.kron(s1[0] @ s2[2], Pz @ Qz[m])
            )
        if K[n2, m] != 0.0:
            H_dec += 0.5 * g2 * K[n2, m] * (
                -np.kron(s2[2], Px @ Qx[m])
                - 1j * np.kron(I4, Px @ Qy[m])
                + np.kron(s2[2], Qz[m])
            )

    N_diag = np.round(np.diag(np.kron(I4, N_op)).real).astype(int)
    even_mask = (N_diag % 2) == 0
    return {
        "H_transformed_even": H_transformed[np.ix_(even_mask, even_mask)],
        "H_decoupled_even": H_dec[np.ix_(even_mask, even_mask)],
        "self_energy": np.asarray(self_energy),
        "Px": Px,
        "Pz": Pz,
        "iN": iN_op,
    }
