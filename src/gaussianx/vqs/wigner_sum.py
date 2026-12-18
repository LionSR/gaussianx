r"""Variational Multi-Gaussian (VMG) Wigner-function state (`arXiv:2507.14076`).

Represents a bosonic mixed quantum state $\hat{\rho}$ by a real linear
combination of complex-centered phase-space Gaussians:

$$
W_{\boldsymbol{\theta}}(\boldsymbol{\xi})
= \sum_{i=1}^{N_{\mathrm{G}}} \operatorname{Re}\!\left[G(\boldsymbol{\xi}; c_i, \boldsymbol{\mu}_i, \Sigma_i)\right],
\qquad \boldsymbol{\mu}_i = \boldsymbol{\alpha}_i + i\boldsymbol{\beta}_i,
$$

or, when `even_parity=True`, the explicitly $\mathbb{Z}_2$-symmetric sum

$$
W_{\boldsymbol{\theta}}(\boldsymbol{\xi})
= \sum_{i=1}^{N_{\mathrm{G}}} \operatorname{Re}\!\left[
    G(\boldsymbol{\xi}; c_i, \boldsymbol{\mu}_i, \Sigma_i)
  + G(\boldsymbol{\xi}; c_i, -\boldsymbol{\mu}_i, \Sigma_i)
\right],
$$

normalized to unit trace $\int \mathrm{d}^{2M}\boldsymbol{\xi}\, W_{\boldsymbol{\theta}}(\boldsymbol{\xi}) = 1$.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
import math

import jax
import jax.numpy as jnp
from jax import Array
import numpy as np

from .._state import VariationalState
from ..gaussian import wigner


def _mode_rotation_matrix(n_modes: int, modes: tuple[int, ...], angles: tuple[float, ...]) -> Array:
    """Build block-diagonal `(2M, 2M)` symplectic rotation applying $R(-\\theta_m)$ on measured modes."""
    rot = np.eye(2 * n_modes, dtype=np.float64)
    for m, th in zip(modes, angles, strict=True):
        c, s = math.cos(th), math.sin(th)
        # Map (q, p) -> (q cos th + p sin th, -q sin th + p cos th) so new q' is the measured quadrature
        rot[2 * m, 2 * m] = c
        rot[2 * m, 2 * m + 1] = s
        rot[2 * m + 1, 2 * m] = -s
        rot[2 * m + 1, 2 * m + 1] = c
    return jnp.asarray(rot, dtype=jnp.float64)


def _resolve_modes_and_angles(
    n_modes: int,
    modes: int | Sequence[int],
    angles: float | Sequence[float] | None,
    quadrature: str,
) -> tuple[tuple[int, ...], tuple[float, ...]]:
    m_tuple = (int(modes),) if isinstance(modes, (int, np.integer)) else tuple(int(m) for m in modes)
    if not m_tuple:
        raise ValueError("modes must be non-empty.")
    if any(m < 0 or m >= n_modes for m in m_tuple):
        raise ValueError(f"modes {m_tuple} out of range for n_modes={n_modes}.")
    if len(set(m_tuple)) != len(m_tuple):
        raise ValueError(f"modes {m_tuple} must be unique.")

    if angles is None:
        if quadrature == "q":
            default_angle = 0.0
        elif quadrature == "p":
            default_angle = 0.5 * math.pi
        else:
            raise ValueError(f"Unknown quadrature {quadrature!r}; expected 'q' or 'p', or specify `angles`.")
        a_tuple = tuple(default_angle for _ in m_tuple)
    elif isinstance(angles, (int, float, np.floating, np.integer)):
        a_tuple = tuple(float(angles) for _ in m_tuple)
    else:
        a_tuple = tuple(float(a) for a in angles)
        if len(a_tuple) != len(m_tuple):
            raise ValueError(f"angles length ({len(a_tuple)}) must match modes length ({len(m_tuple)}).")
    return m_tuple, a_tuple


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class WignerGaussianSum(VariationalState):
    r"""Variational Multi-Gaussian Wigner phase-space state PyTree.

    Attributes
    ----------
    c : Array
        Real component weights of shape `(N_G,)`. Normalized so
        $\sum_i c_i = 1$ (or $\tfrac{1}{2}$ when `even_parity=True`).
    alpha : Array
        Real parts of Gaussian centers, shape `(N_G, 2M)` in interleaved
        `(q_1, p_1, ..., q_M, p_M)` ordering.
    beta : Array
        Imaginary parts of Gaussian centers, shape `(N_G, 2M)`, generating
        sinusoidal interference fringes and Wigner negativity.
    cov_params : Array
        Covariance parameters: shape `(N_G, 2, M)` storing `(r, phi)` per mode
        when `cov_kind="squeezed"`, or shape `(N_G, 2M, 2M)` storing real
        Cholesky factor `L` ($\Sigma = L^{\mathsf{T}} L + \epsilon I$) when
        `cov_kind="cholesky"`.
    cov_kind : str
        Static covariance parametrization: ``"squeezed"`` (block-diagonal,
        $O(M)$ per pair) or ``"cholesky"`` (full multi-mode correlations).
    even_parity : bool
        Static flag enforcing $W(\boldsymbol{\xi}) = W(-\boldsymbol{\xi})$ via
        paired $\pm \boldsymbol{\mu}_i$ components.
    min_eig : float
        Static jitter added to Cholesky covariances for strict positive definiteness.
    """

    c: Array
    alpha: Array
    beta: Array
    cov_params: Array
    cov_kind: str = field(default="squeezed", metadata={"static": True})
    even_parity: bool = field(default=True, metadata={"static": True})
    min_eig: float = field(default=1e-6, metadata={"static": True})

    @property
    def n_gaussians(self) -> int:
        """Number of independent Gaussian components (or even-parity pairs) $N_{\\mathrm{G}}$."""
        return int(self.c.shape[0])

    @property
    def n_modes(self) -> int:
        """Number of physical bosonic modes $M$."""
        return int(self.alpha.shape[1] // 2)

    @property
    def target_weight_sum(self) -> float:
        r"""Target weight sum $\sum_i c_i$ required for $\operatorname{Tr}\hat{\rho} = 1$."""
        return 0.5 if self.even_parity else 1.0

    @property
    def is_block_diag(self) -> bool:
        """Whether covariances are block-diagonal per mode."""
        return self.cov_kind in ("squeezed", "squeezed_cartesian")

    @property
    def is_shared_cov(self) -> bool:
        """Whether all Gaussian components share a single covariance matrix."""
        return self.cov_kind == "shared"

    def covariances(self) -> Array:
        r"""Return covariance matrices `(N_G, M, 2, 2)` (`squeezed*`) or `(N_G, 2M, 2M)` (`cholesky`, `dense`, `shared`)."""
        if self.cov_kind == "squeezed":
            return wigner.squeezed_covariance_blocks(self.cov_params[:, 0, :], self.cov_params[:, 1, :])
        if self.cov_kind == "squeezed_cartesian":
            return wigner.squeezed_covariance_cartesian(self.cov_params[:, 0, :], self.cov_params[:, 1, :])
        if self.cov_kind == "cholesky":
            return wigner.cholesky_covariance(self.cov_params, min_eig=self.min_eig)
        if self.cov_kind == "dense":
            return jnp.asarray(self.cov_params, dtype=jnp.float64)
        if self.cov_kind == "shared":
            d = 2 * self.n_modes
            return jnp.broadcast_to(jnp.asarray(self.cov_params, dtype=jnp.float64)[None, :, :], (self.n_gaussians, d, d))
        raise ValueError(
            f"Unknown cov_kind {self.cov_kind!r}; expected 'squeezed', 'squeezed_cartesian', 'cholesky', 'dense', or 'shared'."
        )

    def eval(self, xi: Array) -> Array:
        r"""Evaluate the real Wigner function $W_{\boldsymbol{\theta}}(\boldsymbol{\xi})$."""
        Sigma = self.cov_params if self.is_shared_cov else self.covariances()
        return wigner.wigner_eval(
            xi,
            self.c,
            self.alpha,
            self.beta,
            Sigma,
            block_diag=self.is_block_diag,
            even_parity=self.even_parity,
            shared_cov=self.is_shared_cov,
        )

    def observables(self) -> dict[str, Array]:
        r"""Return exact `trace`, `n_mode`, `n_mean`, `g1`, and global `parity`."""
        Sigma = self.cov_params if self.is_shared_cov else self.covariances()
        return wigner.wigner_observables(
            self.c,
            self.alpha,
            self.beta,
            Sigma,
            block_diag=self.is_block_diag,
            even_parity=self.even_parity,
            shared_cov=self.is_shared_cov,
        )

    def parity(self) -> Array:
        r"""Global boson-number parity $\langle \hat{\Pi} \rangle = \pi^M W_{\boldsymbol{\theta}}(\mathbf{0})$."""
        return self.observables()["parity"]

    def _to_explicit_dense_lcg(self) -> tuple[Array, Array, Array, bool]:
        """Return `(c, mu, Sigma, is_shared)` with `even_parity` expanded and dense covariances."""
        mu = jnp.asarray(self.alpha, dtype=jnp.float64) + 1j * jnp.asarray(self.beta, dtype=jnp.float64)
        c = self.c
        if self.is_shared_cov:
            Sigma = jnp.asarray(self.cov_params, dtype=jnp.float64)
            is_shared = True
        elif self.is_block_diag:
            Sigma = wigner.blocks_to_dense(self.covariances())
            is_shared = False
        else:
            Sigma = self.covariances()
            is_shared = False
        if self.even_parity:
            c = jnp.concatenate([c, c], axis=0)
            mu = jnp.concatenate([mu, -mu], axis=0)
            if not is_shared:
                Sigma = jnp.concatenate([Sigma, Sigma], axis=0)
        return c, mu, Sigma, is_shared

    @classmethod
    def _from_dense_lcg(cls, c: Array, mu: Array, Sigma: Array) -> "WignerGaussianSum":
        is_shared = Sigma.ndim == 2
        return cls(
            c=c,
            alpha=jnp.real(mu).astype(jnp.float64),
            beta=jnp.imag(mu).astype(jnp.float64),
            cov_params=jnp.asarray(Sigma, dtype=jnp.float64),
            cov_kind="shared" if is_shared else "dense",
            even_parity=False,
            min_eig=0.0,
        )

    def kron(self, other: "WignerGaussianSum") -> "WignerGaussianSum":
        r"""Tensor product $W_a(\boldsymbol{\xi}_a) W_b(\boldsymbol{\xi}_b)$ of two multi-mode LCG states.

        Can be called either as `a.kron(b)` or `WignerGaussianSum.kron(a, b)`.
        Preserves `cov_kind="shared"` when both inputs use shared covariances, and
        otherwise returns a `cov_kind="dense"` state with block-diagonal covariances.
        """
        c1, mu1, S1, _ = self._to_explicit_dense_lcg()
        c2, mu2, S2, _ = other._to_explicit_dense_lcg()
        c12, mu12, S12 = wigner.lcg_kron(c1, mu1, S1, c2, mu2, S2)
        return self._from_dense_lcg(c12, mu12, S12)

    def prune(self, tol: float = 1e-10, *, relative: bool = True) -> "WignerGaussianSum":
        r"""Drop negligible-weight components with $|c_i| \le \mathrm{tol}$ (or $\mathrm{tol}\max_j|c_j|$)."""
        c, mu, Sigma, _ = self._to_explicit_dense_lcg()
        c_p, mu_p, S_p = wigner.lcg_prune(c, mu, Sigma, tol=tol, relative=relative)
        return self._from_dense_lcg(c_p, mu_p, S_p)

    def compress(
        self, tol: float = 1e-10, *, merge_tol: float = 1e-8, relative: bool = True
    ) -> "WignerGaussianSum":
        r"""Merge identical-mean/covariance duplicates within `merge_tol` and prune weights below `tol`."""
        c, mu, Sigma, _ = self._to_explicit_dense_lcg()
        c_c, mu_c, S_c = wigner.lcg_compress(c, mu, Sigma, tol=tol, merge_tol=merge_tol, relative=relative)
        return self._from_dense_lcg(c_c, mu_c, S_c)

    def apply_cptp(self, X: Array, Y: Array) -> "WignerGaussianSum":
        r"""Apply a Gaussian CPTP channel $(\boldsymbol{\mu}, \Sigma) \mapsto (X\boldsymbol{\mu}, X\Sigma X^{\mathsf{T}} + Y)$."""
        c, mu, Sigma, _ = self._to_explicit_dense_lcg()
        mu_out, S_out = wigner.gaussian_cptp_channel(mu, Sigma, jnp.asarray(X, dtype=jnp.float64), jnp.asarray(Y, dtype=jnp.float64))
        return self._from_dense_lcg(c, mu_out, S_out)

    def homodyne_marginal(
        self,
        x: Array,
        modes: int | Sequence[int],
        *,
        angles: float | Sequence[float] | None = None,
        quadrature: str = "q",
        meas_cov: Array | None = None,
    ) -> Array:
        r"""Evaluate exact homodyne marginal probability density $p(\mathbf{x})$ on `modes` (`2103.05530` Eq. 10)."""
        m_tuple, a_tuple = _resolve_modes_and_angles(self.n_modes, modes, angles, quadrature)
        c, mu, Sigma, is_shared = self._to_explicit_dense_lcg()
        if any(abs(a) > 0.0 for a in a_tuple):
            rot = _mode_rotation_matrix(self.n_modes, m_tuple, a_tuple)
            mu, Sigma = wigner.gaussian_cptp_channel(mu, Sigma, rot, jnp.zeros_like(rot))
        meas_idx = tuple(2 * m for m in m_tuple)
        return wigner.homodyne_marginal(
            x, c, mu, Sigma, meas_idx, meas_cov=meas_cov, shared_cov=is_shared
        )

    def homodyne_conditional(
        self,
        outcomes: Array | float,
        modes: int | Sequence[int],
        *,
        angles: float | Sequence[float] | None = None,
        quadrature: str = "q",
        meas_cov: Array | None = None,
        return_prob: bool = False,
    ) -> "WignerGaussianSum | tuple[WignerGaussianSum, Array]":
        r"""Condition the remaining modes on homodyne outcomes on `modes` (`2103.05530` Eqs. 11–14)."""
        m_tuple, a_tuple = _resolve_modes_and_angles(self.n_modes, modes, angles, quadrature)
        if len(m_tuple) >= self.n_modes:
            raise ValueError("homodyne_conditional requires at least one unmeasured mode to remain.")
        c, mu, Sigma, is_shared = self._to_explicit_dense_lcg()
        if any(abs(a) > 0.0 for a in a_tuple):
            rot = _mode_rotation_matrix(self.n_modes, m_tuple, a_tuple)
            mu, Sigma = wigner.gaussian_cptp_channel(mu, Sigma, rot, jnp.zeros_like(rot))
        meas_idx = tuple(2 * m for m in m_tuple)
        c_cond, mu_cond, S_cond, prob = wigner.homodyne_conditional(
            outcomes, c, mu, Sigma, meas_idx, meas_cov=meas_cov, shared_cov=is_shared
        )
        cond_state = self._from_dense_lcg(c_cond, mu_cond, S_cond)
        return (cond_state, prob) if return_prob else cond_state

    def gkp_bin_probability(
        self,
        mode: int = 0,
        *,
        quadrature: str = "q",
        angle: float | None = None,
        spacing: float = math.sqrt(math.pi),
        n_terms: int | None = None,
    ) -> Array:
        r"""Exact Fourier-convolved GKP even-bin readout probability on `mode` (`2103.05530`).

        Returns $P_{\mathrm{even}} \in [0, 1]$ for the marginal along `quadrature` (`"q"` or `"p"`,
        or arbitrary quadrature angle `angle`). The logical Pauli expectation is $2 P_{\mathrm{even}} - 1$.
        """
        m_tuple, a_tuple = _resolve_modes_and_angles(self.n_modes, mode, angle, quadrature)
        c, mu, Sigma, is_shared = self._to_explicit_dense_lcg()
        if abs(a_tuple[0]) > 0.0:
            rot = _mode_rotation_matrix(self.n_modes, m_tuple, a_tuple)
            mu, Sigma = wigner.gaussian_cptp_channel(mu, Sigma, rot, jnp.zeros_like(rot))
        q_idx = 2 * m_tuple[0]
        var_1d = Sigma[q_idx, q_idx] if is_shared else Sigma[:, q_idx, q_idx]
        return wigner.gkp_bin_probability(c, mu[:, q_idx], var_1d, spacing=spacing, n_terms=n_terms)

    def pack_per_component(self) -> Array:
        """Pack per-component real parameters into array of shape `(N_G, p_comp)`."""
        if self.cov_kind == "shared":
            raise ValueError("pack_per_component is not supported for cov_kind='shared'; convert to 'dense' or 'cholesky'.")
        ng = self.n_gaussians
        return jnp.concatenate(
            [
                self.c[:, None],
                self.alpha,
                self.beta,
                self.cov_params.reshape((ng, -1)),
            ],
            axis=1,
        )

    def unpack_per_component(self, theta_mat: Array) -> "WignerGaussianSum":
        """Reconstruct `WignerGaussianSum` from `(N_G, p_comp)` packed parameters."""
        if self.cov_kind == "shared":
            raise ValueError("unpack_per_component is not supported for cov_kind='shared'.")
        ng, M = self.n_gaussians, self.n_modes
        d = 2 * M
        c = theta_mat[:, 0]
        alpha = theta_mat[:, 1 : 1 + d]
        beta = theta_mat[:, 1 + d : 1 + 2 * d]
        cov_flat = theta_mat[:, 1 + 2 * d :]
        cov_params = cov_flat.reshape(
            (ng, 2, M) if self.cov_kind in ("squeezed", "squeezed_cartesian") else (ng, d, d)
        )
        return WignerGaussianSum(
            c=c,
            alpha=alpha,
            beta=beta,
            cov_params=cov_params,
            cov_kind=self.cov_kind,
            even_parity=self.even_parity,
            min_eig=self.min_eig,
        )

    @classmethod
    def from_cat(
        cls,
        alpha: complex | float,
        parity: int = 1,
        *,
        even_parity: bool = False,
    ) -> "WignerGaussianSum":
        r"""Build exact 1-mode cat state $|\mathrm{cat}_\pm(\alpha)\rangle \propto |\alpha\rangle + \mathrm{parity}|-\alpha\rangle$ (`2103.05530` Eq. 27)."""
        c, mu, Sigma = wigner.cat_lcg_params(alpha, parity=parity)
        if even_parity:
            # Components 0, 1 are +/-mu_0 and 2, 3 are +/-mu_2 -> fold into 2 parity-paired terms
            c = c[jnp.array([0, 2])]
            mu = mu[jnp.array([0, 2])]
        return cls(
            c=c,
            alpha=jnp.real(mu).astype(jnp.float64),
            beta=jnp.imag(mu).astype(jnp.float64),
            cov_params=Sigma,
            cov_kind="shared",
            even_parity=even_parity,
            min_eig=0.0,
        )

    @classmethod
    def from_fock(
        cls,
        n: int,
        *,
        r: float | None = None,
    ) -> "WignerGaussianSum":
        r"""Build 1-mode Fock state $|n\rangle\langle n|$ as an $(n+1)$-term thermal Gaussian sum (`2103.05530` Eq. 64)."""
        c, mu, Sigmas = wigner.fock_lcg_params(n, r=r)
        return cls._from_dense_lcg(c, mu, Sigmas)

    @classmethod
    def from_gkp(
        cls,
        delta: float,
        *,
        n_peaks: int | None = None,
        theta: float = 0.0,
        phi: float = 0.0,
        weight_tol: float = 1e-10,
    ) -> "WignerGaussianSum":
        r"""Build 1-mode finite-energy square-lattice GKP state $|\psi_\Delta\rangle$ (`2103.05530` Eq. 17).

        Envelope parameter `delta` $= \Delta > 0$ ($\varepsilon = \Delta^2$, squeezing
        $-10\log_{10}(\Delta^2)\,\mathrm{dB}$), logical Bloch angles `(theta, phi)`
        ($|\psi\rangle = \cos(\theta/2)|0\rangle + e^{-i\phi}\sin(\theta/2)|1\rangle$).
        """
        c, mu, Sigma = wigner.gkp_lcg_params(
            delta, n_peaks=n_peaks, theta=theta, phi=phi, weight_tol=weight_tol
        )
        return cls._from_dense_lcg(c, mu, Sigma)

    @classmethod
    def from_vacuum_perturbation(
        cls,
        n_modes: int,
        n_gaussians: int,
        *,
        cov_kind: str = "squeezed",
        even_parity: bool = True,
        alpha_scale: float = 1e-3,
        beta_range: tuple[float, float] = (1e-5, 1e-3),
        squeeze_scale: float = 1e-4,
        alpha_offset: float = 0.0,
        seed: int = 0,
        min_eig: float = 1e-6,
    ) -> "WignerGaussianSum":
        r"""Initialize a symmetry-broken small perturbation around the vacuum or displaced state.

        Follows Appendix D ($W_{\mathrm{init}, 0}$ and $W_{\mathrm{init}, 1}$) of
        [`arXiv:2507.14076`](https://arxiv.org/abs/2507.14076) so that all $N_{\mathrm{G}}$
        components are linearly independent and the initial quantum geometric tensor $T$ is
        well conditioned.
        """
        rng = np.random.default_rng(seed)
        d = 2 * n_modes
        target_sum = 0.5 if even_parity else 1.0
        c = np.full((n_gaussians,), target_sum / n_gaussians, dtype=np.float64)
        alpha = alpha_offset + rng.uniform(-alpha_scale, alpha_scale, size=(n_gaussians, d))
        beta_mag = rng.uniform(beta_range[0], beta_range[1], size=(n_gaussians, d))
        beta_sgn = rng.choice([-1.0, 1.0], size=(n_gaussians, d))
        beta = beta_sgn * beta_mag

        if cov_kind == "squeezed":
            r = rng.uniform(0.0, squeeze_scale, size=(n_gaussians, n_modes))
            phi = rng.uniform(0.0, 2.0 * math.pi, size=(n_gaussians, n_modes))
            cov_params = np.stack([r, phi], axis=1)
        elif cov_kind == "squeezed_cartesian":
            r = rng.uniform(0.0, squeeze_scale, size=(n_gaussians, n_modes))
            phi = rng.uniform(0.0, 2.0 * math.pi, size=(n_gaussians, n_modes))
            cov_params = np.stack([r * np.cos(phi), r * np.sin(phi)], axis=1)
        elif cov_kind == "cholesky":
            base = math.sqrt(0.5) * np.eye(d, dtype=np.float64)[None, :, :]
            noise = rng.normal(0.0, squeeze_scale, size=(n_gaussians, d, d))
            cov_params = np.broadcast_to(base, (n_gaussians, d, d)).copy() + noise
        else:
            raise ValueError(f"Unknown cov_kind {cov_kind!r}; expected 'squeezed' or 'cholesky'.")

        return cls(
            c=jnp.asarray(c, dtype=jnp.float64),
            alpha=jnp.asarray(alpha, dtype=jnp.float64),
            beta=jnp.asarray(beta, dtype=jnp.float64),
            cov_params=jnp.asarray(cov_params, dtype=jnp.float64),
            cov_kind=cov_kind,
            even_parity=even_parity,
            min_eig=min_eig,
        )


    @classmethod
    def from_vacuum_spectators(
        cls,
        n_modes: int,
        n_gaussians: int,
        *,
        cov_kind: str = "squeezed_cartesian",
        even_parity: bool = True,
        spectator_weight: float = 1e-4,
        alpha_spread: float = 1.5,
        beta_spread: float = 1.2,
        squeeze_spread: float = 0.15,
        alpha_offset: float = 0.0,
        seed: int = 0,
        min_eig: float = 1e-6,
    ) -> "WignerGaussianSum":
        r"""Initialize one dominant vacuum Gaussian plus $N_{\mathrm{G}}-1$ well-separated small-weight spectator Gaussians.

        Eliminates the near-rank-1 metric degeneracy of piled vacuum perturbations
        (`from_vacuum_perturbation`) during strong nonlinear Kerr cat transients while
        preserving $W(t=0) = W_{\mathrm{vac}} + O(\text{spectator\_weight})$ and exact
        unit trace $\operatorname{Tr}\hat{\rho} = 1$.
        """
        rng = np.random.default_rng(seed)
        d = 2 * n_modes
        target_sum = 0.5 if even_parity else 1.0
        if n_gaussians == 1:
            c = np.array([target_sum], dtype=np.float64)
        else:
            c = np.full((n_gaussians,), (target_sum * spectator_weight) / (n_gaussians - 1), dtype=np.float64)
            c[0] = target_sum * (1.0 - spectator_weight)

        alpha = alpha_offset + rng.uniform(-alpha_spread, alpha_spread, size=(n_gaussians, d))
        alpha[0] = alpha_offset
        beta = rng.uniform(-beta_spread, beta_spread, size=(n_gaussians, d))
        beta[0] = 0.0

        if cov_kind == "squeezed_cartesian":
            cov_params = rng.uniform(-squeeze_spread, squeeze_spread, size=(n_gaussians, 2, n_modes))
            cov_params[0] = 0.0
        elif cov_kind == "squeezed":
            r = rng.uniform(0.0, squeeze_spread, size=(n_gaussians, n_modes))
            phi = rng.uniform(0.0, 2.0 * math.pi, size=(n_gaussians, n_modes))
            cov_params = np.stack([r, phi], axis=1)
            cov_params[0] = 0.0
        elif cov_kind == "cholesky":
            base = math.sqrt(0.5) * np.eye(d, dtype=np.float64)[None, :, :]
            noise = rng.normal(0.0, squeeze_spread, size=(n_gaussians, d, d))
            noise[0] = 0.0
            cov_params = np.broadcast_to(base, (n_gaussians, d, d)).copy() + noise
        else:
            raise ValueError(
                f"Unknown cov_kind {cov_kind!r}; expected 'squeezed', 'squeezed_cartesian', or 'cholesky'."
            )

        return cls(
            c=jnp.asarray(c, dtype=jnp.float64),
            alpha=jnp.asarray(alpha, dtype=jnp.float64),
            beta=jnp.asarray(beta, dtype=jnp.float64),
            cov_params=jnp.asarray(cov_params, dtype=jnp.float64),
            cov_kind=cov_kind,
            even_parity=even_parity,
            min_eig=min_eig,
        )


__all__ = ["WignerGaussianSum"]
