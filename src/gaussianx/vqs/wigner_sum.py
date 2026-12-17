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

from dataclasses import dataclass, field
import math

import jax
import jax.numpy as jnp
from jax import Array
import numpy as np

from .._state import VariationalState
from ..gaussian import wigner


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

    def covariances(self) -> Array:
        r"""Return covariance matrices `(N_G, M, 2, 2)` (`squeezed*`) or `(N_G, 2M, 2M)` (`cholesky`)."""
        if self.cov_kind == "squeezed":
            return wigner.squeezed_covariance_blocks(self.cov_params[:, 0, :], self.cov_params[:, 1, :])
        if self.cov_kind == "squeezed_cartesian":
            return wigner.squeezed_covariance_cartesian(self.cov_params[:, 0, :], self.cov_params[:, 1, :])
        if self.cov_kind == "cholesky":
            return wigner.cholesky_covariance(self.cov_params, min_eig=self.min_eig)
        raise ValueError(
            f"Unknown cov_kind {self.cov_kind!r}; expected 'squeezed', 'squeezed_cartesian', or 'cholesky'."
        )

    def eval(self, xi: Array) -> Array:
        r"""Evaluate the real Wigner function $W_{\boldsymbol{\theta}}(\boldsymbol{\xi})$."""
        return wigner.wigner_eval(
            xi,
            self.c,
            self.alpha,
            self.beta,
            self.covariances(),
            block_diag=self.is_block_diag,
            even_parity=self.even_parity,
        )

    def observables(self) -> dict[str, Array]:
        r"""Return exact `trace`, `n_mode`, `n_mean`, `g1`, and global `parity`."""
        return wigner.wigner_observables(
            self.c,
            self.alpha,
            self.beta,
            self.covariances(),
            block_diag=self.is_block_diag,
            even_parity=self.even_parity,
        )

    def parity(self) -> Array:
        r"""Global boson-number parity $\langle \hat{\Pi} \rangle = \pi^M W_{\boldsymbol{\theta}}(\mathbf{0})$."""
        return self.observables()["parity"]

    def pack_per_component(self) -> Array:
        """Pack per-component real parameters into array of shape `(N_G, p_comp)`."""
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
