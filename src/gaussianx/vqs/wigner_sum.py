r"""Variational Multi-Gaussian (VMG) Wigner-function state (`arXiv:2507.14076`).

Represents a bosonic mixed quantum state $\hat{\rho}$ by a real linear
combination of complex-centered phase-space Gaussians:

$$
W_{\boldsymbol{\theta}}(\boldsymbol{\xi})
= \sum_{i=1}^{N_{\mathrm{G}}} \mathrm{Re}\!\left[G(\boldsymbol{\xi}; c_i, \boldsymbol{\mu}_i, \Sigma_i)\right],
\qquad \boldsymbol{\mu}_i = \boldsymbol{\alpha}_i + i\boldsymbol{\beta}_i,
$$

or, when `even_parity=True`, the explicitly $\mathbb{Z}_2$-symmetric sum

$$
W_{\boldsymbol{\theta}}(\boldsymbol{\xi})
= \sum_{i=1}^{N_{\mathrm{G}}} \mathrm{Re}\!\left[
    G(\boldsymbol{\xi}; c_i, \boldsymbol{\mu}_i, \Sigma_i)
  + G(\boldsymbol{\xi}; c_i, -\boldsymbol{\mu}_i, \Sigma_i)
\right],
$$

normalized to unit trace $\int \mathrm{d}^{2M}\boldsymbol{\xi}\, W_{\boldsymbol{\theta}}(\boldsymbol{\xi}) = 1$.
"""

from __future__ import annotations

from collections.abc import Sequence
from copy import replace
from dataclasses import dataclass, field
import math

import jax
import jax.numpy as jnp
from jax import Array
import numpy as np

from .._state import VariationalState
from ..gaussian import wigner


def _measured_quadratures(
    n_modes: int,
    modes: int | Sequence[int],
    angles: float | Sequence[float] | None,
    quadrature: str,
) -> tuple[list[int], list[float]]:
    """Distinct measured modes and the phase-space angle of the quadrature measured in each of them."""
    modes = np.atleast_1d(modes).tolist()
    if not modes or len(set(modes)) < len(modes) or not set(modes) <= set(range(n_modes)):
        raise ValueError(f"modes must be distinct numbers from 0 to {n_modes - 1}, got {modes}.")
    if angles is None:
        if quadrature not in ("q", "p"):
            raise ValueError(f"Unknown quadrature {quadrature!r}; expected 'q' or 'p', or specify `angles`.")
        angles = 0.0 if quadrature == "q" else 0.5 * math.pi
    angles = np.full(len(modes), angles) if np.ndim(angles) == 0 else np.asarray(angles)
    if angles.shape != (len(modes),):
        raise ValueError(f"Expected one angle for each of the {len(modes)} measured modes, got shape {angles.shape}.")
    return modes, angles.tolist()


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
        Covariance parameters in the form that `cov_kind` selects.
    cov_kind : str
        Static covariance parametrization. ``"squeezed"`` and ``"squeezed_cartesian"``
        are products of squeezed modes with parameters `(N_G, 2, M)`, `(r, phi)` and
        $(\zeta_x, \zeta_y)$; the Cartesian form is regular at $r = 0$. The other kinds
        correlate the modes: real factors `L` `(N_G, 2M, 2M)` with
        $\Sigma = L^{\mathsf{T}} L + \epsilon I$ (``"cholesky"``), the covariances
        `(N_G, 2M, 2M)` themselves (``"dense"``), or one covariance `(2M, 2M)` for
        all components (``"shared"``).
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
        r"""Number of independent Gaussian components (or even-parity pairs) $N_{\mathrm{G}}$."""
        return int(self.c.shape[0])

    @property
    def n_modes(self) -> int:
        """Number of physical bosonic modes $M$."""
        return int(self.alpha.shape[1] // 2)

    @property
    def is_block_diag(self) -> bool:
        """Whether covariances are block-diagonal per mode."""
        return self.cov_kind in ("squeezed", "squeezed_cartesian")

    @property
    def is_shared_cov(self) -> bool:
        """Whether all Gaussian components share a single covariance matrix."""
        return self.cov_kind == "shared"

    def covariances(self) -> Array:
        r"""Return the covariances `(N_G, M, 2, 2)` (`squeezed*`) or `(N_G, 2M, 2M)` (`cholesky`, `dense`), or the one covariance `(2M, 2M)` (`shared`)."""
        if self.cov_kind == "squeezed":
            return wigner.squeezed_covariance_blocks(self.cov_params[:, 0], self.cov_params[:, 1])
        if self.cov_kind == "squeezed_cartesian":
            return wigner.squeezed_covariance_cartesian(self.cov_params[:, 0], self.cov_params[:, 1])
        if self.cov_kind == "cholesky":
            return wigner.cholesky_covariance(self.cov_params, min_eig=self.min_eig)
        if self.cov_kind in ("dense", "shared"):
            return jnp.asarray(self.cov_params, dtype=jnp.float64)
        raise ValueError(
            f"Unknown cov_kind {self.cov_kind!r}; expected 'squeezed', 'squeezed_cartesian', 'cholesky', 'dense', or 'shared'."
        )

    def eval(self, xi: Array) -> Array:
        r"""Evaluate the real Wigner function $W_{\boldsymbol{\theta}}(\boldsymbol{\xi})$."""
        components = self.c, self.alpha, self.beta, self.covariances()
        return wigner.wigner_eval(xi, *components, block_diag=self.is_block_diag, even_parity=self.even_parity)

    def observables(self) -> dict[str, Array]:
        r"""Return exact `trace`, `n_mode`, `n_mean`, `g1`, and global `parity`."""
        components = self.c, self.alpha, self.beta, self.covariances()
        return wigner.wigner_observables(*components, block_diag=self.is_block_diag, even_parity=self.even_parity)

    def eval_grid(self, q: Array, p: Array, *, chunk_size: int = 2048) -> Array:
        r"""Wigner function $W(q, p)$ of one mode on the mesh `(len(p), len(q))`, `chunk_size` points at a time."""
        return wigner.wigner_grid_eval(q, p, *self.terms(), chunk_size=chunk_size)

    def terms(self) -> tuple[Array, Array, Array]:
        r"""Weights `(N_G,)`, means `(N_G, 2M)` and covariances `(N_G, 2M, 2M)`, or one shared `(2M, 2M)`.

        The functions of `gaussianx.gaussian.wigner` take them in this form. With `even_parity` both images
        $\pm\boldsymbol{\mu}_i$ of each component are listed, so there are twice as many terms. The means are complex,
        except outside of `jax.jit` for a state with $\boldsymbol{\beta}_i = 0$, such as a GKP state, for which real
        arithmetic is several times faster.
        """
        c, mu, Sigma = self.c, self.alpha, self.covariances()
        if isinstance(self.beta, jax.core.Tracer) or np.any(self.beta):
            mu = mu + 1j * self.beta
        if self.is_block_diag:
            Sigma = wigner.blocks_to_dense(Sigma)
        if self.even_parity:
            c, mu = jnp.concatenate([c, c]), jnp.concatenate([mu, -mu])
            Sigma = Sigma if self.is_shared_cov else jnp.concatenate([Sigma, Sigma])
        return c, mu, Sigma

    @classmethod
    def from_terms(cls, c: Array, mu: Array, Sigma: Array, *, even_parity: bool = False) -> WignerGaussianSum:
        r"""Build a state from weights `(N_G,)`, means `(N_G, 2M)` and one covariance per component or one for all."""
        return cls(
            c=c,
            alpha=jnp.real(mu).astype(jnp.float64),
            beta=jnp.imag(mu).astype(jnp.float64),
            cov_params=jnp.asarray(Sigma, dtype=jnp.float64),
            cov_kind="shared" if Sigma.ndim == 2 else "dense",
            even_parity=even_parity,
            min_eig=0.0,
        )

    def kron(self, other: WignerGaussianSum) -> WignerGaussianSum:
        r"""Tensor product $W_a(\boldsymbol{\xi}_a) W_b(\boldsymbol{\xi}_b)$ of two multi-mode LCG states.

        Preserves `cov_kind="shared"` when both inputs use shared covariances, and
        otherwise returns a `cov_kind="dense"` state with block-diagonal covariances.
        """
        return self.from_terms(*wigner.lcg_kron(*self.terms(), *other.terms()))

    def prune(self, tol: float = 1e-10, *, relative: bool = True) -> WignerGaussianSum:
        r"""Drop negligible-weight components with $|c_i| \le \mathrm{tol}$ (or $\mathrm{tol}\max_j|c_j|$)."""
        return self.from_terms(*wigner.lcg_prune(*self.terms(), tol=tol, relative=relative))

    def compress(
        self, tol: float = 1e-10, *, merge_tol: float = 1e-8, relative: bool = True
    ) -> WignerGaussianSum:
        r"""Merge identical-mean/covariance duplicates within `merge_tol` and prune weights below `tol`."""
        merged = wigner.lcg_compress(*self.terms(), tol=tol, merge_tol=merge_tol, relative=relative)
        return self.from_terms(*merged)

    def apply_cptp(self, X: Array, Y: Array) -> WignerGaussianSum:
        r"""Apply a Gaussian CPTP channel $(\boldsymbol{\mu}, \Sigma) \mapsto (X\boldsymbol{\mu}, X\Sigma X^{\mathsf{T}} + Y)$."""
        c, mu, Sigma = self.terms()
        return self.from_terms(c, *wigner.gaussian_cptp_channel(mu, Sigma, X, Y))

    def _rotated_terms(self, modes: Sequence[int], angles: Sequence[float]) -> tuple[Array, Array, Array]:
        """`terms` in the frame where the position of each of the `modes` is its quadrature at the angle."""
        c, mu, Sigma = self.terms()
        if any(angles):
            frame = np.eye(2 * self.n_modes)
            for m, angle in zip(modes, angles, strict=True):
                s = slice(2 * m, 2 * m + 2)
                frame[s, s] = [[math.cos(angle), math.sin(angle)], [-math.sin(angle), math.cos(angle)]]
            mu, Sigma = wigner.gaussian_cptp_channel(mu, Sigma, frame, np.zeros_like(frame))
        return c, mu, Sigma

    def sample_homodyne(
        self,
        key: Array,
        n_samples: int,
        mode: int = 0,
        *,
        angle: float | None = None,
        quadrature: str = "q",
    ) -> Array:
        r"""Draw `n_samples` independent homodyne outcomes on `mode` with Algorithm 1 of `2103.05530`.

        Components with the same center along the measured quadrature are merged first, which makes the proposals
        cheaper and fewer of them fail. The number of merged components depends on the data, so this method cannot be
        called inside `jax.jit`. It raises `RuntimeError` if fewer than `n_samples` outcomes are accepted.
        """
        modes, angles = _measured_quadratures(self.n_modes, mode, angle, quadrature)
        c, mu, Sigma = self._rotated_terms(modes, angles)
        q = slice(2 * modes[0], 2 * modes[0] + 1)
        c, mu, variance = wigner.lcg_compress(c, mu[:, q], Sigma[..., q, q], tol=0.0)
        samples, accepted = wigner.sample_homodyne_1d(
            key, c, mu[:, 0], variance[..., 0, 0], n_samples=n_samples, return_count=True
        )
        if accepted < n_samples:
            raise RuntimeError(f"Only {accepted} of {n_samples} homodyne samples were accepted.")
        return samples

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
        modes, angles = _measured_quadratures(self.n_modes, modes, angles, quadrature)
        terms = self._rotated_terms(modes, angles)
        return wigner.homodyne_marginal(x, *terms, [2 * m for m in modes], meas_cov=meas_cov)

    def homodyne_conditional(
        self,
        outcomes: Array | float,
        modes: int | Sequence[int],
        *,
        angles: float | Sequence[float] | None = None,
        quadrature: str = "q",
        meas_cov: Array | None = None,
        return_prob: bool = False,
    ) -> WignerGaussianSum | tuple[WignerGaussianSum, Array]:
        r"""Condition the remaining modes on homodyne outcomes on `modes` (`2103.05530` Eqs. 11–14)."""
        modes, angles = _measured_quadratures(self.n_modes, modes, angles, quadrature)
        if len(modes) == self.n_modes:
            raise ValueError("homodyne_conditional requires at least one unmeasured mode to remain.")
        terms = self._rotated_terms(modes, angles)
        *terms, prob = wigner.homodyne_conditional(outcomes, *terms, [2 * m for m in modes], meas_cov=meas_cov)
        state = self.from_terms(*terms)
        return (state, prob) if return_prob else state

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
        modes, angles = _measured_quadratures(self.n_modes, mode, angle, quadrature)
        c, mu, Sigma = self._rotated_terms(modes, angles)
        q = 2 * modes[0]
        return wigner.gkp_bin_probability(c, mu[:, q], Sigma[..., q, q], spacing=spacing, n_terms=n_terms)

    def gkp_bin_probability_given(
        self,
        outcomes: Array,
        measured: Sequence[float],
        readout: Sequence[float],
        *,
        noise: float = 0.0,
        spacing: float = math.sqrt(math.pi),
        n_terms: int | None = None,
    ) -> np.ndarray:
        r"""GKP even-bin probability of one quadrature for each of the `outcomes` `(S,)` of another one.

        `measured` and `readout` are vectors $\mathbf{v}$ `(2M,)` that stand for the quadratures
        $\mathbf{v} \cdot \boldsymbol{\xi}$, which have to commute. Gates after the measurement and a displacement
        by a multiple of the outcome change `readout`, and `noise` is the variance that they add to it. The components
        must share one covariance.
        """
        if not self.is_shared_cov:
            raise ValueError("gkp_bin_probability_given needs one covariance for all components.")
        pair = self.apply_cptp(np.array([readout, measured]), np.diag([noise, 0.0]))
        return wigner.gkp_bin_probability_given(outcomes, *pair.terms(), spacing=spacing, n_terms=n_terms)

    def pack_per_component(self) -> Array:
        """Pack per-component real parameters into array of shape `(N_G, p_comp)`."""
        if self.is_shared_cov:
            raise ValueError("pack_per_component is not supported for cov_kind='shared'; convert to 'dense' or 'cholesky'.")
        cov_params = self.cov_params.reshape((self.n_gaussians, -1))
        return jnp.concatenate([self.c[:, None], self.alpha, self.beta, cov_params], axis=1)

    def unpack_per_component(self, theta_mat: Array) -> WignerGaussianSum:
        """Reconstruct a `WignerGaussianSum` with the options of `self` from packed parameters `(N, p_comp)` of any number of components."""
        if self.is_shared_cov:
            raise ValueError("unpack_per_component is not supported for cov_kind='shared'.")
        d = 2 * self.n_modes
        c, alpha, beta, cov_params = jnp.split(theta_mat, [1, 1 + d, 1 + 2 * d], axis=1)
        cov_params = cov_params.reshape((-1, *self.cov_params.shape[1:]))
        return replace(self, c=c[:, 0], alpha=alpha, beta=beta, cov_params=cov_params)

    @classmethod
    def from_cat(
        cls,
        alpha: complex | float,
        parity: int = 1,
        *,
        even_parity: bool = False,
    ) -> WignerGaussianSum:
        r"""Build exact 1-mode cat state $|\mathrm{cat}_\pm(\alpha)\rangle \propto |\alpha\rangle + \mathrm{parity}|-\alpha\rangle$ (`2103.05530` Eq. 27)."""
        c, mu, Sigma = wigner.cat_lcg_params(alpha, parity=parity)
        # Components 0, 1 have the means +-mu_0 and components 2, 3 have +-mu_2.
        kept = slice(None, None, 2 if even_parity else 1)
        return cls.from_terms(c[kept], mu[kept], Sigma, even_parity=even_parity)

    @classmethod
    def from_fock(
        cls,
        n: int,
        *,
        r: float | None = None,
    ) -> WignerGaussianSum:
        r"""Build 1-mode Fock state $|n\rangle\langle n|$ as an $(n+1)$-term thermal Gaussian sum (`2103.05530` Eq. 64)."""
        return cls.from_terms(*wigner.fock_lcg_params(n, r=r))

    @classmethod
    def from_gkp(
        cls,
        delta: float,
        *,
        n_peaks: int | None = None,
        theta: float = 0.0,
        phi: float = 0.0,
        weight_tol: float = 1e-10,
    ) -> WignerGaussianSum:
        r"""Build 1-mode finite-energy square-lattice GKP state $|\psi_\Delta\rangle$ (`2103.05530` Eq. 17).

        Envelope parameter `delta` $= \Delta > 0$ ($\varepsilon = \Delta^2$, squeezing
        $-10\log_{10}(\Delta^2)\,\mathrm{dB}$), logical Bloch angles `(theta, phi)`
        ($|\psi\rangle = \cos(\theta/2)|0\rangle + e^{-i\phi}\sin(\theta/2)|1\rangle$).
        """
        terms = wigner.gkp_lcg_params(delta, n_peaks=n_peaks, theta=theta, phi=phi, weight_tol=weight_tol)
        return cls.from_terms(*terms)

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
    ) -> WignerGaussianSum:
        r"""Initialize one dominant vacuum Gaussian plus $N_{\mathrm{G}}-1$ well-separated small-weight spectator Gaussians.

        Eliminates the near-rank-1 metric degeneracy of piled vacuum perturbations
        during strong nonlinear Kerr cat transients while preserving
        $W(t=0) = W_{\mathrm{vac}} + O(\text{spectator\_weight})$ and exact
        unit trace $\mathrm{Tr}\,\hat{\rho} = 1$.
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
