# Physical positions and SDC quadratures

This reference relates physical-space Gaussian wavefunctions to Shi–Demler–Cirac (SDC) quadrature covariances, real-space density-matrix kernels, and bijective coordinate pullbacks in gaussianx.

## Physical positions and quadrature covariance

For $n$ physical position coordinates $x \in \mathbb{R}^n$ with Gaussian probability density $\mathcal{N}(x; \mu, \Sigma)$ and positive-definite covariance matrix $\Sigma$, the real positive wavefunction satisfies $\log\psi(x) = \tfrac{1}{2}\log\mathcal{N}(x; \mu, \Sigma)$:

$$
\psi(x) = \frac{\exp[-(x - \mu)^T \Sigma^{-1} (x - \mu) / 4]}{[(2\pi)^n \det\Sigma]^{1/4}},
\qquad
|\psi(x)|^2 = \mathcal{N}(x; \mu, \Sigma).
$$

With $\hbar = 1$ and unit reference length, the SDC quadrature vector $R = (X, P)^T$ in blocked order is defined by $X = b + b^\dagger = \sqrt{2}\thinspace x$ and $P = i(b^\dagger - b) = \sqrt{2}\thinspace p$. These rescalings give the canonical commutator $[X_j, P_k] = 2i\delta_{jk}$. For the real positive wavefunction above, the mean vector $\Delta_R$ and covariance matrix $\Gamma_b$ take the form

$$
\Delta_R = (\sqrt{2}\thinspace\mu, 0)^T,
\qquad
\Gamma_b = \begin{pmatrix} 2\Sigma & 0 \cr 0 & (2\Sigma)^{-1} \end{pmatrix}.
$$

For an arbitrary bosonic Gaussian state, the marginal position density retains mean $\mu = \Delta_X / \sqrt{2}$ and covariance $\Sigma = \Gamma_{XX} / 2$, while phase information and mixedness reside in the remaining blocks of $(\Delta_R, \Gamma_b)$.

The script [examples/oscillator.py](../examples/oscillator.py) tests a single harmonic oscillator mode with Hamiltonian $H = p^2 / (2m) + m\omega^2 x^2 / 2 = R^T h_b R / 4$, where the energy matrix is $h_b = \mathrm{diag}(m\omega^2, 1/m)$. The exact ground state gives

$$
|\psi_0(x)|^2 = \sqrt{m\omega / \pi}\thinspace e^{-m\omega x^2},
\qquad
\langle x^2 \rangle = \frac{\Gamma_{XX} + \Delta_X^2}{2} = \frac{1}{2m\omega}.
$$

This script verifies the deterministic harmonic limit; see [benchmarks/coordinates](../benchmarks/coordinates/README.md) for the quartic `Asinh` coordinate-flow benchmark.

## From a Gaussian covariance to a position kernel

[JAX implementation](../src/gaussianx/gaussian/position.py) · [Nonlinear benchmark](../benchmarks/coordinates/README.md)

Construct a real-space kernel with `kernel = state.position_kernel()` on a `BosonGaussian`, then evaluate `kernel.log_element(X, Y)` on pairs of one-dimensional coordinate arrays. Factor the covariance once per state before evaluating multiple pairs, vectorize across pairs with `jax.vmap`, and keep the factorization inside the differentiated function when optimizing the Gaussian reference.

Let $q, p \in \mathbb{R}^n$ denote the position and momentum quadrature means in $\Delta_R = (q, p)^T$. Write the lower-triangular Cholesky factorization of $\Gamma_b$ in $n \times n$ real blocks as

$$
\Gamma_b = L L^T,
\qquad
L = \begin{pmatrix} A & 0 \cr B & D \end{pmatrix},
\qquad
z = A^{-1}[(X + Y)/2 - q],
\qquad
d = (X - Y)/2.
$$

Conditioned on the midpoint $(X + Y)/2$, the Gaussian Wigner distribution of the momentum quadrature $P$ has mean $p + Bz$ and covariance $D D^T$. Fourier transforming this conditional normal distribution yields the exact complex density-matrix kernel, including its phase:

$$
\log\langle X|\rho_G|Y\rangle =
-\tfrac{n}{2}\log(2\pi) - \log\det A
-\tfrac{1}{2}\left(z^T z + d^T D D^T d\right) + i d^T (p + Bz).
$$

- **Normalization and Hermiticity:** The factor $1/2$ in $d$ follows from $[X, P] = 2i$. The diagonal density integrates to one, and swapping $X$ and $Y$ complex-conjugates the kernel.
- **Pure-state limit:** For a pure Gaussian reference, the kernel reduces to $\psi(X)\psi(Y)^*$ independently of the global phase of $\psi$.

## Changing coordinates

For a smooth bijection $X = f(Z)$, let `inverse(X)` return $(u(X), \ell(X))$, where $u = f^{-1}$ is the inverse coordinate map and $\ell(X) = \log|\det Du(X)|$ is the log Jacobian determinant. The pullbacks in [transformations/coordinates.py](../src/gaussianx/transformations/coordinates.py) evaluate the transformed wavefunction and density kernel as

$$
\begin{aligned}
\log\psi_f(X) &= \log\psi_G(u(X)) + \ell(X)/2,\\
\log\rho_f(X, Y) &= \log\rho_G(u(X), u(Y)) + [\ell(X) + \ell(Y)]/2.
\end{aligned}
$$

- **Unitary invariance:** On the diagonal $Y = X$, the two half-Jacobians sum to one factor $\ell(X)$, preserving probability normalization. Because the coordinate pullback is unitary, it preserves the full eigenvalue spectrum of $\rho_G$, including von Neumann entropy and purity, even though the transformed state $\rho_f$ is generally non-Gaussian.
- **Scope:** These helpers evaluate position-space amplitudes and density kernels; they do not define a moving-frame TDVP for arbitrary nonlinear coordinate maps.
- **Built-in map and local kinetic energy:** `transformations.Asinh(a)` implements the elementwise bijection $X = \mathrm{asinh}(aZ) / a$ (reducing to the identity at $a = 0$) with matching `forward` and `inverse` methods. `transformations.local_kinetic(log_kernel, X)` computes $\sum_i \partial_{X_i}\partial_{Y_i}\rho(X, Y) / \rho(X, X)$ at $Y = X$, whose expectation over the diagonal density equals $\langle P^2 \rangle / 4$. The [quartic oscillator benchmark](../benchmarks/coordinates/README.md) minimizes the variational free energy over `Asinh(a)` and compares the result against the optimal Gaussian reference.
