# Physical positions and SDC quadratures

[The archived Gaussian](../research/legacy/netketf/models/gaussian.py) returns
**log amplitude**, not log density: $\log\psi(x)=\tfrac12\log\mathcal N(x;\mu,\Sigma)$.
For $n$ physical positions and positive definite covariance $\Sigma$,

$$
\psi(x)=\frac{\exp[-(x-\mu)^T\Sigma^{-1}(x-\mu)/4]}
{[(2\pi)^n\det\Sigma]^{1/4}},\qquad |\psi(x)|^2=\mathcal N(x;\mu,\Sigma).
$$

Thus `scale_diag` contains variances, not standard deviations. The full branch
passes `cov + I` as the covariance.

With $\hbar=1$ and unit reference length, the Shi–Demler–Cirac (SDC) variables
are $R=(X,P)^T$ in blocked order, $X=b+b^\dagger=\sqrt2\,x$ and
$P=i(b^\dagger-b)=\sqrt2\,p$. Thus $[X_j,P_k]=2i\delta_{jk}$.
The real positive wavefunction above has

$$
\Delta_R=(\sqrt2\,\mu,0)^T,\qquad
\Gamma_b=\begin{pmatrix}2\Sigma&0\\0&(2\Sigma)^{-1}\end{pmatrix}.
$$

For any Gaussian, the position density still has $\mu=\Delta_X/\sqrt2$ and
$\Sigma=\Gamma_{XX}/2$, but it cannot determine a phase or the full mixed state.

[The example](../examples/oscillator.py) takes one harmonic oscillator mode (with
quartic coupling set to zero; see [benchmarks/coordinates](../benchmarks/coordinates/README.md)
for the quartic `Asinh` flow). Then $H=p^2/(2m)+m\omega^2x^2/2=R^Th_bR/4$ with
$h_b=\mathrm{diag}(m\omega^2,1/m)$. The exact ground state gives

$$
|\psi_0(x)|^2=\sqrt{m\omega/\pi}\,e^{-m\omega x^2},\qquad
\langle x^2\rangle=\frac{\Gamma_{XX}+\Delta_X^2}{2}=\frac{1}{2m\omega}.
$$

This is a deterministic harmonic check, not a reproduction of the quartic VMC or flow training.

## From a Gaussian covariance to a position kernel

[Original research note](notes/FlowNGS.pdf) · [JAX implementation](../src/vargaussx/gaussian/position.py) · [Nonlinear benchmark](../benchmarks/coordinates/README.md)

Use `kernel = state.position_kernel()` on a `BosonGaussian` and then
`kernel.log_element(X, Y)` for each pair of one-dimensional arrays. Factor
once per state, not once per pair; batch with `jax.vmap`. Keep the
factorization inside the differentiated function when varying the reference.

Let $q,p$ be the quadrature means. Factor the covariance into real blocks

$$
\Gamma_b = L L^T,\qquad L=\begin{pmatrix}A&0\\B&D\end{pmatrix},\qquad
z=A^{-1}[(X+Y)/2-q],\qquad d=(X-Y)/2.
$$

Conditioned on the midpoint, the Gaussian Wigner distribution of momentum
has mean $p+Bz$ and covariance $DD^T$. Fourier transforming this conditional
normal distribution gives the complex kernel, including its phase:

$$
\log\langle X|\rho_G|Y\rangle =
-\tfrac n2\log(2\pi)-\log\det A
-\tfrac12\left(z^Tz+d^TDD^T d\right)+i d^T(p+Bz).
$$

The factor $1/2$ in $d$ follows from $[X,P]=2i$. The diagonal integrates
to one and exchanging $X,Y$ conjugates the kernel. A pure reference gives
$\psi(X)\psi(Y)^*$ independently of its global phase.

## Changing coordinates

For a smooth bijection $X=f(Z)$, let `inverse(X)` return
$(u(X),\ell(X))$, with $u=f^{-1}$ and $\ell=\log|\det D u|$. It supplies
one log determinant per configuration. The [pullbacks](../src/vargaussx/transformations/coordinates.py)
implement

$$
\begin{aligned}
\log\psi_f(X)&=\log\psi_G(u(X))+\ell(X)/2,\\
\log\rho_f(X,Y)&=\log\rho_G(u(X),u(Y))+[\ell(X)+\ell(Y)]/2.
\end{aligned}
$$

Thus the diagonal gets **one** Jacobian, not two. This unitary preserves
the entire spectrum, including entropy and purity. The transformed state
need not be Gaussian. These functions evaluate amplitudes and kernels;
they do not supply a moving-frame TDVP for arbitrary neural maps. In the
[archived normalizing flow](../research/legacy/netketf/models/normalizing_flow.py)
`__call__` returns a log probability; that is not interchangeable with
`log_psi`, even when the wavefunction is real positive.

`transformations.Asinh(a)` is one such bijection, $X=\mathrm{asinh}(aZ)/a$ for
every coordinate, with `forward`, this `inverse` and the identity at $a=0$.
For the kinetic energy, `transformations.local_kinetic(log_kernel, X)` returns
$\sum_i\partial_{X_i}\partial_{Y_i}\rho(X,Y)/\rho(X,X)$ at $Y=X$; its average
over the diagonal density is $\langle P^2\rangle/4$. The
[quartic oscillator](../benchmarks/coordinates/README.md) minimizes a free
energy over this map and compares it with the best Gaussian.
