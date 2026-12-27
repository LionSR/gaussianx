# Phase-resolved pure boson overlaps

Phase-resolved overlaps and real-time scalar phase evolution for pure bosonic Gaussian states ([Shi, Demler & Cirac, arXiv:1707.05902v1](https://arxiv.org/abs/1707.05902v1), Sec. III B and App. G).

**Main results (CPU, x64):**
- **Analytic controls:** Squeezed harmonic oscillator, bare electron, and atomic Holstein return amplitudes match exact expressions within $2.5\times 10^{-9}$, $5.1\times 10^{-15}$, and $9.8\times 10^{-13}$.
- **Interacting short trajectories ($N=8$):** Holstein ($k=0$) and SSH ($k=0.88$) vacuum injections achieve step convergence within $8.5\times 10^{-8}$, with energy drift and purity defect below $9.4\times 10^{-9}$.

[Implementation](../../src/gaussianx/gaussian/overlap.py) · [Verification tests](../../test/variational/test_overlap.py) · [Short trajectories](injection.csv) · [Longer injection & spectra](SPECTRUM.md) · [Two-time Gram analysis](GRAM.md)

**Quick start (from the `gaussianx` root):**

```sh
python -B -m pytest -q test/variational/test_overlap.py
python -B benchmarks/overlap/injection.py          # checks only
python -B benchmarks/overlap/injection.py --write  # regenerate injection.csv
```

```python
from gaussianx import overlap

# a, b: pure BosonGaussian states; db: b's fixed-frame real-time tangent.
# E: total expectation in b, including any energy offset.
dtheta_b = overlap.phase_rhs(b.Delta_R, b.Gamma_b, db.Delta_R, db.Gamma_b, E)
C = overlap.amplitude(a.Delta_R, a.Gamma_b, b.Delta_R, b.Gamma_b, theta_a, theta_b)
```

Track the real scalar phase $\theta$ alongside the moment state and evaluate the phase rate at **each** integration stage (see [injection.py](injection.py) for an RK4 example). Both angles default to zero in `overlap.amplitude` because first and second moments specify a Gaussian state only up to a global phase. Call `log_amplitude` for the continuous complex logarithm (including unwrapped phases) or when exponentiating would underflow.

See also the [longer injection and signed spectral comparison](SPECTRUM.md) and the [Gram-matrix analysis](GRAM.md), which tests whether the projected return amplitudes arise from a single unitary group alongside harmonic, atomic, and zero-coupling controls.

## Wavefunction and overlap

In [blocked quadratures](../../NOTATION.md), $[x_i,p_j]=2i\delta_{ij}$. Write $\Delta_R=(q,p)$ for the means, $X=\Gamma_{xx}$, $Y=\Gamma_{xp}$, and $K=X^{-1}Y$. Purity gives $K=K^T$ and $\Gamma_{pp}=X^{-1}+KXK$, while the off-diagonal block $Y$ is generally nonsymmetric. Setting $A=X^{-1}-iK$, fixing the undisplaced wavefunction positive at the origin, and applying the Weyl displacement of Eq. (72) yields

$$
\psi(x)=\frac{e^{i\theta}}{\det(2\pi X)^{1/4}}
\exp\left[-\tfrac14(x-q)^T A(x-q)+\tfrac i2 p^T(x-q/2)\right].
$$

Setting $X=I$, $Y=0$, and $\theta=0$ recovers the canonical coherent ket with $\alpha=(q+ip)/2$. For $\langle a|b\rangle$, let $d=q_b-q_a$, $M=(A_a^\ast+A_b)/2$, and $u=(A_b-A_a^\ast)d/4+i(p_b-p_a)/2$. Integrating the product around $(q_a+q_b)/2$ gives

$$
\begin{aligned}
\log\langle a|b\rangle={}& i\left(\theta_b-\theta_a+\tfrac14(q_a^T p_b-p_a^T q_b)\right)
-\tfrac14\sum_{j=a,b}\log\det X_j-\tfrac12\mathcal L(M)\\
&-\tfrac18 d^T M d+\tfrac12 u^T M^{-1}u .
\end{aligned}
$$

The final transpose in $u^T M^{-1} u$ is the ordinary transpose (without complex conjugation). Writing the Cholesky factorization $\mathrm{Re}\thinspace M=LL^T>0$ and diagonalizing the real symmetric matrix $L^{-1}(\mathrm{Im}\thinspace M)L^{-T}$ with eigenvalues $\lambda_j$ gives $\mathcal L=2\sum_j\log L_{jj}+\sum_j\log(1+i\lambda_j)$.

Each factor $1+i\lambda_j$ stays in the right half-plane as $\mathrm{Im}\thinspace M$ turns on, fixing the square-root branch directly from one real symmetric eigendecomposition without trajectory history or a nonsymmetric eigensolver (and avoiding the sign flips of a principal square root of $\det M$). The JVP uses $\mathrm{tr}(M^{-1}\thinspace dM)$ and remains smooth at repeated eigenvalues.

## Scalar equation and Sec. III B

Write $|\psi\rangle=e^{i\theta}|G\rangle$ and project Eq. (69) onto the ket itself (retaining the scalar tangent as in Eqs. (70)–(71)), giving $i\langle\psi|\dot\psi\rangle=E$. Differentiating the normalized wavefunction, terms odd in $x-q$ average to zero and the second moment is $X$, which yields

$$
\dot\theta=i\langle G|\dot G\rangle-E
=\tfrac14\left(p^T\dot q-q^T\dot p-\mathrm{tr}(\dot Y-\dot X K)\right)-E,
\qquad X\dot K=\dot Y-\dot X K.
$$

Substitute $\dot\Delta_R=\sigma h_\Delta$ and $\dot\Gamma_b=\sigma h_b\Gamma_b-\Gamma_b h_b\sigma$ (Eqs. 31, E29). Adding a constant $c$ to the Hamiltonian leaves the moments unchanged while multiplying the evolved ket by $e^{-ict}$. This equation assumes a fixed frame; a time-dependent additional unitary contributes its own gauge connection.

**Relation to the Wei–Norman phase $\theta_0$ of Eqs. (72)–(75).** Let $|G_c\rangle$ have the same covariance, zero displacement, and $\theta=0$. Matching the centered wavefunction to Eq. (72) gives $2\Lambda_1=(I-A)(I+A)^{-1}$ and $e^{i\theta_0}=e^{i\theta}\langle0|G_c\rangle$ (including normalization).

Equation (75) then reads $C=\langle0|\psi\rangle=e^{i\theta_0}\exp[-\alpha^\dagger\alpha/2+\alpha^\dagger\Lambda_1\alpha^*]$. Working in the normalized gauge evolves only $(\Delta_R,\Gamma_b,\theta)$ and omits the auxiliary squeezing matrix of Eq. (73).

## Measured checks (CPU, x64)

- **Free squeezed oscillator ($H=b^\dagger b+1/2$, initial $X=e^{-2r}$, $r=0.55$):** The even-number generating function gives $C(t)=e^{-it/2}/\sqrt{\cosh^2 r-e^{-2it}\sinh^2 r}$ (whose denominator has positive real part). Over $0\le t\le2\pi$ with 640 RK4 steps, the maximum sampled complex error is $2.5\times10^{-9}$; the moments return at $t=2\pi$ while $C(2\pi)=-1$.
- **Bare electron & atomic Holstein:** Bare injection ($g=0,k=0,t_0=1$) follows $C=e^{2it}$ with maximum error $5.1\times10^{-15}$. Atomic Holstein ($t_0=0, g=1, \omega=0.5$) follows $C=\exp[(g/\omega)^2(e^{-i\omega t}-1+i\omega t)]$ with maximum error $9.8\times10^{-13}$.

For the interacting vacuum-injection checks below, we evolve the [LLP fields](../polaron/README.md) (Eqs. 54, 56, 58–59) on $N=8$ sites with $\omega=0.5$, $t_0=g=1$, and zero-point energy subtracted; $k=0.88$ is evaluated as a continuous LLP momentum parameter (off the $N=8$ periodic grid). The CSV records $\theta$ and $C(t)$ separately, and the retarded Green's function uses the complex amplitude directly: $G^R_k(t)=-i\Theta(t)C(t)$ (Eqs. 67–68).

| model | $k$ | $C(1)$ | max step difference | max energy drift | max purity defect |
|---|---:|---:|---:|---:|---:|
| Holstein | 0 | $-0.45580716+0.60842136i$ | 9.9e-9 | 2.5e-10 | 3.4e-10 |
| SSH | 0.88 | $-0.16411121+0.59744839i$ | 8.5e-8 | 9.4e-9 | 6.6e-9 |

**Scope and assumptions.** Maxima use 11 equally spaced samples per run; step difference compares complex amplitudes at 80 and 160 RK4 steps (320 and 640 for the harmonic oscillator), while energy drift and max-entry $|\Gamma_b\sigma\Gamma_b-\sigma|$ use the finer run.

These checks verify RK4 integration convergence of the fixed-frame pure-state Gaussian equations (see [SPECTRUM.md](SPECTRUM.md) and [fig5/README.md](fig5/README.md) for Fig. 5 spectral comparisons). RK4 maintains purity only to integration error, and `overlap.amplitude` assumes pure physical inputs—reading $X$ and $Y$ directly while ignoring the redundant $\Gamma_{pp}$ block—so ill-conditioned $X$ can lose precision.
