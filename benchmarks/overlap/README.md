# Phase-resolved pure boson overlaps

[Implementation](../../src/gaussianx/gaussian/overlap.py) · [checks](../../test/variational/test_overlap.py) · [short trajectories](injection.csv) · [Shi, Demler & Cirac, arXiv:1707.05902v1](https://arxiv.org/abs/1707.05902v1), Sec. III B and App. G

From the gaussianx root with the package installed:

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

Keep the real scalar $\theta$ alongside the moment state, evaluating the rates together at **each** integration stage. See [injection.py](injection.py) for an RK4 example. Both angles default to zero in the overlap; they cannot be inferred from the moments. Use `log_amplitude` for the continuous complex logarithm (including unwrapped phases) or when exponentiating would underflow.

See also the [longer injection and signed spectral comparison](SPECTRUM.md). The [Gram-matrix analysis](GRAM.md) tests whether those returns can come from one unitary group, with harmonic, atomic and zero-coupling controls.

## Wavefunction and overlap

In [blocked quadratures](../../NOTATION.md), $[x_i,p_j]=2i\delta_{ij}$. Write $\Delta_R=(q,p)$ for the means, $X=\Gamma_{xx}$, $Y=\Gamma_{xp}$, $K=X^{-1}Y$. Purity gives $K=K^T$ and $\Gamma_{pp}=X^{-1}+KXK$; **$Y$ need not be symmetric**. With $A=X^{-1}-iK$, fix the undisplaced wavefunction positive at the origin and use the Weyl displacement of Eq. (72):

$$
\psi(x)=\frac{e^{i\theta}}{\det(2\pi X)^{1/4}}
\exp\left[-\tfrac14(x-q)^T A(x-q)+\tfrac i2 p^T(x-q/2)\right].
$$

Thus $X=I,Y=0,\theta=0$ gives the canonical coherent ket with $\alpha=(q+ip)/2$. For $\langle a|b\rangle$ set $d=q_b-q_a$, $M=(A_a^*+A_b)/2$, $u=(A_b-A_a^*)d/4+i(p_b-p_a)/2$. Integrating the product about $(q_a+q_b)/2$ gives

$$
\begin{aligned}
\log\langle a|b\rangle={}& i\left(\theta_b-\theta_a+\tfrac14(q_a^T p_b-p_a^T q_b)\right)
-\tfrac14\sum_{j=a,b}\log\det X_j-\tfrac12\mathcal L(M)\\
&-\tfrac18 d^T M d+\tfrac12 u^T M^{-1}u .
\end{aligned}
$$

The last transpose is **not** an adjoint. For $\mathrm{Re}\,M=LL^T>0$, diagonalize the real symmetric $L^{-1}(\mathrm{Im}\,M)L^{-T}$ with eigenvalues $\lambda_j$. Then $\mathcal L=2\sum_j\log L_{jj}+\sum_j\log(1+i\lambda_j)$. Each factor stays in the right half-plane as the imaginary part is turned on. Taking a principal square root of the *product* instead can flip the sign. No trajectory history or nonsymmetric eigensolver is required. The JVP uses $\mathrm{tr}(M^{-1}dM)$ even at repeated eigenvalues.

## Scalar equation and Sec. III B

Write $|\psi\rangle=e^{i\theta}|G\rangle$. Project Eq. (69) onto the ket itself (the scalar tangent is retained in Eqs. (70)–(71)): $i\langle\psi|\dot\psi\rangle=E$. Differentiating the normalized wavefunction, terms odd in $x-q$ average to zero; its second moment is $X$. Hence

$$
\dot\theta=i\langle G|\dot G\rangle-E
=\tfrac14\left(p^T\dot q-q^T\dot p-\mathrm{tr}(\dot Y-\dot X K)\right)-E,
\qquad X\dot K=\dot Y-\dot X K.
$$

Use $\dot\Delta_R=\sigma h_\Delta$ and $\dot\Gamma_b=\sigma h_b\Gamma_b-\Gamma_b h_b\sigma$ (31, E29). Adding a constant $c$ to the Hamiltonian leaves the moments unchanged but multiplies the evolved ket by $e^{-ict}$. The formula assumes a fixed frame; a time-dependent additional unitary would contribute its own connection.

This $\theta$ is **not** the Wei–Norman $\theta_0$ of Eqs. (72)–(75). Let $|G_c\rangle$ have the same covariance, zero displacement and zero scalar phase. Matching the centered wavefunction to Eq. (72) gives $2\Lambda_1=(I-A)(I+A)^{-1}$ and $e^{i\theta_0}=e^{i\theta}\langle0|G_c\rangle$ (the latter includes normalization). Thus Eq. (75) uses $C=\langle0|\psi\rangle=e^{i\theta_0}\exp[-\alpha^\dagger\alpha/2+\alpha^\dagger\Lambda_1\alpha^*]$. The normalized gauge avoids evolving a second squeezing matrix via (73).

## Measured checks (CPU, x64)

* Free oscillator $H=b^\dagger b+1/2$, initial squeezed vacuum $X=e^{-2r},r=0.55$. The even-number generating function gives $C(t)=e^{-it/2}/\sqrt{\cosh^2 r-e^{-2it}\sinh^2 r}$ (this single denominator has positive real part). Over $0\le t\le2\pi$ with 640 RK4 steps, maximum sampled complex error was $2.5\times10^{-9}$. The moments return but $C(2\pi)=-1$.
* Bare injection $g=0,k=0,t_0=1$: $C=e^{2it}$, maximum error $5.1\times10^{-15}$. Atomic Holstein $t_0=0$: completing the oscillator square gives $C=\exp[(g/\omega)^2(e^{-i\omega t}-1+i\omega t)]$, error $9.8\times10^{-13}$ for $g=1,\omega=0.5$.

[LLP fields](../polaron/README.md) (54, 56, 58–59), vacuum injection, $N=8$, $\omega=0.5$, no phonon zero point. For the two interacting runs $t_0=g=1$; $k=0.88$ is a continuous LLP parameter, not on this finite periodic grid. The CSV records $\theta$ and $C$ separately; the retarded function is $G^R_k(t)=-i\Theta(t)C(t)$ (67–68), not $|C|^2$.

| model | $k$ | $C(1)$ | max step difference | max energy drift | max purity defect |
|---|---:|---:|---:|---:|---:|
| Holstein | 0 | $-0.45580716+0.60842136i$ | 9.9e-9 | 2.5e-10 | 3.4e-10 |
| SSH | 0.88 | $-0.16411121+0.59744839i$ | 8.5e-8 | 9.4e-9 | 6.6e-9 |

Maxima use 11 equally spaced samples per run. Step difference compares complex amplitudes at 80 vs 160 steps (oscillator: 320 vs 640); drift and max-entry $|\Gamma_b\sigma\Gamma_b-\sigma|$ use the finer run. These are integration checks, **not** errors against exact interacting dynamics or a reproduction of Fig. 5 spectra. RK4 does not enforce purity. The dense overlap assumes pure physical inputs and does not check or repair them; it ignores the redundant $pp$ block. Ill-conditioned $X$ can lose precision. No mixed-state fidelity or moving-frame dynamics is implied.
