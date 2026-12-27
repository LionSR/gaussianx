# Overlap of two Gaussian states with their phases

The means and the covariance of a pure Gaussian state leave its phase open. The spectrum of an electron that is added to a system follows from the overlap $C(t) = \langle \psi(0) \vert \psi(t) \rangle$, which contains this phase. So the phase $\theta$ of the state is followed as one further real number. This page derives the overlap and the equation of motion of $\theta$, and compares them with Sec. III B of [Shi, Demler and Cirac, arXiv:1707.05902v1](https://arxiv.org/abs/1707.05902v1).

The functions are in [`gaussianx.gaussian.overlap`](../../src/gaussianx/gaussian/overlap.py). A state with its phase is a `vqs.BosonKet`:

```python
from gaussianx import driver, operator, vqs

H = operator.Polaron(k=0.0, g=0.5)
start = vqs.BosonKet(vqs.BosonGaussian.vacuum(50))
_, C = driver.RealTime(H, start, dt=0.005).trajectory(2000, lambda ket, H, initial: initial.overlap(ket), stride=10)
```

Applications: [Fig. 5 of this paper](fig5/README.md), and [overlaps of the states at two times](GRAM.md), which show how far the Gaussian states move like exact ones.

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

## Equation of motion of the phase, and Sec. III B

Write $|\psi\rangle=e^{i\theta}|G\rangle$ and project Eq. (69) onto the ket itself (retaining the scalar tangent as in Eqs. (70)–(71)), giving $i\langle\psi|\dot\psi\rangle=E$. Differentiating the normalized wavefunction, terms odd in $x-q$ average to zero and the second moment is $X$, which yields

$$
\dot\theta=i\langle G|\dot G\rangle-E
=\tfrac14\left(p^T\dot q-q^T\dot p-\mathrm{tr}(\dot Y-\dot X K)\right)-E,
\qquad X\dot K=\dot Y-\dot X K.
$$

Substitute $\dot\Delta_R=\sigma h_\Delta$ and $\dot\Gamma_b=\sigma h_b\Gamma_b-\Gamma_b h_b\sigma$ (Eqs. 31, E29). Adding a constant $c$ to the Hamiltonian leaves the moments unchanged while multiplying the evolved ket by $e^{-ict}$. This equation assumes a fixed frame; a time-dependent additional unitary contributes its own gauge connection.

**Relation to the Wei–Norman phase $\theta_0$ of Eqs. (72)–(75).** Let $|G_c\rangle$ have the same covariance, zero displacement, and $\theta=0$. Matching the centered wavefunction to Eq. (72) gives $2\Lambda_1=(I-A)(I+A)^{-1}$ and $e^{i\theta_0}=e^{i\theta}\langle0|G_c\rangle$ (including normalization).

Equation (75) then reads $C=\langle0|\psi\rangle=e^{i\theta_0}\exp[-\alpha^\dagger\alpha/2+\alpha^\dagger\Lambda_1\alpha^*]$. Working in the normalized gauge evolves only $(\Delta_R,\Gamma_b,\theta)$ and omits the auxiliary squeezing matrix of Eq. (73).

## Checks

[`test_overlap.py`](../../test/variational/test_overlap.py) compares the overlap with a numerical integral over the positions and with the overlap of coherent states, and follows the phase of a determinant beyond $\pi$. The equation of motion is tested with a squeezed oscillator, whose overlap $C(t) = e^{-it/2} / \sqrt{\cosh^2 r - e^{-2it} \sinh^2 r}$ for $H = b^\dagger b + 1/2$ is $-1$ after one period, and with a general quadratic Hamiltonian, which must not change the overlap of two states. [`test_polaron.py`](../../test/variational/test_polaron.py) compares a whole evolution with the exact $C(t)$ of the Holstein model without hopping.
