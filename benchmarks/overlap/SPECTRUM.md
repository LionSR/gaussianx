# Vacuum injection to $Tt_0=40$

[Figure](spectrum.pdf) · [Six run summaries](spectrum.csv) · [Benchmark](spectrum.py) · [Causal transform](../../src/flowngs/observable/spectra.py) · [Tests](../../test/variational/test_spectra.py)

**The trajectories reach $T=40$; the spectra are not all positive.** At $N=8$ the squeezed SSH calculation has unit signed area but 0.145 negative weight. Refining the step, changing size and testing a window that preserves positivity for exact dynamics do not explain this away. The curves are signed variational estimates, not measured excitation probabilities.

For a separate [comparison at all four published parameters, $N=50$](fig5/README.md), see the [aligned plots](fig5/comparison.pdf).

## What was injected?

[Shi, Demler & Cirac, arXiv:1707.05902v1](https://arxiv.org/abs/1707.05902v1), Sec. III B, Eqs. (66)–(75) and Fig. 5: add one bare electron to the electron and **phonon vacuum**. In the fixed LLP sector this starts the phonons at $\Delta_R=0$, $\Gamma_b=I$, scalar phase zero. The initial no-electron energy is zero. The [LLP Hamiltonian](../polaron/README.md) excludes phonon zero point, uses hopping $-t_0$ and has post-injection expectation $-2t_0\cos k$, **not** the dressed ground energy. No phase subtraction, ground-state optimization or chemical potential shift.

Here $\hbar=1$, $t_0=g=1$, $\omega_0=0.5$. Holstein: $k=0$, initial energy $-2$. SSH: $k=0.88$ radians, initial energy $-1.27430229$. The latter is a continuous LLP parameter, not a periodic momentum of either grid ($q=2\pi j/N$). We use the strong-coupling parameters only. Fig. 5 compares **couplings** (and different $k$ for SSH) at $N=50$; our figure compares **manifolds** at $N=8$, with separate axis ranges. Neither $N=8$ nor the $N=12$ check establishes the published curves or a thermodynamic limit.

Both evolutions use `driver.RealTime.trajectory` and `vqs.BosonKet` with the [normalized wavefunction phase](README.md) evolved at every RK4 stage. `BosonKet(Coherent(Delta_R))` represents $\Gamma_b=I$ implicitly, storing only the displacement and phase. A single `value_and_grad` supplies the energy and velocity. Coherent overlaps cost $O(N)$ without any matrix factorization. Squeezed allows the full pure covariance to evolve. Neither starts with a displaced or squeezed cloud. The maximum number in fluctuations, $(\mathrm{tr}\,\Gamma_b-2N)/4$, reaches 1.20 and 6.91 respectively for squeezed Holstein and SSH at $N=8$.

## Sign, resolution and checks

Use $C(t)=\langle 0|\psi(t)\rangle$, not its conjugate, real part, or squared modulus. The retarded convention is $G^R(t)=-i\Theta(t)C(t)$, with positive Fourier exponent:

$$
G^R_{T,\eta}(\omega)=-i\int_0^T e^{(i\omega-\eta)t} C(t)\,dt,
\qquad A(\omega)=-\mathrm{Im}\,G^R_{T,\eta}(\omega)/\pi .
$$

~~~python
import jax.numpy as jnp
from flowngs import spectra

# C includes t=0 and T, not the -i factor. Use x64.
omega, G = spectra.retarded(C, 0.02, eta=0.15, n_fft=32768)
A = -G.imag / jnp.pi
~~~

Time is in $1/t_0$, angular frequency and damping in $t_0$, and $A$ in $1/t_0$. An unscaled inverse FFT sums the trapezoid with **both endpoints halved** before padding. At sample spacing $d=0.02$ the Nyquist bound is $\pi/d=157.08$; padded spacing is $2\pi/(32768d)=0.00959$. This is interpolation. An undamped single line gives a sinc with first zeros at $\pm\pi/T$, full central width $0.157$. For $C=e^{-iEt}$, $z=\omega-E+i\eta$, the continuous result is $(1-e^{izT})/z$. Infinite time gives a Lorentzian centered at $E$ with FWHM $2\eta=0.30$. Our $\eta=0.15$ is a numerical choice, not a lifetime or a fit. The endpoint factor is $e^{-6}$; assuming $|C|\le 1$ beyond $T$, the omitted integral contributes at most $e^{-6}/(\pi\eta)=0.00527$ to $A$.

* **Bare:** $g=0$, $k=0$, $C=e^{2it}$, line at $-2$. **Atomic Holstein:** set hopping to zero, retain the original energy unit. With $S=(g/\omega_0)^2=4$, the lines are at $(n-S)\omega_0$ with Poisson weights $e^{-S}S^n/n!$. Thus the lowest energy is $-2$ but the initial expectation is zero. Summing $n=0,\ldots,39$ gives independent references. Maximum complex $C$ errors were $4.2\times10^{-12}$ and $2.5\times10^{-11}$. On $|\omega|\le 8$, maximum complex $G$ errors against the continuous finite-window sums were 0.000334 and 0.000267; maximum $A$ discrepancies from infinite-time broadening were 0.00518 and 0.00052.
* **Independent passive mixer:** two unit-frequency modes with number-conserving hopping $+0.4$, including zero point **1** in `Harmonic`. Only mode 1 starts excited. Its single-particle return is $u=e^{-it}\cos(0.4t)$; an $n$-quantum component returns with $u^n$ apart from the common phase. Coherent $\alpha=0.6+0.4i$ gives $C=e^{-it}\exp[|\alpha|^2(u-1)]$, energy 1.52. Squeezed vacuum $r=0.55$ gives $C=e^{-it}/\sqrt{\cosh^2 r-u^2\sinh^2 r}$, energy $1+\sinh^2 r=1.33425928$. Maximum complex errors: $1.6\times10^{-11}$ and $3.1\times10^{-10}$. These are nonvacuum survival tests, not Eq. (68) injections.
* **Moments:** the periodic grid sum $\Delta\omega\sum A=\mathrm{Re}\,C(0)=1$ by discrete orthogonality (checked to $2\times10^{-13}$). This alone cannot validate the dynamics. The signed band area on $|\omega|\le8$ is only 0.969–0.988. Check higher moments **before** broadening: $iC'(0)=E_{\mathrm{initial}}$, $-C''(0)=E_{\mathrm{initial}}^2+V$. Acting once on vacuum gives one-phonon norm squared $V=g^2$ for Holstein and $4g^2\langle[\sin(k-q)-\sin k]^2\rangle_q=g^2(2+4\sin^2 k)$ for SSH. Sixth-order centered differences with $C(-t)=C(t)^*$ give errors below $5\times10^{-7}$ and $1.8\times10^{-5}$.

## Convergence and the positivity failure

Maximum changes at $N=8$. Step halves $h=0.005$ to $0.0025$ at fixed $d$; $C$ uses all 2,001 samples, spectral differences use $|\omega|\le8$. The shorter run is the prefix ending at 30. Negative weight integrates $\max(-A,0)$ over the full Nyquist interval without modifying the plotted spectrum.

| model, manifold | step $C$ | step $A$ | shorter $A$ | min $A$ | negative weight | min triangular $A$ |
|---|---:|---:|---:|---:|---:|---:|
| Holstein coherent | 2.09e-9 | 1.47e-10 | 0.00698 | 3.87e-6 | 0 | −0.00894 |
| Holstein squeezed | 9.66e-9 | 1.13e-9 | 0.00647 | 4.45e-6 | 0 | −0.0197 |
| SSH coherent | 7.05e-8 | 3.09e-9 | 0.0129 | −0.0504 | 0.0271 | −0.184 |
| SSH squeezed | 2.15e-5 | 5.62e-7 | 0.00531 | −0.389 | 0.145 | −1.127 |

Decimating to $d=0.04$ changes $A$ by at most $5.5\times10^{-6}$; reducing $\eta$ to 0.10 changes it by 0.24–0.70. Changing $N=8$ to 12 in the squeezed runs changes $A$ by up to 0.0259 (Holstein) and 0.0358 (SSH); SSH negative weight is then 0.149. Peak heights depend strongly on the window. The CSV's `max_bin` is the frequency at the largest sampled value, not a ground energy.

**Why test another window?** A hard cutoff can give negative sidelobes. Instead multiply by $1-t/T$ at $\eta=0$. Each exact unit-weight line contributes

$$
\frac{d}{2\pi M}\left|\sum_{j=0}^{M-1} e^{i(\omega-E)jd}\right|^2,\qquad M=T/d,
$$

which is nonnegative even off-grid. Both passive controls pass. All four interacting estimates violate this test, even when damping masks the violation. Nonlinear projected evolution need not generate a positive-definite stationary correlation. Step agreement and conservation cannot certify an exact spectral measure; no negative weight was clipped or renormalized.

Fine-run maximum energy drift was $4.32\times10^{-8}$ and maximum entrywise purity defect $|\Gamma_b\sigma\Gamma_b-\sigma|$ was $6.03\times10^{-8}$. Minimum sampled covariance eigenvalue: 0.0511. The SSH squeezed trajectory is the most sensitive: the $N=8$ pilot with $h=0.01$ already drifted by $3.37\times10^{-5}$ at $T=32$ (purity defect $1.87\times10^{-5}$). At $T=40$ the two finer steps differ by up to $9.75\times10^{-5}$ radians in unwrapped phase. RK4 does not enforce purity; no repair or continuation past failure is used.

## A phase-independent test before Fourier transformation

[Four-time calculation](stationarity.py) · run `python -B benchmarks/overlap/stationarity.py`. Choose $t_i=0,0.08,0.16,0.24$ in units of $1/t_0$. Compare the actual Gram matrix $G_{ij}=\langle\psi(t_i)|\psi(t_j)\rangle$ with the Hermitian Toeplitz matrix $L_{ij}=C(t_j-t_i)$ assembled **only from the returns to the initial state**, with $C(-t)=C(t)^*$. One common time-independent Hamiltonian generating a unitary group on these states would imply $G=L$. The nonlinear variational trajectory need not obey that identity.

For any positive semidefinite matrix $M$ the Schur product $M\circ M^*$ (entrywise squared modulus) is also positive semidefinite. Equivalently, if $M$ is a Gram matrix, this product is the Gram matrix of vectorized pure-state projectors. Therefore $q(M)=v^\mathsf{T} |M|^{\circ 2}v$ must be nonnegative for $v=(1,-3,3,-1)^\mathsf{T}$, regardless of scalar phases. This tests a necessary condition, not sufficiency.

| Projected evolution | $q(G)$ | $q(L)$ | $\max \lvert G_{ij}-L_{ij}\rvert$ |
|---|---:|---:|---:|
| Passive two-mode squeezed control | +0.000549 | +0.000549 | $8.2\times10^{-12}$ |
| SSH $g=1,k=0.88,N=8$ | +0.006211 | −0.002297 | 0.006866 |
| SSH $g=1,k=0.88,N=50$ | +0.006211 | −0.002297 | 0.006866 |

The SSH values coincide to the digits shown. Halving the RK4 step from 0.005 to 0.0025 changes either SSH score by less than $3.6\times10^{-9}$. Thus the returns already violate a necessary condition for a positive stationary spectral measure at these early times. Neither changing a scalar ket phase nor changing a Fourier window can remove that violation in the data. A power spectrum constructed from $G$ instead would be a different, two-time quantity. This result is about the variational approximation, not the exact SSH spectrum.

## Reproduce

From the FlowNGS root with the package and figure dependencies installed:

~~~sh
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
python -B -m pytest -q test/variational/test_spectra.py
python -B benchmarks/overlap/spectrum.py --write  # omit --write for checks only
~~~

CPU, Apple M5, Python 3.14.10, JAX 0.12.1, x64. Each interacting pair uses 8,000 and 16,000 RK4 steps. On a shared machine, a warmed fine trajectory took about 0.01 s for the displacement-only ket, 2.6 s for a squeezed ket ($N=8$), and 6.2 s for squeezed SSH at $N=12$. The full replay including compilation, controls and figure took about 45 seconds. Replacing the explicit fixed covariance with the displacement-only representation changed all tabulated quantities by less than $10^{-13}$. The scan records one complex and five real scalars per sample, not the covariance history. No Fock truncation in the evolution.
