# Vacuum injection to $Tt_0=40$

Long-time ($Tt_0=40$) vacuum-injection spectral functions $A(\omega)=-\mathrm{Im}\thinspace G^R_{T,\eta}(\omega)/\pi$ comparing coherent and squeezed LLP Gaussian trajectories at strong coupling ($t_0=g=1, \omega_0=0.5$, $N=8$ with $N=12$ checks), based on [Shi, Demler & Cirac, arXiv:1707.05902v1](https://arxiv.org/abs/1707.05902v1) (Sec. III B, Eqs. 66–75, Fig. 5).

**Main results:**
- **Numerical convergence & controls:** Halving the RK4 step ($h=0.005\to 0.0025$) converges $A(\omega)$ within $5.62\times 10^{-7}$, and analytic bare, atomic, and passive-mixer controls match closed-form return amplitudes to $\le 3.1\times 10^{-10}$.
- **Positivity failure of projected dynamics:** All four interacting trajectories yield negative minima under a positivity-preserving Fejér triangular window; at $N=8$ ($\eta=0.15$), squeezed SSH has unit signed area and `0.145` negative spectral weight (`0.149` at $N=12$).

**Quick start:** `python -B benchmarks/overlap/spectrum.py --write` (see [Reproduce](#reproduce) for environment flags).

[Figure](spectrum.pdf) · [Six run summaries](spectrum.csv) · [Benchmark](spectrum.py) · [Causal transform](../../src/gaussianx/observable/spectra.py) · [Tests](../../test/variational/test_spectra.py) · [Comparison with Fig. 5](fig5/README.md) for $N=50$ ([aligned plots](fig5/comparison.pdf))

## Injected state

Following [Shi, Demler & Cirac, arXiv:1707.05902v1](https://arxiv.org/abs/1707.05902v1) (Sec. III B, Eqs. 66–75, Fig. 5), one bare electron is added to the electron and **phonon vacuum**. In the fixed LLP sector, the phonons start at $\Delta_R=0$, $\Gamma_b=I$, and scalar phase zero, with zero pre-injection energy. The [LLP Hamiltonian](../polaron/README.md) subtracts phonon zero-point energy, uses hopping $-t_0$, and yields bare post-injection expectation $-2t_0\cos k$ directly (with zero phase subtraction, ground-state pre-optimization, or chemical-potential shift).

Parameters are $\hbar=1$, $t_0=g=1$, and $\omega_0=0.5$: Holstein at $k=0$ (initial energy $-2$) and SSH at $k=0.88$ radians (initial energy $-1.27430229$, evaluated as a continuous LLP momentum parameter off the periodic grid $q=2\pi j/N$). Whereas published Fig. 5 compares couplings (and $k$ values for SSH) at $N=50$, this benchmark fixes strong coupling ($g=1$) and compares coherent versus squeezed manifolds at $N=8$ (with $N=12$ checks) on separate axis ranges; see [fig5/README.md](fig5/README.md) for the $N=50$ comparison.

Both evolutions run `driver.RealTime.trajectory` with `vqs.BosonKet`, propagating the [normalized wavefunction phase](README.md) at every RK4 stage from the undisplaced, unsqueezed phonon vacuum:
- **Coherent (`BosonKet(Coherent(Delta_R))`):** Represents $\Gamma_b=I$ implicitly, storing only displacement and phase; one `value_and_grad` supplies energy and velocity, and overlaps cost $O(N)$ without matrix factorization.
- **Squeezed:** Evolves the full pure covariance matrix; the fluctuation occupation $(\mathrm{tr}\thinspace\Gamma_b-2N)/4$ reaches maxima of 1.20 (Holstein) and 6.91 (SSH) at $N=8$.

## Sign, resolution and checks

The transform operates on the complex return amplitude $C(t)=\langle 0|\psi(t)\rangle$ directly in the retarded convention $G^R(t)=-i\Theta(t)C(t)$ with positive Fourier exponent:

$$
G^R_{T,\eta}(\omega)=-i\int_0^T e^{(i\omega-\eta)t} C(t)\thinspace dt,
\qquad A(\omega)=-\mathrm{Im}\thinspace G^R_{T,\eta}(\omega)/\pi .
$$

~~~python
import jax.numpy as jnp
from gaussianx import spectra

# Pass the raw complex amplitude C on [0, T] (without the -i factor); enable x64.
omega, G = spectra.retarded(C, 0.02, eta=0.15, n_fft=32768)
A = -G.imag / jnp.pi
~~~

Time is in $1/t_0$, angular frequency and damping in $t_0$, and $A$ in $1/t_0$. An unscaled inverse FFT sums the trapezoidal rule with **both endpoints halved** before zero-padding. At sample spacing $d=0.02$, the Nyquist frequency is $\pi/d=157.08$, and zero-padding interpolates onto bin spacing $2\pi/(32768d)=0.00959$.

An undamped single line gives a sinc with first zeros at $\pm\pi/T$ (full central width $0.157$). For $C=e^{-iEt}$ with $z=\omega-E+i\eta$, the continuous integral is $(1-e^{izT})/z$, approaching a Lorentzian centered at $E$ with FWHM $2\eta=0.30$ as $T\to\infty$. Here $\eta=0.15$ serves as a numerical broadening regulator; its endpoint factor is $e^{-6}$, bounding the omitted tail integral by $e^{-6}/(\pi\eta)=0.00527$ in $A$ whenever $|C|\le 1$ beyond $T$.

- **Bare & atomic Holstein:** Bare injection ($g=0, k=0$) gives $C=e^{2it}$ (line at $-2$). Atomic Holstein ($t_0=0$, energy unit retained, $S=(g/\omega_0)^2=4$) has lines at $(n-S)\omega_0$ with Poisson weights $e^{-S}S^n/n!$ (lowest energy $-2$, initial expectation zero; reference summed over $n=0,\ldots,39$).
  Max complex $C$ errors are $4.2\times10^{-12}$ and $2.5\times10^{-11}$; on $|\omega|\le 8$, max complex $G$ errors against finite-window sums are 0.000334 and 0.000267, and max $A$ discrepancies from infinite-time broadening are 0.00518 and 0.00052.
- **Independent passive mixer:** Two unit-frequency modes with number-conserving hopping $+0.4$ (including zero-point energy **1** in `Harmonic`) start with only mode 1 excited, giving single-particle return $u=e^{-it}\cos(0.4t)$ and $n$-quantum return $u^n$ times the common phase.
  Coherent $\alpha=0.6+0.4i$ gives $C=e^{-it}\exp[|\alpha|^2(u-1)]$ (energy 1.52) and squeezed vacuum $r=0.55$ gives $C=e^{-it}/\sqrt{\cosh^2 r-u^2\sinh^2 r}$ (energy $1+\sinh^2 r=1.33425928$); max complex errors are $1.6\times10^{-11}$ and $3.1\times10^{-10}$, validating nonvacuum survival amplitudes independently of Eq. (68).
- **Spectral moments:** Discrete orthogonality guarantees $\Delta\omega\sum A=\mathrm{Re}\thinspace C(0)=1$ (checked to $2\times10^{-13}$), while the signed area on $|\omega|\le8$ is 0.969–0.988. To test the dynamics directly before broadening, we check $iC'(0)=E_{\mathrm{initial}}$ and $-C''(0)=E_{\mathrm{initial}}^2+V$, where the one-phonon norm squared is $V=g^2$ (Holstein) and $4g^2\langle[\sin(k-q)-\sin k]^2\rangle_q=g^2(2+4\sin^2 k)$ (SSH); sixth-order centered differences with $C(-t)=C(t)^*$ match within $5\times10^{-7}$ and $1.8\times10^{-5}$.

## Convergence and the positivity failure

Table entries report maximum changes at $N=8$. Step refinement halves $h=0.005$ to $0.0025$ at fixed $d$ ($C$ over all 2,001 samples, $A$ over $|\omega|\le8$); the shorter run truncates at $T=30$. Negative weight integrates $\max(-A,0)$ over the full Nyquist interval on the unmodified spectrum.

| model, manifold | step $C$ | step $A$ | shorter $A$ | min $A$ | negative weight | min triangular $A$ |
|---|---:|---:|---:|---:|---:|---:|
| Holstein coherent | 2.09e-9 | 1.47e-10 | 0.00698 | 3.87e-6 | 0 | −0.00894 |
| Holstein squeezed | 9.66e-9 | 1.13e-9 | 0.00647 | 4.45e-6 | 0 | −0.0197 |
| SSH coherent | 7.05e-8 | 3.09e-9 | 0.0129 | −0.0504 | 0.0271 | −0.184 |
| SSH squeezed | 2.15e-5 | 5.62e-7 | 0.00531 | −0.389 | 0.145 | −1.127 |

Decimating to $d=0.04$ shifts $A$ by at most $5.5\times10^{-6}$, while reducing $\eta$ to 0.10 shifts it by 0.24–0.70. Increasing $N=8$ to 12 in the squeezed runs shifts $A$ by up to 0.0259 (Holstein) and 0.0358 (SSH), bringing SSH negative weight to 0.149. Peak heights depend strongly on the window; in `spectrum.csv`, `max_bin` records the frequency of the tallest sampled bin (distinct from the ground-state energy).

**Fejér (triangular) positivity test.** Because a hard cutoff at $T$ can introduce negative sidelobes, we also apply the undamped ($\eta=0$) triangular window $1-t/T$. Each exact unit-weight line contributes

$$
\frac{d}{2\pi M}\left|\sum_{j=0}^{M-1} e^{i(\omega-E)jd}\right|^2,\qquad M=T/d,
$$

which is nonnegative even off-grid. Both passive controls pass, whereas all four interacting projected estimates become negative under this window even when damping hides the negativity. Because nonlinear projected TDVP dynamics can break stationarity and positive definiteness of $C(t)$, time-step convergence and energy conservation coexist with negative spectral weight; all curves remain unclipped and unrenormalized.

**Integrator stability.** On the fine runs, max energy drift is $4.32\times10^{-8}$, max entrywise purity defect $|\Gamma_b\sigma\Gamma_b-\sigma|$ is $6.03\times10^{-8}$, and min sampled covariance eigenvalue is 0.0511.

Squeezed SSH is the stiffest trajectory: an $N=8$ pilot at $h=0.01$ drifts by $3.37\times10^{-5}$ by $T=32$ (purity defect $1.87\times10^{-5}$), and at $T=40$ the two finer steps differ by up to $9.75\times10^{-5}$ radians in unwrapped phase. RK4 maintains purity solely via step-size control, with zero projection or repair.

## A phase-independent test before Fourier transformation

Comparing the two-time Gram matrix $G_{ij}=\langle\psi(t_i)|\psi(t_j)\rangle$ with the Hermitian Toeplitz lag matrix $L_{ij}=C(t_j-t_i)$ assembled **solely from returns to the initial state** isolates the violation before any transform.

Unitary evolution under one time-independent Hamiltonian implies $G=L$ and $L\succeq0$. While $G$ is positive semidefinite by construction, $L$ has negative eigenvalues across every window and step tested at $N=8$ and $N=50$, invariant under scalar ket rephasing and Fourier windowing; see the [Gram-matrix analysis](GRAM.md) for controls, refinement tables, and the separate two-time spectrum.

## Reproduce

From the `gaussianx` root with package and figure dependencies installed:

~~~sh
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
python -B -m pytest -q test/variational/test_spectra.py
python -B benchmarks/overlap/spectrum.py --write  # omit --write for checks only
~~~

Benchmarked on an Apple M5 CPU with Python 3.14.10 and JAX 0.12.1 in float64 (8,000 and 16,000 RK4 steps per interacting pair). On a shared host, warmed fine trajectories took ~0.01 s (displacement-only), 2.6 s (squeezed $N=8$), and 6.2 s (squeezed SSH $N=12$), with full replay taking ~45 s.

Replacing an explicit fixed covariance with the displacement-only representation shifts all tabulated values by less than $10^{-13}$. Each scan step records one complex amplitude and five real diagnostics (omitting covariance history), and the Gaussian bosonic evolution runs without Fock-space truncation.
