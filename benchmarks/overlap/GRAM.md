# Two-time Gram matrices of the injected polaron

[Figure at $N=50$, $Tt_0=100$](gram_N50.pdf) · [refinement table](gram_N50.csv) · [lines and weights](peaks_N50.csv) · [benchmark](gram.py) · [transforms](../../src/vargaussx/observable/spectra.py) · [tests](../../test/variational/test_spectra.py)

**The negative weight of the published injection spectrum is a property of the projected Gaussian trajectory, not of a window, a time step or the ring size.** The matrix of returns $L_{ij}=C(t_j-t_i)$ has negative eigenvalues in all four Fig. 5 cases at every window from $T=12.5$ to $100$; they converge under halving the step and doubling the sampling interval. Three exactly solvable controls have none. Nothing is clipped, shifted or renormalized anywhere.

[Shi, Demler & Cirac, arXiv:1707.05902v1](https://arxiv.org/abs/1707.05902v1), Eqs. (66)–(75) and Fig. 5; $t_0=1$, $\omega_0=0.5$. The cases are HB (Holstein $g=0.5$, $k=0$), HR (Holstein $g=1$, $k=0$), SB (SSH $g=0.5$, $k=0$) and SR (SSH $g=1$, $k=0.88$).

## Two matrices, two spectra

One electron is added to the phonon vacuum and the LLP-frame Gaussian state $|\psi(t)\rangle$, with its [phase](README.md), is stored every $d=0.2/t_0$.

- **Published definition.** $C(t)=\langle\psi(0)|\psi(t)\rangle$ and $A(\omega)=\pi^{-1}\mathrm{Re}\int_0^Te^{i\omega t}C(t)\,dt$. Equivalently one forms the Hermitian Toeplitz matrix $L_{ij}=C(t_j-t_i)$, `spectra.lag_matrix`.
- **Two-time alternative.** The actual Gram matrix $G_{ij}=\langle\psi(t_i)|\psi(t_j)\rangle$ of the stored kets. It is positive semidefinite for any trajectory.

For one time-independent Hamiltonian acting unitarily, $G=L$. `spectra.fejer` gives for either matrix $M$

$$
A_M(\omega)=\frac{d}{2\pi m}\sum_{ij}e^{i\omega(t_j-t_i)}M_{ij},
$$

which for $M=L$ is the published transform with the triangular window $1-|t|/T$ and no damping, and for $M=G$ is $\frac{d}{2\pi m}\|\sum_je^{i\omega t_j}|\psi(t_j)\rangle\|^2\ge0$. **The Gram spectrum is a different observable**: the power spectrum of the variational trajectory. It is kept in separate rows and columns throughout and is not offered as a repaired Fig. 5.

A negative eigenvalue of $L$ certifies, without any Fourier window, that no positive measure has the Fourier coefficients $C(t_j)$ (Bochner). Below, eigenvalues are divided by the number of samples $m$, so that they sum to $C(0)=1$.

## Controls

Run before every injection; the script stops if any bound fails.

| Control | Exact reference | $\max\lvert C-C_{\rm exact}\rvert$ | $\max\lvert G-L\rvert$ | Least eigenvalue of $L$, $/m$ |
|---|---|---:|---:|---:|
| Harmonic: two modes, hopping 0.4, squeezed start | closed form | $2.4\times10^{-9}$ | $1.5\times10^{-9}$ | $-4\times10^{-11}$ |
| Atomic Holstein, $t_0=0$, $S=4$ | Poisson lines | $8.1\times10^{-12}$ | $7\times10^{-14}$ | $-9\times10^{-16}$ |
| Zero coupling, $k=0$ | $e^{2it}$ | $1.6\times10^{-12}$ | $1.8\times10^{-12}$ | $-1\times10^{-13}$ |

In these the Gaussian evolution is exact, $G=L$, and both spectra are nonnegative.

## Injections at $N=50$

Window $T=100$, 501 kets, RK4 step $0.0025$ compared with $0.005$.

| Case | Least eigenvalue of $L$, $/m$ | Sum of negative eigenvalues, $/m$ | $\max\lvert G-L\rvert$ | rms | Least $A_L$ | Negative area of $A_L$ | Least $A_G$ | Step change of $G$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| HB | $-0.0018$ | $-0.0042$ | 0.034 | 0.011 | $-0.017$ | 0.0002 | $+4\times10^{-6}$ | $5\times10^{-8}$ |
| HR | $-0.0088$ | $-0.022$ | 0.125 | 0.046 | $-0.12$ | 0.006 | $+2\times10^{-5}$ | $4\times10^{-8}$ |
| SB | $-0.0098$ | $-0.038$ | 0.132 | 0.045 | $-0.14$ | 0.019 | $+7\times10^{-6}$ | $3\times10^{-7}$ |
| SR | $-0.20$ | $-0.78$ | 1.06 | 0.54 | $-3.1$ | 0.60 | $+9\times10^{-5}$ | $3\times10^{-5}$ |

**Window.** The negative eigen-sum grows with the window and does not saturate by $T=100$:

| Case | $T=12.5$ | 25 | 50 | 100 | 100, $d=0.4$ |
|---|---:|---:|---:|---:|---:|
| HB | $-0.0004$ | $-0.0013$ | $-0.0025$ | $-0.0042$ | $-0.0042$ |
| HR | $-0.0061$ | $-0.0080$ | $-0.012$ | $-0.022$ | $-0.022$ |
| SB | $-0.018$ | $-0.023$ | $-0.027$ | $-0.038$ | $-0.038$ |
| SR | $-0.25$ | $-0.34$ | $-0.52$ | $-0.78$ | $-0.77$ |

The least eigenvalue itself is already present at the shortest window ($-0.196$ for SR at $T=12.5$). Doubling the sampling interval changes the eigenvalues and defects of the first table by less than 1% and the least $A_L$ by up to 11% (HB). At $N=8$ and $T=40$ the same quantities are $-0.0007$, $-0.0066$, $-0.015$, $-0.18$ (least eigenvalue) and $0.014$, $0.135$, $0.113$, $1.07$ (largest defect): ring size does not remove them either.

**For SR, $|G-L|$ exceeds 1**: the overlap of two later states differs from the return over the same lag by more than the norm of either. The trajectory is far from a unitary orbit, and the SR curve is not a spectral function in the sense of a probability density, at any resolution. For HB the defect is 3% and the negative area $2\times10^{-4}$: there the published definition is quantitatively close to a positive measure.

## Lines

Positions agree between the two definitions for the Holstein cases and for SB; weights differ by the size of the defect. Weight is the signed area between the minima flanking a maximum; resolution is $2\pi/T=0.063$.

| Case | Line $\omega/t_0$ | $A_L$ weight | $A_G$ weight |
|---|---:|---:|---:|
| HB | $-2.171$ | 0.741 | 0.751 |
| HB | $-1.65$ | 0.072 | 0.066 |
| HR | $-2.753$ | 0.313 | 0.333 |
| HR | $-2.226$ | 0.314 | 0.294 |
| HR | $-1.696$ | 0.161 | 0.143 |
| HR | $-1.15$ | 0.071 | 0.071 |
| SB | $-2.301$ | 0.701 | 0.708 |
| SB | $-1.572$ | 0.155 | 0.103 |

The spacing of the HR ladder is $0.527$, $0.530$, $0.545$, close to $\omega_0=0.5$. **For SR the two definitions do not share lines**: $A_L$ has its maxima at $-3.48$, $-2.807$, $-2.207/-2.123$, $-1.536$, $-0.869$, with troughs of total area $-0.60$ between them; $A_G$ has them at $-3.398$ (weight 0.196), $-2.72/-2.80$, $-2.05$, $-1.40$. The printed Fig. 5 features match $A_L$, not $A_G$; see [the window comparison](fig5/README.md#an-undamped-long-window).

## Limits

- **Unresolved cutoffs.** $T=100$ resolves $0.063$; the negative eigen-sum is still growing with $T$; frequencies beyond $\pi/d=15.7$ are aliased (the comparison at $d=0.4$ changes the eigenvalues by less than 1%).
- Sizes other than 8 and 50 were not run. The step was varied only between $0.005$ and $0.0025$.
- This quantifies the Gaussian projection, not the exact spectral function of either model. No tangent-space (linear-response) spectrum was computed.

## Reproduce

```sh
python -B -m pytest -q test/variational/test_spectra.py
python -B -m benchmarks.overlap.gram                                   # controls and N=8, T=40: a few minutes
python -B -m benchmarks.overlap.gram --n 50 --duration 100 --output "$run"   # 61 minutes on a cluster node
python -B -m benchmarks.overlap.gram --n 50 --duration 100 --output "$run" --replot
```

`$run` receives `gram_N50.csv`, `peaks_N50.csv`, the figure and the plotted curves; the first three are stored here. The stored tables predate the compiled JAX selection of maxima in `lines`, which replaced `scipy.signal.find_peaks`, and have not been regenerated. On the four $N=8$, $Tt_0=20$ injections both give the same 218 lines, with equal positions, heights and widths and weights equal to $6\times10^{-14}$ relative. A flat maximum, which SciPy would report at its midpoint, is not a line; none occurs in these spectra.
