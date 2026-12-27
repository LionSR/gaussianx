# Two-time Gram matrices of the injected polaron

Gram-matrix analysis of the projected Gaussian LLP vacuum-injection trajectories of [Shi, Demler & Cirac, arXiv:1707.05902v1](https://arxiv.org/abs/1707.05902v1) (Eqs. 66–75, Fig. 5; $t_0=1$, $\omega_0=0.5$) across all four cases: HB (Holstein $g=0.5, k=0$), HR (Holstein $g=1, k=0$), SB (SSH $g=0.5, k=0$), and SR (SSH $g=1, k=0.88$).

**Main results:**
- **Intrinsic positivity violation:** The return-amplitude Toeplitz matrix $L_{ij}=C(t_j-t_i)$ has negative eigenvalues in all four Fig. 5 cases across every window $T\in[12.5, 100]$ at both $N=8$ and $N=50$, converging under step halving and sample-interval doubling.
- **Exact controls pass:** Three exactly solvable controls yield $G=L$ and nonnegative spectra to numerical precision (least eigenvalue $>-4\times 10^{-11}$). All reported spectra are unclipped, unshifted, and unrenormalized.

**Quick start:** `python -B -m benchmarks.overlap.gram` (controls and $N=8, T=40$; see [Reproduce](#reproduce) for $N=50$).

[Figure](gram_N50.pdf) at $N=50$, $Tt_0=100$ · [Refinement table](gram_N50.csv) · [Lines and weights](peaks_N50.csv) · [Benchmark](gram.py) · [Transforms](../../src/gaussianx/observable/spectra.py) · [Tests](../../test/variational/test_spectra.py)

## Two matrices, two spectra

One electron is added to the phonon vacuum and the LLP-frame Gaussian state $|\psi(t)\rangle$, together with its [scalar phase](README.md), is stored at intervals $d=0.2/t_0$.

- **Published definition ($L$):** $C(t)=\langle\psi(0)|\psi(t)\rangle$ and $A(\omega)=\pi^{-1}\mathrm{Re}\int_0^Te^{i\omega t}C(t)\thinspace dt$, which correspond to the Hermitian Toeplitz lag matrix $L_{ij}=C(t_j-t_i)$ (`spectra.lag_matrix`).
- **Two-time Gram matrix ($G$):** $G_{ij}=\langle\psi(t_i)|\psi(t_j)\rangle$ built directly from the stored kets, which is positive semidefinite for any trajectory.

Under unitary evolution by a single time-independent Hamiltonian, $G=L$. For either matrix $M$, `spectra.fejer` evaluates

$$
A_M(\omega)=\frac{d}{2\pi m}\sum_{ij}e^{i\omega(t_j-t_i)}M_{ij}.
$$

For $M=L$, this is the published transform with the undamped triangular window $1-|t|/T$; for $M=G$, it equals $\frac{d}{2\pi m}\Vert\sum_je^{i\omega t_j}|\psi(t_j)\rangle\Vert^2\ge0$. The Gram spectrum $A_G(\omega)$ is a distinct observable—the power spectrum of the variational trajectory—and is tabulated in separate rows and columns throughout.

By Bochner's theorem, a negative eigenvalue of $L$ proves independently of any Fourier window that the sequence $C(t_j)$ admits no positive spectral measure. Eigenvalues below are divided by the sample count $m$, so they sum to $C(0)=1$.

## Controls

The benchmark runs three exactly solvable controls before any interacting injection and aborts if any tolerance fails.

| Control | Exact reference | $\max\lvert C-C_{\mathrm{exact}}\rvert$ | $\max\lvert G-L\rvert$ | Least eigenvalue of $L$, $/m$ |
|---|---|---:|---:|---:|
| Harmonic: two modes, hopping 0.4, squeezed start | closed form | $2.4\times10^{-9}$ | $1.5\times10^{-9}$ | $-4\times10^{-11}$ |
| Atomic Holstein, $t_0=0$, $S=4$ | Poisson lines | $8.1\times10^{-12}$ | $7\times10^{-14}$ | $-9\times10^{-16}$ |
| Zero coupling, $k=0$ | $e^{2it}$ | $1.6\times10^{-12}$ | $1.8\times10^{-12}$ | $-1\times10^{-13}$ |

In all three controls the Gaussian evolution is exact, $G=L$ holds to integration accuracy, and both spectra are nonnegative.

## Injections at $N=50$

Each $N=50$ run stores 501 kets over $T=100$ with RK4 step $0.0025$, compared against step $0.005$.

| Case | Least eigenvalue of $L$, $/m$ | Sum of negative eigenvalues, $/m$ | $\max\lvert G-L\rvert$ | rms | Least $A_L$ | Negative area of $A_L$ | Least $A_G$ | Step change of $G$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| HB | $-0.0018$ | $-0.0042$ | 0.034 | 0.011 | $-0.017$ | 0.0002 | $+4\times10^{-6}$ | $5\times10^{-8}$ |
| HR | $-0.0088$ | $-0.022$ | 0.125 | 0.046 | $-0.12$ | 0.006 | $+2\times10^{-5}$ | $4\times10^{-8}$ |
| SB | $-0.0098$ | $-0.038$ | 0.132 | 0.045 | $-0.14$ | 0.019 | $+7\times10^{-6}$ | $3\times10^{-7}$ |
| SR | $-0.20$ | $-0.78$ | 1.06 | 0.54 | $-3.1$ | 0.60 | $+9\times10^{-5}$ | $3\times10^{-5}$ |

**Window dependence.** The sum of negative eigenvalues of $L/m$ grows monotonically with $T$ and remains unsaturated at $T=100$:

| Case | $T=12.5$ | 25 | 50 | 100 | 100, $d=0.4$ |
|---|---:|---:|---:|---:|---:|
| HB | $-0.0004$ | $-0.0013$ | $-0.0025$ | $-0.0042$ | $-0.0042$ |
| HR | $-0.0061$ | $-0.0080$ | $-0.012$ | $-0.022$ | $-0.022$ |
| SB | $-0.018$ | $-0.023$ | $-0.027$ | $-0.038$ | $-0.038$ |
| SR | $-0.25$ | $-0.34$ | $-0.52$ | $-0.78$ | $-0.77$ |

The least eigenvalue is already present at the shortest window ($-0.196$ for SR at $T=12.5$). Doubling the sampling interval ($d=0.2 \to 0.4$) changes the eigenvalues and $|G-L|$ defects in the first table by less than 1% and the least $A_L$ by up to 11% (HB). At $N=8$ and $T=40$, the corresponding values are $-0.0007$, $-0.0066$, $-0.015$, and $-0.18$ (least eigenvalue) and $0.014$, $0.135$, $0.113$, and $1.07$ (largest defect), confirming that the defect persists across ring sizes.

**Regime contrast.** For SR, $|G-L|$ reaches $1.06$: the overlap of two later states differs from the return amplitude at the same lag by more than unit norm, so the trajectory departs strongly from a unitary orbit and $A_L(\omega)$ violates positivity at every resolution. For HB, the defect is 3% and the negative area is $2\times10^{-4}$, leaving the published definition quantitatively close to a positive measure.

## Lines

Peak positions agree between $A_L$ and $A_G$ for both Holstein cases and SB, while peak weights differ at the scale of $|G-L|$. Each weight is the signed area between the flanking minima at frequency resolution $2\pi/T=0.063$.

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

The HR ladder spacings are $0.527$, $0.530$, and $0.545$, close to $\omega_0=0.5$. **For SR, $A_L$ and $A_G$ exhibit distinct peak sets:** $A_L$ peaks at $-3.48$, $-2.807$, $-2.207/-2.123$, $-1.536$, and $-0.869$ with troughs of total area $-0.60$ between them, while $A_G$ peaks at $-3.398$ (weight 0.196), $-2.72/-2.80$, $-2.05$, and $-1.40$. The printed Fig. 5 peak positions align with $A_L$; see [the window comparison](fig5/README.md#an-undamped-long-window).

## Limits

- **Window and aliasing:** $T=100$ resolves $0.063$ while the negative eigen-sum continues growing with $T$; frequencies above $\pi/d=15.7$ alias (doubling $d$ to $0.4$ shifts the eigenvalues by less than 1%).
- **Discretization scope:** Runs cover lattice sizes $N=8$ and $N=50$ and RK4 step sizes $0.005$ and $0.0025$.
- **Physical scope:** These diagnostics characterize the projected Gaussian evolution directly; exact interacting spectra and tangent-space linear-response spectra are outside the scope of this benchmark.

## Reproduce

```sh
python -B -m pytest -q test/variational/test_spectra.py
python -B -m benchmarks.overlap.gram                                         # controls and N=8, T=40: a few minutes
python -B -m benchmarks.overlap.gram --n 50 --duration 100 --output "$run"   # ~61 minutes on a multi-core CPU
python -B -m benchmarks.overlap.gram --n 50 --duration 100 --output "$run" --replot
```

`$run` receives `gram_N50.csv`, `peaks_N50.csv`, the figure, and the plotted curves; the first three are stored here. The archived CSVs predate the compiled JAX peak selector in `lines` (which replaced `scipy.signal.find_peaks`). On the four $N=8, Tt_0=20$ injections, both selectors return the same 218 lines with identical positions, heights, and widths and weights agreeing to $6\times10^{-14}$ relative; flat plateaus (which SciPy reports at their midpoint) are excluded, and none occur in these spectra.
