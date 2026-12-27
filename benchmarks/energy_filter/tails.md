# Full deterministic traces for Figs. 4 and 5

Run from the repository root with the benchmarks extra:

    python benchmarks/energy_filter/tails.py
    python -m pytest -q test/variational/test_tilted_filter.py

[tails.csv](tails.csv) contains 2,819 rows: 780 for Fig. 4 and 2,039 for Fig. 5.
For each figure, panel and width, the **total energy** $E$ coordinates are the
sorted union of the inclusive 0.25 grid and all matching coordinates in
[published.csv](published.csv). Overlapping points appear once. The script
uses only the published coordinates and computes magnetization (mean occupation
per site) at every energy.

Following the captions in [Lu et al.](https://arxiv.org/abs/2006.03032v3),
panel a uses $(g,h)=(1,2)$ and b uses $(2,1)$. These are deterministic traces,
not digitized data, Monte Carlo points, thresholded weights or inset residuals.
The script sweeps eight curve configurations using the local `runs/` directory.

| Figure | N | Range | Width δ | Power M | Minimum trace divided by dimension |
|---|---:|---|---:|---:|---:|
| 4 | 20 | −30 to 0 | 1 | 400 | 7.58113e−24 |
| 4 | 20 | −30 to 0 | 4 | 26 | 2.21039e−6 |
| 5 | 100 | −110 to 0 | 1 | 10000 | 1.25877e−33 |
| 5 | 100 | −110 to 0 | 4 | 626 | 1.31400e−23 |

**Figure 4 dotted line.** The text following Fig. 4 reports exact summation
for the dotted extension where the usual numerical method lost precision.
The authors could enumerate at N=20. Here the same trace algorithm covers
both sizes, including energies below the ground state. The continuation of
Fig. 5 beyond the published solid lines is a prediction of the filter, not
additional data from the paper.

## Method

Use Eq. (7) literally: $P=\cos^M((H-E)/N)$ with
$M=2\thinspace\mathrm{round}((N/\delta)^2/2)$. The `observable.spectra.cosine_power` helper
rounds to the nearest even power, breaking ties upward. At δ=4, this gives
26 for N=20 and 626 for N=100.

There is no Gaussian substitution or Fourier cutoff. For each harmonic
$m=0,\ldots,M/2$, the normalized trace factor is
$C_m=\prod_i\cos(m\epsilon_i/N)$ using the gaps from
the periodic chain. The centered occupation insertion replaces one cosine
at a time by $d_i\sin(m\epsilon_i/N)$, summed over modes, where $d_i$
is the mode direction. With $w_m=2^{-M}\binom{M}{M/2+m}$ and
$\theta_m=2mE/N$, the mass uses $w_0+2\sum_{m>0}w_m C_m\cos\theta_m$.
The centered numerator uses the insertion times $w_m\sin\theta_m/N$.

The implementation takes float64 modes from `ising_filter.quasiparticle_modes` and uses
64 decimal digits for phase generation, products, Clenshaw summation and
division. This resolves cancellation without claiming 64-digit accuracy in
the inputs. At both 64 and 88 digits, the float64 magnetizations
matched the CSV exactly at all 2,819 coordinates. The smallest mass is about
1.26e−33. At lower precision the unresolved-trace guard can raise an error
rather than return an unreliable ratio.

## Independent checks and periodicity

* At N=20, enumerate all $2^{20}$ sign choices for the analytic dispersion
  $\epsilon_i=\sqrt{g^2+h^2+2gh\cos(2\pi i/N)}$. Sum nonnegative cosine
  powers directly. Across all 780 rows the maximum absolute difference in
  magnetization was below 4e−16. The unit test repeats selected energies and
  also checks the normalized mass.
* The cosine power repeats after $\pi N$. At N=20, E=−30, the region
  $|H-E|>\pi N/2$ supplies **4.64333%** of the mass for δ=4, versus about
  2e−14 of the mass for δ=1. For δ=4, dropping this replica would move panel a
  from 0.178140 to 0.143797 and panel b from 0.364211 to 0.350154. The CSV
  retains it: the upturn is not a summation error.
* At N=100, $|H|\le 106.355$, so the largest replica angle is at most
  2.16355 radians. Its pointwise weight is below 5.2e−159 even for M=626.
  The tests independently check E=−110 using an FFT of the central lobe
  multiplied by $e^{\beta(H-E)}$, contracted against the oppositely tilted
  mode trace. The padded interval covers all energy differences. For both
  panels and widths the endpoint magnetizations agreed within 1.2e−16.
