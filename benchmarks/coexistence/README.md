# Two-sublattice Holstein common tangent

[Checkerboard response and six common tangents](../response/CHARGE.md) · [Comparison figure](../response/charge.pdf)

[Shi, Demler & Cirac](https://arxiv.org/abs/1912.11907), ansatz (ii), Figs. 1 and 3. From the gaussianx repository root with the `benchmarks` extra installed:

~~~sh
OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python -B benchmarks/coexistence/tangent.py
python -B -m pytest -q test/variational/test_two_sublattice.py
~~~

[Solver](../../src/gaussianx/models/holstein/two_sublattice.py) · [Benchmark](tangent.py) · [Stationary data](stationary.csv) · [Dense checks](../../test/variational/test_two_sublattice.py)

## Result

Periodic $50\times50$, $t=1$, $g=5$, $\omega_b=10$, $T=0.2$. All energies are per site, excluding oscillator zero point. The filling $\nu$ is **per spin**; physical $\mu$ couples to $n=2\nu$. For each trial $\mu$ we re-solve both branches, *including both densities*, then find the zero of $\Omega_{\mathrm SC}-\Omega_{\mathrm CDW}$ with $\Omega=f-2\mu\nu$, $f=E-TS$. We do not subtract a Hartree shift from $\mu$ or use the shifted plot ordinate $f_s$ in this equation.

| $\mu$ | CDW $\nu$ | SC $\nu$ | common $\Omega$ |
|---:|---:|---:|---:|
| −4.701020601 | 0.500004712 | 0.686336015 | −0.817765708 |
| −5.298979399 | 0.499995288 | 0.313663985 | −0.219806910 |

The second row is a new solve at the particle–hole reflected chemical potential. These are **two separate tangents**, not one line spanning both SC endpoints. At $\nu=0.60$ the upper line gives $f=-6.458990429$ and an SC fraction of 0.536653. Releasing the [pinned half-filled endpoint](../filling/README.md) changes the upper SC filling by only about $1.8\times10^{-6}$. The difference from the paper’s approximate textual interval remains; see the separate comparison with its plotted curves below.

At the upper crossing a Newton–Krylov search from 60% CDW and 40% SC generators also finds a stationary mixed solution. Its $\nu=0.55986002$, $\rho_s=0.34171628$, $\Delta_0=1.00508089$, $\Delta_\pi=-0.50090739$ and its grand potential is **higher by 0.01511902**. Continuing each solution to $\mu\pm0.0005$ gives $d\nu/d\mu$ of 0.00002607 (CDW), 0.56756 (SC) and −0.64450 (mixed). Both nearby mixed states lower the grand potential evaluated back at the central $\mu$. This tests instability in one direction; the endpoint comparison is not a proof of global minimality or an unrestricted domain simulation.

## Representation and checks

Use the [dense equations](../sublattice/README.md) with real, inversion-even, spin-balanced singlets only. Neither complex pairing nor currents are represented. The Bloch phases include the site positions. A kernel has two sublattice indices and satisfies $A(k+Q)=\sigma_z A(k)\sigma_z$ with $Q=(\pi,\ldots,\pi)$. Only half the first FFT axis is stored. Products of operators are block products; entrywise Wick contractions are made in separation space. This costs $O(N\log N)$ time per update and $O(N)$ storage for $N$ sites. Each retained momentum has a four-mode reduced BdG problem and two phonon modes. The physical onsite pair includes displacement dressing; the tabulated gaps instead use the reference $V_{ii}F_{ii}$.

- The solver mixes the generators and a preconditioned displacement step. Acceptance uses the maximum **raw** Bloch field mismatch and unpreconditioned $\lambda$ gradient, including for the Krylov roots. All CSV residuals are below $10^{-11}$. Both crossings close within $10^{-11}$ in grand potential. Secants on all three branches satisfy $d\Omega/d\mu=-2\nu$ and $df/d(2\nu)=\mu$ to $10^{-6}$ in this run.
- At $4\times4$, $\mu=-4.70518289$, independently converged dense endpoint observables agreed to $2\times10^{-12}$, and the expanded states passed the dense residual check without updates. A nonstationary $4\times6$ mixed step tests the full matrices including asymmetric $\lambda$ and $K_p=\omega_b I+4\lambda L\lambda^T$ with both hopping directions and spins.
- As separate $50\times50$ checks, the fixed-density homogeneous solver at the upper SC filling returned the crossing $\mu$ within $2\times10^{-11}$, and the half-filled folded CDW and two-sublattice free energies agreed within $10^{-11}$ at $\mu=-5$.

## What the published curves imply

[Profile and comparison](profile.pdf) · [34 mixed solutions](profile.csv) · [digitized points](fig3_samples.csv) · [continuation](branch.py)

Run `python -B -m benchmarks.coexistence.branch` from the repository root with the `benchmarks` extra. The original source for [Fig. 3(c,d)](https://arxiv.org/abs/1912.11907) is `fig2.pdf` in the arXiv TeX archive. The included CSV is a **digitization, not author-supplied numerical data**. We extracted vector stroke vertices and fit linear scales to labeled ticks: $\nu=0,0.2,\ldots,1$; gaps at $-1,0,1,2$; $f_s$ at $-0.6,-0.4,-0.2,0$; and $\mu$ at $-6.4,-5.6,-4.8,-4.0$. Round abscissae to the 0.01 grid. The staggered curve has fewer vertices; linear interpolation is used on its straight tails. A second SVG extraction agreed to $5\times10^{-5}$ or better per ordinate. This is not a bound on convergence in the paper.

For $g=5$, $T=0.2$, $f_s=f+10\nu$. Form the residual of the tangent through the central minimum using the **plotted** chemical potential:

$$
G(\nu)=f_s(\nu)-f_s(0.5)-2(\nu-0.5)[\mu(\nu)+5].
$$

The outer sign changes are between 0.31 and 0.32, and between 0.68 and 0.69. Linear interpolation gives **0.314 and 0.686**, with interpolation uncertainty of order 0.001. At 0.65 the residual is about 0.021. Thus the numerical coexistence calculation agrees with the tangent reconstructed from the plot, not with the approximate 0.35–0.65 interval in the text. No endpoints were fitted. Do not interpret the isolated central $\mu$ vertex as a tangent slope. The **negative-slope region** is narrower: turning points on the published grid are around 0.39 and 0.61, with a central jump. These are not the coexistence endpoints.

The plot compares the upper side. We continued the mixed root at 24 specified $\rho_s$ and independently at ten specified fillings from 0.51 to 0.60, using a matrix-free SciPy solve on CPU. The scalar continuation constraint fixes the location on the branch, not the Hamiltonian; the original field residual is checked afterward. All 34 solutions have negative consecutive chemical-potential slopes and lie above the coexistence line. The final sampled point at $\rho_s=0.02$ has $\nu=0.604614$; it is **not** a determination of the exact instability boundary. For the ten matched fillings the maximum absolute differences from the vector curves are 0.00083 for $\Delta_0$, 0.00051 for $\Delta_\pi$, 0.00029 for $\mu$ and 0.000040 for $f_s$. The checkerboard origins are opposite, so compare $-\Delta_\pi$ to the paper. At $\nu=0.60$ the mixed solution gives $\Delta_0=1.656871$ and $\mu=-4.792552$, versus 1.657034 and −4.792562 digitized. This is a comparison of selected cuts, not the full phase diagram or a domain simulation.
