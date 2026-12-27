# Two-sublattice Holstein common tangent

Reproduces the phase-coexistence construction of [Shi, Demler & Cirac](https://arxiv.org/abs/1912.11907) (ansatz (ii), Figs. 1 and 3) on a periodic $50\times50$ Holstein lattice ($t=1$, $g=5$, $\omega_b=10$, $T=0.2$).

- **Common tangents:** Reoptimizing both CDW and SC branches yields two particle–hole reflected common tangents at $\mu = -4.701020601$ ($\nu \in [0.500004712, 0.686336015]$) and $\mu = -5.298979399$ ($\nu \in [0.313663985, 0.499995288]$), matching the tangent endpoints (`0.314` and `0.686`) reconstructed from digitized Fig. 3(c,d) while differing from the approximate `0.35–0.65` text interval.
- **Mixed-order branch:** All 34 continued mixed-order solutions lie above the coexistence line with negative $d\mu/d\nu$. At the ten matched fillings from 0.51 to 0.60, differences from the digitized Fig. 3 curves are bounded by $\le 0.00083$ in $\Delta_0$, $0.00051$ in $\Delta_\pi$, $0.00029$ in $\mu$, and $0.000040$ in $f_s$.

At all six common tangents the two endpoint solves converged. The largest absolute difference of the grand potentials per site was $3.56\times10^{-15}\thinspace t$ or less, and the largest endpoint residual was below $10^{-11}$. The [table](cuts.csv) records both residuals, both convergence flags and the absolute difference at each crossing.

[Checkerboard response and six common tangents](../response/CHARGE.md) · [Comparison figure](../response/charge.pdf) · [Solver](../../src/gaussianx/models/holstein/two_sublattice.py) · [Benchmark](tangent.py) · [Stationary data](stationary.csv) · [Dense checks](../../test/variational/test_two_sublattice.py)

From the `gaussianx` repository root with the `benchmarks` extra installed:

~~~sh
OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python -B benchmarks/coexistence/tangent.py
python -B -m pytest -q test/variational/test_two_sublattice.py
~~~

## Result

All energies are per site (excluding oscillator zero point) on periodic $50\times50$ at $t=1$, $g=5$, $\omega_b=10$, $T=0.2$. The filling $\nu$ is **per spin**, so the physical chemical potential $\mu$ couples to $n=2\nu$. For each trial $\mu$, we re-solve both branches (*including both densities*) and find the zero of $\Omega_{\mathrm{SC}}-\Omega_{\mathrm{CDW}}$ with $\Omega=f-2\mu\nu$ and $f=E-TS$, using the physical $\mu$ (including the Hartree shift) and unshifted free energy $f$ directly.

| $\mu$ | CDW $\nu$ | SC $\nu$ | common $\Omega$ |
|---:|---:|---:|---:|
| −4.701020601 | 0.500004712 | 0.686336015 | −0.817765708 |
| −5.298979399 | 0.499995288 | 0.313663985 | −0.219806910 |

- **Two separate tangents:** The second row is an independent solve at the particle–hole reflected chemical potential; each tangent joins the central CDW branch to one SC endpoint. At $\nu=0.60$, the upper tangent gives $f=-6.458990429$ and an SC fraction of 0.536653. Releasing the [pinned half-filled endpoint](../filling/README.md) shifts the upper SC filling by $1.8\times10^{-6}$, leaving the offset from the paper's approximate text interval intact (see the comparison with plotted curves below).
- **Unstable mixed stationary state:** At the upper crossing, a Newton–Krylov search seeded from 60% CDW and 40% SC generators locates a stationary mixed solution with $\nu=0.55986002$, $\rho_s=0.34171628$, $\Delta_0=1.00508089$, $\Delta_\pi=-0.50090739$, and a grand potential **higher by 0.01511902**. Continuing each branch to $\mu\pm0.0005$ gives $d\nu/d\mu$ of 0.00002607 (CDW), 0.56756 (SC), and −0.64450 (mixed), and both nearby mixed states lower the grand potential when evaluated back at the central $\mu$. This probes local instability along one direction within the two-sublattice family; unrestricted domain energies are tested separately in [domains](../domains/README.md).

## Representation and checks

The solver applies the [dense equations](../sublattice/README.md) to real, inversion-even, spin-balanced singlets (zero complex pairing and zero currents). Bloch phases include site positions; each two-sublattice kernel satisfies $A(k+Q)=\sigma_z A(k)\sigma_z$ with $Q=(\pi,\ldots,\pi)$, so only half the first FFT axis is stored.

Operator products are block products and entrywise Wick contractions are evaluated in separation space, requiring $O(N\log N)$ time per update and $O(N)$ storage for $N$ sites (a four-mode reduced BdG problem and two phonon modes per retained momentum). The physical onsite pair includes displacement dressing, while the tabulated gaps report the reference quantity $V_{ii}F_{ii}$.

- **Residuals and thermodynamic consistency:** The solver mixes generators with a preconditioned displacement step, checking convergence against the maximum **raw** Bloch field mismatch and unpreconditioned $\lambda$ gradient (including Krylov roots). The residuals in `stationary.csv` and `profile.csv` are below $10^{-11}$. The uniform scan in `stationary_filling.csv` reaches $9.89\times10^{-10}$. Both crossings close within $10^{-11}$ in grand potential, and secants on all three branches satisfy $d\Omega/d\mu=-2\nu$ and $df/d(2\nu)=\mu$ to $10^{-6}$.
- **Dense real-space verification:** At $4\times4$, $\mu=-4.70518289$, independently converged dense endpoint observables agreed to $2\times10^{-12}$ and expanded states passed the dense residual check with zero updates. A nonstationary $4\times6$ mixed step tests the full matrices, including asymmetric $\lambda$ and $K_p=\omega_b I+4\lambda L\lambda^T$, across both hopping directions and spins.
- **Cross-solver $50\times50$ checks:** The fixed-density homogeneous solver at the upper SC filling returned the crossing $\mu$ within $2\times10^{-11}$, and the half-filled folded CDW and two-sublattice free energies agreed within $10^{-11}$ at $\mu=-5$.

## What the published curves imply

[Profile and comparison](profile.pdf) · [34 mixed solutions](profile.csv) · [digitized points](fig3_samples.csv) · [continuation](branch.py)

Run `python -B -m benchmarks.coexistence.branch` from the repository root with the `benchmarks` extra.

- **Vector digitization:** The arXiv TeX source for [Fig. 3(c,d)](https://arxiv.org/abs/1912.11907) is `fig2.pdf`, and the included CSV is digitized directly from its vector stroke vertices. Linear scales were fitted to labeled ticks ($\nu=0,0.2,\ldots,1$; gaps at $-1,0,1,2$; $f_s$ at $-0.6,-0.4,-0.2,0$; $\mu$ at $-6.4,-5.6,-4.8,-4.0$) with abscissae rounded to the 0.01 grid; the sparser staggered curve uses linear interpolation along its straight tails. A second SVG extraction agreed to $5\times10^{-5}$ per ordinate, quantifying extraction precision.
- **Reconstructed tangent:** For $g=5$, $T=0.2$, $f_s=f+10\nu$, the tangent residual through the central minimum using the **plotted** chemical potential is

$$
G(\nu)=f_s(\nu)-f_s(0.5)-2(\nu-0.5)[\mu(\nu)+5].
$$

The outer sign changes lie in $(0.31, 0.32)$ and $(0.68, 0.69)$, yielding linear-interpolation endpoints **0.314 and 0.686** ($\pm 0.001$), while the residual at 0.65 is about 0.021. The numerical coexistence calculation therefore matches the tangent implied by the plotted curves (with zero fitted endpoints; the isolated central $\mu$ vertex is excluded from tangent-slope estimates) and lies outside the approximate 0.35–0.65 interval mentioned in the text. The **negative-slope spinodal region** is narrower, with turning points on the published grid near 0.39 and 0.61 plus a central jump.

- **Mixed-branch continuation:** Comparing the upper side, we continued the mixed root at 24 specified $\rho_s$ values and independently at ten fillings from 0.51 to 0.60 using a matrix-free CPU SciPy solve. The scalar continuation constraint selects the position along the branch at fixed Hamiltonian, and the original field residual is verified afterward. All 34 solutions have negative consecutive chemical-potential slopes and lie above the coexistence line; the final sample at $\rho_s=0.02$ ($\nu=0.604614$) is a point at finite $\rho_s$ above the exact instability boundary.
- **Pointwise accuracy:** The gap symbols cover $0.51\le\nu\le0.60$. The chemical potential and excess free energy extend through $\nu=0.70$. Across the ten mixed-branch fillings, maximum absolute differences from the digitized vector curves are 0.00083 for $\Delta_0$, 0.00051 for $\Delta_\pi$, 0.00029 for $\mu$, and 0.000040 for $f_s$ (comparing $-\Delta_\pi$ to the paper because the checkerboard sublattice origins are opposite). At $\nu=0.60$, the mixed solution gives $\Delta_0=1.656871$ and $\mu=-4.792552$, versus 1.657034 and −4.792562 digitized. This comparison covers selected cuts at constant $T$ within the two-sublattice family.

## The full range of fillings

[Figure](filling_curve.pdf) · [Published coordinates](published_filling.csv) · [Numerical values](stationary_filling.csv) · [Differences](filling_comparison.csv)

The inset of Fig. 1(a) and the chemical potential in Fig. 3(d) describe the same relation at $P$, with the axes exchanged. Calibrating the two sets of ticks independently gives a maximum difference of $9.97\times10^{-5}t$ at the 101 reported fillings. The inset also has a segment at $\nu=1/2$ from $\mu/t=-5.1720$ to $-4.8279$. The isolated point at $\mu/t=-4.1125$ in both figures is distinct from this segment.

We solve the uniform equations at each of the 99 interior fillings and the charge-ordered equations at half filling. We use the continued mixed state where one exists on the grid, $0.51\le\nu\le0.60$, together with its particle–hole reflection. The reflected state has the same $f_s=f+10\nu$ and $\Delta_0$. Under a sublattice exchange that keeps the sign of the density wave fixed, $\Delta_\pi$ changes sign, and $\mu$ becomes $-10-\mu$. As in the original comparison, we reverse the plotted checkerboard origin relative to the stored solution. The two gap components are formed from $V_{ii}F_{ii}$ of the Gaussian factor. The uniform alternatives remain in the table. These are homogeneous stationary branches. Phase separation lowers the free energy in the coexistence interval.

At $\nu=0.61$ the calculation switches to the uniform branch. It gives $\Delta_\pi=0$ where the published value is $0.039442\thinspace t$. The differences (calculated minus published) are $(\delta\mu,\delta\Delta_0,\delta\Delta_\pi)/t=(-0.000778,+0.005446,-0.039442)$. At $\nu=0.64$ we find $\delta f_s/t=-0.00005762$.

At $\nu=0.01$ the uniform solution has $\Delta_0/t=0.19983$ and $\mu/t=-6.03932$, compared with $0.34313$ and $-6.07669$ in the paper. At exactly zero and full filling the fermionic sector is one-dimensional, so the pair amplitude vanishes. The displaced oscillator gives $f_s=T\log(1-e^{-\omega_b/T})$. The corresponding chemical potentials diverge for $T>0$. We leave those differences empty. At exactly half filling the chemical potential fixed by particle–hole symmetry is $-5t$. These facts make the endpoint gaps and the isolated half-filling vertex difficult to interpret as equilibrium values.

To repeat the extraction, supply the directory with `fig0.pdf` and `fig2.pdf` from the [arXiv source](https://arxiv.org/src/1912.11907v1). The second command reads the checked-in `profile.csv` and recomputes the uniform and half-filled branches. It runs in double precision.

```sh
.venv/bin/python benchmarks/coexistence/digitize_filling.py /path/to/source
.venv/bin/python benchmarks/coexistence/filling_curve.py --force
```

The extraction marks the vertices of the staggered gap explicitly. The source path draws the intervening zero values as straight segments. All abscissae are checked against the $0.01$ mesh. The tolerances include the tick residual and a $0.005$ PDF point rounding allowance. A three-filling CPU check at $\nu=0.01,0.60,0.99$ took $0.70$ s in separate calls and $0.65$ s in a single compiled map after compilation. The chemical potentials differed by less than $9\times10^{-16}t$.
