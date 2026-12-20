# Finite-energy filtering of periodic free fermions

Lu, Bañuls & Cirac, [arXiv:2006.03032v3](https://arxiv.org/abs/2006.03032v3), PRX Quantum **2**, 020321 (2021). Independent reproduction of the free-fermion figures. All plotted settings covered; unresolved sampling discrepancies remain.

## Paper figures

[Figs. 2](figures/fig2.pdf), [3](figures/fig3.pdf), [4](figures/fig4.pdf),
[5](figures/fig5.pdf), [6](figures/fig6.pdf) reproduce the free-fermion figure layouts.
Fig. 1 and Fig. 7 are schematics. Figs. 8–9 in Appendix D (nonintegrable chain)
are out of scope. The solid traces use free-fermion mode products, not many-body
exact diagonalization. Figs. 4–6 show the Fock-basis Metropolis samples; the
spectral importance-sampling check is separate and never stands in for a symbol.
In Figs. 5–6 the guarded data use our additional numerical threshold, not a
threshold reported for the paper's ordinary symbols. The raw comparison is
retained in [magnetization.png](magnetization.png) and the CSVs.

## Run from the repository root

    python benchmarks/energy_filter/reproduce_2006_03032.py
    python benchmarks/energy_filter/ensemble.py
    python benchmarks/energy_filter/check_sampling.py

The [source archive](https://arxiv.org/src/2006.03032v3) has SHA256 fe5cbd52624619233735c6e8f7e4d3adcc9ab0a95cb3a9657bc2edf854b159ff. Extracted locally under .cache/arxiv/2006.03032v3/. QSFT.tex lines 497–566 give the sampling details. Source Fig1.pdf through Fig5.pdf correspond to printed Figs. 2–6, with a/b panel suffixes. No sampler or occupation lists are included.

* [Figs. 2–3](filter.png): [filter.csv](filter.csv) uses the **same** 50 independent uniform bit strings in both panels (NumPy seed 200603032), N=100, g=1, h=2, x=3. The paper has different abscissae in the two panels. [paper.csv](paper.csv) contains marker centers, not the authors' raw data. Regenerate with python benchmarks/energy_filter/digitize.py path/to/2006.03032v3.pdf using Poppler and the full article. E2/E3 are total mean energies. D is dimensionless at delta=0.1. Shifts are filtered minus unfiltered energy **per site**. Compare distributions and within-sample errors, never pair rows across the files.
* [Figs. 4–6](ensemble.png): [ensemble.csv](ensemble.csv) gives deterministic reference lines, not MC symbols. The two coupling pairs follow the captions. Traces are restricted to [-24,0] and [-60,0] respectively because small denominators amplify cancellation. Fig. 6 uses the exact Gibbs expectation, not the discretized filter.

PeriodicLattice.chain supplies dispersion, momentum order and inversion partners. The conjugate of F_qr gives Eq. (15) up to the site origin. gaussian.fermions.paired_fock_return preserves the complex phase, treating 0 and pi as single modes. observable.spectra.cosine_filter and filtered_moment do not depend on the model. models.ising_filter inserts H via a time derivative and uses the same modes for the full trace. The six-site test checks all 64 Fourier Fock states against Eq. (13) in real space.

## Monte Carlo and comparison

From the repository root, after the commands above:

    python benchmarks/energy_filter/tails.py
    python benchmarks/energy_filter/monte_carlo.py
    python benchmarks/energy_filter/monte_carlo.py --floor 1e-8
    python benchmarks/energy_filter/monte_carlo.py --floor 1e-12 --x 5
    python benchmarks/energy_filter/compare.py
    python benchmarks/energy_filter/figures.py

The optional control `python benchmarks/energy_filter/positive.py` regenerates
the spectral sampling CSVs already supplied in the repository. It draws
quasiparticle eigenstates and weights them by the full nonnegative cosine power,
unlike the paper, which uses Fourier overlaps in the momentum occupation basis.

[Magnetization figure](magnetization.png) · [989 paired rows](comparison.csv) · [source extraction](digitization.md) · [full traces](tails.md). The reference data in published.csv determine the coordinates only, not the computed values. Original PDFs can be re-extracted with digitize_ensemble.py. Use a separate --output for custom MC grids. After sharding, invoke the same command without --shard to export tables from the cache. Local runs retain starts, post-warmup counts, energy indices and acceptance flags. The run IDs in the CSVs identify the cache; seed plus configuration suffices to regenerate the streams.

* mc4–6: all 289 original symbols, including 82 with the paper's hard cutoff. The symmetric proposal toggles one momentum occupation. For Fig. 6 choose that or an adjacent energy move with equal probability, rejecting out-of-bounds moves. Use the caption grid from -100 to 100 in steps of 0.5. The text also mentions bounds ±150. Measure particle count divided by N after **every** attempt. The canonical target is exp(-beta E) times D; the microcanonical target is D. Reject negative or zero Fourier mass and, for cutoff symbols, D below 0.01. No extra weighting of the accepted chain.
* Four chains per point; 5000 warmup plus 25000 retained proposals each. Seeds start at 200603032 and follow sorted (figure,panel,delta,coordinate,kind). Start from diagonal Fermi occupations tilted toward the target; include the lowest diagonal state among candidates. Initial mass must exceed 1e-12 and the applicable threshold. The seed, initialization, chain split, warmup and energy proposal are our choices. No exact chain replay is claimed. Mixed means split Rhat < 1.01 and ESS >= 1000 for magnetization **and** for sampled energy where applicable. These are checks, not guarantees. MCSE is unreliable for trapped chains.
* guard4–6 and refine4–6: the 207 ordinary markers repeated at x=3 with D below 1e-8 excluded, and x=5 with D below 1e-12 excluded. These are numerical controls, **not** the raw or paper-cutoff runs. At x=3 small positive Fourier artifacts allow entry into spurious regions, particularly at high beta. These controls change the target. Neither fixes slow single-bit mixing in Fig. 4b. ties_down.csv preserves the initial alternative power rounding for delta=4. The present code resolves half-integer ties upward as inferred from the solid curves.
* positive4–6: independent importance estimates using 100000 proposals per marker, not a reconstruction of the paper's Markov chains. Sample Bogoliubov signs at a Gibbs tilt. At fixed E use equal mixtures of opposite tilts to include both cosine lobes. For Fig. 6 also propose an integer offset from the nearest energy node with a tilted Gaussian law, and include the exact discrete proposal correction. Use the nonnegative full cosine power; diagonal Fock cutoffs cannot be applied in this basis. ESS here is Kish ESS, not autocorrelation ESS.
* The full traces agree with the 678 solid vertices to 1.1e-6 or better; 22 dotted points differ by up to 1.84e-4. The unguarded Fig. 6 chain at beta=5 for g=0.3 gives 0.43725 versus 0.03307 digitized, 0.04253 exact Gibbs and 0.04254 from positive importance sampling. Retain all failures. The figure's raw, cutoff and guarded MC results are not selected by proximity to the published values.

## Fig. 6 energy-window check

    python benchmarks/energy_filter/monte_carlo.py --figures 6 --window 5

The prose says that sampled energies were around a beta-dependent energy within
±5. It does not specify how the center was found, nor whether this was an explicit
restriction. In this control we restrict the grid to that width around the
mean Gibbs energy shifted by the mode of the Boltzmann-weighted filter lobe,
$E_c = U(\beta)-N\arctan(\beta N/M)$, rounded to the nearest grid node.
We retain the same proposals, x=3 and the two paper cutoff settings. All 64
comparisons and windows are stored in [window6.csv](window6.csv).
The ordinary-marker mean absolute difference is 0.13015, versus 0.14538 on the
unrestricted grid. At beta=5 in the g=0.3 panel the mean is 0.38740, versus
0.43725 unrestricted and 0.03307 digitized. None of the chains passed both
mixing checks. This window alone does **not** explain the discrepancy.

## Shared sampler

The JAX driver metropolis_scan accepts a proposal, a measurement and an arbitrary state tree. It is also used by the fixed-number t–V iGasampling model. The occupation, pair-product cache, hard threshold and optional energy coordinate belong to the filter model. Only the changed block needs updating: O(R) per proposal instead of O(NR), with direct reconstruction at zero factors. Final cache drift is recorded against a full rebuild. Markov diagnostics and independent importance statistics are deliberately distinct. Other independent estimators such as direct Slater sampling need no MH wrapper.

**Preflight evidence** (check_sampling.py, not paper data): N=12, g=2,h=1, E=-10, delta=1 and cutoff 0.01 leave 498 states in nine single-flip components, largest mass 0.997971483. The support agrees at x=3 and full expansion. This does not imply the N=100 graph is disconnected. For the Fig. 6 vacuum at g=0.3,h=0.8, the spectrum lies in [-55,55]. At E=-100 the exact cosine weight is at most cos(0.45)^10000 < 10^-455, whereas x=3 gives about 1.24e-11. Boltzmann multiplication at beta=5 makes this spurious endpoint dominate a naive grid search. Log arithmetic alone does not repair it.
