# Independent audit of the Fermi polaron benchmarks

I checked `docs/benchmarks/polarons/dolgirev_qu_fermi_polaron.yml` against [Dolgirev et al., v5](https://arxiv.org/pdf/2008.02416v5), [Qu et al., v1](https://arxiv.org/pdf/2209.10998v1), all 16 figure pairs and the six cited data files. Line references refer to the record.

1. **Yes.** Lines 15, 32 and 68 identify the external Bethe-ansatz, Monte Carlo and Chevy curves and disclose reduced excitation bases and coarser radial spacing.
2. **Yes.** The papers give residues near 0.6 and 0.004 and crossings near 1.37 and 2.2. Independently reading Qu Fig. 2(a) gives the molecular endpoint $-0.499\pm0.007$, allowing half a stroke width.
3. **Yes.** Lines 65, 293 and 462 distinguish local momenta, residues and energies from published values. The one-dimensional cuts label $Q^*$.
4. **Yes.** Lines 293, 499 and 517 disclose the choices of damping and exclude fitted heights from the evidence. The two-dimensional archive confirms widths $0.20$ and $0.14\,E_F$.
5. **Cannot tell.** All ten Ramsey residuals are below $10^{-10}$. The quench and radial ground-state sweeps lack residuals, as acknowledged on line 235.
6. **Cannot tell.** Three Ramsey starts agree in energy. Lines 313 and 443 explain the lower-energy selection, but the discarded continuations are unavailable.
7. **Yes.** The quoted peak separations and residue comparisons follow from the saved spectra and summaries. The separate $N=3$ linearization test gave a maximum frequency difference of $1.78\times10^{-14}$.
8. **Yes.** The radial crossings on line 89 recompute to 2.232 and 2.307 at $k_F/40$, and 2.151 and 2.296 at $k_F/20$. Both Ramsey spectra reconstruct within $5.4\times10^{-7}$.
9. **Yes.** A fresh $N=51,\gamma=10,Q=0,\Lambda=15k_F$ calculation gave $G_2(0)=0.1135597072$, versus $0.1135597068$ saved. The maximum difference over 241 points was $1.46\times10^{-9}$.

Base commit `1773fa55d51748ed27fd8e9dee505503fa54bbb0`. Working record blob `b5dd85c0dd3ceae890ebef7f43fcd2f044d7e7ad`.
