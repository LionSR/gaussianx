# Independent audit of the Gaussian Hubbard calculations of Shi et al.

## Independent review at `ff1d5df6` of the seven archived files

20 December 2026 · OpenAI Codex (GPT-6) · **Findings**

This review concerns the seven files cited in the [record at this revision](https://github.com/LionSR/gaussianx/blob/ff1d5df64f9a0b6d0037296f872b0db809771f6e/docs/benchmarks/fermi_hubbard/shi_2023_hubbard_fgs.yml). The comparison with `0720624e` includes the revised audit calculation.

1. **Yes.** The Gaussian predictions cover Figs. 1–6. MPS and QMC curves provide external references.
2. **Yes.** Reading pp. 4–6 of [Shi et al.](https://arxiv.org/pdf/2308.06700v1) recovered 1,036 entries byte for byte. Of 234 ratios, 130 have no published denominator.
3. **Yes.** The Bethe and Gaussian calculations are independent. The published curves alone give 7, 0 and 5 inconsistent ratios in Figs. 2, 4 and 6.
4. **Yes.** Source lengths and checksums agree with `sources.csv`, lines 65–72. The coordinate allowances exclude statistical error.
5. **Yes.** Four archives regenerate all 1,144 signed comparisons. Seven Gaussian values in Fig. 1 and three in Fig. 5 lie outside the allowances.
6. **Yes.** The record discloses the minimum over two spin-mixed starts, but the other 36 endpoints were lost (line 66).
7. **Cannot tell.** The driver saves energies without convergence flags (`reproduce_2308_06700.py`, lines 303–323 and 342–352). A capped descent with finite energy can win.
8. **Yes.** The particle–hole test rejects the wrong hopping sign and unchanged occupancy.
9. **Yes.** On the 40-site ring at $U/t=-4$, `solve_balanced_hubbard_fgs((40,),1/40,-4.)` gives $E_b/t=1.631405435660659$, within $1.8\times10^{-14}$ of the archive. Two discrepant Fig. 5 settings reproduce their stored values exactly. These checks used JAX 0.12.1 on a CPU with scoped double precision.

```yaml
audit:
  date: 2026-12-20
  by: OpenAI Codex (GPT-6)
  verdict: findings
  report: https://github.com/LionSR/gaussianx/blob/main/benchmarks/audits/shi_2023_hubbard_fgs.md
  digest: sha256:0dca08ae3d1bca7f
```

## Previous review

OpenAI Codex (GPT-6), 20 December 2026

**Verdict — findings.** The comparison with [Shi, He, Liu and Zhang, arXiv:2308.06700v1](https://arxiv.org/pdf/2308.06700v1) is reproducible from the archived observables. The remaining questions concern the other minima reached on the chains and the convergence of individual calculations. The [record](../../docs/benchmarks/fermi_hubbard/shi_2023_hubbard_fgs.yml) discloses both limitations.

## Evidence

I checked the lengths and SHA-256 sums of the PDF, TeX manuscript and six EPS drawings against [the source inventory](../resources/hubbard/sources.csv#L65-L72), and verified the extracted files against the [v1 archive](https://arxiv.org/src/2308.06700v1). I inspected the nineteen panels on pp. 4–6 and both sets of images on the benchmark page. File names below refer to [the benchmark directory](../hubbard_fgs/) unless given in full. Energies are in units of the hopping $t$, per pair in Fig. 1 and per site otherwise. The density counts particles of one spin per site.

1. **Yes. Scope.** The ledger (record, lines 74–97) covers the Gaussian predictions at the stated sizes in all six figures. The paper uses matrix product states (MPS) and projector Monte Carlo (QMC) as references. It supplies both energy curves for the ratios in Fig. 2 only at $L=60$ and in Fig. 4 only at $L=10$. The record explains these restrictions. The classification *Calculated* describes the coverage of the Gaussian calculations.

2. **Yes. Reference values.** The digitizer reads paths and marker centres directly (`digitize_2308_06700.py`, lines 121–186). Repeating the extraction from the PDF reproduced `published_2308_06700.csv` byte for byte. Of 234 published ratios, 52 on rings and 78 on squares lack the requisite energy curves. Their denominators remain blank in `2308_06700_published_ratios.csv`.

3. **Yes. Independence.** The balanced calculation solves the gap and number equations. The finite-ring Lieb–Wu calculation solves for charge and spin rapidities. The comparison of three published curves is explicitly a consistency check (record, line 59). For $r=|1-a/b|$, the combined reading bound $d_r+(d_a+|a/b|d_b)/(|b|-d_b)$ follows by the reverse triangle inequality. I recover 7 of 26 differences outside it in Fig. 2, none of 26 in Fig. 4 and 5 of 52 in Fig. 6, all five at half filling.

4. **Yes. Attribution.** The legends distinguish the Bethe values in Figs. 2, 3 and 6, published QMC data in Figs. 4 and 5, and published Gaussian crosses in Figs. 5(c) and 6(d). The experimental points appear only in the authors’ panels. The comparison table separates `published` from `calculated`.

5. **Yes. Numerical sources.** The v1 archive contains drawings and no numerical tables. I independently read the EPS path vertices and marker translations, using the outermost labelled ordinate ticks of each panel. All 1,036 readings agreed with the PDF extraction to within 0.589 times their respective reading allowances. These allowances describe coordinate precision. The paper gives no pointwise sampling errors. At $L=60$, $\rho=1/2$, $U/t=-12$, the two published MPS energies differ, $-6.19512627$ in Fig. 2(b) and $-6.22269482$ in Fig. 6(a). The record retains both (line 53).

6. **Yes. Precision.** The saved readings suffice for the quoted differences. For example, with the local Gaussian energy $e$ and the published QMC energy $q$, I used $d_r+|e/q|d_q/(|q|-d_q)$. All 26 Fig. 4 ratios lie within this allowance. The largest absolute differences in (c) and (d) are $0.0000163802$ and $0.0000345540$ (`2308_06700_comparison.csv`, lines 454 and 467). No row claims a full numerical match.

7. **Yes. Choice of settings.** I found no use of a published ordinate to fit a Gaussian prediction. The lattice, fillings and interaction grids come from the paper. The local orbital searches use fixed seed rules and select by energy (`reproduce_2308_06700.py`, lines 282–311 and 331–346). The paper specifies a random initial state in Sec. IV without giving a seed.

8. **No. Other minima.** The selection rule is given, but the other spin-mixed endpoint is absent at each of the $3\times12=36$ interacting, imbalanced chain points (record, line 40). `src/gaussianx/minimizers/__init__.py`, lines 206–214, retains all final objectives in `aux`. `src/gaussianx/models/hubbard_fgs.py`, lines 764–768 and 811–818, returns the selected state. `reproduce_2308_06700.py`, lines 303–323, saves one spin-mixed energy and one distinct collinear energy. The latter is lower for $\rho_\uparrow=3/8$ at $U/t=-5,-4$ (`2308_06700_fig6_imbalanced.csv`, lines 35–36). To complete this check, preserve both objectives and their start indices at those 36 points. A new run would document new endpoints.

9. **Cannot tell. Convergence.** The historical archives lack pointwise residuals or stopping flags, as stated on line 40. The chain and square searches allow 1,200 and 900 steps with tolerances $10^{-8}$ and $10^{-7}$, respectively. The selection rule admits a finite endpoint at the iteration cap. The driver saves observables without the returned convergence flag (lines 303–323 and 342–352). The balanced BCS branch sets its flag unconditionally (`src/gaussianx/models/hubbard_fgs.py`, lines 585–598). Resolving this question requires the actual residuals of the gap and number equations and the stopping status of each descent. The missing diagnostics do not establish nonconvergence.

10. **Yes. Complete data.** I checked the four stage archives against the four figure tables, all 1,144 signed comparisons and all 234 published ratios. Regenerating both comparison tables reproduced their bytes. Seven of 77 finite-size values in Fig. 1 lie outside the reading allowances, all at $L=40$. All 78 Gaussian values in Fig. 3 lie inside, as do 64 of the 78 Bethe comparisons with MPS. Fig. 5 has three discrepant Gaussian ordinates at two distinct parameter sets (comparison lines 508, 698 and 721). In Fig. 6(b), 27 of 52 ratios using the published MPS denominator lie outside, counting the common free and balanced solutions once. In Fig. 6(a) the balanced energy itself differs at eight couplings. The largest discrepancy in (c) is $0.01413t$ per site, and all 13 values in (d) lie within the drawing precision.

11. **Yes. Controls.** The particle–hole test contracts both Hamiltonians independently. Removing the staggered sign spoils the energy relation, and omitting the transformation spoils the double occupancy (`test/variational/test_hubbard_fgs.py`, lines 157–178). The three-curve checks have actual failures in Figs. 2 and 6. The open circles in Fig. 5(c) give the free determinant at $U=0$. On the $10\times10$ square, nine orbitals lie below a fourfold shell at $\rho=0.10$. With one particle per spin in this shell, the paired limit has $d=0.10^2+1(4-1)/100^2=0.0103$, distinct from $0.0100$.

12. **Yes. Fresh calculation.** I used the working tree with `PYTHONPATH=$PWD/src:$PWD .venv/bin/python`, JAX 0.12.1 on CPU and scoped double precision. For Fig. 1(b), `solve_balanced_hubbard_fgs((4,4), rho=1/16, U=-10., method="bcs")` gave $E_b/t=-E/t-8=3.56590308412291$. The first `eb_2d_L4` entry in `stage1_two_body.npz` is $3.5659030841230575$. The absolute difference is $1.47\times10^{-13}$. The dimensionless gap and per-spin number residuals were below $3\times10^{-17}$. At the same coupling the $256^2$ sum for Eq. (23) gave the saved $3.653232882948047$. The calculation took 2.15 seconds including imports and compilation. No MPS or Monte Carlo calculation was run.

## Audited revision

The working tree was based on commit `48e47add9eaf845d03341722b2001d5234a492e0` and included staged changes. The tested solver files had Git object IDs `e720a0f8` (`solvers.py`), `a3774ede` (`observable/mean_field.py`) and `dd762552` (`models/hubbard_fgs.py`). The record and its seven data files have the following digest from `docs/scripts/benchmark_pages.py --audit`.

```yaml
audit:
  date: 2026-12-20
  by: OpenAI Codex (GPT-6)
  verdict: findings
  report: https://github.com/LionSR/gaussianx/blob/main/benchmarks/audits/shi_2023_hubbard_fgs.md
  digest: sha256:21f9af9793017e5c
```
