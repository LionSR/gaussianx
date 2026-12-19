# Frequencies of the two-dimensional Hubbard model

[Kraus and Osborne, arXiv:1205.5113v1](https://arxiv.org/abs/1205.5113v1)
treat each pair of momenta $k,-k$ separately. The [journal
article](https://d-nb.info/1211083179/34) revises the numerical section.
The two comparisons use separate sets of coordinates.

## Reproduce the calculation

Install `.[benchmarks,digitize]`. The calculations use double precision.
Run from the root of the repository. The full command belongs in a batch
job. The two shorter commands can recompute the comparisons or render
the figures separately. The renderer uses `pdftoppm`.

```sh
python benchmarks/kraus_dispersion/reproduce_1205_5113.py --data-only
python benchmarks/kraus_dispersion/compare_1205_5113.py
python benchmarks/kraus_dispersion/reproduce_1205_5113.py --plot-only
```

To recover the two published datasets from the originals, unpack the
[TeX source](https://arxiv.org/src/1205.5113v1) and download the journal
PDF linked above. Pass the directory containing `Excitations_uneg.pdf`
and `Excitations_upos.pdf` and the path of the journal PDF, respectively.

```sh
python benchmarks/kraus_dispersion/digitize_1205_5113.py /path/to/1205.5113v1
python benchmarks/kraus_dispersion/digitize_prb_88_195126.py /path/to/article.pdf
```

## What the comparison measures

The periodic square has $M=31^2$ sites. The hopping is $-t$, with $t=1$.
Write $\epsilon_k=-2(\cos k_x+\cos k_y)$ and use the frequency convention
of Eq. (2), a quarter of the physical time-dependent variational frequency.
The [extracted frequencies](published_1205_5113.csv) use the frames,
ticks and connectivity of the source drawings. There are 620 markers and
3,587 readable mesh vertices. Thirteen vertices in the first surface lie
outside the clipping window. All are calculated.

The [comparison](1205_5113_comparison.csv) retains each step, with
signed differences (calculation minus source) and the reading bounds.
The following choices were inferred from the plotted levels or fillings.
There is no optimization of a continuous parameter at individual momenta.

| Column | Change from the preceding column |
| --- | --- |
| `minus` | Eq. (4) with $-\mu N$, spin-balanced homogeneous minimum, ordinary zero-based momentum grid, increasing frequencies |
| `plus` | Replace $-\mu N$ by $+\mu N$ |
| `interior` | Use indices $1,\ldots,30$ in units $2\pi/31$, with the 31st marker at $(1,2)$ |
| `descending` | Count frequencies from the top, taking ranks 1, 2, 4 and 7 for the circles, squares, diamonds and flat series |
| `normal` | For repulsion, minimize over both spin populations within uniform collinear Slater states |
| `bare` | For repulsion, fill $\epsilon_k+\mu+u/2<0$ for both spins |
| `split` | Raise only the up-spin threshold to $0.02t$, retaining complete shells |
| `reversed` | Reverse the residual interaction at the same mean field |

The sign reversal transposes the two indices contracted with the
variation of the covariance. The physical derivative has the Wick sign,
as is also checked by differentiating the nonlinear equation in
[the tests](../../test/variational/test_kraus_dispersion.py). At a
zero-based origin the formal four-mode block duplicates the two modes
because $-k=k$. This endpoint is absent from the interior mesh.

For repulsion, minimizing the sum of the lowest $N_\sigma$ kinetic levels
plus $\mu(N_\uparrow+N_\downarrow)+uN_\uparrow N_\downarrow/M$
amounts to enumerating $962^2$ integer pairs. Equal populations give a
one-dimensional minimization. A fixed-rank determinant can occupy only
part of the last shell. We resolve ties in momentum-index order for
spin up and use the time-reversed momenta for spin down. The states
table records both that rank and the rank from a sign test on the
Hartree energy. The split reference uses the two fixed kinetic thresholds. The
[states](1205_5113_states.csv) include these energies per site, the
occupations that change under a Hartree update and the adjacent shell
energies. For attraction, the same table gives the gap and number
residuals and two checks on the full pairing sum. The discrepancy in
Table I remains open.

The [spectra](1205_5113_spectra.npz) have axes $k_x,k_y$ and increasing
positive frequency. The [channel table](1205_5113_channels.csv)
projects each observable onto the entire frequency space at each cut
point. For a matrix $V$ of independent eigenvectors of either sign at a
given absolute frequency, the projector is $V(V^\dagger V)^+V^\dagger$.
Each member of a multiplet has the same reported strength. This avoids
assigning a physical significance to a specific basis in the multiplet.
The last test is individual. For a normalized variation $X$, the column
`tangent_defect` gives $\|\Gamma X+X\Gamma\|_F$. The flat sector
has value two on both spin-split cuts. These directions leave the
pure-state manifold at first order.

## Further checks

* [The revised Hubbard cuts](prb_88_195126_comparison.csv) use
  [journal readings](published_prb_88_195126.csv). The factor of two
  between the plotted energy scales is inferred. The uniform mixture of
  six two-quasiparticle states and the incoherent sum of squared tangent
  amplitudes give different observables. Neither explains all of Fig. 3.
* [The small-cluster spectrum](fig1_bcs_2x3_validation.csv) and
  [spin-wave check](fig1_validation_summary.csv) compare the coupled
  random-phase calculation with dense linearization in physical time.
  The length-two direction contains one bond per pair.
* [The collective modes](fig4_rpa_paths.npz) use the full momentum
  coupling on $31\times31$ and $32\times32$ grids, with broadening
  $0.05t$ for the response maps. The odd grid approaches the
  zone boundary at $30\pi/31$. The two nominal particle–hole partners
  therefore need not agree exactly.
* On an Apple Silicon CPU, after one warm-up point, evaluating the 961
  independent blocks together took 0.208 s at $(-4,1)$ and 0.194 s at
  $(4,-4)$ with the bare sea. The previous loop took 0.274 s and 0.257 s
  on the same inputs. All sorted frequencies agreed to the last stored
  bit on these two comparisons.
