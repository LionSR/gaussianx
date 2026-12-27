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

Both calculation commands use `gaussianx.experiment.sweep` and share
`--root runs/kraus_dispersion` by default. Each of the six pairs $(u,\mu)$
in Tables I and III specifies one run. Its record includes the side and
the threshold used to split the last shell. The full command also
evaluates eighteen controls, two small lattices, nine spin-wave tests
and seven paths in momentum space. Run either command with
`--shard i n` for $0\le i\lt n$ to divide the grid over $n$ processes
sharing the same directory. Shards write only their own runs. Omit
`--shard` to finish any missing runs and collect the tables. The
published coordinates enter the comparison only at this last step.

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

There is a lower bound that requires no sum over distinct sites. At each site the two spin orders contribute $2|\Delta/u|^2$. Dividing by $N=2Mn$ gives $p\geq|\Delta/u|^2/n$. For the three calculated uniform states these lower bounds are $0.05629,0.02309,0.27103$. Thus in columns one and three the equal-site terms alone exceed the printed totals. This rules out the printed sum for these states. It leaves open which quantity the authors tabulated.

The [spectra](1205_5113_spectra.nc) have axes $k_x,k_y$ and increasing
positive frequency. The [channel table](1205_5113_channels.csv)
projects each observable onto the entire frequency space at each cut
point. For a matrix $V$ of independent eigenvectors of either sign at a
given absolute frequency, the projector is $V(V^\dagger V)^+V^\dagger$.
Each member of a multiplet has the same reported strength. This avoids
assigning a physical significance to a specific basis in the multiplet.
The last test is individual. For a normalized variation $X$, the column
`tangent_defect` gives $\Vert\Gamma X+X\Gamma\Vert_F$. The flat sector
has value two on both spin-split cuts. These directions leave the
pure-state manifold at first order.

Equal spin populations do not imply equal occupations at $k$ and $-k$.
For a normal determinant the energy of the corresponding particle or
hole is $(1-2n_k)\xi_k$. This sign matters when a discrete minimum
partly fills a shell. We retain all positive frequencies of the
covariance equation before testing tangency. For instance, on a
$3\times3$ square, fill the momentum $(1,0)2\pi/3$ for each spin and
leave all other momenta empty. At $(u,\mu)=(4,10)$, with $+\mu N$,
that block has ten positive frequencies in the units of the preprint.
Four at $85/18$ have defect two. The other six have defect zero,
including the highest at $85/18+1/9$. Keeping the six lowest
frequencies would lose a tangent direction.

## Further checks

The [two rasterized meshes](prb_88_195126_outlines.pdf) allow a further
test at the energy scale fixed by the one-dimensional cuts. To repeat it,
use the same journal PDF in the extraction command above. This writes
[the measured outlines](published_prb_88_195126_outlines.csv). The
[comparison script](journal_surfaces.py) then uses the previously calculated
frequencies to obtain [each signed difference](prb_88_195126_outlines.csv).

The pixel at the upper left is $(0,0)$. Read the left, front and right
corners $A,B,C$ of the floor and the row of the first unit tick on the
vertical axis. Their coordinates are listed in `AXES`. The vertical scale
$s$ is the difference of the row of $A$ and the tick row. Use the same
thirty intervals per side as in the preprint. The projected vertex is

$$
B + \frac{i-1}{30}(A-B) + \frac{j-1}{30}(C-B) - (0,s E_{ij}),
\qquad 1\le i,j\le30.
$$

At each integer column take the extreme rows at which an edge of this
mesh crosses the column. In the JPEG image call a pixel coloured if the
range of its three RGB components is at least 32 on a scale of 255.
Check also 24 and 48. Require at least three coloured pixels even at
48, and retain the eleven upper-edge readings clipped at the top as
censored observations. The residual is projected row minus measured row
at the same column. A geometric comparison also admits a displacement
of two pixels in each coordinate, to allow for a pixel in locating a
tick and a pixel in locating an edge. It tests the five integer columns
in that interval. This is a resolution criterion for the drawing.
Neighbouring columns are correlated and the back of the surface is hidden.

| Energy and mesh | Fig. 2c, 527 readings | Fig. 4b, 500 readings |
| --- | ---: | ---: |
| Eq. (4) and the original frequency order, zero-based indices | 0 | 73 |
| Inferred preprint convention and scale | 0 | 107 |
| Half scale, the same mesh | 472 | 463 |
| Also include $k_x=2\pi$ | 521 | 488 |
| Instead include $k_y=2\pi$ | 358 | 412 |
| Include both edges | 407 | 434 |

The last three choices were tried after seeing the discrepancy at the
back of the mesh. They use index $31$ modulo $31$. Extending both axes
includes the formal four-mode block at zero momentum. With half scale
and the original mesh, 852 of 1,027 readings meet the criterion at all
three colour thresholds. With the extra $k_x$ edge this count is 926.
The projected outline alone cannot establish the choice of mesh or the
energies at hidden vertices.

### Energy cuts and independent calculations

* [The revised Hubbard cuts](prb_88_195126_comparison.csv) use
  [journal readings](published_prb_88_195126.csv). The factor of two
  between the plotted energy scales is inferred. The uniform mixture of
  six two-quasiparticle states and the incoherent sum of squared tangent
  amplitudes give different observables. Neither explains all of Fig. 3.
* [The small-cluster spectrum](fig1_bcs_2x3_validation.csv) and
  [spin-wave check](fig1_validation_summary.csv) compare the coupled
  random-phase calculation with dense linearization in physical time.
  The length-two direction contains one bond per pair. On $2\times3$ we
  diagonalize each momentum sector. On $2\times4$ we solve the determinant
  equation at one momentum. Evaluating the Woodbury response at a single
  frequency and momentum costs linear time in the number of sites. The [tests](../../test/variational/test_kraus_dispersion.py)
  check that double counting the short bond changes the spin-wave pole
  and that mixing a paired state with the infinite-temperature state
  invalidates the purity identity.
* [The collective modes](fig4_rpa_paths.nc) use the full momentum
  coupling on $31\times31$ and $32\times32$ grids, with broadening
  $0.05t$ for the response maps. The odd grid approaches the
  zone boundary at $30\pi/31$. The two nominal particle–hole partners
  therefore need not agree exactly.
* On an Apple Silicon CPU, after one warm-up point, evaluating the 961
  independent blocks together took 0.208 s at $(-4,1)$ and 0.194 s at
  $(4,-4)$ with the bare sea. The previous loop took 0.274 s and 0.257 s
  on the same inputs. All sorted frequencies agreed to the last stored
  bit on these two comparisons.
