# Computational cost of the Fermi–Hubbard comparisons

The [reproduction protocol](https://sirui-lu.com/gaussianx/benchmarks/protocol/#computational-cost)
and the cost tables on the paper pages use the same [measurements](allocations.csv).
The [assignments](record.yml) give the observation time, paper revisions, methods,
figures and roles. This is a measurement of one set of computations. It includes
tests, parameter searches and abandoned attempts. Repeating a reported result
from a saved state can cost much less.

## Sources for the comparisons

The [input inventory](sources.csv) covers seven arXiv revisions, including
calculations made locally. The [cost table](allocations.csv) covers cluster allocations.
The absence of a paper from the latter has no bearing on the former.

Each row names the revision under test, the figure or table, the source URL
and, for a TeX archive, the file inside it. The length and SHA-256 digest
refer to the file as downloaded or to the uncompressed member, without
changing line endings. A digest identifies a file. It gives no estimate of
the precision of a plotted number.

The following sources were checked on 20 December 2026.

| Revision | Values used |
| --- | --- |
| [1005.5284v2](https://arxiv.org/abs/1005.5284v2) | The six critical exponents in Table I come from the TeX table. The other coordinates come from the individual PDF figures. The comparison with earlier Monte Carlo work distinguishes the zero-temperature extrapolations in [Hirsch, p. 4410](https://people.smp.uq.edu.au/JoelCorney/biborb/bibs/Hubbard/papers/Hirsch1985a.pdf#page=8) from the finite-temperature data in [Varney et al., Fig. 4](https://web.cs.ucdavis.edu/%7Ebai/publications/varneyleebai09.pdf). |
| [1205.5113v1](https://arxiv.org/abs/1205.5113v1) | Tables I–IV and the two dispersion drawings belong to the preprint. The [revised journal cuts](https://d-nb.info/1211083179/34#page=4) have their own axes and comparison. |
| [1206.3102v2](https://arxiv.org/abs/1206.3102v2) | Fig. 2 contains both the exact and projected trajectories. The near-origin values must be read before any interpolation in time. |
| [1305.4577v2](https://arxiv.org/abs/1305.4577v2) | The sectors, energies and pairing measures are printed in Table I. Fig. 2 supplies spatial and momentum profiles. |
| [1408.2567v1](https://arxiv.org/abs/1408.2567v1) | Tables I–II and Sec. III supply the energies and basis sizes. The source drawings give paths, signed radii and bar heights. Comparison values from Monte Carlo and variational Monte Carlo remain attributed to their original methods. |
| [1912.11907v1](https://arxiv.org/abs/1912.11907v1) | Fig. 2 uses `fig1.pdf`. The numbering of the three drawings starts at zero. The arXiv text includes the supplemental material. |
| [2308.06700v1](https://arxiv.org/abs/2308.06700v1) | Read the Gaussian and reference series separately in the PDF, pp. 4–6. The EPS files permit a second check of the coordinates. The matrix product state and Monte Carlo points in these figures are published references. The separate projector calculations have their own tables. |

The cited archives contain the articles and drawings. A search of the
papers, source files and public listings by title and identifier did not
locate separate numerical tables for the plotted series used here.
This leaves open the possibility of further releases. A later source
should be compared against the readings at the same parameters.

For [Fig. 7](https://arxiv.org/abs/1005.5284v2) the three energies
quoted by Hirsch concern $u/t=2,4,8$. The other citation,
[Giamarchi and Lhuillier](https://journals.aps.org/prb/abstract/10.1103/PhysRevB.43.12943),
identifies a variational Monte Carlo study at $u/t=10$. The abstract
does not supply the energy used in Fig. 7. That denominator has not
been verified from a numerical source. A
[comparison of size ratios](../../kraus_hubbard/1005_5284_fig7_ratios.csv)
eliminates the common denominator under an explicit hypothesis. It
provides no additional reference energy. The independent projection
data are kept separate from these historical values.

For example, to check the file behind the contours in
Fig. 20 of Kraus and Cirac, save the [source archive](https://arxiv.org/src/1005.5284v2)
as `1005.5284v2.tar.gz`. Run the following in the directory containing
`sources.csv`.

```sh
python - <<'PY'
import csv
import hashlib
import tarfile

with open("sources.csv", newline="", encoding="utf-8") as f:
    record = next(row for row in csv.DictReader(f) if row["member"] == "Symmetry_wave.pdf")
with tarfile.open("1005.5284v2.tar.gz") as archive:
    data = archive.extractfile(record["member"]).read()
assert len(data) == int(record["bytes"])
assert hashlib.sha256(data).hexdigest() == record["sha256"]
PY
```

## What was measured

The first allocation began at 12:33:36 UTC on 19 December 2026. Each row represents
one allocated batch job or one allocated member of an array. The processor counts
come from Slurm. The CPU nodes use x86-64 processors, and the accelerator runs
use NVIDIA V100 cards. The Hubbard calculations use double precision. The
elapsed time includes program startup, compilation, input and output. A common
JAX compilation cache was available to the sweeps. Standalone timing tests
identify their own cache settings.

The selection is confined to the batch jobs in the working directory for these
comparisons. It omits queueing, cancelled requests which received no resources,
local calculations, and earlier or concurrent studies in other directories.
In particular, local digitization, the four-site open-system calculation and
previously saved determinants have no cluster charge here. A missing row does
not give a zero estimate for the cost of reproducing the associated paper.

| Field | Interpretation |
| --- | --- |
| `allocation` | Local row identifier. Job numbers, account names and machine identifiers are omitted. |
| `stage` | Key in the assignments, obtained from the program, its arguments and the purpose of the calculation. |
| `state` | Scheduler outcome at the observation time. The solver's convergence test is a separate measurement. |
| `start_utc`, `elapsed_s` | Start time and elapsed seconds through completion or the observation time. Concurrent durations overlap. |
| `cores`, `accelerators`, `device` | Allocated CPU cores, number of accelerators and accelerator model. A GPU job also occupies CPU cores. |
| `cpu_s` | Slurm `TotalCPU` for a completed allocation, including user and system time. A blank denotes an unavailable measurement. |
| `max_rss_kib` | Slurm `MaxRSS` of the batch step in KiB when available. It is the largest reported resident set of a task, with no sum over tasks. |

A member of an array contributes `cores × elapsed_s` CPU seconds to the
allocation. Include each member once. The batch step supplies memory statistics
only. A second addition of the steps would double the cost. The unsuccessful
column includes allocation time up to failure, cancellation, timeout or memory
exhaustion. A replacement attempt has its own row. The timing of an individual
solver call excludes work outside that call and is recorded separately.

## What made the calculations expensive

- [Kraus and Cirac](https://arxiv.org/abs/1005.5284v2) minimize a Gaussian energy in a trap. The calculation compares 1,764 grid points at four curvatures. Repulsive states in different particle and spin sectors can have different stationary energies. The fixed-number searches and the independent imaginary-time trajectories are therefore separate entries. For attractive interactions, interval calculations bound the minimum at 120 choices of potential in Fig. 18 and 30 points on a line selected from Fig. 15. The same 30 states test the pairing map in Fig. 17. A further six potentials bound the sensitivity of the weakest attractive point in the tightest trap. For the four repulsive readings above zero in Fig. 18 the open boundary permits an analytic exclusion of pairing throughout a potential interval. The cost of the exploratory search over orbital supports is included with the tests for repulsion. The final proof uses only small integer matrices and a trial determinant.
- [Y.-R. Shi et al.](https://arxiv.org/abs/2308.06700v1) compare Gaussian states with matrix product states and Monte Carlo results. The Gaussian calculations used 0.097 core-hours at equal spin populations and 31.751 at unequal populations. A real-space check and exact diagonalization used another 5.759 core-hours. The MPS values come from the published figures. An earlier attempt to compute them used 1,183.412 core-hours, including five quimb trials on the 20-site ring and the block2 runs with 22 tasks cancelled on 19 December at 22:36 UTC. The cost table lists these trials separately and the comparison excludes their results. At half filling the particle–hole transformation on one spin relates attractive and repulsive calculations. Some of the same projector runs therefore also enter Figs. 7 and 9 of Kraus and Cirac. Mixed arrays are grouped as a single shared expense. The additional runs confined to the 12 × 12 square are identified separately.
- [Rodríguez-Guzmán et al.](https://arxiv.org/abs/1408.2567v1) project nonorthogonal Slater determinants onto spatial and spin symmetries. On the half-filled 10 × 10 square an unrestricted collinear determinant requires 800 spatial images and 26 polar angles for the exact singlet quadrature. A variation of the last determinant in a basis of size $n$ requires $20{,}800n$ pairs of images and their derivatives per energy evaluation. The original task concerned Tables I and II on 4 × 4. The extra applications in Sec. III A have their own entry. The table comparison and further optimizations are deferred. When the remaining 15 tasks were cancelled at 01:04 UTC on 20 December, they held 416 cores. The total allocation for this paper was 4,445 core-hours, including the cancelled jobs and excluding separate software timing tests. The last saved determinants are checkpoints. A calculation that stopped at a checkpoint has no implied convergence guarantee.
- Timings and software checks include tests of the common code, comparisons with other solvers, and hardware measurements. Only the numerical predictions and the independent reference runs belong to the scientific comparisons.

## Time spent in the solvers

In both timing tables `allocation` refers to [the cost table](allocations.csv)
and `run` identifies the calculation. The clock measures elapsed seconds.
The parameters are the linear size `L`, particle count `n` **per spin**,
and interaction `U` in units of the hopping. For a projector chain, `dim`
is the spatial dimension, `length` and `dt` give the projection length
and step in inverse hopping units, and `warmup` and `samples` count discarded
and retained sweeps. For diagonalization, `dimension` is the number of basis
states in the selected symmetry sector.

### Auxiliary-field projection

The [timings](projector_timings.csv) link each of the 4,080 saved chains
to one allocation. Join on `run` in the [chain parameters](../../hubbard_fgs/projector_chains.csv)
to select a size, filling, coupling, step, projection length or seed.
The [timer](../../hubbard_fgs/projector.py) starts before the first
update and stops after the block averages and profiles have been computed.
It includes compilation on a cache miss. Each chain ran on one core.
The following sums include all parameter checks and refinements.

| System | Chains | Core-hours in saved chains |
| --- | ---: | ---: |
| Two sites | 8 | 0.016 |
| Four-site ring | 8 | 0.014 |
| 4 × 4 | 1,004 | 26.096 |
| 6 × 6 | 980 | 76.780 |
| 8 × 8 | 1,004 | 178.156 |
| 10 × 10 | 980 | 545.562 |
| 12 × 12 | 96 | 75.611 |

The 10 × 10 square accounts for 60% of the 902.235 core-hours in these
chains. Half filling alone cost 374.068 core-hours on that square.
The 12 × 12 runs cover a smaller set of parameters, so the two totals
cannot be used to infer how the cost of a single run grows with size.

The 1,232 allocations in `mc-check`, `projection` and `tail` total
909.831 core-hours, **including** the solver times above. The difference
includes startup, output and interrupted work. Of the 38 allocations that
ran out of memory, 20 saved a total of 56 complete chains before stopping.
The remaining 18 and a further 66 successful allocations produced no new
chain. Each saved chain was matched to its log and checked against its
parameters and trace error. Only complete chains enter the averages.

### Exact diagonalization

The [solver times](square_timings.csv) refer to the 24 [eigenstates](../../hubbard_fgs/2308_06700_exact_curve.csv)
on the periodic 4 × 4 square. Each value is in elapsed seconds on two
cores. The first call at a filling builds the symmetric basis and sparse
operators. Later calls in the same process reuse them. The timer includes
the lowest-eigenvalue solve, residual and double occupancy.

| Particles per spin | Sector dimension | First call in the scan (s) | Additional calls | Sum of additional times (s) |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 13,382 | 81.44 | 9 | 3.11 |
| 8 | 650,759 | 5,942.02 | 10 | 86.41 |

The scan omitted both fillings at $U/t=-4$ and the four-particle-per-spin
case at $U/t=-1$, which were already saved. Including these three calls
gives 4.582 core-hours in the symmetric sectors. The 5.684 core-hours
in `ed-square` also include process startup and the separate inversion
check. At half filling the inversion sector alone has 2,593,773 basis
states. Its largest recorded resident set was 4,172,972 KiB, compared
with 1,254,824 KiB for the scan with all square symmetries.

## Recalculate the total

From the repository root, using the Python standard library,

```sh
python - <<'PY'
import csv
with open("benchmarks/resources/hubbard/allocations.csv") as f:
    rows = list(csv.DictReader(f))
for field in ("cores", "accelerators"):
    seconds = sum(int(a[field]) * int(a["elapsed_s"]) for a in rows)
    print(field, seconds / 3600)
PY
```

[The renderer](../../../docs/src/lib/costs.ts) sums integer seconds
before rounding the displayed numbers. The [authoring guide](../../../docs/CONTRIBUTING.md#record-computational-cost)
describes the format for adding another measurement.
