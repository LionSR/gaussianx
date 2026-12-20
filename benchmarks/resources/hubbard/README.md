# Computational cost of the Fermi–Hubbard comparisons

The [reproduction protocol](../../../docs/benchmarks/protocol.md#computational-cost)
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

- [Kraus and Cirac](https://arxiv.org/abs/1005.5284v2) minimize a Gaussian energy in a trap. The calculation compares 1,764 grid points at four curvatures. Repulsive states in different particle and spin sectors can have different stationary energies. The fixed-number searches and the independent imaginary-time trajectories are therefore separate entries.
- [Y.-R. Shi et al.](https://arxiv.org/abs/2308.06700v1) compare Gaussian states with matrix product states and Monte Carlo results. The MPS data in the comparison are published references. The cost table retains the time spent on a separate attempt to calculate MPS values with block2, including the 22 tasks cancelled on 19 December at 22:36 UTC. These costs do not enter the estimate for a Gaussian calculation. The Gaussian values and the projector calculations have separate entries. At half filling the particle–hole transformation on one spin relates attractive and repulsive calculations. Some of the same projector runs therefore also enter Figs. 7 and 9 of Kraus and Cirac. Mixed arrays are grouped as a single shared expense. The additional runs confined to the 12 × 12 square are identified separately.
- [Rodríguez-Guzmán et al.](https://arxiv.org/abs/1408.2567v1) project nonorthogonal Slater determinants onto spatial and spin symmetries. On the half-filled 10 × 10 square an unrestricted collinear determinant requires 800 spatial images and 26 polar angles for the exact singlet quadrature. A variation of the last determinant in a basis of size $n$ requires $20{,}800n$ pairs of images and their derivatives per energy evaluation. The original task concerned Tables I and II on 4 × 4. The extra applications in Sec. III A have their own entry. The table comparison and further optimizations are deferred. When the remaining 15 tasks were cancelled at 01:04 UTC on 20 December, they held 416 cores. The total allocation for this paper was 4,445 core-hours, including the cancelled jobs and excluding separate software timing tests. The last saved determinants are checkpoints. A calculation that stopped at a checkpoint has no implied convergence guarantee.
- Timings and software checks include tests of the common code, comparisons with other solvers, and hardware measurements. Only the numerical predictions and the independent reference runs belong to the scientific comparisons.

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

[The renderer](../../../docs/scripts/benchmark_costs.py) sums integer seconds
before rounding the displayed numbers. The [authoring guide](../../../docs/scripts/README.md#record-computational-cost)
describes the format for adding another measurement.
