# Legacy research archive

The original [netketf](netketf/) (20 files),
[LGT](LGT/) (33), and [dipolarMolecules](dipolarMolecules/) (6) trees
from commit `f0838dc` are preserved here (the former `Boson/` tree has been
removed after migration to `examples/oscillator.py` and `benchmarks/coordinates/`).
SHA-256 hashes match the Git blobs for the remaining 59 files here and both files
in the [notes archive](../../docs/notes/).
The old runtime is unsupported. Third-party tutorials are retained as
historical artifacts only; do not copy their code into the new examples.

## Migration index

Start with the [current examples](../../examples/). The helium and rotor
examples live with their benchmarks:

| Archived work | Current example | Benchmark notes |
| --- | --- | --- |
| [Gaussian and flow models](netketf/models/) | [Pure and mixed coordinate formulas](../../docs/coordinates.md) | [Nonlinear oscillator](../../benchmarks/coordinates/README.md) |
| Helium in [dipolarMolecules](dipolarMolecules/) | [Frozen helium pair](../../benchmarks/helium/pair.py) | [Helium conventions and analytic check](../../benchmarks/helium/README.md) |
| U(1) plaquette in [LGT](LGT/) | [Single-plaquette rotor](../../benchmarks/rotor/plaquette.py) | [Rotor conventions and analytic check](../../benchmarks/rotor/README.md) |

These are fixed-input checks, not training runs or claims of reproduced training results.

The remaining trees stay siblings because archived scripts import `netketf` by name.
The historical import root is `research/legacy`, not the package root. Several
scripts write figures relative to their working directory. Some notebooks use
Julia or rely on specialized GPU environments. The old NetKet training drivers,
samplers, generic utilities, and original experiments have not been ported as a
unit. No archival figure is used as a numerical acceptance criterion.

Keep the original tutorial credits in [normalizing_flow](LGT/normalizing_flow/).
The notebooks with similar names contain distinct cells. Redistribution terms
must be checked separately before reusing externally authored materials.
