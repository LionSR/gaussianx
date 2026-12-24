r"""Reference results that every method shares, one key per physical problem.

A `Problem` is a model on a finite lattice, a sector and a question: the ground state, or the
Gibbs state as a function of temperature. `lookup` reads what a method has stored for it, `save`
stores a result, and `ed.exact` diagonalizes what is missing. Look a reference up before
computing it.

```python
import numpy as np
from gaussianx import ed, reference as ref

ring = ref.Problem(model=ref.Heisenberg(), lattice=ref.Lattice.chain(8), target="thermal")
levels = ed.exact(ring)                             # solved once, read afterwards
table = levels.thermal(np.linspace(0.1, 10, 50))    # any temperature, any field `mu`
print(table["energy"] / 8, table["szsz"][:, 0, 1])
```

The library is the directory `$GAUSSIANX_DATA/reference`, or `~/.cache/gaussianx/reference`
when the variable is not set. Units and names follow `reference.FIELDS`: energies are total
energies, and entropies are in nats.
"""

from .library import FIELDS, PAIRS, Result, catalog, library_root, lookup, merge_levels, save
from .problem import Heisenberg, Hubbard, Ising, Lattice, Model, Problem, Sector, SpinlessTV

__all__ = [
    "FIELDS",
    "Heisenberg",
    "Hubbard",
    "Ising",
    "Lattice",
    "Model",
    "PAIRS",
    "Problem",
    "Result",
    "Sector",
    "SpinlessTV",
    "catalog",
    "library_root",
    "lookup",
    "merge_levels",
    "save",
]
