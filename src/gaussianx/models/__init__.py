"""Model-specific reductions and observables, separate from Hamiltonian definitions.

Every public module or package in this directory is a model. Each one is
imported here and listed in ``__all__``, so adding a model requires only adding
a file, without editing any shared list.
"""

from importlib import import_module
from pkgutil import iter_modules

__all__ = sorted(
    module.name for module in iter_modules(__path__) if not module.name.startswith("_")
)

for _name in __all__:
    import_module(f"{__name__}.{_name}")
