"""Shared parameter interface. States themselves are native JAX PyTrees."""

from dataclasses import fields

import jax


class VariationalState:
    """Immutable state with named array leaves, no duplicate parameter storage.

    Concrete states are registered dataclasses. Class constants and static
    metadata are not variational parameters. Neither are absent modes (None).
    """

    __slots__ = ()
    needs_retraction: bool = False

    @property
    def parameters(self) -> dict[str, object]:
        """Shallow optimizer view. Unlike dataclasses.asdict, never copies arrays."""
        return {
            f.name: value
            for f in fields(self)
            if not f.metadata.get("static")
            and (value := getattr(self, f.name)) is not None
        }

    @property
    def n_parameters(self) -> int:
        """Stored scalar entries, not the number of independent tangent directions."""
        return sum(x.size for x in jax.tree.leaves(self))
