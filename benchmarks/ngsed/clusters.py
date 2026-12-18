"""Periodic clusters selectable by name in the NGSED figure scripts."""

from functools import partial

from gaussianx.lattice import PeriodicLattice

CLUSTERS = {
    "tilted_8": PeriodicLattice.tilted_8,
    "tilted_10": PeriodicLattice.tilted_10,
    "square_2x2": partial(PeriodicLattice.square, 2, 2),
    "square_4x4": partial(PeriodicLattice.square, 4, 4),
}
