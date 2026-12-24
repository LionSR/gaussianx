"""Finite observation regions with an uncertain centre."""

import numpy as np
import pytest

from gaussianx.lattice import square_disk_cover


@pytest.mark.parametrize("radius", [1, 2.5, 3, 5])
def test_disk_cover_contains_open_and_closed_disks(radius):
    cover = list(square_disk_cover(radius, subdivisions=8))
    masks = {tuple(map(tuple, window)) for window in cover}
    assert len(cover) == len(masks)
    r = int(radius + 0.5)
    sites = np.mgrid[-r : r + 1, -r : r + 1].reshape(2, -1).T
    for i in range(16):
        for j in range(i + 1):
            # Include non-grid centres and both conventions for boundary ties.
            distances = ((30 * sites - [i, j]) ** 2).sum(axis=1)
            for window in (sites[distances < (30 * radius) ** 2], sites[distances <= (30 * radius) ** 2]):
                assert tuple(map(tuple, window)) in masks
    with pytest.raises(ValueError):
        list(square_disk_cover(radius, subdivisions=0))
