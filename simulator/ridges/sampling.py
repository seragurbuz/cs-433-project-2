"""Random sampling of the geometries (P, w, h), respecting the minimum fabrication feature size."""
import numpy as np


def sample_geometries(n, period, fill, height, min_feature, seed=0):
    """Returns an array [n, 3]: period P, ridge width w, thickness h, in whole nanometres.

    Uniform sampling in (P, w/P, h), then rounded to 1 nm. Cases where the ridge or the groove is too narrow
    are rejected, and so is a geometry already drawn. Same seed and ranges -> same list, whatever n:
    increasing n only appends geometries.
    """
    rng = np.random.default_rng(seed)
    kept = []
    while len(kept) < n:
        P = round(rng.uniform(*period))
        w = round(rng.uniform(*fill)*P)
        h = round(rng.uniform(*height))
        if w >= min_feature and P - w >= min_feature and (P, w, h) not in kept:
            kept.append((P, w, h))
    return np.array(kept, float)
