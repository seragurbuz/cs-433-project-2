"""Fixed geometry-level outer folds shared by all whole-release evaluations."""
import numpy as np


def fold_ids(n):
    if n != 5000:
        raise ValueError("This whole-release protocol is fixed for the 5,000 paired geometries")
    order = np.random.default_rng(4331203).permutation(n)
    for fold, test in enumerate(np.array_split(order, 5), 1):
        rest = order[~np.isin(order, test)]
        # Use a separately shuffled validation set for early stopping within the outer fold.
        rest = np.random.default_rng(4331203 + fold).permutation(rest)
        val, train = rest[:100], rest[100:]
        yield fold, train, val, test
