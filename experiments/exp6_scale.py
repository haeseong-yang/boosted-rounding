"""Relax-and-round at larger scale with certified ratios.
Ratios are value/bound for D,E (maximize) and bound/value for A (minimize): 1.0 = certified optimal."""

import numpy as np


def design_instance(rng, m, n, rare=10, per_rare=5):
    """Heterogeneous Gaussian design points plus a few 'rare' directions that only a handful of points cover."""
    X = rng.normal(size=(m, n)) * np.exp(0.7 * rng.normal(size=(m, 1)))
    X[:, :rare] *= 0.05  # the first `rare` coordinates are weakly covered ...
    for j in range(rare):  # ... except by a few strong points
        idx = rng.choice(m, per_rare, replace=False)
        X[idx] = 0.05 * rng.normal(size=(per_rare, n))
        X[idx, j] = 3.0
    return X


def graph_instance(rng, nv, extra):
    """Sparse base graph (random spanning tree + extra edges); candidates = all non-edges."""
    E = set()
    perm = rng.permutation(nv)
    for t in range(1, nv):
        u, v = perm[t], perm[rng.integers(t)]
        E.add((min(u, v), max(u, v)))
    while len(E) < nv - 1 + extra:
        u, v = rng.choice(nv, 2, replace=False)
        E.add((min(u, v), max(u, v)))
    L = np.zeros((nv, nv))
    for u, v in E:
        L[u, u] += 1
        L[v, v] += 1
        L[u, v] -= 1
        L[v, u] -= 1
    cand = [(u, v) for u in range(nv) for v in range(u + 1, nv) if (u, v) not in E]
    Amat = np.zeros((len(cand), nv))
    for i, (u, v) in enumerate(cand):
        Amat[i, u], Amat[i, v] = 1, -1
    return Amat, L + np.ones((nv, nv))
