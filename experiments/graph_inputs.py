"""Graph offsets and candidate edge incidence vectors."""

import numpy as np


def laplacian_offset(nv, E):
    """Form the graph Laplacian plus the all-ones rank-one shift for scoring."""
    L = np.zeros((nv, nv))
    for u, v in E:
        L[u, u] += 1
        L[v, v] += 1
        L[u, v] -= 1
        L[v, u] -= 1
    return L + np.ones(
        (nv, nv)
    )  # lambda_min(L + ee^T) = algebraic connectivity when < nv


def candidates(nv, E, rng, sample=None):
    """Return incidence rows of eligible nonedges, optionally sampled without replacement."""
    Es = {(min(u, v), max(u, v)) for u, v in E}
    cand = [(u, v) for u in range(nv) for v in range(u + 1, nv) if (u, v) not in Es]
    if sample is not None and sample < len(cand):
        cand = [cand[i] for i in np.sort(rng.choice(len(cand), sample, replace=False))]
    Amat = np.zeros((len(cand), nv))
    for i, (u, v) in enumerate(cand):
        Amat[i, u], Amat[i, v] = 1, -1
    return Amat
