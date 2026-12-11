"""m = 10^6 rank-one design: relaxation by uniform subsampling + column generation with certificates computed on the
FULL candidate set (chunked passes), then all rounding methods on the final working set.
The data are stored in float32 (m x n = 10^6 x 50, 200 MB); all linear algebra on working sets is in float64."""

import numpy as np
from boosted_rounding.relax import spectral, criterion, _bound

CHUNK = 200_000


def make_instance(seed, m, n, rare=10, per_rare=5):
    """Same distribution as exp6_scale.design_instance, generated in chunks."""
    rng = np.random.default_rng(seed)
    X = np.empty((m, n), np.float32)
    for s in range(0, m, CHUNK):
        Y = rng.normal(size=(min(CHUNK, m - s), n)) * np.exp(
            0.7 * rng.normal(size=(min(CHUNK, m - s), 1))
        )
        Y[:, :rare] *= 0.05
        X[s : s + len(Y)] = Y
    for j in range(rare):
        idx = rng.choice(m, per_rare, replace=False)
        X[idx] = 0.05 * rng.normal(size=(per_rare, n))
        X[idx, j] = 3.0
    return X


def full_certificate(X, S, wS, k, kind, mu):
    """Value, certified bound, and full gradient for the relaxed solution supported on S (one pass over X)."""
    A = X[S].astype(np.float64)
    M = A.T @ (wS[:, None] * A)
    lam, U = np.linalg.eigh(M)
    F, dF = spectral(kind, np.maximum(lam, 1e-300), mu)
    g = np.empty(len(X))
    for s in range(0, len(X), CHUNK):
        g[s : s + CHUNK] = ((X[s : s + CHUNK].astype(np.float64) @ U) ** 2) @ dF
    top = np.argpartition(-g, k)[:k]
    gap = g[top].sum() - g[S] @ wS
    n = X.shape[1]
    return criterion(kind, M), _bound(kind, F, gap, mu, n), g


def rel_gap(kind, val, bnd):
    """Return the relative objective gap to the bound, accounting for the direction of optimization."""
    if kind == "A":
        return (
            np.inf if bnd <= 0 else (val - bnd) / bnd
        )  # a nonpositive lower bound on tr(X^-1) is vacuous
    return (bnd - val) / val
