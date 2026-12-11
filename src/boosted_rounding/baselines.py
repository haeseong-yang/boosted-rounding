"""Practical swapping and Fedorov-type exchange baselines.

The swap wrapper is shared with the block implementation in swapping.py. Local
search uses a shortlist and stops at the first improving exchange. Its score
is the original objective on the selected information matrix.
"""

import time
import numpy as np
from .relax import criterion
from .swapping import NUS, practical_swap


# ---------------------------------------------------------------- Allen-Zhu et al. swapping algorithm


def allen_zhu_swap(Amat, C, kind, k, w, nus=NUS, pool=None, max_iter=None):
    """Evaluate the practical swap grid and return (objective, selected indices).

    :param Amat: Rank-one vectors of shape (m, n).
    :param C: Common information offset of shape (n, n).
    :param kind: Objective, D, A, or E.
    :param k: Selection size.
    :param w: Fractional weights of length m.
    :param nus: Grid multipliers defining the learning rates.
    :param pool: Optional array of candidate indices.
    :param max_iter: Optional swap cap per learning rate.
    :return: Original objective value and a set of k indices.
    """
    result = practical_swap(
        Amat,
        w,
        k,
        criterion=kind,
        offset=C,
        nus=nus,
        pool=pool,
        max_iterations=max_iter,
    )
    return result.objective, result.indices


def _value(kind, M):
    """Evaluate the current information matrix for the chosen spectral objective."""
    return criterion(kind, M)


def _improves(kind, new, old, tol=1e-9):
    """Test a strict numerically significant improvement in the requested objective."""
    return (
        new < old * (1 - tol)
        if kind == "A"
        else new > old * (1 + tol) + (tol if old <= 0 else 0)
    )


def _smoothed_grad(M, mu):
    """Return the spectral derivative of the smoothed minimum eigenvalue."""
    lam, U = np.linalg.eigh(M)
    z = np.exp(-mu * (lam - lam[0]))
    return (U * (z / z.sum())) @ U.T


def local_search(
    Amat, C, kind, k, J0, L=20, max_swaps=None, time_limit=120.0, pool=None
):
    """Returns (value, J, number of swaps)."""
    t0 = time.time()
    pool = np.arange(len(Amat)) if pool is None else np.asarray(pool)
    P = Amat[pool]
    m, n = P.shape
    pos = {g: l for l, g in enumerate(pool)}
    inS = np.zeros(m, bool)
    inS[[pos[j] for j in J0]] = True
    max_swaps = 10 * k if max_swaps is None else max_swaps
    M = P[inS].T @ P[inS] + C
    val = _value(kind, M)
    swaps = 0
    while swaps < max_swaps and time.time() - t0 < time_limit:
        if kind in "DA":
            Minv = np.linalg.inv(M)
            Q = P @ Minv
            d = (Q * P).sum(1)  # a^T M^-1 a
            if kind == "D":
                gain = np.log1p(d)
            else:
                gain = (Q * Q).sum(1) / (1 + d)  # decrease of tr(M^-1)
        else:
            lam0 = np.linalg.eigvalsh(M)[0]
            mu = np.log(n) / (0.01 * max(lam0, 1e-12) + 1e-12)
            gain = ((P @ _smoothed_grad(M, mu)) * P).sum(1)
        gain[inS] = -np.inf
        moved = False
        for j in np.argsort(-gain)[:L]:
            if not np.isfinite(gain[j]):
                break
            Mj = M + np.outer(P[j], P[j])
            S = np.flatnonzero(inS)
            if kind in "DA":
                Mi = np.linalg.inv(Mj)
                Qs = P[S] @ Mi
                ds = (Qs * P[S]).sum(1)
                if kind == "D":
                    loss = -np.log(np.maximum(1 - ds, 1e-300))
                else:
                    loss = np.where(
                        ds < 1 - 1e-12,
                        (Qs * Qs).sum(1) / np.maximum(1 - ds, 1e-300),
                        np.inf,
                    )
                cands = S[np.argsort(loss)[:1]]
            else:
                lj = np.linalg.eigvalsh(Mj)[0]
                muj = np.log(n) / (0.01 * max(lj, 1e-12) + 1e-12)
                loss = ((P[S] @ _smoothed_grad(Mj, muj)) * P[S]).sum(1)
                cands = S[np.argsort(loss)[:5]]
            for i in cands:
                Mn = Mj - np.outer(P[i], P[i])
                vn = _value(kind, Mn)
                if _improves(kind, vn, val):
                    inS[i], inS[j] = False, True
                    M, val, moved = Mn, vn, True
                    break
            if moved:
                break
        if not moved:
            break
        swaps += 1
    return val, pool[np.flatnonzero(inS)], swaps
