"""Relax-and-round for PSD matrices of rank greater than one.

Item i is a block G_i (d x n) with A_i = G_i^T G_i; blocks are stored as an array G of shape (m, d, n).
The objective is a spectral criterion of X(w) = sum_i w_i A_i + C as in relax.py ('D', 'A', 'E').
Contents: accelerated projected gradient for the relaxation with certificates (same scheme as
relax.solve_relaxation_pga), whitening and leverage scores lambda_i = lambda_max(B_i), plain / boosted / derandomized
rounding with the fill step (same practical variants as pipeline.py), and a block Fedorov-type local search.
Section 5.2 block swapping is implemented in swapping.py.
"""

import time
import numpy as np
from .relax import spectral, criterion, project_capped_simplex, _bound, _converged
from .pipeline import better, boosted_p, calibrate, fill


# ---------------------------------------------------------------- relaxation


def gram(G, w, C):
    """Form the weighted sum of block Gram matrices and the common offset."""
    m, d, n = G.shape
    Gf = G.reshape(m * d, n)
    return Gf.T @ (np.repeat(w, d)[:, None] * Gf) + C


def _eval(G, C, w, kind, mu, grad=True):
    """Evaluate the concave relaxation and contract its spectral derivative against all factors."""
    M = gram(G, w, C)
    lam, U = np.linalg.eigh(M)
    lam = np.maximum(lam, 1e-300)
    F, dF = spectral(kind, lam, mu)
    if not grad:
        return F, None, M
    m, d, n = G.shape
    Y = G.reshape(m * d, n) @ U
    return F, ((Y**2) @ dF).reshape(m, d).sum(1), M


def solve_relaxation_groups(
    G, k, kind, C=None, iters=600, tol=1e-4, mu_stages=(0.1, 0.02, 0.005)
):
    """Solve Appendix B's block relaxation by accelerated projected ascent.

    :param G: Row factors of shape (m, d, n).
    :param k: Sum of fractional weights, with individual weights in [0, 1].
    :param kind: D, A, or E objective.
    :param C: Common PSD offset with a positive definite uniform start.
    :param iters: Total iteration budget.
    :param tol: Objective-specific relative certificate tolerance.
    :param mu_stages: E smoothing errors as fractions of the starting eigenvalue.
    :return: Feasible weights and original objective, bound, and timing.
    """
    m, d, n = G.shape
    C = np.zeros((n, n)) if C is None else C
    t0 = time.time()
    w = np.full(m, k / m)
    lam0 = np.linalg.eigvalsh(gram(G, w, C)).min()
    stages = [np.log(n) / (fr * lam0) for fr in mu_stages] if kind == "E" else [None]
    for mu in stages:
        F, g, _ = _eval(G, C, w, kind, mu)
        L = 1.0 / max(1e-12, k / np.abs(g).max())
        y, Fy, gy, tk = w.copy(), F, g, 1.0
        for it in range(iters // len(stages)):
            while True:
                wn = project_capped_simplex(y + gy / L, k)
                Fn, _, _ = _eval(G, C, wn, kind, mu, grad=False)
                dlt = wn - y
                if Fn >= Fy + gy @ dlt - 0.5 * L * (dlt @ dlt) - 1e-12 * abs(Fy):
                    break
                L *= 2
            if Fn < F:
                tk, y = 1.0, w.copy()
                Fy, gy, _ = _eval(G, C, y, kind, mu)
                continue
            tn = (1 + np.sqrt(1 + 4 * tk**2)) / 2
            y = project_capped_simplex(wn + ((tk - 1) / tn) * (wn - w), k)
            w, F, tk = wn, Fn, tn
            Fy, gy, _ = _eval(G, C, y, kind, mu)
            L *= 0.8
            if it % 20 == 0:
                Fw, gw, _ = _eval(G, C, w, kind, mu)
                top = np.argpartition(-gw, k)[:k]
                if _converged(kind, Fw, gw[top].sum() - gw @ w, mu, n, tol):
                    break
    F, g, M = _eval(G, C, w, kind, mu)
    top = np.argpartition(-g, k)[:k]
    gap = g[top].sum() - g @ w
    return w, dict(
        time=time.time() - t0,
        mu=mu,
        value=criterion(kind, M),
        bound=_bound(kind, F, gap, mu, n),
    )


# ---------------------------------------------------------------- rounding


def whiten_groups(G, w, thresh=1e-9):
    """Support, whitened blocks Y_i = G_i T^T (d x r) with sum_i w_i Y_i^T Y_i = I_r, and lambda_i = lambda_max."""
    sup = np.nonzero(w > thresh)[0]
    Aw = gram(G[sup], w[sup], 0.0)
    ev, U = np.linalg.eigh(Aw)
    keep = ev > 1e-10 * ev.max()
    T = (U[:, keep] / np.sqrt(ev[keep])).T  # r x n
    Y = G[sup] @ T.T  # |sup| x d x r
    lam = np.linalg.eigvalsh(Y @ Y.transpose(0, 2, 1))[:, -1]
    return sup, Y, lam, int(keep.sum())


def value(G, C, J, kind):
    """Evaluate the rectangular-factor information sum of a selected index set."""
    return criterion(kind, gram(G[J], np.ones(len(J)), C))


def best_of(G, C, kind, k, sup, p, T, rng, w=None):
    """Return the best of T hard-cardinality block samples with historical retries and optional fill."""
    best, bestJ = None, None
    for _ in range(T):
        for _ in range(200):
            x = rng.random(len(sup)) < p
            if x.sum() <= k:
                break
        J = sup[x]
        if len(J) > k:
            J = rng.choice(J, k, replace=False)
        if w is not None:
            J = fill(J, sup, w, k)
        v = value(G, C, J, kind)
        if best is None or better(kind, v, best):
            best, bestJ = v, J
    return best, bestJ


def derandomized(Y, w_sup, lam, r, eps, k, c=1.0):
    """Algorithm 2 (cardinality only, hard cap k) for blocks, items in order of decreasing weight."""
    order = np.argsort(-w_sup)
    Y, w_sup, lam = Y[order], w_sup[order], lam[order]
    th = c * 2 * np.log(4 * r) / eps
    p = np.minimum(1.0, (1 - eps / 2) * w_sup * (1 + th * lam))
    q = (1 - eps / 2) * w_sup
    s = np.log(1 / (1 - eps / 4))
    B = Y.transpose(0, 2, 1) @ Y  # |sup| x r x r
    H = th * ((1 - eps) * np.eye(r) - np.einsum("i,ijk->jk", q, B))
    logmgf = np.log1p(p * np.expm1(s))
    rest, used = logmgf.sum(), 0
    x = np.zeros(len(w_sup), bool)
    for i in range(len(w_sup)):
        H = H + th * q[i] * B[i]
        rest -= logmgf[i]
        v0 = np.exp(np.linalg.eigvalsh(H)).sum() + np.exp(s * (used - k) + rest)
        H1 = H - th * B[i]
        v1 = np.exp(np.linalg.eigvalsh(H1)).sum() + np.exp(s * (used + 1 - k) + rest)
        if v1 < v0 and used < k:
            x[i], H, used = True, H1, used + 1
    out = np.zeros(len(x), bool)
    out[order] = x
    return out


def _grad_matrix(kind, M):
    """Gradient of the criterion in the improving direction (D: log det, A: -tr inv, E: smoothed lambda_min)."""
    lam, U = np.linalg.eigh(M)
    lam = np.maximum(lam, 1e-300)
    if kind == "D":
        return (U / lam) @ U.T
    if kind == "A":
        return (U / lam**2) @ U.T
    mu = np.log(len(lam)) / (0.01 * max(lam[0], 1e-12))
    z = np.exp(-mu * (lam - lam[0]))
    return (U * (z / z.sum())) @ U.T


def block_local_search(G, C, kind, k, J0, L=20, R=5, max_swaps=None, time_limit=120.0):
    """Fedorov-type exchange of whole blocks: rank additions by the first-order gain tr(G_j Grad G_j^T), and for each
    of the L best try the R removals with the smallest first-order loss, evaluated exactly; first improvement."""
    t0 = time.time()
    m = len(G)
    inS = np.zeros(m, bool)
    inS[J0] = True
    max_swaps = 10 * k if max_swaps is None else max_swaps
    M = gram(G[inS], np.ones(inS.sum()), C)
    val, swaps = criterion(kind, M), 0
    flat = G.reshape(-1, G.shape[-1])
    while swaps < max_swaps and time.time() - t0 < time_limit:
        gain = ((flat @ _grad_matrix(kind, M)) * flat).reshape(m, -1).sum(axis=1)
        eligible = np.flatnonzero(~inS)
        moved = False
        for j in eligible[np.argsort(-gain[eligible])[:L]]:
            Mj = M + G[j].T @ G[j]
            S = np.flatnonzero(inS)
            loss = np.einsum("idn,nk,idk->i", G[S], _grad_matrix(kind, Mj), G[S])
            for i in S[np.argsort(loss)[:R]]:
                Mn = Mj - G[i].T @ G[i]
                vn = criterion(kind, Mn)
                if better(kind, vn, val) and (
                    not np.isfinite(val) or abs(vn - val) > 1e-9 * abs(val)
                ):
                    inS[i], inS[j] = False, True
                    M, val, moved = Mn, vn, True
                    break
            if moved:
                break
        if not moved:
            break
        swaps += 1
    return val, np.flatnonzero(inS), swaps


def round_methods(
    G, C, kind, k, w, bound, rng, T=21, eps_grid=(0.2, 0.5, 0.8), derand=True
):
    """Certified ratios (1 = certified optimal) and times for all methods; same practical variants as pipeline.py."""
    n = G.shape[2]
    C = np.zeros((n, n)) if C is None else C
    ratio = (lambda v: bound / v) if kind == "A" else (lambda v: v / bound)
    out = {}
    t = time.time()
    sup, Y, lam, r = whiten_groups(G, w)
    t_white = time.time() - t
    Jtop = np.argsort(-w)[:k]
    out["top-k"] = (ratio(value(G, C, Jtop, kind)), 0.0)
    t = time.time()
    v, _ = best_of(G, C, kind, k, sup, w[sup], T, rng)
    out["plain"] = (ratio(v), time.time() - t + t_white)
    t = time.time()
    best, bestJ, cs = None, None, {}
    for e in eps_grid:
        cs[e] = calibrate(w[sup], lam, r, e, k)
        v, J = best_of(
            G,
            C,
            kind,
            k,
            sup,
            boosted_p(w[sup], lam, r, e, cs[e]),
            T // len(eps_grid),
            rng,
            w=w,
        )
        if best is None or better(kind, v, best):
            best, bestJ = v, J
    out["BF"] = (ratio(best), time.time() - t + t_white)
    if derand:
        t = time.time()
        bd = None
        for e in eps_grid:
            x = derandomized(Y, w[sup], lam, r, e, k, cs[e])
            vv = value(G, C, fill(sup[x], sup, w, k), kind)
            bd = vv if bd is None or better(kind, vv, bd) else bd
        out["DF"] = (ratio(bd), time.time() - t + t_white)
    t = time.time()
    v, _, sw1 = block_local_search(G, C, kind, k, Jtop)
    out["LS"] = (ratio(v), time.time() - t)
    t = time.time()
    v, _, sw2 = block_local_search(G, C, kind, k, bestJ)
    out["BF+LS"] = (ratio(v), time.time() - t)
    return out, dict(support=len(sup), r=r, swaps=(sw1, sw2))
