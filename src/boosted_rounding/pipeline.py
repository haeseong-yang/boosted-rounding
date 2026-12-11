"""Relax-and-round pipeline with certified approximation ratios (rank-one data, optional PSD offset C)."""

import time
import numpy as np
from .rws import boosted_probabilities
from .relax import criterion


def whiten_support(Amat, w, sketch=None, eta=0.25, rng=None, thresh=1e-9):
    """Whitened vectors b_i (rows) and leverage scores lambda_i for i in supp(w).
    With sketch=q, lambda_i is a JL estimate inflated by 1/(1-eta) (an overestimate w.h.p.)."""
    sup = np.nonzero(w > thresh)[0]
    Aw = Amat[sup].T @ (w[sup, None] * Amat[sup])
    ev, U = np.linalg.eigh(Aw)
    keep = ev > 1e-10 * ev.max()
    T = (U[:, keep] / np.sqrt(ev[keep])).T  # r x n
    if sketch is None:
        Bv = Amat[sup] @ T.T  # |sup| x r
        lam = (Bv**2).sum(1)
    else:
        rng = np.random.default_rng(0) if rng is None else rng
        S = rng.normal(size=(sketch, T.shape[0])) / np.sqrt(sketch)
        lam = ((Amat[sup] @ (S @ T).T) ** 2).sum(1) / (1 - eta)
        Bv = None
    return sup, Bv, lam, int(keep.sum())


def value(Amat, C, J, kind):
    """Evaluate the original spectral objective of the selected rank-one information matrix."""
    X = Amat[J].T @ Amat[J] + C
    return criterion(kind, X)


def better(kind, a, b):
    """Choose the direction of strict improvement for a spectral objective."""
    return a < b if kind == "A" else a > b


def boosted_p(w, lam, r, eps, c=1.0):
    """Evaluate Equation (3) with a multiplicative scale on the theoretical boost."""
    th = c * 2 * np.log(4 * r) / eps
    return boosted_probabilities(w, lam, r, eps, theta=th)


def calibrate(w, lam, r, eps, k):
    """Largest theta-scale c in [0,1] with sum p <= k - sqrt(k) (c = 1 is the theoretical choice)."""
    target = k - np.sqrt(k)
    if boosted_p(w, lam, r, eps).sum() <= target:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(40):
        mid = (lo + hi) / 2
        lo, hi = (
            (mid, hi) if boosted_p(w, lam, r, eps, mid).sum() <= target else (lo, mid)
        )
    return lo


def fill(J, sup, w, k):
    """Add the highest-weight unselected support items until |J| = k (keeps any spectral guarantee)."""
    if len(J) >= k:
        return J
    chosen = set(J.tolist())
    extra = [i for i in sup[np.argsort(-w[sup])] if i not in chosen][: k - len(J)]
    return np.concatenate([J, np.array(extra, dtype=int)])


def best_of(Amat, C, kind, k, sup, p, T, rng, w=None):
    """Return the best rank-one draw using historical feasibility retries and optional fill."""
    best, bestJ = None, None
    for _ in range(T):
        for _ in range(200):
            x = rng.random(len(sup)) < p
            if x.sum() <= k:
                break
        J = sup[x]
        if len(J) > k:  # still infeasible: drop random indices
            J = rng.choice(J, k, replace=False)
        if w is not None:
            J = fill(J, sup, w, k)
        v = value(Amat, C, J, kind)
        if best is None or better(kind, v, best):
            best, bestJ = v, J
    return best, bestJ


def derandomized(Bv, w_sup, lam, r, eps, k, c=1.0):
    """Algorithm 2 (cardinality only, hard cap k) in whitened coordinates; returns a boolean mask over supp.
    Items are processed in order of decreasing weight (the guarantee holds for any order)."""
    order = np.argsort(-w_sup)
    Bv, w_sup, lam = Bv[order], w_sup[order], lam[order]
    th = c * 2 * np.log(4 * r) / eps
    p = np.minimum(1.0, (1 - eps / 2) * w_sup * (1 + th * lam))
    q = (1 - eps / 2) * w_sup
    s = np.log(1 / (1 - eps / 4))
    H = th * ((1 - eps) * np.eye(r) - (Bv.T * q) @ Bv)  # theta[(1-eps)I - Q]
    logmgf = np.log1p(p * np.expm1(s))
    rest = logmgf.sum()
    used = 0
    x = np.zeros(len(w_sup), bool)
    for i in range(len(w_sup)):
        b = Bv[i]
        H = H + th * q[i] * np.outer(b, b)  # remove q_i B_i from the undecided part
        rest -= logmgf[i]
        v0 = np.exp(np.linalg.eigvalsh(H)).sum() + np.exp(s * (used - k) + rest)
        H1 = H - th * np.outer(b, b)
        v1 = np.exp(np.linalg.eigvalsh(H1)).sum() + np.exp(s * (used + 1 - k) + rest)
        if v1 < v0 and used < k:
            x[i], H, used = True, H1, used + 1
    out = np.zeros(len(x), bool)
    out[order] = x
    return out


def round_all(
    Amat,
    C,
    kind,
    k,
    w,
    bound,
    rng,
    T=21,
    eps_grid=(0.1, 0.2, 0.3, 0.5, 0.7),
    derand=True,
    derand_eps=(0.2, 0.5, 0.8),
):
    """Run the rank-one practical rounding comparisons with the prespecified stream and accuracy grid."""
    out = {}
    C = np.zeros((Amat.shape[1],) * 2) if C is None else C
    t = time.time()
    sup, Bv, lam, r = whiten_support(Amat, w)
    t_white = time.time() - t
    ratio = (lambda v: bound / v) if kind == "A" else (lambda v: v / bound)
    # top-k weights
    J = np.argsort(-w)[:k]
    out["top-k weights"] = (ratio(value(Amat, C, J, kind)), 0.0)
    # plain p = w
    t = time.time()
    v, _ = best_of(Amat, C, kind, k, sup, w[sup], T, rng)
    out["plain (best of %d)" % T] = (ratio(v), time.time() - t + t_white)
    # boosted: for each eps in a small grid, calibrate the theta-scale so that sum p <= k - sqrt(k)
    t = time.time()
    best, cs = None, {}
    for e in derand_eps:
        cs[e] = calibrate(w[sup], lam, r, e, k)
        v, _ = best_of(
            Amat,
            C,
            kind,
            k,
            sup,
            boosted_p(w[sup], lam, r, e, cs[e]),
            T // len(derand_eps),
            rng,
            w=w,
        )
        best = v if best is None or better(kind, v, best) else best
    out["boosted+fill (best of %d)" % T] = (ratio(best), time.time() - t + t_white)
    eps = {e: round(c, 3) for e, c in cs.items()}
    if derand:
        t = time.time()
        best = None
        for e in derand_eps:
            x = derandomized(Bv, w[sup], lam, r, e, k, cs[e])
            vv = value(Amat, C, fill(sup[x], sup, w, k), kind)
            best = vv if best is None or better(kind, vv, best) else best
        out["derandomized+fill"] = (ratio(best), time.time() - t + t_white)
    return out, dict(support=len(sup), r=r, eps=eps)
