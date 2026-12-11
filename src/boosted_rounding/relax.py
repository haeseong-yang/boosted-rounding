"""Frank-Wolfe solver for the continuous relaxation  max_{w in [0,1]^m, sum w = k} F(eig(sum_i w_i a_i a_i^T + C))
for rank-one data a_i (rows of Amat) and an optional PSD offset C (e.g. L + ee^T for graph augmentation).

kinds (all written as concave maximization):
  'D': F = sum log(lam)                      criterion det(X)^{1/n}            (maximize)
  'A': F = -sum 1/lam                        criterion tr(X^{-1})              (minimize)
  'E': F = -(1/mu) log sum exp(-mu lam)      criterion lambda_min(X)           (maximize; smoothed)
The Frank-Wolfe gap <grad, s - w> upper-bounds F* - F(w) and gives a certificate for the criterion.
Gradients can optionally be computed with a Gaussian sketch (JL), cost O(m n s) instead of O(m n^2).
"""

import time
import numpy as np


def spectral(kind, lam, mu=None):
    """Return F(lam) and F'(lam) (elementwise derivative)."""
    if kind == "D":
        return np.log(lam).sum(), 1 / lam
    if kind == "A":
        return -(1 / lam).sum(), 1 / lam**2
    if kind == "E":
        lo = lam.min()
        z = np.exp(-mu * (lam - lo))
        return lo - np.log(z.sum()) / mu, z / z.sum()
    raise ValueError(kind)


def criterion(kind, X):
    """Evaluate determinant root, inverse trace, or minimum eigenvalue of an information matrix."""
    lam = np.linalg.eigvalsh(X)
    if kind == "D":
        return np.exp(np.log(np.maximum(lam, 1e-300)).mean())
    if kind == "A":
        return (1 / lam).sum() if lam.min() > 0 else np.inf
    return lam.min()


def solve_relaxation(
    Amat, k, kind, C=None, iters=300, tol=1e-3, sketch=None, rng=None, verbose=False
):
    """Solve the rank-one relaxation by Appendix B Frank–Wolfe iterations.

    :param Amat: Candidate rows of shape (m, n).
    :param k: Total fractional weight on the capped simplex.
    :param kind: D, A, or E criterion.
    :param C: Optional PSD offset with a positive definite uniform start.
    :param iters: Maximum number of iterations.
    :param tol: Relative stopping tolerance.
    :param sketch: Optional Gaussian gradient sketch dimension.
    :param rng: NumPy generator for the sketched gradients.
    :param verbose: Print progress at regular intervals.
    :return: A feasible weight vector and objective, bound and timing diagnostics.
    """
    m, n = Amat.shape
    C = np.zeros((n, n)) if C is None else C
    rng = np.random.default_rng(0) if rng is None else rng
    t0 = time.time()
    w = np.full(m, k / m)
    M = Amat.T @ (w[:, None] * Amat)
    lam0 = np.linalg.eigvalsh(M + C)
    mu = None
    if kind == "E":
        # smoothing error ln(n)/mu = 0.5% of lambda_min at the uniform start (a lower bound on the optimum)
        mu = np.log(n) / (0.005 * lam0.min())
    hist = []
    for it in range(iters):
        lam, U = np.linalg.eigh(M + C)
        F, dF = spectral(kind, lam, mu)
        if sketch is None:
            Y = Amat @ U
            g = (Y**2) @ dF
        else:
            s = sketch
            Gh = (U * np.sqrt(dF)) @ U.T  # G^{1/2}
            S = rng.normal(size=(s, n)) / np.sqrt(s)
            g = ((Amat @ (S @ Gh).T) ** 2).sum(1)
        top = np.argpartition(-g, k)[:k]
        gap = g[top].sum() - g @ w
        hist.append((F, gap))
        if verbose and it % 50 == 0:
            print(it, F, gap)
        if sketch is None and _converged(kind, F, gap, mu, n, tol):
            break
        Ms = Amat[top].T @ Amat[top]
        D = Ms - M
        # golden-section line search on gamma in [0, 1]
        lo_, hi_ = 0.0, 1.0
        phi = lambda gm: spectral(
            kind, np.maximum(np.linalg.eigvalsh(M + gm * D + C), 1e-300), mu
        )[0]
        gr = (np.sqrt(5) - 1) / 2
        a_, b_ = hi_ - gr * (hi_ - lo_), lo_ + gr * (hi_ - lo_)
        fa, fb = phi(a_), phi(b_)
        for _ in range(25):
            if fa < fb:
                lo_, a_, fa = a_, b_, fb
                b_ = lo_ + gr * (hi_ - lo_)
                fb = phi(b_)
            else:
                hi_, b_, fb = b_, a_, fa
                a_ = hi_ - gr * (hi_ - lo_)
                fa = phi(a_)
        gamma = (lo_ + hi_) / 2
        s_vec = np.zeros(m)
        s_vec[top] = 1
        w = (1 - gamma) * w + gamma * s_vec
        M = M + gamma * D
    # final exact certificate (always with exact gradient)
    lam, U = np.linalg.eigh(M + C)
    F, dF = spectral(kind, lam, mu)
    g = ((Amat @ U) ** 2) @ dF
    top = np.argpartition(-g, k)[:k]
    gap = g[top].sum() - g @ w
    info = dict(
        time=time.time() - t0,
        iters=it + 1,
        gap=gap,
        mu=mu,
        value=criterion(kind, M + C),
        bound=_bound(kind, F, gap, mu, n),
    )
    return w, info


def _bound(kind, F, gap, mu, n):
    """Certified bound on the relaxation optimum, in criterion units
    (upper bound for D and E, lower bound on min tr(X^{-1}) for A)."""
    if kind == "D":
        return np.exp((F + gap) / n)
    if kind == "A":
        return -(F + gap)
    return F + gap + np.log(n) / mu


def _converged(kind, F, gap, mu, n, tol):
    """Test the criterion-specific stopping rule using the Frank–Wolfe certificate."""
    if kind == "D":
        return gap / n <= tol
    if kind == "A":
        return gap <= tol * (-F)
    return gap <= tol * max(F, 1e-12)


def project_capped_simplex(v, k, iters=60):
    """Euclidean projection onto {0 <= w <= 1, sum w = k} via bisection on the shift."""
    lo, hi = v.min() - 1, v.max()
    for _ in range(iters):
        tau = (lo + hi) / 2
        if np.clip(v - tau, 0, 1).sum() > k:
            lo = tau
        else:
            hi = tau
    return np.clip(v - (lo + hi) / 2, 0, 1)


def _eval(Amat, C, w, kind, mu, grad=True):
    """Evaluate the rank-one relaxation, gradient and weighted sum at a fractional point."""
    M = Amat.T @ (w[:, None] * Amat)
    lam, U = np.linalg.eigh(M + C)
    lam = np.maximum(lam, 1e-300)
    F, dF = spectral(kind, lam, mu)
    if not grad:
        return F, None, M
    return F, ((Amat @ U) ** 2) @ dF, M


def solve_relaxation_pga(
    Amat, k, kind, C=None, iters=400, tol=1e-3, mu_stages=(0.1, 0.02, 0.005)
):
    """Solve the rank-one relaxation by projected ascent with adaptive restart.

    :param Amat: Candidate row vectors (m, n).
    :param k: Fractional weight budget.
    :param kind: D, A, or E spectral criterion.
    :param C: Optional (n, n) offset with a positive definite uniform start.
    :param iters: Total iteration budget across stages.
    :param tol: Relative Frank–Wolfe gap tolerance.
    :param mu_stages: Smoothing error as fractions of the starting minimum eigenvalue.
    :return: Feasible weights and their original objective and certified bound.
    """
    m, n = Amat.shape
    C = np.zeros((n, n)) if C is None else C
    t0 = time.time()
    w = np.full(m, k / m)
    lam0 = np.linalg.eigvalsh(Amat.T @ (w[:, None] * Amat) + C).min()
    stages = [np.log(n) / (fr * lam0) for fr in mu_stages] if kind == "E" else [None]
    total = 0
    for mu in stages:
        F, g, _ = _eval(Amat, C, w, kind, mu)
        L = 1.0 / max(1e-12, (k / np.abs(g).max()))  # initial curvature guess
        y, Fy, gy, tk = w.copy(), F, g, 1.0
        for it in range(iters // len(stages)):
            total += 1
            while True:
                wn = project_capped_simplex(y + gy / L, k)
                Fn, _, _ = _eval(Amat, C, wn, kind, mu, grad=False)
                d = wn - y
                if Fn >= Fy + gy @ d - 0.5 * L * (d @ d) - 1e-12 * abs(Fy):
                    break
                L *= 2
            if Fn < F:  # adaptive restart
                tk, y = 1.0, w.copy()
                Fy, gy, _ = _eval(Amat, C, y, kind, mu)
                continue
            tn = (1 + np.sqrt(1 + 4 * tk**2)) / 2
            y = project_capped_simplex(wn + ((tk - 1) / tn) * (wn - w), k)
            w, F, tk = wn, Fn, tn
            Fy, gy, _ = _eval(Amat, C, y, kind, mu)
            L *= 0.8
            if it % 20 == 0:
                Fw, gw, _ = _eval(Amat, C, w, kind, mu)
                top = np.argpartition(-gw, k)[:k]
                if _converged(kind, Fw, gw[top].sum() - gw @ w, mu, n, tol):
                    break
    F, g, M = _eval(Amat, C, w, kind, mu)
    top = np.argpartition(-g, k)[:k]
    gap = g[top].sum() - g @ w
    return w, dict(
        time=time.time() - t0,
        iters=total,
        gap=gap,
        mu=mu,
        value=criterion(kind, M + C),
        bound=_bound(kind, F, gap, mu, n),
    )
