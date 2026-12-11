"""Relaxation solvers: our methods (Frank-Wolfe for D and A, accelerated projected gradient with smoothing
continuation for E; Section 7) versus the projected entropic mirror descent of Allen-Zhu, Li, Singh, Wang
(Math. Program. 2021, Algorithm 3 with Algorithm 4, and the practical choices of their Section 4.1):
  - start at uniform weights; multiplicative update w <- w * exp(-eta g), normalized, then KL projection onto
    {w in simplex, w_i <= 1/k}; pi = k w;
  - D: f = -(1/n) log det, A: f = tr(Sigma^{-1})/n, with backtracking (eta = 1, halved until
    f(w+) <= f(w) + 0.5 <g, w+ - w>), stopped after 100 iterations;
  - E: f = ||Sigma^{-1}||_op = 1/lambda_min (a subgradient), eta_t = gamma0/sqrt(t+1), gamma0 halved whenever the
    objective doubles, stopped after 1000 iterations.
Their method has no stopping certificate; we evaluate the iterates of both methods with the same duality-gap
certificate (Section 7), which is valid at any feasible point. Certificate time is excluded from all timings.
"""

import sys, time
import numpy as np
from boosted_rounding.relax import (
    solve_relaxation,
    solve_relaxation_pga,
    _eval,
    _bound,
    criterion,
)
from exp6_scale import design_instance
from graph_inputs import laplacian_offset, candidates

from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"


def certificate(Amat, C, w, kind, k, extra_mu=()):
    """Value and certified bound on the relaxation optimum at w (upper bound for D and E, lower bound for A).
    For E, the smoothed bound is valid for every mu; we take the best over a wide grid."""
    M = Amat.T @ (w[:, None] * Amat) + C
    val = criterion(kind, M)
    n = M.shape[0]
    lam0 = max(np.linalg.eigvalsh(M)[0], 1e-12)
    mus = (
        [None]
        if kind != "E"
        else [np.log(n) / (f * lam0) for f in 10.0 ** -np.arange(0.5, 6.01, 0.25)]
        + list(extra_mu)
    )
    best = None
    for mu in mus:
        F, g, _ = _eval(Amat, C, w, kind, mu)
        top = np.argpartition(-g, k)[:k]
        bnd = _bound(kind, F, g[top].sum() - g @ w, mu, n)
        if best is None or (bnd > best if kind == "A" else bnd < best):
            best = bnd
    return val, best


def rel(kind, val, bnd):
    """Relative gap between a value and a bound; inf if the bound is vacuous."""
    if kind == "A":
        return (val - bnd) / bnd if bnd > 0 else np.inf
    return (bnd - val) / val if val > 0 else np.inf


def kl_cap_project(v, b):
    """KL projection of a positive vector v (sum 1) onto {w in simplex, w_i <= b} (Algorithm 4)."""
    order = np.argsort(-v)
    vs = v[order]
    tail = np.cumsum(vs[::-1])[::-1]  # tail[q] = sum_{i >= q} vs[i]
    q = np.arange(len(v))
    Cq = (1 - q * b) / np.maximum(tail, 1e-300)
    ok = np.flatnonzero((Cq > 0) & (Cq * vs <= b))
    if len(ok) == 0:
        return np.full_like(v, 1 / len(v))
    q = ok[0]  # smallest number of capped entries
    out = np.empty_like(v)
    out[order[:q]] = b
    out[order[q:]] = Cq[q] * vs[q:]
    return out


def md_objective(Amat, C, w, kind, k):
    """Evaluate the convex mirror-descent objective and its gradient at simplex weights."""
    M = Amat.T @ ((k * w)[:, None] * Amat) + C
    lam, U = np.linalg.eigh(M)
    lam = np.maximum(lam, 1e-300)
    n = len(lam)
    if kind == "D":
        f, G = -np.log(lam).sum() / n, -(U / lam) @ U.T / n
    elif kind == "A":
        f, G = (1 / lam).sum() / n, -(U / lam**2) @ U.T / n
    else:
        f, G = 1 / lam[0], -np.outer(U[:, 0], U[:, 0]) / lam[0] ** 2
    g = k * ((Amat @ G) * Amat).sum(1)
    return f, g


def mirror_descent(Amat, C, kind, k, iters, checkpoints):
    """Run capped entropic mirror descent and return the requested timed weight checkpoints."""
    m = len(Amat)
    w = np.full(m, 1 / m)
    f, g = md_objective(Amat, C, w, kind, k)
    gamma0, out, t0, paused = 1.0, {}, time.time(), 0.0
    for t in range(1, iters + 1):
        if kind in "DA":
            eta = 1.0
            for _ in range(60):
                z = -eta * g
                wn = kl_cap_project(
                    w * np.exp(z - z.max()) / (w * np.exp(z - z.max())).sum(), 1 / k
                )
                fn, gn = md_objective(Amat, C, wn, kind, k)
                if fn <= f + 0.5 * g @ (wn - w):
                    break
                eta /= 2
        else:
            eta = gamma0 / np.sqrt(t)
            z = -eta * g
            wn = kl_cap_project(
                w * np.exp(z - z.max()) / (w * np.exp(z - z.max())).sum(), 1 / k
            )
            fn, gn = md_objective(Amat, C, wn, kind, k)
            if fn >= 2 * f:
                gamma0 /= 2
        w, f, g = wn, fn, gn
        if t in checkpoints:
            out[t] = (time.time() - t0 - paused, k * w.copy())
    return out


def ours(Amat, C, kind, k, tol, method):
    """Run the chosen Frank–Wolfe or APG solver and extract the weight and timing record."""
    if method == "FW":
        w, info = solve_relaxation(Amat, k, kind, C=C, iters=2000, tol=tol)
    else:
        w, info = solve_relaxation_pga(Amat, k, kind, C=C, iters=1200, tol=tol)
    return info["time"], w, info["iters"], info["mu"]


def instances(rng):
    """Yield fixed synthetic and prepared real-data cases with offsets and criteria."""
    yield (
        "synthetic m=30,000 n=60 k=400",
        design_instance(rng, 30000, 60),
        None,
        400,
        "DAE",
    )
    yield "Housing k=20", np.load(DATA / "housing.npy"), None, 20, "DAE"
    yield "Regensburg k=35", np.load(DATA / "regensburg.npy"), None, 35, "DAE"
    E = np.load(DATA / "dolphins_edges.npy")
    yield (
        "Dolphins k=50 (graph)",
        candidates(62, E, rng, sample=1500),
        laplacian_offset(62, E),
        50,
        "AE",
    )
    yield (
        "synthetic m=100,000 n=100 k=500",
        design_instance(rng, 100000, 100),
        None,
        500,
        "DAE",
    )


if __name__ == "__main__":
    if len(sys.argv) > 1:
        DATA = Path(sys.argv[1])
    rng = np.random.default_rng(12)
    for name, Amat, C, k, kinds in instances(rng):
        n = Amat.shape[1]
        C = np.zeros((n, n)) if C is None else C
        for kind in kinds:
            iters = 100 if kind in "DA" else 1000
            cps = ({10, 30, 100} if kind in "DA" else {30, 100, 300, 1000}) | {
                3 * iters
            }
            pts = []  # (label, time, w, mu)
            for t, (tt, w) in sorted(
                mirror_descent(Amat, C, kind, k, 3 * iters, cps).items()
            ):
                pts.append((f"MD {t}{'*' if t == iters else ''} it", tt, w, None))
            for method in ["FW", "APG"] if kind in "DA" else ["APG"]:
                for tol in (1e-3, 1e-4):
                    tt, w, it, mu = ours(Amat, C, kind, k, tol, method)
                    pts.append((f"{method} tol {tol:.0e} ({it} it)", tt, w, mu))
            certs = [
                certificate(Amat, C, w, kind, k, [] if mu is None else [mu])
                for _, _, w, mu in pts
            ]
            best = max(b for _, b in certs) if kind == "A" else min(b for _, b in certs)
            print(
                f"{name} [{kind}]  (best bound over all points: {best:.6g})", flush=True
            )
            for (lab, tt, _, _), (v, b) in zip(pts, certs):
                print(
                    f"    {lab:24s} {tt:7.2f}s   own certified gap {rel(kind, v, b):8.1e}   gap to best bound {rel(kind, v, best):8.1e}",
                    flush=True,
                )
