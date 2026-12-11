"""Validated public API for cardinality-constrained spectral design.

Practical rounding uses calibrated probabilities and a best-of-samples search.
These heuristics are not a substitute for checking the assumptions of the paper.
"""

from dataclasses import dataclass
from numbers import Integral
from typing import Literal
from numpy.typing import ArrayLike
import numpy as np
from . import relax, pipeline, rank_general

Criterion = Literal["D", "A", "E"]
DesignMethod = Literal["boosted", "derandomized", "plain", "scaled", "top-k"]


@dataclass(frozen=True)
class RoundingResult:
    indices: np.ndarray
    objective: float
    theta_scale: float | None
    expected_size: float | None
    used_top_k: bool
    target_met: bool | None
    feasible_draws: int


@dataclass(frozen=True)
class DesignResult:
    indices: np.ndarray
    objective: float
    weights: np.ndarray
    relaxation_value: float
    relaxation_bound: float
    certified_ratio: float | None
    rounding: RoundingResult
    relaxation_info: dict


def _inputs(factors, k, criterion, offset):
    """Validate the shapes, objective and offset for cardinality-constrained design."""
    a = np.asarray(factors, dtype=float)
    if a.ndim not in (2, 3) or any(s == 0 for s in a.shape) or not np.isfinite(a).all():
        raise ValueError("factors must be a finite, nonempty (m,n) or (m,d,n) array")
    m, n = a.shape[0], a.shape[-1]
    if isinstance(k, bool) or not isinstance(k, Integral) or not 1 <= k <= m:
        raise ValueError("k must be an integer in [1, m]")
    if criterion not in ("D", "A", "E"):
        raise ValueError("criterion must be D, A, or E")
    c = np.zeros((n, n)) if offset is None else np.asarray(offset, dtype=float)
    if (
        c.shape != (n, n)
        or not np.isfinite(c).all()
        or not np.allclose(c, c.T, rtol=1e-10, atol=1e-12)
    ):
        raise ValueError("offset must be finite and symmetric with shape (n,n)")
    c = (c + c.T) / 2
    ev = np.linalg.eigvalsh(c)
    if ev[0] < -1e-12 * max(np.max(np.abs(ev)), np.finfo(float).tiny):
        raise ValueError("offset must be positive semidefinite")
    return a, int(k), c


def _matrix(a, w, c):
    """Form the weighted information matrix plus its common PSD offset."""
    if a.ndim == 2:
        return a.T @ (w[:, None] * a) + c
    return rank_general.gram(a, w, c)


def _score(a, j, c, kind):
    """Evaluate the selected D, A or E objective, including singular selections."""
    selected = a[j].reshape(-1, a.shape[-1])
    ev = np.linalg.eigvalsh(selected.T @ selected + c)
    threshold = np.finfo(float).eps * len(ev) * max(abs(ev[-1]), np.finfo(float).tiny)
    if kind == "E":
        return float(max(0.0, ev[0]))
    if ev[0] <= threshold:
        return float("inf") if kind == "A" else 0.0
    return float(np.sum(1 / ev) if kind == "A" else np.exp(np.log(ev).mean()))


def _fill(j, order, k):
    """Complete a feasible index set to cardinality k by descending fractional weight."""
    if len(j) == k:
        return np.sort(j)
    chosen = np.zeros(len(order), dtype=bool)
    chosen[j] = True
    return np.sort(np.concatenate((j, order[~chosen[order]][: k - len(j)])))


def _derandomize(v, w, p, r, eps, k, c):
    """Original potential comparison in log space to avoid exponential overflow."""
    theta = c * 2 * np.log(4 * r) / eps
    q = (1 - eps / 2) * w
    order = np.argsort(-w, kind="stable")
    H = (
        theta * ((1 - eps) * np.eye(r) - (v.T * q) @ v)
        if v.ndim == 2
        else theta * ((1 - eps) * np.eye(r) - np.einsum("i,idj,idk->jk", q, v, v))
    )
    s = -np.log1p(-eps / 4)
    logmgf = np.log1p(p * np.expm1(s))
    rest = float(logmgf.sum())
    x = np.zeros(len(w), dtype=bool)
    used = 0
    for i in order:
        b = np.outer(v[i], v[i]) if v.ndim == 2 else v[i].T @ v[i]
        H += theta * q[i] * b
        rest -= logmgf[i]
        h1 = H - theta * b
        v0 = np.logaddexp(
            np.logaddexp.reduce(np.linalg.eigvalsh(H)), s * (used - k) + rest
        )
        v1 = np.logaddexp(
            np.logaddexp.reduce(np.linalg.eigvalsh(h1)), s * (used + 1 - k) + rest
        )
        if v1 < v0 and used < k:
            x[i] = True
            used += 1
            H = h1
    return x


def round_weights(
    factors: ArrayLike,
    weights: ArrayLike,
    k: int,
    *,
    criterion: Criterion = "E",
    offset: ArrayLike | None = None,
    method: DesignMethod = "boosted",
    epsilon: float = 0.5,
    trials: int = 21,
    seed: int | np.random.Generator | None = None,
    calibrate: bool = True,
) -> RoundingResult:
    """Select exactly k candidates using a practical spectral design heuristic.

    :param factors: Row vectors (m, n) or row factors (m, d, n).
    :param weights: Fractional weights of length m that sum to k.
    :param k: Required cardinality.
    :param criterion: D maximizes determinant root, A minimizes inverse trace,
        and E maximizes the smallest eigenvalue.
    :param offset: Optional common PSD matrix of shape (n, n).
    :param method: Boosted, derandomized, plain, scaled, or top-k.
    :param epsilon: Parameter for practical probabilities or potentials.
    :param trials: Number of random attempts before selection and fill.
    :param seed: NumPy random seed or generator.
    :param calibrate: Scale the boost toward expected size k - sqrt(k).
    :return: Selected indices, original objective, and calibration diagnostics.

    For randomization, infeasible draws are discarded and feasible draws can
    be filled. The best objective is compared with top-k. This is a
    cardinality heuristic, with potentially different draws from the paper's
    fixed experiment protocols.
    """
    a, k, c = _inputs(factors, k, criterion, offset)
    w = np.asarray(weights, dtype=float)
    if (
        w.shape != (len(a),)
        or not np.isfinite(w).all()
        or np.any(w < -1e-9)
        or np.any(w > 1 + 1e-9)
        or not np.isclose(w.sum(), k, rtol=0, atol=1e-7 * max(1, k))
    ):
        raise ValueError("weights must be in [0,1] and sum to k")
    w = np.clip(w, 0, 1)
    if method not in ("boosted", "derandomized", "plain", "scaled", "top-k"):
        raise ValueError("unknown rounding method")
    if not np.isfinite(epsilon) or not 0 < epsilon < 1:
        raise ValueError("epsilon must be in (0,1)")
    if isinstance(trials, bool) or not isinstance(trials, Integral) or trials < 1:
        raise ValueError("trials must be a positive integer")
    order = np.argsort(-w, kind="stable")
    top = np.sort(order[:k])
    best = top
    score = _score(a, top, c, criterion)
    used_top = True
    count = 0
    theta = expected = met = None
    if method == "top-k" or k == len(a):
        return RoundingResult(best, score, theta, expected, True, met, count)
    sup = np.flatnonzero(w > 0)
    if method in ("plain", "scaled"):
        p = w[sup] if method == "plain" else (1 - epsilon / 2) * w[sup]
        expected = float(p.sum())
        v = None
    else:
        white = pipeline.whiten_support if a.ndim == 2 else rank_general.whiten_groups
        sup, v, lam, r = white(a, w, thresh=0.0)
        if r == 0:
            return RoundingResult(best, score, None, None, True, None, 0)
        target = k - np.sqrt(k)
        # Explicitly flag unattainable expected-size target at theta scale zero.
        theta = pipeline.calibrate(w[sup], lam, r, epsilon, k) if calibrate else 1.0
        p = pipeline.boosted_p(w[sup], lam, r, epsilon, theta)
        expected = float(p.sum())
        met = bool(expected <= target + 1e-10 * max(1, k))
    rng = np.random.default_rng(seed)
    masks = (
        (_derandomize(v, w[sup], p, r, epsilon, k, theta) for _ in range(1))
        if method == "derandomized"
        else (rng.random(len(sup)) < p for _ in range(trials))
    )
    for mask in masks:
        if mask.sum() > k:
            continue
        count += 1
        j = _fill(sup[mask], order, k)
        val = _score(a, j, c, criterion)
        if pipeline.better(criterion, val, score):
            best, score, used_top = j, val, False
    return RoundingResult(best, score, theta, expected, used_top, met, count)


def solve(
    factors: ArrayLike,
    k: int,
    *,
    criterion: Criterion = "E",
    offset: ArrayLike | None = None,
    solver: Literal["apg", "fw"] = "apg",
    method: DesignMethod = "boosted",
    epsilon: float = 0.5,
    trials: int = 21,
    seed: int | np.random.Generator | None = None,
    iterations: int = 400,
    tolerance: float = 1e-3,
    calibrate: bool = True,
) -> DesignResult:
    """Solve a fractional spectral design relaxation, then round it.

    :param factors: Candidate vectors (m, n) or factors (m, d, n).
    :param k: Required cardinality.
    :param criterion: D, A, or E spectral goal.
    :param offset: Optional common PSD matrix (n, n).
    :param solver: Accelerated projected gradient, or Frank–Wolfe for vectors.
    :param method: Practical rounding method passed to round_weights.
    :param epsilon: Rounding loss parameter passed to round_weights.
    :param trials: Number of random rounding attempts.
    :param seed: NumPy random seed or generator.
    :param iterations: Iteration cap for the fractional solver.
    :param tolerance: Relative stopping criterion.
    :param calibrate: Scale boost for the practical expected-size target.
    :return: Fractional solution, bound, and rounded set with objective ratio.

    The uniform information matrix must be numerically positive definite.
    The ratio uses the numerical Frank–Wolfe bound of Appendix B.
    """
    a, k, c = _inputs(factors, k, criterion, offset)
    if solver not in ("apg", "fw") or (solver == "fw" and a.ndim == 3):
        raise ValueError("solver must be apg, or fw for rank-one factors")
    if (
        isinstance(iterations, bool)
        or not isinstance(iterations, Integral)
        or iterations < 3
    ):
        raise ValueError("iterations must be an integer >= 3")
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("tolerance must be positive")
    m, n = len(a), a.shape[-1]
    ev = np.linalg.eigvalsh(_matrix(a, np.full(m, k / m), c))
    if ev[0] <= np.finfo(float).eps * n * max(abs(ev[-1]), np.finfo(float).tiny):
        raise ValueError(
            "uniform information matrix is numerically singular; reduce to its span or provide a valid PSD offset"
        )
    if k == m or n == 1:
        # Exact solution; avoids argpartition(k=m) and log(1) smoothing.
        j = (
            np.arange(m)
            if k == m
            else np.argsort(-(a.reshape(m, -1) ** 2).sum(1), kind="stable")[:k]
        )
        w = np.zeros(m)
        w[j] = 1
        v = _score(a, j, c, criterion)
        info = dict(value=v, bound=v, gap=0.0, iters=0, time=0.0, exact=True)
    else:
        fn = (
            rank_general.solve_relaxation_groups
            if a.ndim == 3
            else (
                relax.solve_relaxation_pga
                if solver == "apg"
                else relax.solve_relaxation
            )
        )
        w, info = fn(a, k, criterion, C=c, iters=iterations, tol=tolerance)
    if not np.isfinite(w).all() or not np.isfinite(info["bound"]):
        raise FloatingPointError("relaxation returned nonfinite weights or bound")
    result = round_weights(
        a,
        w,
        k,
        criterion=criterion,
        offset=c,
        method=method,
        epsilon=epsilon,
        trials=trials,
        seed=seed,
        calibrate=calibrate,
    )
    b = float(info["bound"])
    v = result.objective
    if criterion == "A":
        b = max(0.0, b)
        ratio = b / v if v > 0 else None
    else:
        ratio = v / b if b > 0 else None
    return DesignResult(
        result.indices, v, w, float(info["value"]), b, ratio, result, info
    )
