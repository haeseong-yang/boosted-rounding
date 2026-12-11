"""Algorithm 3 and its Section 6 practical grid for row-oriented PSD factors."""

from dataclasses import dataclass
from math import ceil, sqrt
import numpy as np

NUS = (0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.5, 3.0, 4.0, 5.0)


@dataclass(frozen=True)
class SwapResult:
    """Final subset and stopping diagnostics for the theoretical Algorithm 3."""

    indices: np.ndarray
    spectral_value: float
    iterations: int
    reason: str


def action(eigenvalues, alpha):
    """Solve tr(A)=1 with c+alpha*z_min positive by bisection."""
    shifts = alpha * (eigenvalues - eigenvalues[0])
    lo, hi = 1.0, sqrt(len(shifts))
    for _ in range(53):
        mid = (lo + hi) / 2
        if np.sum((mid + shifts) ** -2) > 1.0:
            lo = mid
        else:
            hi = mid
    return 1.0 / (hi + shifts)


def choose_pair(y, in_set, eigenvectors, action_root, alpha):
    """Contract both trace scores in the eigenbasis of the current sum."""
    m, d, r = y.shape
    rotated = (y.reshape(m * d, r) @ eigenvectors) ** 2
    diagonal = rotated.reshape(m, d, r).sum(axis=1)
    numerator = diagonal @ action_root**2
    leverage = 2 * alpha * (diagonal @ action_root)
    remove = np.flatnonzero(in_set & (leverage < 1))
    add = np.flatnonzero(~in_set)
    if len(remove) == 0 or len(add) == 0:
        return None
    return (
        int(remove[np.argmin(numerator[remove] / (1 - leverage[remove]))]),
        int(add[np.argmax(numerator[add] / (1 + leverage[add]))]),
    )


def algorithm3(y: np.ndarray, initial: np.ndarray, epsilon: float) -> SwapResult:
    """Run Algorithm 3 on its positive-weight support in whitened coordinates.

    :param y: Row factors of B_i, shape (m, d, r).
    :param initial: Distinct starting indices of length k in the support.
    :param epsilon: Theorem parameter in (0, 1/3].
    :return: Final indices, whitened score, and reason for stopping.

    Proposition 5.2 gives the target when the whitened weighted sum is the
    identity and the cardinality threshold is met. In floating point, a
    target stop requires a freshly computed score above the threshold by
    a roundoff margin. The score is recomputed from the returned set on
    every exit.
    """
    if not 0 < epsilon <= 1 / 3:
        raise ValueError("Theorem parameter epsilon must lie in (0, 1/3]")
    m, d, r = y.shape
    idx = np.asarray(initial)
    if (
        not np.issubdtype(idx.dtype, np.integer)
        or idx.ndim != 1
        or not len(idx)
        or len(np.unique(idx)) != len(idx)
        or np.any((idx < 0) | (idx >= m))
    ):
        raise ValueError("Initial indices must form a nonempty subset of the pool")
    mask = np.zeros(m, dtype=bool)
    mask[idx] = True
    k = len(idx)
    target = 1 - 3 * float(epsilon)

    def selected_sum():
        rows = y[mask].reshape(-1, r)
        return rows.T @ rows

    def clears_target(z):
        # The trace of the PSD sum bounds its spectral norm and scales the
        # Gram-product error. Account for the dot-product length and the
        # eigensolver dimension, with unit scale for roundoff in the threshold.
        scale = max(1.0, float(z.sum()))
        margin = 8 * np.finfo(z.dtype).eps * (k * d + r) * scale
        return float(z[0]) - target > margin

    matrix = selected_sum()
    alpha, limit = sqrt(r) / epsilon, ceil(k / epsilon)
    for iteration in range(limit + 1):
        z, v = np.linalg.eigh(matrix)
        if z[0] >= target or iteration == limit:
            if iteration:
                # If the check is inconclusive, continue from the rebuilt sum.
                matrix = selected_sum()
                z, v = np.linalg.eigh(matrix)
            if clears_target(z):
                return SwapResult(
                    np.flatnonzero(mask), float(z[0]), iteration, "target"
                )
        if iteration == limit:
            return SwapResult(
                np.flatnonzero(mask), float(z[0]), iteration, "iteration_limit"
            )
        pair = choose_pair(y, mask, v, action(z, alpha), alpha)
        if pair is None:
            z = np.linalg.eigvalsh(selected_sum())
            reason = "target" if clears_target(z) else "no_eligible_pair"
            return SwapResult(np.flatnonzero(mask), float(z[0]), iteration, reason)
        i, j = pair
        mask[i], mask[j] = False, True
        matrix += y[j].T @ y[j] - y[i].T @ y[i]


def woodbury_update(a_root, added, removed, alpha):
    """Appendix A.1: (A^{-1/2} + alpha (P-N))^{-1}, with row factors."""
    u = np.sqrt(alpha) * np.concatenate((added.T, removed.T), axis=1)
    signature = np.diag(np.r_[np.ones(len(added)), -np.ones(len(removed))])
    product = a_root @ u
    return a_root - product @ np.linalg.solve(signature + u.T @ product, product.T)


@dataclass(frozen=True)
class PracticalSwapResult:
    """Result of the practical block-exchange grid.

    The reported objective is evaluated in original coordinates. The whitened
    score is the minimum eigenvalue of the selected sum in whitened coordinates.
    """

    indices: np.ndarray
    objective: float
    nu: float
    candidate: str
    whitened_minimum: float
    rank: int


def _find_constant(
    eigenvalues: np.ndarray, alpha: float, rank: int, iterations: int = 50
) -> float:
    """Find the action shift by bisection as in the original practical wrapper.

    :param eigenvalues: Eigenvalues of the current whitened sum, shape (rank,).
    :param alpha: Positive learning rate.
    :param rank: Dimension of the whitened space.
    :param iterations: Number of bisection steps.
    :return: Shift c where trace((c I + alpha Z)^-2) is approximately one.
    """
    lo, hi = -alpha * eigenvalues[0], sqrt(rank)
    for _ in range(iterations):
        c = (lo + hi) / 2
        if (1.0 / (c + alpha * eigenvalues) ** 2).sum() > 1:
            lo = c
        else:
            hi = c
    return (lo + hi) / 2 + 1e-15


def _practical_candidates(
    whitened: np.ndarray, initial: np.ndarray, alpha: float, limit: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return the spectral-best and terminal candidate sets for one learning rate.

    :param whitened: Row factors of B_i, shape (m, d, r).
    :param initial: Distinct indices in the supplied candidate pool.
    :param alpha: Positive learning rate.
    :param limit: Maximum number of swaps.
    :return: Two arrays of local indices, each in increasing order.
    """
    m, d, r = whitened.shape
    mask = np.zeros(m, dtype=bool)
    mask[initial] = True
    rows = whitened[mask].reshape(-1, r)
    current = rows.T @ rows
    best_value = -np.inf
    best = initial
    seen = {np.packbits(mask).tobytes()}
    stall = 0
    for _ in range(limit):
        eigenvalues, basis = np.linalg.eigh(current)
        smallest = eigenvalues[0]
        if smallest > best_value + 1e-12:
            best_value, best, stall = smallest, np.flatnonzero(mask), 0
        else:
            stall += 1
            if stall >= r and smallest > 1e-12:
                break
        denominator = _find_constant(eigenvalues, alpha, r) + alpha * eigenvalues
        terms = ((whitened.reshape(-1, r) @ basis) ** 2).reshape(m, d, r).sum(axis=1)
        numerator = terms @ (1 / denominator**2)
        penalty = 2 * alpha * (terms @ (1 / denominator))
        remove = np.flatnonzero(mask & (penalty < 1))
        add = np.flatnonzero(~mask)
        if not len(remove) or not len(add):
            break
        i = remove[np.argmin(numerator[remove] / (1 - penalty[remove]))]
        j = add[np.argmax(numerator[add] / (1 + penalty[add]))]
        mask[i], mask[j] = False, True
        current += whitened[j].T @ whitened[j] - whitened[i].T @ whitened[i]
        key = np.packbits(mask).tobytes()
        if key in seen:
            break
        seen.add(key)
    return best, np.flatnonzero(mask)


def practical_swap(
    factors: np.ndarray,
    weights: np.ndarray,
    k: int,
    *,
    criterion: str = "E",
    offset: np.ndarray | None = None,
    nus: tuple[float, ...] = NUS,
    pool: np.ndarray | None = None,
    max_iterations: int | None = None,
) -> PracticalSwapResult:
    """Apply the practical Algorithm 3 wrapper to a spectral design problem.

    Track the best whitened minimum eigenvalue within each trajectory. Compare
    its spectral-best and terminal candidates by the original objective across
    the grid. The default pool is all candidates, as in the original rank-one
    wrapper. Whitening uses the weighted sum alone. This is the experiment's
    practical baseline, distinct from the theoretical iteration in algorithm3.

    :param factors: Candidate row vectors (m, n) or block factors (m, d, n).
    :param weights: Fractional weights in [0, 1] of length m that sum to k.
    :param k: Number of distinct candidates to select.
    :param criterion: D, A, or E spectral objective.
    :param offset: Optional common (n, n) positive semidefinite offset.
    :param nus: Positive grid multipliers in alpha = nu sqrt(r).
    :param pool: Optional eligible candidate indices.
    :param max_iterations: Optional cap per grid point.
    :return: Chosen set, original objective, and winning grid diagnostics.
    """
    from .relax import criterion as score

    g = np.asarray(factors, dtype=float)
    if g.ndim == 2:
        g = g[:, None, :]
    w = np.asarray(weights, dtype=float)
    if g.ndim != 3 or not g.size or w.shape != (len(g),):
        raise ValueError("Expected row or block factors and one weight per candidate")
    if not np.isfinite(g).all() or not np.isfinite(w).all():
        raise ValueError("Factors and weights must be finite")
    if np.any((w < 0) | (w > 1)) or not np.isclose(w.sum(), k, atol=1e-7, rtol=1e-9):
        raise ValueError("Weights must be in [0, 1] and sum to k")
    if not isinstance(k, (int, np.integer)) or isinstance(k, (bool, np.bool_)):
        raise ValueError("k must be an integer")
    pool = np.arange(len(w)) if pool is None else np.asarray(pool)
    if (
        pool.ndim != 1
        or not np.issubdtype(pool.dtype, np.integer)
        or not 1 <= k <= len(pool)
        or len(np.unique(pool)) != len(pool)
        or np.any((pool < 0) | (pool >= len(w)))
    ):
        raise ValueError("The pool must contain at least k distinct candidate indices")
    if (
        criterion not in ("D", "A", "E")
        or not len(nus)
        or any(not np.isfinite(nu) or nu <= 0 for nu in nus)
    ):
        raise ValueError("Select a valid criterion and positive alpha multipliers")
    cap = max(2 * k, 200) if max_iterations is None else max_iterations
    if not isinstance(cap, (int, np.integer)) or cap < 1:
        raise ValueError("max_iterations must be a positive integer")

    _, d, n = g.shape
    c = np.zeros((n, n)) if offset is None else np.asarray(offset, dtype=float)
    if c.shape != (n, n) or not np.isfinite(c).all() or not np.allclose(c, c.T):
        raise ValueError("The offset must be a finite symmetric (n, n) matrix")
    supported = w > 1e-12
    active = g[supported].reshape(-1, n)
    gram = active.T @ (np.repeat(w[supported], d)[:, None] * active)
    eigenvalues, basis = np.linalg.eigh(gram)
    keep = eigenvalues > 1e-10 * eigenvalues[-1]
    rank = int(keep.sum())
    if rank == 0:
        raise ValueError("The weighted sum must have positive numerical rank")
    y = g[pool] @ (basis[:, keep] / np.sqrt(eigenvalues[keep]))
    initial = np.argsort(-w[pool])[:k]
    minimize = criterion == "A"
    best = None
    for nu in nus:
        spectral, terminal = _practical_candidates(y, initial, nu * sqrt(rank), cap)
        for choice, local in (("spectral", spectral), ("terminal", terminal)):
            indices = pool[local]
            selected = g[indices].reshape(-1, n)
            value = score(criterion, selected.T @ selected + c)
            if best is None or (
                value < best.objective if minimize else value > best.objective
            ):
                transformed = y[local].reshape(-1, rank)
                smallest = np.linalg.eigvalsh(transformed.T @ transformed)[0]
                best = PracticalSwapResult(
                    indices, float(value), float(nu), choice, float(smallest), rank
                )
    return best
