"""Weighted-sum rounding and numerical certificates for manuscript Algorithms 1–2."""

from dataclasses import dataclass
from numbers import Integral
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray


PSDMethod = Literal[
    "boosted", "randomized", "derandomized", "plain", "scaled", "capped"
]


@dataclass(frozen=True)
class WeightedSumResult:
    """Selected indices and diagnostics for spectral domination and packing.

    Rank is the whitening rank used to construct probabilities. Diagnostic rank
    and spectral ratio come from a factor-based check when whitening discards
    directions. The projected ratio and normalized residual are also reported.
    """

    indices: NDArray[np.intp]
    probabilities: NDArray[np.float64]
    rank: int
    spectral_ratio: float
    packing_costs: NDArray[np.float64]
    budgets: NDArray[np.float64]
    budget_condition_met: bool
    spectral_ok: bool
    packing_ok: bool
    success: bool
    draws: int
    whitening_error: float
    relative_psd_residual: float
    initial_log_potential: float | None
    final_log_potential: float | None
    diagnostic_rank: int
    projected_spectral_ratio: float
    theorem_eligible: bool


def psd_factors(
    matrices: ArrayLike, *, symmetry_rtol: float = 1e-12
) -> NDArray[np.float64]:
    """Convert explicit PSD matrices to full-width row factors.

    :param matrices: An (m, n, n) array of symmetric PSD candidate matrices.
    :param symmetry_rtol: Relative tolerance for input validation.
    :return: Factors G of shape (m, n, n) with A_i approximately G_i.T @ G_i.
    """
    a = np.asarray(matrices, dtype=float)
    if (
        a.ndim != 3
        or not a.size
        or a.shape[1] != a.shape[2]
        or not np.isfinite(a).all()
        or not 0 <= symmetry_rtol < 1
    ):
        raise ValueError(
            "Expected finite square candidate matrices and a valid tolerance"
        )
    scale = np.max(np.abs(a), axis=(1, 2), keepdims=True)
    if np.any(np.abs(a - a.swapaxes(1, 2)) > symmetry_rtol * scale):
        raise ValueError("Candidate matrices must be symmetric")
    eigenvalues, vectors = np.linalg.eigh(a / 2 + a.swapaxes(1, 2) / 2)
    if np.any(eigenvalues[:, 0] < -symmetry_rtol * np.max(np.abs(eigenvalues), axis=1)):
        raise ValueError("Candidate matrices must be positive semidefinite")
    return np.sqrt(np.maximum(eigenvalues, 0.0))[:, :, None] * vectors.swapaxes(1, 2)


def boosted_probabilities(weights, leverage, rank, epsilon, *, theta=None):
    """Evaluate the independent boost in Equation (3) on a whitened support.

    :param weights: Fractional weights of shape (m,).
    :param leverage: Maximum eigenvalue of each whitened candidate, shape (m,).
    :param rank: Dimension of the whitened range.
    :param epsilon: Requested loss in (0, 1).
    :param theta: Optional explicit boost. None uses the theoretical value.
    :return: Inclusion probabilities of shape (m,).
    """
    if theta is None:
        theta = 2 * np.log(4 * rank) / epsilon
    return np.minimum(1.0, (1 - epsilon / 2) * weights * (1 + theta * leverage))


def _factor_basis(flat, weights):
    """Find an equilibrated whitening transform using QR and SVD of row factors.

    :param flat: Stacked rows of all positive-weight factors, shape (rows, n).
    :param weights: Fractional weights repeated for each row.
    :return: A whitening transform and its numerical support rank.
    """
    weighted = np.sqrt(weights)[:, None] * flat
    scales = np.max(np.abs(weighted), axis=0)
    live = scales > 0
    equilibrated = weighted[:, live] / scales[live]
    triangular = np.linalg.qr(equilibrated, mode="r")
    _, singular, vh = np.linalg.svd(triangular, full_matrices=False)
    keep = singular > np.finfo(float).eps * max(equilibrated.shape) * singular[0]
    transform = np.zeros((flat.shape[1], int(keep.sum())))
    transform[live] = (vh[keep].T / singular[keep]) / scales[live, None]
    return transform, int(keep.sum())


def _packing(weights, costs, budgets, cardinality):
    """Construct aligned physical and normalized packing budgets.

    A cardinality row is prepended when requested. Without explicit costs or
    cardinality, the default all-ones row has budget sum(weights).
    """
    m = len(weights)
    c = (
        np.ones((1, m))
        if costs is None and cardinality is None
        else (np.empty((0, m)) if costs is None else np.asarray(costs, dtype=float))
    )
    if c.ndim != 2 or c.shape[1] != m or (costs is not None and not len(c)):
        raise ValueError("costs must have shape (number of constraints, m)")
    if not np.isfinite(c).all() or np.any(c < 0) or np.any(c.max(axis=1) <= 0):
        raise ValueError("Packing rows must be finite, nonnegative, and nonzero")
    if budgets is None:
        bound = c @ weights
    else:
        bound = np.atleast_1d(np.asarray(budgets, dtype=float))
        if bound.shape != (len(c),):
            raise ValueError("Supply one budget per packing row")
    if cardinality is not None:
        if (
            isinstance(cardinality, bool)
            or not isinstance(cardinality, Integral)
            or not 0 <= cardinality <= m
        ):
            raise ValueError("cardinality must be an integer in [0, m]")
        c = np.vstack((np.ones(m), c))
        bound = np.r_[cardinality, bound]
    if not np.isfinite(bound).all() or np.any(bound < 0):
        raise ValueError("Packing budgets must be finite and nonnegative")
    scale = c.max(axis=1)
    return c, bound, c / scale[:, None], bound / scale


def _derandomized(white, w, probabilities, costs, budgets, epsilon, theta):
    """Minimize the log potential from Equation (7) in candidate-index order."""
    r = white.shape[-1]
    flat = white.reshape(-1, r)
    q = (1 - epsilon / 2) * w
    expectation = flat.T @ (np.repeat(q, white.shape[1])[:, None] * flat)
    action = theta * ((1 - epsilon) * np.eye(r) - expectation)
    s = -np.log1p(-epsilon / 4)
    terms = np.log1p(probabilities[None, :] * np.expm1(s * costs))
    remaining = terms.sum(axis=1)
    used = np.zeros(len(costs))
    chosen = np.zeros(len(w), dtype=bool)

    def potential(matrix, spent):
        """Combine the matrix and scalar exponential terms in log space."""
        spectral = np.logaddexp.reduce(np.linalg.eigvalsh(matrix))
        packing = np.logaddexp.reduce(s * (spent - budgets) + remaining)
        return float(np.logaddexp(spectral, packing))

    initial = potential(action, used)
    for i, g in enumerate(white):
        block = g.T @ g
        # Remove the fractional contribution before evaluating both decisions.
        action += theta * q[i] * block
        remaining -= terms[:, i]
        included = action - theta * block
        spent = used + costs[:, i]
        if potential(included, spent) < potential(action, used):
            chosen[i], action, used = True, included, spent
    return chosen, initial, potential(action, used)


def round_psd_sum(
    factors: ArrayLike,
    weights: ArrayLike,
    epsilon: float,
    *,
    costs: ArrayLike | None = None,
    budgets: ArrayLike | None = None,
    cardinality: int | None = None,
    method: PSDMethod = "boosted",
    trials: int = 1,
    seed: int | np.random.Generator | None = None,
    fill: bool = False,
    rank_rtol: float = 1e-12,
    check_tol: float = 1e-9,
) -> WeightedSumResult:
    """Round a weighted PSD sum using Algorithm 1, Algorithm 2, or a comparator.

    All methods work on the positive-weight support. A randomized call returns
    the first numerically feasible draw or its last draw. It never truncates
    a draw. The paper's budget and whitening assumptions govern the guarantee.

    :param factors: Row vectors (m, n) or factors (m, d, n) with A_i = G_i.T @ G_i.
    :param weights: Fractional coefficients in [0, 1] of length m.
    :param epsilon: Target spectral loss in (0, 1).
    :param costs: Optional nonnegative cost rows of shape (ell, m).
    :param budgets: Optional length-ell budgets. By default they are costs @ w.
    :param cardinality: Optional integer cap added to the supplied packing rows.
    :param method: Boosted, derandomized, plain, scaled, or capped. Randomized is
        an alias for boosted. Scaled uses (1 - epsilon/2) w.
    :param trials: Maximum independent draws for a randomized method.
    :param seed: NumPy random seed or generator.
    :param fill: Add remaining positive-weight items when budgets permit.
    :param rank_rtol: Relative eigenvalue cutoff for constructing probabilities.
    :param check_tol: Tolerance for numerical checks of inequalities.
    :return: Selected zero-based indices and spectral and packing diagnostics.
    """
    a = np.asarray(factors, dtype=float)
    if a.ndim not in (2, 3) or not a.size or not np.isfinite(a).all():
        raise ValueError("Factors must be finite, nonempty row vectors or block rows")
    m, n = a.shape[0], a.shape[-1]
    w = np.asarray(weights, dtype=float)
    if (
        w.shape != (m,)
        or not np.isfinite(w).all()
        or np.any((w < 0) | (w > 1))
        or not np.any(w > 0)
    ):
        raise ValueError("Weights must be in [0, 1] with positive sum")
    if not 0 < epsilon < 1 or not 0 <= rank_rtol < 1 or not 0 <= check_tol < 1:
        raise ValueError("Epsilon must be in (0, 1); tolerances must be in [0, 1)")
    if method not in (
        "boosted",
        "randomized",
        "derandomized",
        "plain",
        "scaled",
        "capped",
    ):
        raise ValueError("Unknown rounding method")
    if isinstance(trials, bool) or not isinstance(trials, Integral) or trials < 1:
        raise ValueError("trials must be a positive integer")

    c, limits, normalized, normalized_limits = _packing(w, costs, budgets, cardinality)
    support = np.flatnonzero(w > 0)
    ws, cs, cn = w[support], c[:, support], normalized[:, support]
    g = a[support].reshape(len(support), -1, n)
    flat = g.reshape(-1, n)
    row_weights = np.repeat(ws, g.shape[1])
    reference = flat.T @ (row_weights[:, None] * flat)
    eigenvalues, basis = np.linalg.eigh(reference)
    keep = eigenvalues > rank_rtol * eigenvalues[-1]
    r = int(keep.sum())
    if r == 0:
        raise ValueError("Weighted sum has zero numerical rank")
    white = g @ (basis[:, keep] / np.sqrt(eigenvalues[keep]))
    white_rows = white.reshape(-1, r)
    whitening_error = float(
        np.linalg.norm(
            white_rows.T @ (row_weights[:, None] * white_rows) - np.eye(r), 2
        )
    )

    # Gram-based truncation can hide real weak directions. Check an independent
    # factor basis before claiming domination in the original space.
    diagnostic_rank = r
    verification = white
    verification_error = whitening_error
    if r < n or eigenvalues[0] < 1e-10 * eigenvalues[-1]:
        stable, diagnostic_rank = _factor_basis(flat, row_weights)
        verification = g @ stable
        transformed = verification.reshape(-1, diagnostic_rank)
        check_matrix = transformed.T @ (row_weights[:, None] * transformed)
        verification_error = float(
            np.linalg.norm(check_matrix - np.eye(diagnostic_rank), 2)
        )

    block_gram = (
        white @ white.swapaxes(1, 2)
        if g.shape[1] <= r
        else white.swapaxes(1, 2) @ white
    )
    leverage = np.linalg.eigvalsh(block_gram)[:, -1]
    theta = 2 * np.log(4 * r) / epsilon
    q = (1 - epsilon / 2) * ws
    if method == "plain":
        probabilities = ws
    elif method == "scaled":
        probabilities = q
    elif method == "capped":
        tau = epsilon**2 / (8 * np.log(4 * r))
        probabilities = np.minimum(1.0, np.maximum(q, ws * leverage / tau))
    else:
        probabilities = boosted_probabilities(ws, leverage, r, epsilon, theta=theta)

    implied = cn @ ws
    threshold = (
        max(8 * diagnostic_rank * np.log(4 * diagnostic_rank), 32 * np.log(4 * len(c)))
        / epsilon**2
    )
    condition = bool(np.all(normalized_limits >= threshold))
    theorem_eligible = bool(
        condition
        and diagnostic_rank == r
        and whitening_error <= check_tol
        and np.all(
            implied
            <= normalized_limits + 16 * np.finfo(float).eps * np.maximum(implied, 1)
        )
        and method in ("boosted", "randomized", "derandomized")
    )

    def check(chosen):
        """Evaluate full-support spectral domination and normalized budget use."""
        selected = verification[chosen].reshape(-1, diagnostic_rank)
        if len(selected) < diagnostic_rank:
            full_ratio = 0.0
        else:
            full_ratio = float(np.linalg.svd(selected, compute_uv=False)[-1] ** 2)
        projected = white[chosen].reshape(-1, r)
        projected_ratio = float(np.linalg.eigvalsh(projected.T @ projected)[0])
        rows = g[chosen].reshape(-1, n)
        residual = float(
            np.linalg.eigvalsh(rows.T @ rows - (1 - epsilon) * reference)[0]
            / eigenvalues[-1]
        )
        spend = cn[:, chosen].sum(axis=1)
        pack = bool(np.all(spend <= normalized_limits + check_tol))
        if cardinality is not None:
            pack = pack and int(chosen.sum()) <= cardinality
        spec = (
            full_ratio >= 1 - epsilon - check_tol
            and residual >= -check_tol
            and verification_error <= check_tol
        )
        return full_ratio, projected_ratio, residual, spec, pack

    initial = final = None
    if method == "derandomized":
        chosen, initial, final = _derandomized(
            white, ws, probabilities, cn, normalized_limits, epsilon, theta
        )
        draws = 1
    else:
        rng = np.random.default_rng(seed)
        for draws in range(1, trials + 1):
            chosen = rng.random(len(support)) < probabilities
            *_, spectral_ok, packing_ok = check(chosen)
            if spectral_ok and packing_ok:
                break
    if fill and check(chosen)[-1]:
        used = cn[:, chosen].sum(axis=1)
        for i in np.argsort(-ws, kind="stable"):
            if not chosen[i] and np.all(used + cn[:, i] <= normalized_limits):
                if cardinality is not None and chosen.sum() >= cardinality:
                    break
                chosen[i] = True
                used += cn[:, i]
    ratio, projected_ratio, residual, spec, pack = check(chosen)
    full_probabilities = np.zeros(m)
    full_probabilities[support] = probabilities
    return WeightedSumResult(
        indices=support[chosen],
        probabilities=full_probabilities,
        rank=r,
        spectral_ratio=ratio,
        packing_costs=cs[:, chosen].sum(axis=1),
        budgets=limits,
        budget_condition_met=condition,
        spectral_ok=spec,
        packing_ok=pack,
        success=spec and pack,
        draws=draws,
        whitening_error=whitening_error,
        relative_psd_residual=residual,
        initial_log_potential=initial,
        final_log_potential=final,
        diagnostic_rank=diagnostic_rank,
        projected_spectral_ratio=projected_ratio,
        theorem_eligible=theorem_eligible,
    )
