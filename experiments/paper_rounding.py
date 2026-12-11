"""Section 6 practical sampling and objective readouts."""

from time import perf_counter
import numpy as np
from artifacts import read_json
from boosted_rounding import pipeline
from boosted_rounding import rank_general

EPS = (0.2, 0.5, 0.8)
TRIALS = 21
MAX_PROPOSALS = 200
ROUNDING_PROTOCOL = "shared-feasibility-retry-v1"


def read_rounding_checkpoint(path):
    """Reject records from a different practical rounding protocol."""
    payload = read_json(path)
    rows = payload if isinstance(payload, list) else [payload]
    if any(row.get("rounding_protocol") != ROUNDING_PROTOCOL for row in rows):
        raise ValueError(
            f"{path} uses a different rounding protocol. "
            "Use a fresh run directory or the matching checkpoints."
        )
    return payload


def ratios(kind, bound, value, graph_size=None):
    """Convert an original objective and bound to a certified ratio, including graph resistance."""
    raw = bound / value if kind == "A" else value / bound
    if kind == "A" and graph_size is not None:
        return {
            "ratio": max(0.0, graph_size * bound - 1) / (graph_size * value - 1),
            "shifted_ratio": raw,
            "resistance": graph_size * value - 1,
            "resistance_bound": max(0.0, graph_size * bound - 1),
        }
    return {"ratio": raw}


def methods(is_block):
    """Choose the vector or block numerical operations for a candidate representation."""
    return rank_general if is_block else pipeline


def probabilities(w, lam, r, k):
    """Calibrate Equation (3) on the fixed accuracy grid and record expected-size feasibility."""
    scale = {eps: pipeline.calibrate(w, lam, r, eps, k) for eps in EPS}
    p = {eps: pipeline.boosted_p(w, lam, r, eps, scale[eps]) for eps in EPS}
    target = k - np.sqrt(k)
    details = {
        eps: {
            "scale": scale[eps],
            "expectation": prob.sum(),
            "target": target,
            "target_attainable": float((1 - eps / 2) * w.sum()) <= target,
            "target_met": float(prob.sum()) <= target + 1e-10,
        }
        for eps, prob in p.items()
    }
    return scale, p, details


def sample_best(data, c, kind, k, support, p, rng, *, boosted, weights, count):
    """Score one feasible set per slot, with weight-based fill for BF."""
    module = methods(data.ndim == 3)
    start = perf_counter()
    winner = None
    metrics = []
    for trial in range(count):
        for attempts in range(1, MAX_PROPOSALS + 1):
            mask = rng.random(len(support)) < p
            if mask.sum() <= k:
                break
        idx = support[mask]
        before = len(idx)
        if before > k:
            idx = rng.choice(idx, k, replace=False)
        if boosted:
            idx = pipeline.fill(idx, support, weights, k)
        result = module.value(data, c, idx, kind)
        metrics.append(
            {
                "objective": result,
                "raw_size": before,
                "size": len(idx),
                "attempts": attempts,
            }
        )
        if winner is None or pipeline.better(kind, result, winner["value"]):
            winner = {"value": result, "indices": idx, "trial": trial}
    return dict(winner, trials=metrics, seconds=perf_counter() - start)


def rounding_trials(data, c, kind, k, support, weights, probabilities, rng):
    """Evaluate 21 plain and 21 BF sets in order on the same random stream."""
    plain = sample_best(
        data,
        c,
        kind,
        k,
        support,
        weights[support],
        rng,
        boosted=False,
        weights=weights,
        count=TRIALS,
    )
    options = [
        dict(
            sample_best(
                data,
                c,
                kind,
                k,
                support,
                probabilities[eps],
                rng,
                boosted=True,
                weights=weights,
                count=TRIALS // len(EPS),
            ),
            epsilon=eps,
        )
        for eps in EPS
    ]
    best = (min if kind == "A" else max)(options, key=lambda entry: entry["value"])
    return plain, dict(best, alternatives=options)


def deterministic(data, c, kind, k, w, sup, whitened, lam, r, scale):
    """Return the best practical derandomized result across the prescribed accuracy grid."""
    module = methods(data.ndim == 3)
    trials = []
    start = perf_counter()
    for eps in EPS:
        mask = module.derandomized(whitened, w[sup], lam, r, eps, k, scale[eps])
        idx = pipeline.fill(sup[mask], sup, w, k)
        trials.append(
            {
                "epsilon": eps,
                "value": module.value(data, c, idx, kind),
                "indices": idx,
                "size_before_fill": int(mask.sum()),
            }
        )
    best = (min if kind == "A" else max)(trials, key=lambda item: item["value"])
    return dict(best, alternatives=trials, seconds=perf_counter() - start)
