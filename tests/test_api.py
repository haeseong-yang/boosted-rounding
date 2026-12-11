from itertools import combinations
import numpy as np
import pytest
from boosted_rounding import solve, round_weights
from boosted_rounding.relax import project_capped_simplex


def score(a, j, c, kind):
    """Evaluate a test selection independently from the public implementation."""
    b = a[list(j)].reshape(-1, a.shape[-1])
    ev = np.linalg.eigvalsh(b.T @ b + c)
    return {
        "D": lambda: np.exp(np.log(ev).mean()),
        "A": lambda: (1 / ev).sum(),
        "E": lambda: ev[0],
    }[kind]()


@pytest.mark.parametrize("kind", ["D", "A", "E"])
@pytest.mark.parametrize(
    "shape,solver", [((8, 3), "apg"), ((8, 3), "fw"), ((8, 2, 3), "apg")]
)
def test_small_exact_comparison(kind, shape, solver):
    """Verify practical feasibility and bounds against enumeration of all small subsets."""
    a = np.random.default_rng(12).normal(size=shape)
    c = 0.2 * np.eye(3)
    k = 4
    r = solve(a, k, criterion=kind, offset=c, solver=solver, seed=4, iterations=90)
    assert len(np.unique(r.indices)) == k
    assert np.all((r.indices >= 0) & (r.indices < len(a)))
    assert np.all((r.weights >= -1e-10) & (r.weights <= 1 + 1e-10))
    assert r.weights.sum() == pytest.approx(k)
    assert r.objective == pytest.approx(score(a, r.indices, c, kind))
    vals = [score(a, j, c, kind) for j in combinations(range(len(a)), k)]
    if kind == "A":
        assert r.relaxation_bound <= min(vals) + 1e-7
        assert r.objective >= min(vals) - 1e-7
    else:
        assert r.relaxation_bound >= max(vals) - 1e-7
        assert r.objective <= max(vals) + 1e-7
    assert 0 <= r.certified_ratio <= 1 + 1e-7


@pytest.mark.parametrize("method", ["boosted", "derandomized", "plain", "top-k"])
@pytest.mark.parametrize("shape", [(20, 4), (20, 2, 4)])
def test_rounding_feasible_and_reproducible(method, shape):
    """Verify fixed-seed cardinality and objective selection."""
    a = np.random.default_rng(0).normal(size=shape)
    w = np.full(20, 0.3)
    r = round_weights(a, w, 6, method=method, seed=3)
    s = round_weights(a, w, 6, method=method, seed=3)
    top = round_weights(a, w, 6, method="top-k")
    assert len(np.unique(r.indices)) == 6
    np.testing.assert_array_equal(r.indices, s.indices)
    assert r.objective >= top.objective - 1e-12


def test_small_budget_calibration_status():
    """Expose an unattainable expected-cardinality calibration target."""
    r = round_weights(np.eye(3), np.full(3, 1 / 3), 1, epsilon=0.5)
    assert r.theta_scale == 0 and r.target_met is False
    assert len(r.indices) == 1


@pytest.mark.parametrize("kind", ["D", "A", "E"])
def test_exact_cases(kind):
    """Check the all-candidates and one-dimensional exact endpoints."""
    a = np.array([[1.0], [4.0], [2.0]])
    r = solve(a, 2, criterion=kind)
    np.testing.assert_array_equal(r.indices, [1, 2])
    assert r.certified_ratio == pytest.approx(1)
    r = solve(np.eye(3), 3, criterion=kind)
    np.testing.assert_array_equal(r.indices, [0, 1, 2])
    assert r.certified_ratio == pytest.approx(1)


def test_singular_and_offset():
    """Check the uniform-information rank condition and PSD offsets."""
    a = np.ones((5, 3))
    with pytest.raises(ValueError, match="singular"):
        solve(a, 3)
    r = solve(a, 3, offset=np.eye(3))
    assert r.objective == pytest.approx(1)
    r = round_weights(np.zeros((5, 3)), np.full(5, 0.4), 2, criterion="A")
    assert np.isinf(r.objective) and len(r.indices) == 2


@pytest.mark.parametrize(
    "kwargs",
    [
        {"k": 0},
        {"k": 5},
        {"k": True},
        {"criterion": "X"},
        {"offset": -np.eye(3)},
        {"epsilon": 1.0},
        {"method": "unknown"},
        {"trials": 0},
    ],
)
def test_invalid_inputs(kwargs):
    """Reject invalid budgets, solvers, objectives and controls."""
    args = {"k": 2}
    args.update(kwargs)
    with pytest.raises(ValueError):
        round_weights(np.eye(3), np.full(3, 2 / 3), **args)


def test_invalid_weights_and_projection():
    """Check fractional weight validation and capped-simplex feasibility."""
    with pytest.raises(ValueError):
        round_weights(np.eye(3), np.ones(3), 2)
    w = project_capped_simplex(np.array([-1.0, 0.2, 1.0, 3.0]), 2)
    assert w.sum() == pytest.approx(2)
    assert np.all((w >= 0) & (w <= 1))
