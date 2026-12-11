import numpy as np
import pytest
from boosted_rounding import round_psd_sum


@pytest.mark.parametrize("block", [False, True])
@pytest.mark.parametrize("method", ["randomized", "derandomized"])
def test_theorem_regime(block, method):
    # r=2, k=400; two packing rows; theorem requires about 267 at eps=.5.
    """Check the theoretical methods on rank-one and higher-rank two-budget instances."""
    a = np.tile(np.eye(2), (400, 1))
    if block:
        a = np.stack([a, 0.5 * a[:, ::-1]], axis=1)
    w = np.full(800, 0.5)
    costs = np.stack([np.ones(800), np.tile([0.8, 1.0], 400)])
    r = round_psd_sum(
        a, w, 0.5, costs=costs, method=method, trials=30, seed=1, fill=True
    )
    assert r.budget_condition_met and r.success
    assert r.spectral_ratio >= 0.5 - 1e-9
    assert np.all(r.packing_costs <= r.budgets + 1e-9)
    assert len(r.indices) == len(set(r.indices))
    if method == "derandomized":
        assert r.initial_log_potential <= np.log(0.5) + 1e-9
        assert r.final_log_potential <= r.initial_log_potential + 1e-9


def test_probability_formula_support_and_rank():
    """Check Equation (3) against an explicit rank-one calculation."""
    a = np.array([[1.0, 0.0], [2.0, 0.0], [0.0, 100.0]])
    w = np.array([0.4, 0.6, 0.0])
    eps = 0.4
    r = round_psd_sum(a, w, eps, seed=1)
    p = np.minimum(
        1,
        (1 - eps / 2) * w[:2] * (1 + 2 * np.log(4) / eps * np.array([1.0, 4.0]) / 2.8),
    )
    np.testing.assert_allclose(r.probabilities, [*p, 0.0])
    assert r.rank == 1 and 2 not in r.indices
    assert not r.budget_condition_met


def test_failure_not_truncated():
    """Keep the sampled set and report the failed packing check."""
    a = np.eye(2)
    r = round_psd_sum(a, [0.5, 0.5], 0.2, seed=0)
    assert len(r.indices) == 2 and not r.packing_ok and not r.success


def test_fractional_budget():
    """Preserve the weighted budget before numerical packing checks."""
    r = round_psd_sum(np.ones((10, 1)), np.full(10, 0.25), 0.5, seed=0)
    assert r.budgets[0] == 2.5


@pytest.mark.parametrize("costs", [[[0, 0]], [[1, -1]], [1, 1]])
def test_invalid_costs(costs):
    """Reject incorrectly shaped, zero or negative packing rows."""
    with pytest.raises(ValueError):
        round_psd_sum(np.eye(2), [0.5, 0.5], 0.5, costs=costs)


def test_c4_discarded_positive_directions_do_not_pass():
    """Reject the original seed-0 false PSD and budget success in item C4."""
    a = np.zeros((400, 4))
    a[:397, 0] = 1.0
    a[397:, 1:] = 1e-7 * np.eye(3)
    result = round_psd_sum(a, np.full(400, 0.5), 0.5, seed=0)
    assert result.rank == 1 and result.diagnostic_rank == 4
    assert result.projected_spectral_ratio == pytest.approx(262 / 397)
    assert result.spectral_ratio == 0
    assert result.relative_psd_residual > -1e-9
    assert result.packing_ok
    assert not result.budget_condition_met and not result.theorem_eligible
    assert not result.spectral_ok and not result.success


def test_graph_structural_null_does_not_lose_theoretical_rank():
    """Use the true rank of a connected weighted incidence matrix."""
    a = np.repeat(np.array([[1.0, -1.0, 0.0], [0.0, 1.0, -1.0]]), 400, axis=0)
    result = round_psd_sum(a, np.full(800, 0.5), 0.5, seed=1, trials=20)
    assert result.rank == result.diagnostic_rank == 2
    assert result.budget_condition_met and result.theorem_eligible and result.success


def test_explicit_packing_and_comparators():
    """Distinguish the plain and scaled probabilities and retain both budgets."""
    a = np.tile(np.eye(2), (8, 1))
    w = np.full(len(a), 0.5)
    costs = np.tile([0.25, 1.0], 8)[None, :]
    plain = round_psd_sum(
        a, w, 0.5, costs=costs, budgets=[5.0], cardinality=8, method="plain", seed=6
    )
    scaled = round_psd_sum(
        a, w, 0.5, costs=costs, budgets=[5.0], cardinality=8, method="scaled", seed=6
    )
    np.testing.assert_array_equal(plain.probabilities, w)
    np.testing.assert_array_equal(scaled.probabilities, 0.75 * w)
    np.testing.assert_array_equal(plain.budgets, [8.0, 5.0])
    assert not plain.theorem_eligible and not scaled.theorem_eligible


def test_explicit_psd_matrices_round_trip():
    """Convert PSD matrices to row factors and reject non-PSD input."""
    from boosted_rounding import psd_factors

    blocks = np.random.default_rng(1).normal(size=(4, 2, 5))
    matrix = blocks.swapaxes(1, 2) @ blocks
    factors = psd_factors(matrix)
    np.testing.assert_allclose(factors.swapaxes(1, 2) @ factors, matrix, atol=2e-14)
    with pytest.raises(ValueError, match="positive semidefinite"):
        psd_factors(np.array([np.diag([2.0, -1.0])]))
