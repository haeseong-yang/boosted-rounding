"""Tests of block scores and the theoretical and practical return rules."""

import numpy as np
import pytest

from boosted_rounding import practical_swap
from boosted_rounding.swapping import (
    _find_constant,
    _practical_candidates,
    action,
    algorithm3,
    choose_pair,
    woodbury_update,
)


@pytest.mark.parametrize(
    "kind,expected",
    [("D", 14.39348143681016), ("A", 0.42020459664481036), ("E", 5.6537316467395025)],
)
def test_rank_one_and_block_calls_match_original_wrapper(kind, expected):
    """Check row factors and rank-one blocks against an original-wrapper fixture."""
    x = np.random.default_rng(9).normal(size=(30, 5))
    w = np.arange(1, len(x) + 1, dtype=float)
    w *= 10 / w.sum()
    offset = 0.125 * np.eye(5)
    first = practical_swap(x, w, 10, criterion=kind, offset=offset)
    second = practical_swap(x[:, None, :], w, 10, criterion=kind, offset=offset)
    reference = (
        [2, 9, 17, 18, 19, 21, 22, 23, 24, 28]
        if kind == "A"
        else [2, 6, 9, 17, 18, 19, 22, 23, 24, 28]
    )
    np.testing.assert_array_equal(first.indices, reference)
    np.testing.assert_array_equal(second.indices, reference)
    assert first.objective == pytest.approx(expected, abs=1e-12)


def test_block_action_and_trace_scores():
    """Compare the rank-general action, scores and first update with dense matrices."""
    rng = np.random.default_rng(17)
    g = rng.normal(size=(19, 2, 4)) * 0.12
    b = g.transpose(0, 2, 1) @ g
    mask = np.arange(19) < 7
    z, v = np.linalg.eigh(b[mask].sum(axis=0))
    alpha = 1.7
    c = _find_constant(z, alpha, 4)
    root = 1 / (c + alpha * z)
    np.testing.assert_allclose(root @ root, 1, atol=1e-13)
    np.testing.assert_allclose(root, action(z, alpha), atol=1e-13)
    half = (v * root) @ v.T
    num = np.array([np.trace(half @ half @ bi) for bi in b])
    penalty = 2 * alpha * np.array([np.trace(half @ bi) for bi in b])
    remove = np.flatnonzero(mask & (penalty < 1))
    add = np.flatnonzero(~mask)
    i = remove[np.argmin(num[remove] / (1 - penalty[remove]))]
    j = add[np.argmax(num[add] / (1 + penalty[add]))]
    assert choose_pair(g, mask, v, root, alpha) == (i, j)
    _, chosen = _practical_candidates(g, np.flatnonzero(mask), alpha, 1)
    mask[i], mask[j] = False, True
    np.testing.assert_array_equal(chosen, np.flatnonzero(mask))
    direct = np.linalg.inv(np.linalg.inv(half) + alpha * (b[j] - b[i]))
    np.testing.assert_allclose(
        woodbury_update(half, g[j], g[i], alpha), direct, atol=1e-13
    )


def test_theoretical_algorithm3_reaches_target_after_exchanges():
    """Attain the theoretical minimum eigenvalue from a singular initial sum."""
    y = np.repeat(np.eye(2)[:, None, :], 600, axis=0) / np.sqrt(300)
    result = algorithm3(y, np.arange(600), 0.15)
    # After 165 exchanges the exact minimum is 165/300 = 0.55.
    assert result.reason == "target" and result.iterations == 166
    assert np.count_nonzero(result.indices >= 600) == 166
    assert len(np.unique(result.indices)) == 600
    selection = y[result.indices].reshape(-1, 2)
    smallest = np.linalg.eigvalsh(selection.T @ selection)[0]
    assert smallest > 0.55
    assert result.spectral_value == pytest.approx(smallest, rel=0, abs=2e-15)


def test_theoretical_algorithm3_roundoff_above_target_does_not_certify():
    """A freshly computed value just above the target can still be ambiguous."""
    factor = np.nextafter(0.25, 1.0)
    y = np.full((2, 1, 1), factor)
    epsilon = 0.3125
    target = 1 - 3 * epsilon
    assert factor**2 > target

    result = algorithm3(y, np.array([0]), epsilon)

    assert result.reason == "iteration_limit"
    assert result.iterations == 4
    assert result.spectral_value == factor**2
