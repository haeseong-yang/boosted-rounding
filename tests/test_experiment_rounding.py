"""Regression tests for the practical manuscript sampler and its checkpoints."""

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from artifacts import write_json
from paper_rounding import (
    EPS,
    ROUNDING_PROTOCOL,
    read_rounding_checkpoint,
    rounding_trials,
    sample_best,
)


class ProposalStream:
    """Supply predetermined draws and verify uniform truncation's arguments."""

    def __init__(self, proposals, truncated=None):
        self.proposals = iter(proposals)
        self.truncated = truncated
        self.draws = 0
        self.removals = 0

    def random(self, size):
        self.draws += 1
        proposal = np.asarray(next(self.proposals))
        assert len(proposal) == size
        return proposal

    def choice(self, candidates, size, *, replace):
        self.removals += 1
        assert replace is False
        assert size == 2
        np.testing.assert_array_equal(candidates, [1, 2, 3])
        return np.array(self.truncated)


@pytest.mark.parametrize("boosted", [False, True])
@pytest.mark.parametrize("block", [False, True])
def test_first_feasible_proposal_is_scored(boosted, block):
    vectors = np.array([[1.0], [2.0], [3.0], [4.0]])
    data = vectors[:, None, :] if block else vectors
    weights = np.array([0.6, 0.1, 0.3, 0.5])
    rng = ProposalStream([[0.1, 0.1, 0.1, 0.1], [0.9, 0.1, 0.9, 0.9]])

    result = sample_best(
        data,
        np.zeros((1, 1)),
        "E",
        2,
        np.arange(4),
        np.full(4, 0.5),
        rng,
        boosted=boosted,
        weights=weights,
        count=1,
    )

    np.testing.assert_array_equal(result["indices"], [1, 0] if boosted else [1])
    assert result["trials"] == [
        {
            "objective": 5 if boosted else 4,
            "raw_size": 1,
            "size": 2 if boosted else 1,
            "attempts": 2,
        }
    ]
    assert rng.draws == 2
    assert rng.removals == 0


@pytest.mark.parametrize("boosted", [False, True])
@pytest.mark.parametrize("feasible_at_limit", [False, True])
def test_proposal_limit_and_last_proposal_fallback(boosted, feasible_at_limit):
    last = [0.9, 0.1, 0.9, 0.1] if feasible_at_limit else [0.9, 0.1, 0.1, 0.1]
    rng = ProposalStream([[0.1] * 4] * 199 + [last], truncated=[3, 1])

    result = sample_best(
        np.arange(1, 5, dtype=float)[:, None],
        np.zeros((1, 1)),
        "E",
        2,
        np.arange(4),
        np.full(4, 0.5),
        rng,
        boosted=boosted,
        weights=np.array([0.9, 0.3, 0.6, 0.1]),
        count=1,
    )

    np.testing.assert_array_equal(
        result["indices"], [1, 3] if feasible_at_limit else [3, 1]
    )
    assert result["trials"] == [
        {
            "objective": 20,
            "raw_size": 2 if feasible_at_limit else 3,
            "size": 2,
            "attempts": 200,
        }
    ]
    assert rng.draws == 200
    assert rng.removals == int(not feasible_at_limit)


@pytest.mark.parametrize("kind", ["A", "D", "E"])
def test_scoring_schedule_and_ties(kind):
    data = np.arange(1, 5, dtype=float)[:, None]
    weights = np.full(4, 0.5)
    p = {eps: np.full(4, 0.5) for eps in EPS}
    first, second, best = (
        [0.1, 0.9, 0.9, 0.9],
        [0.9, 0.1, 0.9, 0.9],
        [0.9, 0.9, 0.9, 0.1],
    )
    rng = ProposalStream([first] * 20 + [second] + [first] * 7 + [best] * 14)

    plain, bf = rounding_trials(data, np.eye(1), kind, 1, np.arange(4), weights, p, rng)

    np.testing.assert_array_equal(plain["indices"], [1])
    np.testing.assert_array_equal(bf["indices"], [3])
    assert plain["trial"] == 20
    assert len(plain["trials"]) == 21
    assert [option["epsilon"] for option in bf["alternatives"]] == list(EPS)
    assert all(len(option["trials"]) == 7 for option in bf["alternatives"])
    assert bf["epsilon"] == 0.5
    assert bf["trial"] == 0
    assert rng.draws == 42
    assert rng.removals == 0


def test_checkpoint_requires_matching_protocol(tmp_path):
    path = tmp_path / "result.json"
    accepted = {"rounding_protocol": ROUNDING_PROTOCOL}
    for payload in (accepted, [accepted, accepted]):
        write_json(path, payload)
        assert read_rounding_checkpoint(path) == payload
    for payload in ({}, [accepted, {"rounding_protocol": "obsolete"}]):
        write_json(path, payload)
        with pytest.raises(ValueError, match="Use a fresh run directory"):
            read_rounding_checkpoint(path)
