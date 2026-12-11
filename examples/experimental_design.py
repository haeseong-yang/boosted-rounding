"""Select a fixed number of vectors for a D-optimal design."""

import numpy as np

from boosted_rounding import solve


def main() -> None:
    """Solve the D-optimal relaxation and round to a feasible design."""
    vectors = np.random.default_rng(2).normal(size=(120, 6))
    result = solve(vectors, 16, criterion="D", solver="fw", method="boosted", seed=7)
    assert len(result.indices) == 16
    print(
        f"Objective {result.objective:.3f}. Certified ratio {result.certified_ratio:.3f}"
    )


if __name__ == "__main__":
    main()
