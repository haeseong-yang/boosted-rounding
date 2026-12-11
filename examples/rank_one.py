"""Round a synthetic weighted sum of rank-one matrices."""

import numpy as np

from boosted_rounding import round_psd_sum


def main() -> None:
    """Check spectral domination and cardinality on a diagonal instance."""
    factors = np.tile(np.eye(3), (500, 1))
    weights = np.full(len(factors), 0.5)
    result = round_psd_sum(factors, weights, epsilon=0.5, seed=7, trials=20)
    assert result.success
    print(
        f"Selected {len(result.indices)} candidates. Spectral ratio {result.spectral_ratio:.3f}"
    )


if __name__ == "__main__":
    main()
