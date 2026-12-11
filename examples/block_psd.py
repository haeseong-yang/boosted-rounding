"""Apply derandomized rounding to explicit rank-two PSD matrices."""

import numpy as np

from boosted_rounding import psd_factors, round_psd_sum


def main() -> None:
    """Factor PSD matrices and select a feasible set deterministically."""
    blocks = np.array(
        [np.diag([2.0, 1.0, 0.0]), np.diag([0.0, 2.0, 1.0]), np.diag([1.0, 0.0, 2.0])]
    )
    matrices = np.repeat(blocks, 500, axis=0)
    factors = psd_factors(matrices)
    weights = np.full(len(matrices), 0.5)
    result = round_psd_sum(factors, weights, epsilon=0.5, method="derandomized")
    assert result.success
    print(
        f"Selected {len(result.indices)} blocks. Spectral ratio {result.spectral_ratio:.3f}"
    )


if __name__ == "__main__":
    main()
