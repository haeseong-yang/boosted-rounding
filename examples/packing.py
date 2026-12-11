"""Round with cardinality and an additional resource budget."""

import numpy as np

from boosted_rounding import round_psd_sum


def main() -> None:
    """Use the supplied costs and a simultaneous integer cardinality cap."""
    factors = np.tile(np.eye(2), (500, 1))
    weights = np.full(len(factors), 0.5)
    prices = np.tile([0.8, 1.0], 500)[None, :]
    result = round_psd_sum(
        factors,
        weights,
        0.5,
        costs=prices,
        budgets=prices @ weights,
        cardinality=500,
        seed=23,
        trials=30,
        fill=True,
    )
    assert result.success
    print(result.packing_costs, result.budgets)


if __name__ == "__main__":
    main()
