# Boosted Randomized Rounding of Weighted Sums of Positive Semidefinite Matrices

Given PSD matrices $A_i$ and fractional weights $w_i$, weighted-sum rounding seeks a set $J$ whose sum $\sum_{i\in J}A_i$ dominates $(1-\epsilon)\sum_i w_iA_i$ under cardinality or packing constraints. Boosted rounding whitens the reference sum and raises the inclusion probabilities of high-leverage candidates. See the manuscript for budget conditions and proofs.

## Installation

Use Python 3.10 or later. Install the NumPy-based package from a checkout:

    python -m pip install .

The experiment and development dependencies are optional:

    python -m pip install ".[experiments,dev]"

## Quick start

Rank-one candidates are rows of an (m, n) array. For higher-rank inputs, use (m, d, n) row factors $G_i$ with $A_i=G_i^\top G_i$, or convert explicit matrices with **psd_factors**.

    import numpy as np
    from boosted_rounding import round_psd_sum

    factors = np.tile(np.eye(3), (500, 1))
    weights = np.full(len(factors), 0.5)
    result = round_psd_sum(factors, weights, epsilon=0.5, seed=7, trials=20)

    assert result.success
    print(len(result.indices), round(result.spectral_ratio, 3))

Indices are zero-based. The default cardinality budget is the sum of the weights. Provide **costs** with one row per packing constraint and optional explicit **budgets**. Pass **cardinality** to impose an integer size cap alongside those rows.

## Supported algorithms

| Interface | Method |
|---|---|
| **round_psd_sum** with boosted or derandomized | Algorithms 1 and 2 |
| **round_psd_sum** with plain, scaled or capped | Independent Bernoulli comparators |
| **round_weights** | Practical cardinality rounding with calibration and top-k comparison |
| **solve** | Fractional D-, A-, or E-optimal design followed by practical rounding |
| **practical_swap** | Block exchanges with spectral tracking within trajectories and original-objective selection across the grid |

**budget_condition_met** evaluates Equation (6). **theorem_eligible** also checks the selected method, fractional feasibility and numerical whitening diagnostics. Returned ratios and flags are floating-point diagnostics. The calibrated design procedures are heuristics.

## Usage examples

- [Rank-one spectral rounding](examples/rank_one.py)
- [Higher-rank PSD rounding](examples/block_psd.py)
- [Cardinality-constrained experimental design](examples/experimental_design.py)
- [Packing-constrained rounding](examples/packing.py)

## Paper reproduction

Published numerical outputs are under [results](results). After installing the experiment dependencies, reproduce selected jobs with:

    python experiments/reproduce.py --only table3 figure1 --out runs

See the [experiment guide](experiments/README.md) for all tables, figures and supplementary calculations. Real-data runs require the [processed input arrays](experiments/data/README.md).

<img src="results/figures/figure3.png" alt="Figure 3. Certified ratios of seven rounding and exchange methods for higher-rank instances." width="700">

## Citation

Jourdain Lamperski, Haeseong Yang, and Oleg A. Prokopyev. *Boosted Randomized Rounding of Weighted Sums of Positive Semidefinite Matrices*. Manuscript, 2026. [Citation metadata](CITATION.cff)

## Contact

Jourdain Lamperski, University of Pittsburgh. [lamperski@pitt.edu](mailto:lamperski@pitt.edu)

## License

The license is pending the authors' selection.
