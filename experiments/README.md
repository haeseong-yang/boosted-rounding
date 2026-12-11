# Reproduce the manuscript experiments

Start in the repository root. Use Python 3.12 and the versions in requirements.txt to match the numerical environment:

    python -m pip install .
    python -m pip install -r experiments/requirements.txt
    python experiments/reproduce.py --data experiments/data --out runs

The driver uses one BLAS thread and writes numerical checkpoints and execution logs in the chosen run directory. Reuse the same run directory to resume. Use a fresh directory when changing inputs, code, numerical settings or library versions. Real-data inputs are documented in [data/README.md](data/README.md). There are no data inputs for the synthetic experiments.

| Job | Manuscript result | Seed or setting |
|---|---|---|
| table2 | D/A/E in the theoretical regime | 8, 200 draws per method |
| table3 | Packing constraints | 4, 200 draws per row |
| table4 | Small-budget spectral rounding | 5, 100 accepted draws per epsilon |
| table5 | Larger design and graph instances | 6 |
| table6 | Column generation and gradient/leverage sketching | 7 |
| table7 | One million candidates | 10 for generation and 11 for the instance stream |
| figure1 | Simulated budget crossings | 1, 4,000 trials per evaluation |
| figure2 | Rank-one relax-and-round | Design seed 6, graph seed 9, rounding seeds 0–9 |
| figure3 | Higher-rank relax-and-round | Instance seed 13, MNIST preprocessing seed 0, rounding seeds 0–9 |
| independence | Finite common-probability grid and analytic lower-bound calculations | Grid seed 5 |

Run the supplementary drivers with **--only correctness rank-scaling runtime relaxation-solvers higher-rank-check**. These jobs write their benchmark summaries to the run logs. Appendix B compares relaxation checkpoints under a common certificate. Appendix C uses summary and checkpoint data produced by the table jobs. The independence file labelled analytic uses an exponentially tilted convolution for the cardinality-constrained joint event and a hypergeometric product for the fixed-size bound.

The practical exchange uses the same wrapper for Figures 2 and 3 and Table 7. Each alpha trajectory tracks the best whitened minimum eigenvalue. Across the grid, the wrapper compares that set and the terminal set using the original D, A or E objective. Figures 2 and 3 use the 14-point grid. Table 7 uses the original five-point grid. For graph A, the plots and tables report the total-effective-resistance ratio.

Figures 2 and 3 and Tables 5 and 7 use the same practical sampler. For each scored set, plain rounding and boosted rounding with fill (BF) draw independent Bernoulli proposals and accept the first set of size at most `k`, with a limit of 200 proposals. If all 200 exceed `k`, uniformly choose `k` indices without replacement from the last proposal. BF fills remaining places from the unselected support in decreasing order of fractional weight. Plain scores 21 sets using the fractional weights as probabilities. BF scores seven sets at each of `0.2`, `0.5`, and `0.8`, in that order, and retains the existing probability calibration (zero boost when the expected-size target is unattainable). Each method returns the best set by the original objective, retaining the first in case of a tie.

For Figures 2 and 3, each instance uses NumPy PCG64 seeds 0–9, with plain and then BF on each stream. Tables 5 and 7 keep their original instance and rounding stream boundaries. The affected checkpoints record `shared-feasibility-retry-v1`. Use a fresh run directory for checkpoints from an earlier sampler. The theoretical experiments and the practical sampler have separate drivers.

Regenerate just the plots and table CSVs from an existing run directory:

    python experiments/export.py --raw runs --output runs/export

The shipped results preserve the existing runtime measurements. [Environment and thread settings](../results/environment.json)
