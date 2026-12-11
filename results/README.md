# Numerical outputs

The table and figure CSVs give the final numerical results at full stored precision. Figures are provided in vector PDF and PNG formats. The seed-level figure summaries record each randomized method's 10 certified ratios. The supplementary folder contains the independence calculations, sketching summaries, original benchmark timings, and the chosen swapping grid settings.

Under the [shared feasibility-retry procedure](../experiments/README.md), the mean BF ratio is higher than plain rounding on 31 of 31 Figure 2 instances and 22 of 22 Figure 3 instances, and higher than the top-`k` ratio on 25 and 12 instances, respectively. Swapping exceeds the mean BF ratio on 14 of 22 Figure 3 instances.

Wall-clock values are the original recorded measurements from the reproduction runs. They depend on the machine and concurrent workloads. The final swapping selections were checked without replacing the retained benchmark timings. [Environment metadata](environment.json)
