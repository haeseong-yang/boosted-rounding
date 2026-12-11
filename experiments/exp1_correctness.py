"""Supplementary correctness checks on six synthetic instances."""

import numpy as np
from rounding import (
    evaluate,
    inst_adversarial,
    inst_draft_tight,
    inst_gaussian,
    inst_graph,
    inst_heavy_tailed,
    inst_higher_rank,
    whiten,
)


def main():
    """Run the supplementary correctness check on six prescribed instances."""
    rng = np.random.default_rng(0)
    TRIALS = 300
    instances = {
        "gaussian (D-opt w)": inst_gaussian(rng),
        "heavy-tailed (D-opt w)": inst_heavy_tailed(rng),
        "rank-3 PSD": inst_higher_rank(rng),
        "graph augmentation": inst_graph(rng),
        "adversarial": inst_adversarial(),
        "draft tight": inst_draft_tight(),
    }
    for eps in [0.2, 0.1]:
        print(f"\n===== eps = {eps} =====")
        print(
            f"{'instance':24s} {'r':>3s} {'k':>5s} {'k/(r ln4r/e^2)':>14s} {'max lam':>8s} | "
            f"{'method':12s} {'P(spec)':>7s} {'P(|J|<=k)':>9s} {'P(both)':>7s} {'E|J|/k':>6s} {'med lmin':>8s}"
        )
        for name, (G, w) in instances.items():
            F, lam, r = whiten(G, w)
            k = int(round(w.sum()))
            ratio = k / (r * np.log(4 * r) / eps**2)
            for meth, c in [
                ("plain", 1),
                ("scaled", 1),
                ("boosted", 1),
                ("boosted", 0.25),
            ]:
                res = evaluate(F, w, lam, r, eps, meth, TRIALS, rng, c)
                label = meth if meth != "boosted" else f"boost c={c}"
                print(
                    f"{name:24s} {r:3d} {k:5d} {ratio:14.2f} {lam.max():8.3f} | {label:12s} "
                    f"{res['spec']:7.2f} {res['size']:9.2f} {res['both']:7.2f} {res['Ep']:6.3f} {res['lmin_med']:8.3f}"
                )


if __name__ == "__main__":
    main()
