"""Fresh Section 6.1 lower-bound experiments with RNG checkpoints."""

import argparse
import math
from pathlib import Path
import numpy as np
from scipy.optimize import brentq, minimize_scalar
from scipy.special import logit, logsumexp
from scipy.stats import binom, hypergeom

from artifacts import atomic_npz, read_json, write_json
from exp4_extensions import boosted_p
from rounding import (
    inst_adversarial,
    inst_gaussian,
    inst_graph,
    inst_heavy_tailed,
    inst_higher_rank,
    whiten,
)


def cardinality_probability(p, k):
    """Probability of at most k successes under independent unequal probabilities."""
    forced = int(np.count_nonzero(p == 1))
    limit = k - forced
    if limit < 0:
        return 0.0
    free = p[(p > 0) & (p < 1)]
    if limit >= len(free):
        return 1.0
    masses = np.zeros(limit + 1, dtype=np.longdouble)
    masses[0] = 1
    for prob in free:
        masses[1:] = (1 - prob) * masses[1:] + prob * masses[:-1]
        masses[0] *= 1 - prob
    return float(masses.sum())


def original_grid_stream():
    """Advance exactly the uncorrected small-budget prelude, which used no other RNG."""
    rng = np.random.default_rng(5)
    cases = (
        inst_gaussian(rng),
        inst_heavy_tailed(rng),
        inst_higher_rank(rng),
        inst_graph(rng),
        inst_adversarial(),
    )
    summary = []
    for family, (g, w) in zip(
        ("Gaussian", "Student-t", "rank-3 PSD", "graph", "adversarial"), cases
    ):
        _, lam, r = whiten(g, w)
        k = int(round(w.sum()))
        grid = (0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9)
        e = next(
            (e for e in grid if boosted_p(w, lam, r, e).sum() <= k - np.sqrt(k)),
            grid[-1],
        )
        pboost = boosted_p(w, lam, r, e)
        finished = []
        for p in (w, pboost):
            attempts = 0
            hits = 0
            for _ in range(100):
                for _ in range(200):
                    x = rng.random(len(w)) < p
                    attempts += 1
                    if x.sum() <= k:
                        hits += 1
                        break
            finished.append({"accepted": hits, "draws": attempts})
        expectation_grid = []
        for epsilon in grid:
            p = boosted_p(w, lam, r, epsilon)
            row = {
                "epsilon": epsilon,
                "expected": p.sum(),
                "forced": int(np.count_nonzero(p == 1)),
            }
            if family == "graph":
                row["feasible_probability"] = cardinality_probability(p, k)
            expectation_grid.append(row)
        summary.append(
            {
                "family": family,
                "r": r,
                "k": k,
                "epsilon": e,
                "expected": pboost.sum(),
                "forced": int(np.count_nonzero(pboost == 1)),
                "plain": finished[0],
                "boosted": finished[1],
                "expectation_grid": expectation_grid,
            }
        )
    return rng, summary


def monte_carlo(out):
    """Resume the 12 common-probability searches for the joint diagonal success event."""
    rng, params = original_grid_stream()
    write_json(out / "legacy_prelude.json", params)
    rows = []
    for eps in (0.2, 0.1, 0.05):
        for n in (16, 64, 256, 1024):
            path = out / f"{eps}-{n}.json"
            if path.exists():
                row = read_json(path)
                rng.bit_generator.state = row["rng_after"]
                rows.append(row)
                continue
            counts = []
            raw = []

            def evaluate(N):
                """Evaluate all prescribed common probabilities in the original Monte Carlo stream."""
                ps = np.linspace(0.5 - eps / 2, 0.5 + eps / 4, 31)
                results = []
                for p in ps:
                    x = rng.binomial(2 * N, p, size=(3000, n))
                    ok = (x >= (1 - eps) * N).all(axis=1) & (x.sum(axis=1) <= n * N)
                    results.append(int(ok.sum()))
                    raw.append(np.packbits(ok))
                counts.append({"N": N, "probabilities": ps, "success_counts": results})
                return max(results) / 3000

            hi = 2
            while evaluate(hi) < 0.5:
                hi *= 2
            lo = hi // 2
            while hi - lo > max(1, lo // 20):
                mid = (lo + hi) // 2
                if evaluate(mid) >= 0.5:
                    hi = mid
                else:
                    lo = mid
            row = {
                "n": n,
                "epsilon": eps,
                "N": hi,
                "normalized": hi * eps**2 / np.log(n),
                "evaluations": counts,
                "rng_after": rng.bit_generator.state,
            }
            atomic_npz(path.with_suffix(".npz"), packed_success_flags=np.stack(raw))
            rows.append(write_json(path, row))
            print(n, eps, hi, row["normalized"], flush=True)
    write_json(out / "summary.json", rows)


def joint_tail(n, N, eps, fft_size):
    """Tilt the conditional coordinate count before convoluting its centered PMF."""
    t = math.ceil((1 - eps) * N)
    coords = np.arange(t, 2 * N + 1)

    def marginal(q):
        """Return the log success probability and truncated coordinate PMF for one probability."""
        lp = binom.logpmf(coords, 2 * N, q)
        normalizer = logsumexp(lp)
        return normalizer, np.exp(lp - normalizer)

    center_prob = brentq(lambda q: marginal(q)[1] @ (coords - N), 0.1, 0.6, xtol=1e-15)
    grid = np.arange(-fft_size // 2, fft_size // 2)

    def log_success(p):
        """Evaluate the joint success log probability by tilted circular convolution."""
        q = min(p, center_prob)
        normalizer, pmf = marginal(q)
        anchor = round(n * (pmf @ coords)) // n
        poly = np.zeros(fft_size)
        poly[(coords - anchor) % fft_size] = pmf
        freq = np.fft.fft(poly)
        sums = np.fft.fftshift(np.fft.ifft((freq / freq[0]) ** n).real)
        total = grid + n * anchor
        valid = (total <= n * N) & (sums > 0)
        delta = logit(p) - logit(q)
        tilt = n * N * (np.log(p / q) + np.log((1 - p) / (1 - q)))
        return (
            n * normalizer
            + tilt
            + logsumexp(np.log(sums[valid]) + ((total[valid] - n * N) * delta))
        )

    best = minimize_scalar(
        lambda p: -log_success(p),
        method="bounded",
        bounds=(0.48, 0.52),
        options={"xatol": 1e-13},
    )
    return {
        "p": best.x,
        "success": np.exp(-best.fun),
        "uniform_upper": np.exp(n * hypergeom.logsf(t - 1, 2 * n * N, 2 * N, n * N)),
        "common_p_upper": np.exp(n * binom.logsf(t - 1, 2 * N, 0.5)),
        "threshold": t,
        "fft_size": fft_size,
    }


def analytic(out):
    """Compute numerical and fixed-size bounds for the three large diagonal settings."""
    rows = []
    for multiple in (0.8, 0.4, 0.2):
        n, eps = 10_000, 0.1
        N = round(multiple * math.log(n) / eps**2)
        results = [joint_tail(n, N, eps, nfft) for nfft in (2**15, 2**17)]
        rows.append(
            {
                "n": n,
                "epsilon": eps,
                "multiple": multiple,
                "N": N,
                "estimate": results[-1],
                "fft_checks": results,
            }
        )
        print(multiple, N, results[-1], flush=True)
    write_json(out / "analytic.json", rows)
    sensitivity = []
    for row in rows:
        n, eps, multiple = row["n"], row["epsilon"], row["multiple"]
        exact = multiple * math.log(n) / eps**2
        for scheme in (math.floor, round, math.ceil):
            N = scheme(exact)
            sensitivity.append(
                {
                    "ratio": multiple,
                    "integer_rule": scheme.__name__,
                    "N": N,
                    **joint_tail(n, N, eps, 2**15),
                }
            )
    write_json(out / "integer_sensitivity.json", sensitivity)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--analytic-only", action="store_true")
    args = parser.parse_args()
    analytic(args.out)
    if not args.analytic_only:
        monte_carlo(args.out)
