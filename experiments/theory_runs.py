"""Generate Figure 1 and Tables 2 through 4 from the recorded RNG streams."""

import argparse
from pathlib import Path
from time import perf_counter
import numpy as np

from artifacts import atomic_npz, read_json, write_json
from exp3_general import inst_rotated_adversarial
from exp4_extensions import boosted_p as theory_p, derandomize
from exp6_scale import design_instance
from boosted_rounding.pipeline import calibrate, whiten_support, value
from boosted_rounding.relax import solve_relaxation_pga
from rounding import (
    inst_adversarial,
    inst_gaussian,
    inst_graph,
    inst_heavy_tailed,
    inst_higher_rank,
    whiten,
)


def metric(F, mask):
    """Measure the least eigenvalue of the chosen whitened PSD sum."""
    chosen = np.flatnonzero(mask)
    if not len(chosen):
        return 0.0
    cols = np.concatenate([F[i] for i in chosen], axis=1)
    return float(np.linalg.eigvalsh(cols @ cols.T)[0])


def figure1(out):
    """Estimate the smallest budgets crossing 50 percent joint success on the diagonal family."""
    rng = np.random.default_rng(1)
    r, h, M, trials = 20, 10, 10**7, 4000
    output = []
    for eps in (0.4, 0.3, 0.2, 0.15, 0.1, 0.07, 0.05):
        for method in ("boosted", "capped"):
            path = out / f"{eps:.2f}-{method}.json"
            if path.exists():
                row = read_json(path)
                rng.bit_generator.state = row["rng_after"]
                output.append(row)
                continue
            rows = []
            arrays = []

            def evaluate(N):
                """Estimate joint spectral and cardinality success for a candidate diagonal replication count."""
                k = h * (1 + N)
                q = 1 - eps / 2
                if method == "boosted":
                    theta = 2 * np.log(4 * r) / eps
                    pl = min(1.0, q * 0.5 * (1 + theta / N))
                    ph = min(1.0, q / M * (1 + theta))
                else:
                    tau = eps**2 / (8 * np.log(4 * r))
                    pl = min(1.0, max(q * 0.5, 0.5 / (N * tau)))
                    ph = min(1.0, max(q / M, 1 / (M * tau)))
                light = rng.binomial(2 * N, pl, size=(trials, h))
                heavy = rng.binomial(M, ph, size=(trials, h))
                lmin = np.minimum(light.min(axis=1) / N, heavy.min(axis=1))
                sizes = light.sum(axis=1) + heavy.sum(axis=1)
                ok = (
                    (light / N >= 1 - eps).all(1)
                    & (heavy >= 1 - eps).all(1)
                    & (sizes <= k)
                )
                success = float(ok.mean())
                rows.append(
                    {"N": N, "k": k, "success": success, "p_light": pl, "p_heavy": ph}
                )
                arrays.append(np.stack([lmin, sizes, ok], axis=1))
                return success

            hi = 2
            while evaluate(hi) < 0.5:
                hi *= 2
                if hi > 10**8:
                    raise RuntimeError("No empirical crossing")
            lo = hi // 2
            while hi - lo > max(1, lo // 50):
                mid = (lo + hi) // 2
                if evaluate(mid) >= 0.5:
                    hi = mid
                else:
                    lo = mid
            evaluate(hi)  # The historical driver consumes this extra draw.
            k = h * (1 + hi)
            row = {
                "epsilon": eps,
                "method": method,
                "budget": k,
                "trials": trials,
                "evaluations": rows,
                "bracket_N": [lo, hi],
                "rng_after": rng.bit_generator.state,
            }
            atomic_npz(path.with_suffix(".npz"), trials=np.stack(arrays))
            output.append(write_json(path, row))
            print(eps, method, k, flush=True)
    write_json(out / "summary.json", output)


def table2(out):
    """Measure the three rounding variants under the stated theoretical-regime budgets."""
    rng = np.random.default_rng(8)
    n, m, eps = 15, 30000, 0.5
    k = int(np.ceil((8 * n * np.log(4 * n) + 45) / eps**2))
    data = design_instance(rng, m, n, rare=5, per_rare=5)
    c = np.zeros((n, n))
    output = []
    for kind in "DAE":
        variant = "historical-settings"
        path = out / f"{kind}-{variant}.json"
        if path.exists():
            row = read_json(path)
            rng.bit_generator.state = row["rng_after"]
            output.append(row)
            continue
        settings = {"iters": 600, "tol": 1e-4}
        state = rng.bit_generator.state
        w, info = solve_relaxation_pga(data, k, kind, C=c, **settings)
        sup, b, lam, r = whiten_support(data, w)
        order = np.argsort(-w[sup])
        pd = theory_p(w[sup], lam, r, eps)
        rows = {}
        trials = {}
        for method, p, fill in (
            ("plain", w[sup], False),
            ("boosted", pd, False),
            ("boosted + fill", pd, True),
        ):
            records = []
            for seed in range(200):
                mask = rng.random(len(sup)) < p
                before = int(mask.sum())
                if fill and mask.sum() < k:
                    mask[order[~mask[order]][: k - mask.sum()]] = True
                idx = sup[mask]
                eigen = (
                    float(np.linalg.eigvalsh(b[mask].T @ b[mask])[0])
                    if mask.any()
                    else 0.0
                )
                obj = value(data, c, idx, kind)
                cert = info["bound"] / obj if kind == "A" else obj / info["bound"]
                records.append(
                    {
                        "trial": seed,
                        "size": len(idx),
                        "size_before_fill": before,
                        "lambda": eigen,
                        "objective": obj,
                        "ratio": cert,
                        "success": eigen >= 1 - eps and len(idx) <= k,
                    }
                )
            rows[method] = {
                "probability": np.mean([e["success"] for e in records]),
                "median": np.median([e["ratio"] for e in records]),
                "size": np.mean([e["size"] for e in records]) / k,
            }
            trials[method] = records
        row = {
            "criterion": kind,
            "k": k,
            "epsilon": eps,
            "settings": settings,
            "variant": variant,
            "relaxation": info,
            "relative_gap": abs(info["bound"] / info["value"] - 1),
            "rows": rows,
            "trials": trials,
            "rng_before": state,
            "rng_after": rng.bit_generator.state,
        }
        atomic_npz(path.with_suffix(".npz"), weights=w)
        output.append(write_json(path, row))
        print(kind, variant, row["relative_gap"], rows, flush=True)
    write_json(out / "summary.json", output)


def table3(out):
    """Evaluate two packing constraints and spectral domination on all prescribed instances."""
    rng = np.random.default_rng(4)
    n, eps = 10, 0.2
    results = []
    for family in ("rotated adversarial", "rank-3 PSD"):
        for rho in (2, 4, 8, 16):
            path = out / f"{family}-{rho}.json"
            if path.exists():
                row = read_json(path)
                rng.bit_generator.state = row["rng_after"]
                results.append(row)
                continue
            k = int(rho * n * np.log(4 * n) / eps**2)
            g, w = (
                inst_rotated_adversarial(rng, n, k)
                if family.startswith("rotated")
                else inst_higher_rank(rng, n=n, m=3 * k, k=k, rank=3)
            )
            f, lam, r = whiten(g, w)
            cost = rng.random(len(w))
            budget = float(cost @ w)
            p = theory_p(w, lam, r, eps)
            trials = []
            for probe in range(200):
                mask = rng.random(len(w)) < p
                e = metric(f, mask)
                spend = float(cost @ mask)
                trials.append(
                    {
                        "trial": probe,
                        "lambda": e,
                        "size": int(mask.sum()),
                        "spend": spend,
                        "success": e >= 1 - eps
                        and mask.sum() <= w.sum() + 1e-9
                        and spend <= budget,
                    }
                )
            xd, psi = derandomize(
                f, w, lam, r, eps, [np.ones(len(w)), cost], [w.sum(), budget]
            )
            row = {
                "family": family,
                "rho": rho,
                "rank": r,
                "k": k,
                "cardinality_budget": w.sum(),
                "cost_budget": budget,
                "normalized_cost_budget": budget / cost.max(),
                "threshold": max(8 * r * np.log(4 * r), 32 * np.log(8)) / eps**2,
                "probability": np.mean([e["success"] for e in trials]),
                "lambda": metric(f, xd),
                "size": xd.sum() / w.sum(),
                "cost": float(cost @ xd) / budget,
                "potential": psi,
                "trials": trials,
                "selected": np.flatnonzero(xd),
                "rng_after": rng.bit_generator.state,
            }
            results.append(write_json(path, row))
            print(family, rho, row["probability"], flush=True)
    write_json(out / "summary.json", results)


def table4(out):
    """Record calibrated accept-and-retry samples and deterministic scores for small budgets."""
    rng = np.random.default_rng(5)
    cases = [
        ("Gaussian", inst_gaussian(rng)),
        ("Student-t", inst_heavy_tailed(rng)),
        ("rank-3 PSD", inst_higher_rank(rng)),
        ("graph", inst_graph(rng)),
        ("adversarial", inst_adversarial()),
    ]
    rows = []
    for name, (g, w) in cases:
        path = out / f"{name}.json"
        if path.exists():
            row = read_json(path)
            rng.bit_generator.state = row["rng_after"]
            rows.append(row)
            continue
        f, lam, r = whiten(g, w)
        k = int(round(w.sum()))

        def sample(p):
            """Generate 100 accepted evaluations with the original draw order and hard cardinality budget."""
            results = []
            for trial in range(100):
                for count in range(1, 201):
                    x = rng.random(len(w)) < p
                    if x.sum() <= k:
                        results.append(
                            {
                                "trial": trial,
                                "lambda": metric(f, x),
                                "draws": count,
                                "size": int(x.sum()),
                            }
                        )
                        break
                else:
                    raise RuntimeError(
                        f"{name}: trial {trial} failed 200 feasibility draws"
                    )
            return results

        plain = sample(w)
        randomized = []
        for eps in (0.2, 0.5, 0.8):
            scale = calibrate(w, lam, r, eps, k)
            p = theory_p(w, lam, r, eps, theta=scale * 2 * np.log(4 * r) / eps)
            values = sample(p)
            randomized.append(
                {
                    "epsilon": eps,
                    "scale": scale,
                    "mean_size": p.sum(),
                    "target_met": p.sum() <= k - np.sqrt(k) + 1e-8,
                    "median": np.median([a["lambda"] for a in values]),
                    "max": max(a["lambda"] for a in values),
                    "trials": values,
                }
            )
        deterministic = []
        for eps in (0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9):
            mask, psi = derandomize(
                f, w, lam, r, eps, [np.ones(len(w))], [w.sum()], hard_card=k
            )
            deterministic.append(
                {
                    "epsilon": eps,
                    "lambda": metric(f, mask),
                    "size": int(mask.sum()),
                    "potential": psi,
                    "indices": np.flatnonzero(mask),
                }
            )
        best = max(randomized, key=lambda row: row["median"])
        row = {
            "family": name,
            "r": r,
            "k": k,
            "fractional_budget": w.sum(),
            "plain": np.median([a["lambda"] for a in plain]),
            "boosted": best["median"],
            "boosted_best": best["max"],
            "epsilon": best["epsilon"],
            "derandomized": max(a["lambda"] for a in deterministic),
            "plain_trials": plain,
            "boosted_grid": randomized,
            "deterministic_grid": deterministic,
            "rng_after": rng.bit_generator.state,
        }
        rows.append(write_json(path, row))
        print(
            name,
            {
                key: row[key]
                for key in (
                    "plain",
                    "boosted",
                    "boosted_best",
                    "epsilon",
                    "derandomized",
                )
            },
            flush=True,
        )
    write_json(out / "summary.json", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=("figure1", "table2", "table3", "table4"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    started = perf_counter()
    globals()[args.experiment](args.out)
    print("elapsed seconds", perf_counter() - started, flush=True)
