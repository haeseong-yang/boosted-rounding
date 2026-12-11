"""Run the 53 Section 6.2 cases with relaxation and seed-level checkpoints."""

import argparse
from pathlib import Path
from time import perf_counter
import numpy as np

from artifacts import atomic_npz, read_json, write_json
from boosted_rounding.baselines import local_search
from boosted_rounding.swapping import practical_swap
from exp6_scale import design_instance
from graph_inputs import candidates, laplacian_offset
from exp13_higher_rank import (
    fisher_blocks,
    fisher_instance,
    multiresponse_instance,
    star_instance,
)
from paper_rounding import (
    ROUNDING_PROTOCOL,
    deterministic,
    methods,
    probabilities,
    ratios,
    read_rounding_checkpoint,
    rounding_trials,
)
from boosted_rounding.rank_general import (
    block_local_search,
    solve_relaxation_groups,
    whiten_groups,
)
from boosted_rounding.relax import solve_relaxation_pga
from boosted_rounding.pipeline import whiten_support

SEEDS = range(10)


def instances(data_dir, family):
    """Yield the two figure families with original instance and rounding seed boundaries."""

    def emit(label, data, c, kinds, ks, graph=False):
        """Yield the cross product of budgets and criteria for one prepared instance."""
        for k in ks:
            for kind in kinds:
                yield label, data, c, kind, k, graph

    if family == "rank-one":
        import networkx as nx

        for name, ks in [("Housing", (20, 50)), ("Regensburg", (35, 70))]:
            data = np.load(data_dir / (name.lower() + ".npy"))
            yield from emit(name, data, np.eye(data.shape[1]) * 1e-7, "DAE", ks)
        data = design_instance(np.random.default_rng(6), 30000, 60)
        yield from emit("synthetic design", data, None, "DAE", (400,))
        rng = np.random.default_rng(9)
        graphs = [
            (
                "WS(45, 4, 0.3)",
                45,
                list(nx.watts_strogatz_graph(45, 4, 0.3, seed=rng).edges),
                None,
            ),
            (
                "BA(45, 2)",
                45,
                list(nx.barabasi_albert_graph(45, 2, seed=rng).edges),
                None,
            ),
            ("Karate", 34, np.load(data_dir / "karate_edges.npy").tolist(), None),
            ("Dolphins", 62, np.load(data_dir / "dolphins_edges.npy").tolist(), 1500),
        ]
        for name, n, edges, sample in graphs:
            x = candidates(n, edges, rng, sample)
            yield from emit(name, x, laplacian_offset(n, edges), "EA", (50, 150), True)
    else:
        rng = np.random.default_rng(13)
        yield from emit(
            "Fisher, synthetic", fisher_instance(rng), None, "DAE", (30, 100)
        )
        yield from emit(
            "multiresponse", multiresponse_instance(rng), None, "DAE", (40, 130)
        )
        edges = np.load(data_dir / "dolphins_edges.npy")
        yield from emit(
            "stars, Dolphins",
            star_instance(rng, 62, edges),
            laplacian_offset(62, edges),
            "EA",
            (10, 30),
            True,
        )
        with np.load(data_dir / "mnist_pca10.npz") as mnist:
            g = fisher_blocks(mnist["X"], mnist["P"])
        yield from emit("Fisher, MNIST", g, None, "DAE", (100, 300))


def run_case(case, directory):
    """Complete one relax-and-round case, persisting weights, methods and each seed."""
    name, data, c, kind, k, graph = case
    merged = directory / "result.json"
    if merged.exists():
        return read_rounding_checkpoint(merged)
    directory.mkdir(parents=True, exist_ok=True)
    is_block = data.ndim == 3
    module = methods(is_block)
    n = data.shape[-1]
    c = np.zeros((n, n)) if c is None else c
    graph_size = n if graph else None
    relax_path = directory / "relaxation.json"
    weight_path = directory / "weights.npz"
    if relax_path.exists() and weight_path.exists():
        info = read_json(relax_path)
        with np.load(weight_path) as a:
            w = a["weights"]
    else:
        solver = solve_relaxation_groups if is_block else solve_relaxation_pga
        w, info = solver(data, k, kind, C=c, iters=600, tol=1e-4)
        atomic_npz(weight_path, weights=w)
        write_json(relax_path, info)
    bound = info["bound"]
    rng_mode = "independent rounding seeds 0 through 9, plain before BF"
    sup, white, lam, r = (whiten_groups if is_block else whiten_support)(data, w)
    scale, p, calibration = probabilities(w[sup], lam, r, k)
    ls = block_local_search if is_block else local_search

    def annotate(entry):
        """Add a bound-normalized ratio to an original objective record."""
        return dict(entry, **ratios(kind, bound, entry["value"], graph_size))

    def search(indices):
        """Run local search from the given selection and record its objective and exchanges."""
        start = perf_counter()
        val, idx, iters = ls(data, c, kind, k, indices)
        return annotate(
            {
                "value": val,
                "indices": idx,
                "swaps": iters,
                "seconds": perf_counter() - start,
            }
        )

    det_path = directory / "deterministic.json"
    if det_path.exists():
        det = read_json(det_path)
    else:
        top = np.argsort(-w)[:k]
        start = perf_counter()
        swap = practical_swap(data, w, k, criterion=kind, offset=c)
        dt = perf_counter() - start
        det = {
            "top-k": annotate(
                {
                    "value": module.value(data, c, top, kind),
                    "indices": top,
                    "seconds": 0.0,
                }
            ),
            "DF": annotate(
                deterministic(data, c, kind, k, w, sup, white, lam, r, scale)
            ),
            "AZ": annotate(
                {
                    "value": swap.objective,
                    "indices": swap.indices,
                    "seconds": dt,
                    "nu": swap.nu,
                    "candidate": swap.candidate,
                    "whitened_minimum": swap.whitened_minimum,
                }
            ),
            "LS": search(top),
        }
        write_json(det_path, det)
    raw = []
    for seed in SEEDS:
        checkpoint = directory / f"seed-{seed:02d}.json"
        if checkpoint.exists():
            raw.append(read_rounding_checkpoint(checkpoint))
            continue
        rng = np.random.default_rng(seed)
        plain, bf = rounding_trials(data, c, kind, k, sup, w, p, rng)
        row = {
            "rounding_protocol": ROUNDING_PROTOCOL,
            "seed": seed,
            "plain": annotate(plain),
            "BF": annotate(bf),
            "BF+LS": search(bf["indices"]),
        }
        raw.append(write_json(checkpoint, row))
        print(f"  {name} {kind} k={k} seed={seed}", flush=True)
    keys = ("top-k", "DF", "AZ", "LS")
    result = {
        "rounding_protocol": ROUNDING_PROTOCOL,
        "family": "higher rank" if is_block else "rank one",
        "name": name,
        "crit": ({"A": "res.", "E": "conn."}[kind] if graph else kind),
        "k": k,
        "r": r,
        "m": len(data),
        "relaxation": info,
        "gap": abs(bound / info["value"] - 1),
        "calibration": calibration,
        "rng_order": rng_mode,
        "det": {key: det[key]["ratio"] for key in keys},
        "seeds": {
            key: [row[key]["ratio"] for row in raw] for key in ("plain", "BF", "BF+LS")
        },
        "det_seconds": {key: det[key]["seconds"] for key in keys},
        "raw_path": directory.name,
    }
    return write_json(merged, result)


def main():
    """Run all instances of the chosen figure family and aggregate their seed-level results."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--family", choices=("rank-one", "higher-rank"), required=True)
    parser.add_argument(
        "--reverse", action="store_true", help="Run groups from the last case first"
    )
    args = parser.parse_args()
    source = instances(args.data, args.family)
    cases = list(enumerate(source, 1)) if args.reverse else enumerate(source, 1)
    if args.reverse:
        cases = reversed(cases)
    for index, case in cases:
        print(
            f"CASE {args.family}/{index:02d}: {case[0]}, {case[3]}, k={case[4]}",
            flush=True,
        )
        run_case(case, args.out / args.family / f"{index:02d}")
    args.out.mkdir(parents=True, exist_ok=True)
    rows = [
        read_rounding_checkpoint(path)
        for path in sorted((args.out / args.family).glob("*/result.json"))
    ]
    write_json(args.out / f"{args.family}.json", rows)
    print(f"Completed {len(rows)} {args.family} cases", flush=True)


if __name__ == "__main__":
    main()
