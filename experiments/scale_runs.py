"""Resumable Appendix B/C scale experiments and raw FW certificates."""

import argparse
from pathlib import Path
from time import perf_counter
import numpy as np

from artifacts import atomic_npz, read_json, write_json
from boosted_rounding.swapping import practical_swap
from boosted_rounding.baselines import local_search
from exp6_scale import design_instance, graph_instance
from exp10_large import full_certificate, make_instance, rel_gap
from paper_rounding import (
    ROUNDING_PROTOCOL,
    deterministic,
    probabilities,
    ratios,
    read_rounding_checkpoint,
    rounding_trials,
)
from boosted_rounding.pipeline import boosted_p, value, whiten_support
from boosted_rounding.relax import (
    solve_relaxation,
    solve_relaxation_pga,
)


def practical(data, c, kind, k, w, info, rng, *, exchange, graph_size=None):
    """Compare fixed practical methods at the supplied fractional solution and certified bound."""
    c = np.zeros((data.shape[1], data.shape[1])) if c is None else c
    bound = info["bound"]

    def annotate(a):
        """Add the certified ratio to a method record."""
        return dict(a, **ratios(kind, bound, a["value"], graph_size))

    sup, y, lam, r = whiten_support(data, w)
    scale, p, calibration = probabilities(w[sup], lam, r, k)
    top = np.argsort(-w)[:k]
    plain, bf = rounding_trials(data, c, kind, k, sup, w, p, rng)
    old_df = deterministic(data, c, kind, k, w, sup, y, lam, r, scale)
    out = {
        "top-k": annotate(
            {"value": value(data, c, top, kind), "indices": top, "seconds": 0.0}
        ),
        "plain": annotate(plain),
        "BF": annotate(bf),
        "DF": annotate(old_df),
    }
    if exchange:
        start = perf_counter()
        swap = practical_swap(
            data, w, k, criterion=kind, offset=c, nus=(0.2, 0.6, 1.0, 2.0, 5.0)
        )
        elapsed = perf_counter() - start
        out["AZ"] = annotate(
            {
                "value": swap.objective,
                "indices": swap.indices,
                "seconds": elapsed,
                "nu": swap.nu,
                "candidate": swap.candidate,
                "whitened_minimum": swap.whitened_minimum,
            }
        )
        for key, initial in (("LS", top), ("BF+LS", bf["indices"])):
            start = perf_counter()
            v, idx, steps = local_search(data, c, kind, k, initial)
            out[key] = annotate(
                {
                    "value": v,
                    "indices": idx,
                    "swaps": steps,
                    "seconds": perf_counter() - start,
                }
            )
    return out, calibration, r


def restore_weights(path, fn):
    """Read a weights checkpoint when available or solve and record the relaxation."""
    desc = path / "relaxation.json"
    weights = path / "weights.npz"
    if desc.exists() and weights.exists():
        with np.load(weights) as f:
            return f["w"], read_json(desc)
    w, info = fn()
    atomic_npz(weights, w=w)
    write_json(desc, info)
    return w, info


def table5(out):
    """Reproduce large design and graph relax-and-round cases with the prescribed instance stream."""
    rng = np.random.default_rng(6)
    x = design_instance(rng, 30000, 60)
    rows = []

    def row(group, data, c, kind, k, graph):
        """Complete or resume one Table 5 design or graph criterion."""
        loc = out / f"{group}-{kind}"
        end = loc / "result.json"
        if end.exists():
            rec = read_rounding_checkpoint(end)
            rng.bit_generator.state = rec["rng_after"]
            return rec
        before = rng.bit_generator.state
        w, info = restore_weights(
            loc, lambda: solve_relaxation_pga(data, k, kind, C=c, iters=600, tol=1e-4)
        )
        methods, cal, r = practical(
            data,
            c,
            kind,
            k,
            w,
            info,
            rng,
            exchange=False,
            graph_size=data.shape[1] if graph else None,
        )
        record = {
            "rounding_protocol": ROUNDING_PROTOCOL,
            "group": group,
            "criterion": kind,
            "k": k,
            "rank": r,
            "m": len(data),
            "relaxation": info,
            "gap": abs(info["bound"] / info["value"] - 1),
            "methods": methods,
            "calibration": cal,
            "rng_before": before,
            "rng_after": rng.bit_generator.state,
        }
        print(
            group,
            kind,
            record["gap"],
            {k: v["ratio"] for k, v in methods.items()},
            flush=True,
        )
        return write_json(end, record)

    for kind in "DAE":
        rows.append(row("design", x, None, kind, 400, False))
    a, c = graph_instance(rng, 120, 40)
    for kind in "EA":
        rows.append(row("graph", a, c, kind, 150, True))
    write_json(out / "summary.json", rows)


def next_columns(gradient, selected, count):
    """Return up to count unused candidate indices of largest full-gradient value."""
    unseen = np.ones(len(gradient), dtype=bool)
    unseen[selected] = False
    available = np.flatnonzero(unseen)
    return available[np.argsort(-gradient[available], kind="stable")[:count]]


def column_generation(data, initial, kind, k, loc, step, cap, threshold):
    """Expand the working set by highest-gradient unseen candidates until the gap or round cap."""
    subset = np.asarray(initial)
    history = []
    for r in range(cap + 1):
        desc = loc / f"round-{r:02d}.json"
        cache = desc.with_suffix(".npz")
        if desc.exists() and cache.exists():
            row = read_json(desc)
            with np.load(cache) as state:
                w = state["w"]
                used = state["subset"]
                new = state["new"]
        else:
            start = perf_counter()
            used = subset
            w, local = solve_relaxation_pga(
                data[used].astype(float, copy=False), k, kind, iters=600, tol=1e-4
            )
            # X[used] with weights w represents the full vector padded by zeros.
            val, bound, g = full_certificate(data, used, w, k, kind, local["mu"])
            gap = float(rel_gap(kind, val, bound))
            stop = (
                "target"
                if gap <= threshold
                else "round_cap"
                if r == cap
                else "continue"
            )
            new = (
                next_columns(g, used, step) if stop == "continue" else np.array([], int)
            )
            row = {
                "round": r,
                "working_size": len(used),
                "value": val,
                "bound": bound,
                "gap": gap,
                "stop": stop,
                "working_relaxation": local,
                "seconds": perf_counter() - start,
            }
            atomic_npz(cache, w=w, subset=used, new=new, full_gradient=g)
            write_json(desc, row)
        history.append(row)
        print(
            loc.name,
            row["round"],
            row["working_size"],
            row["gap"],
            row["stop"],
            flush=True,
        )
        if row["stop"] != "continue":
            return used, w, history
        subset = np.union1d(used, new)


def table6(out):
    """Measure subsampling, full-certificate column generation and randomized sketching."""
    rng = np.random.default_rng(7)
    rows = []
    for rare in (0, 10):
        data = design_instance(rng, 30000, 60, rare=rare)
        for kind in "DE":
            loc = out / f"rare{rare}-{kind}"
            init = rng.choice(len(data), 3000, replace=False)
            _, full = restore_weights(
                loc / "full",
                lambda: solve_relaxation_pga(data, 400, kind, iters=600, tol=1e-4),
            )
            used, _, history = column_generation(
                data, init, kind, 400, loc, 500, 5, 2e-3
            )
            row = {
                "rare": rare,
                "criterion": kind,
                "full_incumbent": full["value"],
                "full_bound": full["bound"],
                "subsample_over_full_incumbent": history[0]["value"] / full["value"],
                "subsample_over_full_bound": history[0]["value"] / full["bound"],
                "rounds": history[-1]["round"],
                "working_size": len(used),
                "gap": history[-1]["gap"],
                "stop": history[-1]["stop"],
                "history": history,
            }
            rows.append(write_json(loc / "result.json", row))
    write_json(out / "summary.json", rows)
    sketch(out / "sketch", rng)


def sketch(out, rng):
    """Compare exact and randomized gradient and leverage estimates at fixed sketch dimensions."""
    result_path = out / "summary.json"
    if result_path.exists():
        return
    data = design_instance(rng, 30000, 300, rare=0)
    rows = []
    for q in (None, 60, 30):
        path = out / f"gradient-{q}.json"
        if path.exists() and path.with_suffix(".npz").exists():
            rec = read_json(path)
            rng.bit_generator.state = rec["rng_after"]
            with np.load(path.with_suffix(".npz")) as a:
                w = a["w"]
        else:
            w, info = solve_relaxation(
                data, 1500, "D", iters=60, sketch=q, rng=rng, tol=0
            )
            rec = {
                "q": q,
                "info": info,
                "relative_gap": info["bound"] / info["value"] - 1,
                "rng_after": rng.bit_generator.state,
            }
            atomic_npz(path.with_suffix(".npz"), w=w)
            write_json(path, rec)
        rows.append(rec)
    sup, _, lam, r = whiten_support(data, w)
    lev = []
    for q in (None, 200, 100, 50):
        computed = (
            lam
            if q is None
            else whiten_support(data, w, sketch=q, eta=0.25, rng=rng)[2]
        )
        p = boosted_p(w[sup], computed, r, 0.5)
        lev.append(
            {
                "q": q,
                "sum_p_over_k": p.sum() / 1500,
                "underestimate": np.mean(computed < lam),
                "max_ratio": np.max(computed / lam),
            }
        )
        atomic_npz(
            out / f"leverage-{q}.npz", leverage=computed, exact=lam, probabilities=p
        )
    write_json(result_path, {"gradient": rows, "leverage": lev})


def table7(out):
    """Run the million-candidate relaxation and compare rounding on the final working sets."""
    data = make_instance(10, 1_000_000, 50)
    rng = np.random.default_rng(11)
    rows = []
    for kind in "DAE":
        loc = out / kind
        end = loc / "result.json"
        if end.exists():
            row = read_rounding_checkpoint(end)
            rng.bit_generator.state = row["rng_after"]
            rows.append(row)
            continue
        initial = np.sort(rng.choice(len(data), 20_000, replace=False))
        used, w, history = column_generation(
            data, initial, kind, 1000, loc, 2000, 7, 1e-3
        )
        final = history[-1]
        methods, cal, r = practical(
            data[used].astype(float), None, kind, 1000, w, final, rng, exchange=True
        )
        rows.append(
            write_json(
                end,
                {
                    "rounding_protocol": ROUNDING_PROTOCOL,
                    "criterion": kind,
                    "k": 1000,
                    "r": r,
                    "history": history,
                    "relaxation": final,
                    "rounds": final["round"],
                    "working_size": len(used),
                    "gap": final["gap"],
                    "seconds": sum(rec["seconds"] for rec in history),
                    "methods": methods,
                    "calibration": cal,
                    "rng_after": rng.bit_generator.state,
                },
            )
        )
    write_json(out / "summary.json", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=("table5", "table6", "table7"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    globals()[args.experiment](args.out)
