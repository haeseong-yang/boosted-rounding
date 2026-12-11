"""Build manuscript tables and figures from completed numerical summaries."""

import argparse
import csv
from pathlib import Path

import numpy as np

from artifacts import read_json
from paper_rounding import read_rounding_checkpoint


METHODS = (
    ("top-k", "k largest weights", "#646464", "x"),
    ("plain", "Plain rounding", "#278341", "o"),
    ("BF", "Boosted + fill", "#2479ad", "o"),
    ("DF", "Derandomized + fill", "#4867ab", "d"),
    ("AZ", "Swapping", "#a94438", "^"),
    ("LS", "Local search from top-k", "#ac6c20", "s"),
    ("BF+LS", "Boosted + fill + local search", "#e36124", "*"),
)


def write_table(path, headers, rows):
    """Write numerical rows and one header row to a CSV at path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(headers)
        writer.writerows(rows)


def table_values(number, records):
    """Return the header and numerical rows for one of Tables 2–7."""
    if number == 2:
        return (
            ("Criterion", "Method", "Success", "Median", "Mean size / k"),
            [
                (r["criterion"], name, v["probability"], v["median"], v["size"])
                for r in records
                if r["variant"] == "historical-settings"
                for name, v in r["rows"].items()
            ],
        )
    if number in (3, 4):
        if number == 3:
            keys = ("family", "rho", "k", "probability", "lambda", "size", "cost")
            headers = (
                "Instance",
                "rho",
                "k",
                "P(all hold)",
                "DF minimum eigenvalue",
                "Size / k",
                "Cost / budget",
            )
        else:
            keys = (
                "family",
                "r",
                "k",
                "plain",
                "boosted",
                "boosted_best",
                "derandomized",
            )
            headers = (
                "Instance",
                "r",
                "k",
                "Plain median",
                "BF median",
                "BF maximum",
                "DF",
            )
        return headers, [tuple(r[k] for k in keys) for r in records]
    if number == 5:
        return (
            (
                "Instance",
                "k",
                "Relaxation seconds",
                "Gap",
                "Top-k",
                "Plain",
                "BF",
                "DF",
            ),
            [
                (
                    f"{r['group']}/{r['criterion']}",
                    r["k"],
                    r["relaxation"]["time"],
                    r["gap"],
                    *(r["methods"][k]["ratio"] for k in ("top-k", "plain", "BF", "DF")),
                )
                for r in records
            ],
        )
    if number == 6:
        return (
            (
                "Instance",
                "Subsample / incumbent",
                "Rounds",
                "Final pool",
                "Gap",
                "Subsample / bound",
            ),
            [
                (
                    f"rare={r['rare']}/{r['criterion']}",
                    r["subsample_over_full_incumbent"],
                    r["rounds"],
                    r["working_size"],
                    r["gap"],
                    r["subsample_over_full_bound"],
                )
                for r in records
            ],
        )
    return (
        (
            "Criterion",
            "Rounds",
            "Final pool",
            "Time (s)",
            "Gap",
            "Top-k",
            "Plain",
            "BF",
            "DF",
            "AZ",
            "LS",
            "BF+LS",
        ),
        [
            (
                r["criterion"],
                r["rounds"],
                r["working_size"],
                r["seconds"],
                r["gap"],
                *(r["methods"][k]["ratio"] for k, _, _, _ in METHODS),
            )
            for r in records
        ],
    )


def save_figure(fig, stem):
    """Write a vector PDF and a high-resolution PNG for a figure."""
    import matplotlib.pyplot as plt

    stem.parent.mkdir(parents=True, exist_ok=True)
    for suffix in (".pdf", ".png"):
        fig.savefig(stem.with_suffix(suffix), dpi=220, bbox_inches="tight")
    plt.close(fig)


def figure1(records, out):
    """Plot empirical budget crossings and fixed-exponent log-space fits."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5.7, 3.5), layout="constrained")
    for name, exponent in (("boosted", 2), ("capped", 3)):
        data = sorted(
            (r for r in records if r["method"] == name), key=lambda r: -r["epsilon"]
        )
        eps = np.array([r["epsilon"] for r in data])
        budgets = np.array([r["budget"] for r in data])
        (artist,) = ax.loglog(1 / eps, budgets, "o", label=name.capitalize())
        fit = np.exp(np.mean(np.log(budgets * eps**exponent / (20 * np.log(80)))))
        x = np.geomspace(min(1 / eps), max(1 / eps), 200)
        label = "$" + rf"{fit:.2f}\, r\ln(4r)/\epsilon^{exponent}" + "$"
        ax.loglog(
            x,
            fit * 20 * np.log(80) * x**exponent,
            "--",
            color=artist.get_color(),
            label=label,
        )
    ax.set(xlabel=r"$1/\epsilon$", ylabel="Estimated budget at 50% success")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    save_figure(fig, out / "figure1")
    write_table(
        out / "figure1.csv",
        ("epsilon", "method", "budget", "trials"),
        [(r["epsilon"], r["method"], r["budget"], r["trials"]) for r in records],
    )


def figure_methods(num, records, out):
    """Plot certified ratios and write the underlying data for Figure 2 or 3."""
    import matplotlib.pyplot as plt

    plotted = []
    fig, ax = plt.subplots(
        figsize=(8.3, 0.31 * len(records) + 1.4), layout="constrained"
    )
    y = np.arange(len(records))[::-1]
    for shift, (method, label, color, marker) in enumerate(METHODS):
        values, errors = [], []
        for i, r in enumerate(records, 1):
            trials = r["seeds"].get(method)
            value = float(np.mean(trials)) if trials is not None else r["det"][method]
            sd = float(np.std(trials)) if trials is not None else None
            values.append(value)
            errors.append(sd)
            plotted.append(
                (
                    i,
                    r["name"],
                    r["crit"],
                    r["k"],
                    r["r"],
                    method,
                    value,
                    sd,
                    len(trials) if trials is not None else 0,
                )
            )
        ax.errorbar(
            values,
            y + (shift - 3) * 0.105,
            xerr=None if errors[0] is None else errors,
            fmt=marker,
            markersize=4,
            color=color,
            capsize=1.6,
            elinewidth=0.7,
            label=label,
        )
    ax.set(
        yticks=y,
        yticklabels=[f"{r['name']}  {r['crit']}, k={r['k']}" for r in records],
        xlabel="Certified ratio",
        xlim=(0, 1.025),
        ylim=(-0.5, len(records) - 0.5),
    )
    ax.tick_params(labelsize=8)
    ax.grid(axis="x", alpha=0.24)
    ax.legend(
        loc="lower center", bbox_to_anchor=(0.5, 1), ncol=3, fontsize=7.5, frameon=False
    )
    save_figure(fig, out / f"figure{num}")
    write_table(
        out / f"figure{num}.csv",
        ("case", "instance", "criterion", "k", "r", "method", "ratio", "sd", "trials"),
        sorted(plotted, key=lambda row: row[0]),
    )


def export(raw, destination):
    """Export each table or figure for which a summary exists below raw."""
    for num in range(2, 8):
        path = raw / f"table{num}" / "summary.json"
        if path.is_file():
            records = (
                read_rounding_checkpoint(path) if num in (5, 7) else read_json(path)
            )
            write_table(
                destination / "tables" / f"table{num}.csv",
                *table_values(num, records),
            )
    path = raw / "figure1/summary.json"
    if path.is_file():
        figure1(read_json(path), destination / "figures")
    for num, family in ((2, "rank-one"), (3, "higher-rank")):
        path = raw / "figures-raw" / f"{family}.json"
        if path.is_file():
            figure_methods(num, read_rounding_checkpoint(path), destination / "figures")


def main():
    """Read command-line paths and export completed summaries."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    export(args.raw, args.output)


if __name__ == "__main__":
    main()
