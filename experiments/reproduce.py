"""Run selected manuscript experiments and export reproducible numerical outputs."""

import argparse
import os
from pathlib import Path
import subprocess
import sys

from export import export


ROOT = Path(__file__).resolve().parent
MAIN = (
    "table2",
    "table3",
    "table4",
    "table5",
    "table6",
    "table7",
    "figure1",
    "figure2",
    "figure3",
    "independence",
)
SUPPLEMENTARY = {
    "correctness": "exp1_correctness.py",
    "rank-scaling": "exp3_general.py",
    "runtime": "exp11_runtime.py",
    "relaxation-solvers": "exp12_relaxation_solvers.py",
    "higher-rank-check": "exp13_higher_rank.py",
}


def experiment_command(name, out, data):
    """Return the script and arguments for one named experiment."""
    if name in ("table2", "table3", "table4", "figure1"):
        return ["theory_runs.py", name, "--out", str(out / name)]
    if name in ("table5", "table6", "table7"):
        return ["scale_runs.py", name, "--out", str(out / name)]
    if name in ("figure2", "figure3"):
        family = "rank-one" if name == "figure2" else "higher-rank"
        return [
            "figure_runs.py",
            "--data",
            str(data),
            "--out",
            str(out / "figures-raw"),
            "--family",
            family,
        ]
    if name == "independence":
        return ["lower_bound.py", "--out", str(out / "lower-bound")]
    script = SUPPLEMENTARY[name]
    return (
        [script, str(data)]
        if name in ("relaxation-solvers", "higher-rank-check")
        else [script]
    )


def validate_data(names, data):
    """Check that the requested real-data experiments have their input arrays."""
    required = set()
    if "figure2" in names:
        required.update(
            ("housing.npy", "regensburg.npy", "dolphins_edges.npy", "karate_edges.npy")
        )
    if "figure3" in names:
        required.update(("dolphins_edges.npy", "mnist_pca10.npz"))
    if "relaxation-solvers" in names:
        required.update(("housing.npy", "regensburg.npy", "dolphins_edges.npy"))
    if "higher-rank-check" in names:
        required.add("dolphins_edges.npy")
    missing = sorted(name for name in required if not (data / name).is_file())
    if missing:
        raise FileNotFoundError(
            f"Missing arrays in {data}: {', '.join(missing)}. See experiments/data/README.md."
        )


def main():
    """Parse run options and write per-driver results to the run directory."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--only",
        nargs="+",
        choices=MAIN + tuple(SUPPLEMENTARY),
        help="Default runs all manuscript jobs",
    )
    p.add_argument(
        "--data",
        type=Path,
        default=ROOT / "data",
        help="Directory of user-prepared processed inputs",
    )
    p.add_argument(
        "--out", type=Path, default=Path("runs"), help="Run and checkpoint directory"
    )
    args = p.parse_args()
    names = MAIN if not args.only else args.only
    data = args.data.resolve()
    out = args.out.resolve()
    validate_data(names, data)
    (out / "logs").mkdir(parents=True, exist_ok=True)
    env = dict(
        os.environ,
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        PYTHONUNBUFFERED="1",
        MPLBACKEND="Agg",
        MPLCONFIGDIR=str(out / "matplotlib-cache"),
    )
    for name in names:
        script, *command = experiment_command(name, out, data)
        log = out / "logs" / f"{name}.log"
        print(f"{name}: {log}", flush=True)
        with log.open("a", encoding="utf-8") as stream:
            subprocess.run(
                [sys.executable, str(ROOT / script), *command],
                env=env,
                cwd=ROOT,
                stdout=stream,
                stderr=subprocess.STDOUT,
                check=True,
            )
    os.environ.setdefault("MPLBACKEND", "Agg")
    export(out, out / "export")


if __name__ == "__main__":
    main()
