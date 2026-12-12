"""Smoke checks for the standalone runtime experiment."""

import ast
from pathlib import Path

import numpy as np

import exp11_runtime as runtime


def test_runtime_imports_resolve_in_all_phases():
    """Resolve the imports inside the runtime script's main guard too."""
    script = Path(runtime.__file__)
    nodes = ast.walk(ast.parse(script.read_text(encoding="utf-8")))
    for node in nodes:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            code = compile(ast.Module(body=[node], type_ignores=[]), str(script), "exec")
            exec(code, {})


def test_runtime_benchmark_entry_points():
    """Obtain a certified draw and check the swapping return on a tiny instance."""
    candidates = np.ones((1024, 1))
    budget, epsilon = 768, 0.5
    weights = np.full(len(candidates), budget / len(candidates))
    rng = np.random.default_rng(0)
    _, trials, selected = runtime.boosted_time(candidates, weights, budget, epsilon, rng)
    assert selected is not None and 1 <= trials <= 50
    assert (1 - epsilon) * budget <= len(selected) <= budget
    _, iterations, certified = runtime.az_time(
        candidates, weights, budget, epsilon, np.arange(budget)
    )
    assert certified and iterations == 0
