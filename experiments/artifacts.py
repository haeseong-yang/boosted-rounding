"""Atomic JSON checkpoints for independently restartable experiments."""

import json
import math
import os
from pathlib import Path
import numpy as np


def serializable(x):
    """Convert arrays and nonfinite floats to checkpoint JSON representations."""
    if isinstance(x, np.ndarray):
        return serializable(x.tolist())
    if isinstance(x, np.generic):
        return serializable(x.item())
    if isinstance(x, dict):
        return {str(k): serializable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [serializable(v) for v in x]
    if isinstance(x, float) and not math.isfinite(x):
        return "inf" if x > 0 else "-inf" if x < 0 else "nan"
    return x


def write_json(path, data):
    """Atomically write a numerical checkpoint and return the original record."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(serializable(data), allow_nan=False, indent=1) + "\n")
    tmp.replace(path)
    return data


def read_json(path):
    """Load a JSON checkpoint from the filesystem."""
    return json.loads(Path(path).read_text())


def atomic_npz(path, **data):
    """Atomically store named arrays in a compressed NumPy checkpoint."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.npz")
    np.savez_compressed(tmp, **data)
    tmp.replace(path)
