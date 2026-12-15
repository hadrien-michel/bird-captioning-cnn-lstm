"""Small helpers: logging to console and file, timers, atomic saves, RNG states."""
from __future__ import annotations

import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch


class Tee:
    """Copy everything printed to a log file as well (prints stay ASCII for Windows consoles)."""

    def __init__(self, path: Path, append: bool):
        self.file = open(path, "a" if append else "w", encoding="utf-8")
        self.stdout = sys.stdout

    def write(self, s):
        # every message goes to the screen and to log.txt
        self.stdout.write(s)
        self.file.write(s)
        self.file.flush()

    def flush(self):
        self.stdout.flush()
        self.file.flush()


def log(msg: str = "") -> None:
    """Print one line right away (no buffering, so progress shows during long runs)."""
    print(msg, flush=True)


def section(title: str) -> None:
    """Print a title between two lines, to separate the stages in the log."""
    log("")
    log("=" * 78)
    log(title)
    log("=" * 78)


class Timer:
    """A stopwatch: Timer() starts it, calling it returns the seconds elapsed."""

    def __init__(self):
        self.t0 = time.perf_counter()

    def __call__(self) -> float:
        return time.perf_counter() - self.t0


def atomic_torch_save(obj, path: Path) -> None:
    """Write to a temporary file, then rename: a crash mid-save cannot cost the checkpoint."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def atomic_json_save(obj, path: Path) -> None:
    """Same safe save, for JSON files (state.json, results.json)."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=_json_default)
    os.replace(tmp, path)


def _json_default(o):
    """Turn the few types JSON does not know (numpy numbers, tuples, paths) into ones it does."""
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, tuple):
        return list(o)
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))


def load_json(path: Path, default=None):
    """Read a JSON file, or return `default` if it does not exist yet."""
    path = Path(path)
    if not path.exists():
        return default
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def rng_states() -> dict:
    """Snapshot of the three random generators, stored in each checkpoint."""
    return {"torch": torch.get_rng_state(), "numpy": np.random.get_state(), "random": random.getstate()}


def set_rng_states(s: dict) -> None:
    """Put the random generators back as they were (used by --resume)."""
    torch.set_rng_state(s["torch"])
    np.random.set_state(s["numpy"])
    random.setstate(s["random"])


def epoch_generator(seed: int, epoch: int, salt: int = 0) -> torch.Generator:
    """The shuffle of epoch k depends only on (seed, k): the same whether or not epochs
    1..k-1 ran in this process, which is what makes --resume continue exactly."""
    return torch.Generator().manual_seed(seed * 1_000_003 + epoch * 7919 + salt)


def fmt(x, nd=3) -> str:
    """Format one table cell: 3 decimals for numbers, '-' when missing."""
    if x is None:
        return "-"
    if isinstance(x, float):
        if x != x:          # NaN (e.g. a precision with no claim to check)
            return "nan"
        return f"{x:.{nd}f}"
    return str(x)


def table(rows: list[list], header: list[str]) -> str:
    """Lay out rows as an aligned text table for the log."""
    cells = [header] + [[fmt(c) for c in r] for r in rows]
    w = [max(len(str(r[k])) for r in cells) for k in range(len(header))]   # width of each column
    lines = ["  ".join(str(c).ljust(w[k]) for k, c in enumerate(r)) for r in cells]
    lines.insert(1, "  ".join("-" * x for x in w))
    return "\n".join(lines)
