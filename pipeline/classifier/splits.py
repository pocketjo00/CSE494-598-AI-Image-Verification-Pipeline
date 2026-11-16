"""Train/val/test splits grouped by source photo.

Every fake shares a `source_group` with the real photo it was edited from, so
the whole family (the original plus up to six fakes) lands in a single split.
Leave-one-generator-out (LOGO) sets are derived from these splits at
evaluation time: train without generator G's fakes, test on test reals plus G's
test fakes.
"""
from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupShuffleSplit


def make_splits(rows: list[dict], val: float = 0.15, test: float = 0.15, seed: int = 0) -> dict[str, str]:
    ids = np.array([r["image_id"] for r in rows])
    groups = np.array([r["source_group"] for r in rows])
    idx = np.arange(len(rows))

    gss = GroupShuffleSplit(n_splits=1, test_size=test, random_state=seed)
    trval, te = next(gss.split(idx, groups=groups))
    gss2 = GroupShuffleSplit(n_splits=1, test_size=val / (1 - test), random_state=seed)
    tr_sub, va_sub = next(gss2.split(trval, groups=groups[trval]))

    split = {}
    for name, sel in (("train", trval[tr_sub]), ("val", trval[va_sub]), ("test", te)):
        for i in sel:
            split[ids[i]] = name

    # The whole point: no group may straddle two splits.
    by_group: dict[str, set[str]] = {}
    for r in rows:
        by_group.setdefault(r["source_group"], set()).add(split[r["image_id"]])
    leaks = [g for g, s in by_group.items() if len(s) > 1]
    assert not leaks, f"source groups split across sets: {leaks[:5]}"
    return split


def write_splits(path: Path, rows: list[dict], split: dict[str, str], seed: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["image_id", "split", "source_group", "subclass", "generator", "seed"])
        for r in rows:
            w.writerow([r["image_id"], split[r["image_id"]], r["source_group"], r["subclass"], r["generator"], seed])


def read_splits(path: Path) -> dict[str, str]:
    with open(path, newline="", encoding="utf-8") as fh:
        return {r["image_id"]: r["split"] for r in csv.DictReader(fh)}


def split_table(rows: list[dict], split: dict[str, str]) -> str:
    c = Counter((split[r["image_id"]], r["subclass"]) for r in rows)
    subclasses = ["real_undamaged", "real_damaged", "fake_damaged"]
    lines = ["split   " + "".join(f"{s:>16}" for s in subclasses) + f"{'total':>8}"]
    for sp in ("train", "val", "test"):
        n = [c[(sp, s)] for s in subclasses]
        lines.append(f"{sp:<8}" + "".join(f"{x:>16}" for x in n) + f"{sum(n):>8}")
    return "\n".join(lines)
