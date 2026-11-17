"""Package normalized images for an outside detector (e.g. CO-SPY on a Colab GPU).

The zip holds exactly the pixels the CLIP probe saw:
  clean/<n>.jpg          normalized images (copied from data/normalized when present)
  <perturbation>/<n>.jpg perturbed test images: raw file -> perturbation -> normalization
  index.csv              file, image_id, split, condition, y, generator

Files are numbered rather than named by image_id, because image ids contain
spaces and slashes. index.csv maps them back. Labels are included only so the
notebook can print a sanity-check AUROC. The detector never sees them.
"""
from __future__ import annotations

import csv
import io
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .preprocess import PERTURBATIONS, normalized_bytes_from_path, normalized_path

INDEX_FIELDS = ["file", "image_id", "split", "condition", "y", "generator"]


def _job(args: tuple[str, str, str | None]) -> tuple[str, bytes | None, str]:
    norm, raw, pert = args
    try:
        if pert is None and norm and Path(norm).exists():
            return norm, Path(norm).read_bytes(), ""
        return norm, normalized_bytes_from_path(raw, pert), ""
    except Exception as e:  # noqa: BLE001
        return norm, None, f"{type(e).__name__}: {e}"


def export_images(rows: list[dict], split: dict[str, str], raw_root: Path, norm_root: Path, out_zip: Path,
                  splits: tuple[str, ...] = ("val", "test"), perturbations: tuple[str, ...] = tuple(PERTURBATIONS),
                  perturb_splits: tuple[str, ...] = ("test",), workers: int = 4) -> dict[str, int]:
    """Writes out_zip and returns per-condition image counts. Raises if any image fails."""
    unknown = set(perturbations) - set(PERTURBATIONS)
    if unknown:
        raise ValueError(f"unknown perturbations: {sorted(unknown)}")
    plan = []   # (condition, row)
    for r in rows:
        s = split.get(r["image_id"])
        if s in splits:
            plan.append(("clean", r))
    for pert in perturbations:
        plan += [(pert, r) for r in rows if split.get(r["image_id"]) in perturb_splits]

    jobs = [(str(normalized_path(norm_root, r["image_id"])), str(raw_root / r["rel_path"]),
             None if cond == "clean" else cond) for cond, r in plan]
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_zip.with_suffix(".tmp.zip")
    counts: dict[str, int] = {}
    errors = []
    index = io.StringIO()
    w = csv.DictWriter(index, fieldnames=INDEX_FIELDS)
    w.writeheader()
    # JPEGs are already compressed, so store them without deflate.
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED) as z, ProcessPoolExecutor(max_workers=workers) as ex:
        for k, ((cond, r), (_, data, err)) in enumerate(zip(plan, ex.map(_job, jobs, chunksize=8))):
            if data is None:
                errors.append(f"{cond} {r['image_id']}: {err}")
                continue
            n = counts.get(cond, 0)
            counts[cond] = n + 1
            name = f"{cond}/{n:05d}.jpg"
            z.writestr(name, data)
            w.writerow({"file": name, "image_id": r["image_id"], "split": split[r["image_id"]], "condition": cond,
                        "y": r["y"], "generator": r.get("generator", "")})
            if (k + 1) % 1000 == 0:
                print(f"  exported {k + 1}/{len(plan)}")
        z.writestr("index.csv", index.getvalue())
    if errors:
        tmp.unlink()
        raise RuntimeError(f"{len(errors)} images failed, e.g. " + "; ".join(errors[:3]))
    tmp.replace(out_zip)
    return counts
