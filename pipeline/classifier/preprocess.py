"""Shortcut-free preprocessing for the classifier.

The step-2 audit showed that raw FraudBench files give the answer away: reals are
all Q75 libjpeg JPEGs with no metadata, four generators wrote PNG bytes under
a .jpg name, and the fakes are 2-30x larger. Every image, real or fake, goes
through exactly the same normalization before a model sees it:

    open -> apply EXIF orientation -> RGB -> resize short side to 512 (Lanczos)
         -> center-crop 512x512 -> JPEG quality 90, 4:2:0, no metadata

norm_v1 kept the aspect ratio. On the full dataset that leaked: several
generators output slightly different shapes than real photos (0.756 vs 0.750,
1.32 vs 1.33), so the normalized width/height alone gave AUROC 0.68 and the
trivial file-feature model 0.786. norm_v2 crops to a fixed square, which is also
what CLIP's own preprocessing does, so the model loses no view it had before.

Resizing by a non-integer factor also wipes out most of the old JPEG grid, so
"was this compressed before?" stops being a free label. A small leak remains:
the fakes start at different resolutions, so the amount of downscaling
differs. `shortcut_check()` measures how much a trivial model can still get out of
file-level features before and after.
"""
from __future__ import annotations

import io
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Callable

from PIL import Image, ImageOps

NORM_VERSION = "norm_v2"
SHORT_SIDE = 512
JPEG_QUALITY = 90

Image.MAX_IMAGE_PIXELS = 200_000_000


def normalize_bytes(im: Image.Image) -> bytes:
    """The single definition of what a model sees: JPEG bytes. Writing these to disk
    (training) and decoding them in memory (single-image analysis) give identical pixels."""
    im = ImageOps.exif_transpose(im).convert("RGB")
    w, h = im.size
    s = SHORT_SIDE / min(w, h)
    if s != 1:
        im = im.resize((max(SHORT_SIDE, round(w * s)), max(SHORT_SIDE, round(h * s))), Image.Resampling.LANCZOS)
    w, h = im.size
    l, t = (w - SHORT_SIDE) // 2, (h - SHORT_SIDE) // 2
    im = im.crop((l, t, l + SHORT_SIDE, t + SHORT_SIDE))         # fixed square: no aspect-ratio shortcut
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=JPEG_QUALITY, subsampling=2)   # no exif/icc/xmp passed in, so none is written
    return buf.getvalue()


def normalize(im: Image.Image) -> Image.Image:
    return Image.open(io.BytesIO(normalize_bytes(im))).convert("RGB")


# --- robustness perturbations: applied to the *raw* submission, before normalization,
# because upload pipelines recompress or resize before the image ever reaches us.

def _jpeg(q: int) -> Callable[[Image.Image], Image.Image]:
    def f(im: Image.Image) -> Image.Image:
        buf = io.BytesIO()
        im.convert("RGB").save(buf, "JPEG", quality=q)
        buf.seek(0)
        return Image.open(buf).copy()
    return f


def _resize(scale: float) -> Callable[[Image.Image], Image.Image]:
    def f(im: Image.Image) -> Image.Image:
        w, h = im.size
        return im.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.BILINEAR)
    return f


def _center_crop(frac: float) -> Callable[[Image.Image], Image.Image]:
    def f(im: Image.Image) -> Image.Image:
        w, h = im.size
        cw, ch = int(w * frac), int(h * frac)
        l, t = (w - cw) // 2, (h - ch) // 2
        return im.crop((l, t, l + cw, t + ch))
    return f


def _screenshot(im: Image.Image) -> Image.Image:
    """Roughly what a screenshot of a phone gallery does: downscale, then save losslessly as PNG."""
    im = _resize(0.75)(im.convert("RGB"))
    buf = io.BytesIO()
    im.save(buf, "PNG")
    buf.seek(0)
    return Image.open(buf).copy()


PERTURBATIONS: dict[str, Callable[[Image.Image], Image.Image]] = {
    "jpeg_q70": _jpeg(70),
    "jpeg_q85": _jpeg(85),
    "resize_0.5": _resize(0.5),
    "crop_80": _center_crop(0.8),
    "screenshot": _screenshot,
}


def normalized_bytes_from_path(path: str | os.PathLike, perturbation: str | None = None) -> bytes:
    """Raw file -> (optional perturbation) -> normalized JPEG bytes. Used for both
    embedding and exporting, so outside detectors see exactly the pixels the probe saw."""
    with Image.open(path) as im:
        im.load()
        im = ImageOps.exif_transpose(im)
        if perturbation:
            im = PERTURBATIONS[perturbation](im)
        return normalize_bytes(im)


def load_normalized(path: str | os.PathLike, perturbation: str | None = None) -> Image.Image:
    return Image.open(io.BytesIO(normalized_bytes_from_path(path, perturbation))).convert("RGB")


# ------------------------------------------------------- normalize to disk

def _norm_one(args: tuple[str, str]) -> tuple[str, int, int, int, str | None]:
    src, dst = args
    try:
        if not os.path.exists(dst):
            with Image.open(src) as im:
                im.load()
                data = normalize_bytes(im)
            Path(dst).parent.mkdir(parents=True, exist_ok=True)
            tmp = dst + ".tmp"
            with open(tmp, "wb") as f:
                f.write(data)
            os.replace(tmp, dst)
        with Image.open(dst) as im:
            w, h = im.size
        return dst, os.path.getsize(dst), w, h, None
    except Exception as e:  # noqa: BLE001
        return dst, 0, 0, 0, f"{type(e).__name__}: {e}"


def normalized_path(out_root: Path, image_id: str) -> Path:
    return out_root / NORM_VERSION / f"{image_id}.jpg"


def normalize_dataset(rows: list[dict], raw_root: Path, out_root: Path, workers: int) -> list[dict]:
    """Writes normalized copies and returns per-image (path, bytes, w, h, error). Skips files already done."""
    jobs = [(str(raw_root / r["rel_path"]), str(normalized_path(out_root, r["image_id"]))) for r in rows]
    out = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for i, (r, (dst, size, w, h, err)) in enumerate(zip(rows, ex.map(_norm_one, jobs, chunksize=8)), 1):
            out.append({"image_id": r["image_id"], "norm_path": dst, "norm_size_bytes": size,
                        "norm_width": w, "norm_height": h, "norm_error": err or ""})
            if i % 1000 == 0:
                print(f"  normalized {i}/{len(rows)}")
    return out


# ---------------------------------------------------------- shortcut check

def shortcut_check(manifest_rows: list[dict], norm_rows: list[dict], splits: dict[str, str]) -> dict[str, float]:
    """AUROC of a trivial model that only sees file-level facts (bytes, width, height,
    format). It's trained on the train split and scored on test. Raw files should
    score high (that's the shortcut); normalized files should land near 0.5."""
    import numpy as np
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_auc_score

    norm = {r["image_id"]: r for r in norm_rows}

    def feats(r: dict, normalized: bool) -> list[float]:
        if normalized:
            n = norm[r["image_id"]]
            return [float(n["norm_size_bytes"]), float(n["norm_width"]), float(n["norm_height"]),
                    float(n["norm_size_bytes"]) / max(1.0, float(n["norm_width"]) * float(n["norm_height"]))]
        w, h = float(r["width"] or 0), float(r["height"] or 0)
        return [float(r["size_bytes"]), w, h, float(r["size_bytes"]) / max(1.0, w * h),
                float(r["sniffed_format"] == "png")]

    out = {}
    for normalized in (False, True):
        tr = [r for r in manifest_rows if splits.get(r["image_id"]) == "train"]
        te = [r for r in manifest_rows if splits.get(r["image_id"]) == "test"]
        Xtr, ytr = np.array([feats(r, normalized) for r in tr]), np.array([int(r["y"]) for r in tr])
        Xte, yte = np.array([feats(r, normalized) for r in te]), np.array([int(r["y"]) for r in te])
        clf = HistGradientBoostingClassifier(max_iter=200, random_state=0).fit(Xtr, ytr)
        out["normalized" if normalized else "raw"] = float(roc_auc_score(yte, clf.predict_proba(Xte)[:, 1]))
    return out
