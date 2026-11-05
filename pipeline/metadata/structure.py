"""Stage 2c: file-structure forensics. These traces are harder to fake than EXIF.

  * JPEG segment layout: which APPn blocks exist (Photoshop IRB, Adobe, ICC, MPF...)
  * quantization tables: estimated quality, and whether they're the standard
    IJG/libjpeg tables (software encoders) or custom ones (most camera firmware)
  * double compression: DCT-histogram anomalies (needs jpegio; skipped without it)
  * EXIF thumbnail mismatch: the embedded thumbnail may still show the original
  * generator-typical resolutions and lossless formats for a claimed photo

The thresholds marked UNCALIBRATED are reasonable starting values. Tune them on
the validation split (real_undamaged/real_damaged vs fake) before trusting them.
"""
from __future__ import annotations

import io
import struct
from typing import Any

from PIL import Image, ImageChops, ImageOps, ImageStat

from ..signals import StageResult

# ITU-T T.81 Annex K tables, natural (row-major) order, which is how Pillow exposes them.
_IJG_LUMA = [
    16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55,
    14, 13, 16, 24, 40, 57, 69, 56, 14, 17, 22, 29, 51, 87, 80, 62,
    18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92,
    49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99,
]
_IJG_CHROMA = [
    17, 18, 24, 47, 99, 99, 99, 99, 18, 21, 26, 66, 99, 99, 99, 99,
    24, 26, 56, 99, 99, 99, 99, 99, 47, 66, 99, 99, 99, 99, 99, 99,
] + [99] * 32

# Output sizes common to diffusion / image APIs. Real cameras and phones rarely produce these.
GENERATOR_SIZES = {
    (512, 512), (768, 768), (1024, 1024), (2048, 2048), (1024, 1536), (1536, 1024),
    (1024, 1792), (1792, 1024), (896, 1152), (1152, 896), (832, 1216), (1216, 832),
    (768, 1344), (1344, 768), (640, 1536), (1536, 640), (1328, 1328), (1664, 928), (928, 1664),
}

DQ_THRESHOLD = 0.12            # UNCALIBRATED
THUMB_DIFF_THRESHOLD = 0.10     # UNCALIBRATED, mean abs grayscale difference on a 0-1 scale
THUMB_ASPECT_TOL = 0.08         # UNCALIBRATED, relative aspect-ratio difference


def _scaled(table: list[int], q: int) -> list[int]:
    scale = 5000 / q if q < 50 else 200 - 2 * q
    return [min(max(int((v * scale + 50) // 100), 1), 255) for v in table]


def estimate_jpeg_quality(qtables: dict[int, list[int]]) -> tuple[int | None, bool, float]:
    """Best-matching IJG quality (1-100), whether the match is exact, and the mean abs error per coefficient."""
    if not qtables or 0 not in qtables:
        return None, False, float("inf")
    luma = list(qtables[0])
    chroma = list(qtables[1]) if 1 in qtables else None
    best = (None, float("inf"))
    for q in range(1, 101):
        err = sum(abs(a - b) for a, b in zip(luma, _scaled(_IJG_LUMA, q)))
        if chroma:
            err += sum(abs(a - b) for a, b in zip(chroma, _scaled(_IJG_CHROMA, q)))
        if err < best[1]:
            best = (q, err)
    n = 128 if chroma else 64
    return best[0], best[1] == 0, best[1] / n


def walk_jpeg_segments(data: bytes) -> list[dict[str, Any]]:
    """List the marker segments before the first SOS: marker name, length, identifier."""
    segs: list[dict[str, Any]] = []
    i = 2
    n = len(data)
    while i + 4 <= n:
        if data[i] != 0xFF:
            break
        marker = data[i + 1]
        if marker == 0xFF:          # fill byte
            i += 1
            continue
        if marker in (0xD8, 0x01) or 0xD0 <= marker <= 0xD7:
            i += 2
            continue
        length = struct.unpack(">H", data[i + 2:i + 4])[0]
        payload = data[i + 4:i + 2 + length]
        name = _MARKER_NAMES.get(marker, f"0x{marker:02X}")
        ident = None
        if 0xE0 <= marker <= 0xEF:
            name = f"APP{marker - 0xE0}"
            ident = payload.split(b"\x00", 1)[0][:40].decode("latin-1", "replace")
        elif marker == 0xFE:
            ident = payload[:200].decode("utf-8", "replace")
        segs.append({"marker": name, "length": length, "id": ident})
        if marker == 0xDA:          # start of scan: compressed data follows
            break
        i += 2 + length
    return segs


_MARKER_NAMES = {0xC0: "SOF0", 0xC1: "SOF1", 0xC2: "SOF2", 0xC4: "DHT", 0xDB: "DQT", 0xDD: "DRI",
                 0xDA: "SOS", 0xFE: "COM"}


def check_structure(path: str, data: bytes | None = None, exif_make: str | None = None) -> StageResult:
    result = StageResult(stage="structure", ran=True)
    f = result.features
    if data is None:
        with open(path, "rb") as fh:
            data = fh.read()

    try:
        im = Image.open(io.BytesIO(data))
    except Exception as e:  # noqa: BLE001
        result.ran, result.error = False, f"{type(e).__name__}: {e}"
        return result

    with im:
        fmt = im.format
        w, h = im.size
        f.update(format=fmt, width=w, height=h, megapixels=round(w * h / 1e6, 3),
                 aspect=round(w / h, 4) if h else None, icc_present="icc_profile" in im.info)

        if (w, h) in GENERATOR_SIZES:
            result.add("structure.generator_resolution",
                       f"{w}x{h} is a standard AI-generator output size", size=[w, h])
        if fmt in ("PNG", "BMP", "TIFF") or (fmt == "WEBP" and im.info.get("lossless")):
            result.add("structure.lossless_format",
                       f"{fmt} is unusual for a camera photo (screenshot, export, or generator output)", format=fmt)

        if fmt != "JPEG":
            f["is_jpeg"] = False
            return result
        f["is_jpeg"] = True

        segs = walk_jpeg_segments(data)
        app_ids = [f"{s['marker']}:{s['id']}" for s in segs if s["marker"].startswith("APP")]
        f["jpeg_app_segments"] = app_ids
        f["jpeg_progressive"] = any(s["marker"] == "SOF2" for s in segs)
        f["jpeg_comment"] = next((s["id"] for s in segs if s["marker"] == "COM"), None)
        try:
            from PIL import JpegImagePlugin
            f["jpeg_subsampling"] = {0: "4:4:4", 1: "4:2:2", 2: "4:2:0"}.get(JpegImagePlugin.get_sampling(im), "other")
        except Exception:  # noqa: BLE001
            f["jpeg_subsampling"] = None

        editors = [a for a in app_ids if a.startswith(("APP13:Photoshop", "APP12:Ducky"))]
        if editors:
            result.add("structure.editor_segments",
                       "JPEG contains Photoshop/Save-for-Web segments", segments=editors)

        q, exact, mae = estimate_jpeg_quality(getattr(im, "quantization", {}) or {})
        f.update(jpeg_quality_est=q, jpeg_ijg_exact=exact, jpeg_qtable_mae=round(mae, 3),
                 jpeg_qtable_count=len(getattr(im, "quantization", {}) or {}))
        if exact and exif_make:
            result.add("structure.ijg_tables_with_camera_claim",
                       f"Standard libjpeg tables (Q={q}) but EXIF claims a {exif_make} camera; "
                       "most camera firmware uses custom tables, so this was probably re-encoded by software",
                       quality=q, make=exif_make)

        _check_thumbnail(data, im, result)

    _check_double_compression(path, result)
    return result


def _check_thumbnail(data: bytes, im: Image.Image, result: StageResult) -> None:
    try:
        import piexif  # type: ignore
        thumb_bytes = piexif.load(data).get("thumbnail")
    except Exception:  # noqa: BLE001 - piexif chokes on some malformed EXIF; skip quietly
        thumb_bytes = None
    result.features["exif_thumbnail_present"] = bool(thumb_bytes)
    if not thumb_bytes:
        return
    try:
        thumb = Image.open(io.BytesIO(thumb_bytes)).convert("L")
    except Exception:  # noqa: BLE001
        result.add("structure.thumbnail_corrupt", "Embedded EXIF thumbnail can't be decoded")
        return

    # Some cameras letterbox thumbnails with black bars. Compare only the content area.
    bbox = thumb.point(lambda v: 255 if v > 16 else 0).getbbox() or (0, 0, *thumb.size)
    thumb = thumb.crop(bbox)
    tw, th = thumb.size
    if tw < 8 or th < 8:
        return
    main_aspect = im.width / im.height
    thumb_aspect = tw / th
    aspect_diff = abs(main_aspect - thumb_aspect) / main_aspect
    # A thumbnail may be stored rotated relative to the main image. Accept either orientation.
    aspect_diff = min(aspect_diff, abs(1 / main_aspect - thumb_aspect) * main_aspect)
    result.features["thumb_aspect_diff"] = round(aspect_diff, 4)
    if aspect_diff > THUMB_ASPECT_TOL:
        result.add("structure.thumbnail_aspect_mismatch",
                   "EXIF thumbnail has a different aspect ratio (main image cropped after capture?)",
                   main_aspect=round(main_aspect, 3), thumb_aspect=round(thumb_aspect, 3))
        return

    im.draft("L", (tw * 2, th * 2))   # fast DCT-domain downscale for JPEG
    main = im.convert("L").resize((tw, th), Image.Resampling.BILINEAR)
    # Equalize both so a global brightness or contrast tweak doesn't count as a content change.
    diff = ImageStat.Stat(ImageChops.difference(ImageOps.equalize(main), ImageOps.equalize(thumb))).mean[0] / 255
    result.features["thumb_diff"] = round(diff, 4)
    if diff > THUMB_DIFF_THRESHOLD:
        result.add("structure.thumbnail_mismatch",
                   "EXIF thumbnail content differs from the main image; it may show the unedited original",
                   mean_abs_diff=round(diff, 4), threshold=THUMB_DIFF_THRESHOLD)


def _check_double_compression(path: str, result: StageResult) -> None:
    """Double quantization leaves periodic valleys or peaks in DCT coefficient histograms.
    A JPEG compressed once has a smooth, roughly Laplacian histogram.
    Score = fraction of anomalous bins across several low-frequency AC positions."""
    try:
        import jpegio  # type: ignore
        import numpy as np
    except ImportError:
        result.features["dq_score"] = None
        return
    try:
        coef = jpegio.read(path).coef_arrays[0]
    except Exception:  # noqa: BLE001
        result.features["dq_score"] = None
        return

    scores = []
    for (u, v) in ((0, 1), (1, 0), (1, 1), (0, 2), (2, 0), (1, 2), (2, 1)):
        c = coef[u::8, v::8].ravel()
        c = c[(c != 0) & (np.abs(c) <= 16)]
        if c.size < 2000:
            continue
        hist = np.bincount(np.abs(c).astype(np.int64), minlength=17)[1:17].astype(float)
        bad = total = 0
        for k in range(1, len(hist) - 1):
            nb = (hist[k - 1] + hist[k + 1]) / 2
            if nb < 30:            # too sparse to judge
                continue
            total += 1
            if hist[k] < 0.5 * nb or hist[k] > 1.5 * nb:
                bad += 1
        if total >= 3:
            scores.append(bad / total)
    score = float(np.mean(scores)) if scores else None
    result.features["dq_score"] = None if score is None else round(score, 4)
    if score is not None and score > DQ_THRESHOLD:
        result.add("structure.double_compression",
                   "DCT histograms show double-quantization artifacts (re-saved JPEG)",
                   dq_score=round(score, 4), threshold=DQ_THRESHOLD)
