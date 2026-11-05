"""Stage 2b: EXIF consistency.

The question here isn't whether EXIF exists. It's whether the fields agree with
each other, with the pixels, and with the claim. Missing EXIF is recorded as a
feature but carries no weight, because uploads and messaging apps routinely
strip it.

Optionally runs exiftool (if it's on PATH) to pick up its structural warnings,
which catch things like broken IFD offsets left behind by careless editors.
"""
from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from typing import Any

from PIL import ExifTags, Image

from ..signals import StageResult
from .keywords import EDITOR_KEYWORDS, GENERATOR_KEYWORDS, match_any

T = ExifTags.Base
IFD = ExifTags.IFD

_CAPTURE_TAGS = {
    "ExposureTime": T.ExposureTime, "FNumber": T.FNumber, "ISO": T.ISOSpeedRatings,
    "FocalLength": T.FocalLength,
}


@dataclass
class ClaimContext:
    """What the claim says about the photo. Every field is optional."""
    claim_date: date | None = None     # when the review/refund claim was filed
    order_date: date | None = None     # when the item was bought or delivered


def _parse_exif_dt(v: Any) -> datetime | None:
    if not isinstance(v, str):
        return None
    v = v.strip().rstrip("\x00")
    for fmt in ("%Y:%m:%d %H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y:%m:%d"):
        try:
            return datetime.strptime(v[:19] if "%S" in fmt else v[:10], fmt)
        except ValueError:
            continue
    return None


def _to_float(v: Any) -> float | None:
    try:
        return float(v)
    except (TypeError, ValueError, ZeroDivisionError):
        return None


def _gps_deg(dms: Any, ref: Any) -> float | None:
    try:
        d, m, s = (float(x) for x in dms)
    except (TypeError, ValueError, ZeroDivisionError):
        return None
    deg = d + m / 60 + s / 3600
    return -deg if str(ref).upper() in ("S", "W") else deg


def check_exif(path: str, ctx: ClaimContext | None = None, use_exiftool: bool = True) -> StageResult:
    ctx = ctx or ClaimContext()
    result = StageResult(stage="exif", ran=True)
    f = result.features
    try:
        with Image.open(path) as im:
            exif = im.getexif()
            width, height = im.size
            sub = exif.get_ifd(IFD.Exif) if exif else {}
            gps = exif.get_ifd(IFD.GPSInfo) if exif else {}
    except Exception as e:  # noqa: BLE001
        result.ran, result.error = False, f"{type(e).__name__}: {e}"
        return result

    f["exif_present"] = bool(exif)
    f["exif_tag_count"] = len(exif) + len(sub) + len(gps)
    if not exif:
        # Recorded so the shortcut audit can see it. Not evidence in either direction.
        result.add("exif.absent", "No EXIF metadata (common after upload/messaging; not suspicious by itself)")
        _exiftool(path, result, use_exiftool)
        return result

    make = str(exif.get(T.Make, "")).strip("\x00 ") or None
    model = str(exif.get(T.Model, "")).strip("\x00 ") or None
    software = str(exif.get(T.Software, "")).strip("\x00 ") or None
    f.update(make=make, model=model, software=software)

    # --- software field
    if kw := match_any(software, GENERATOR_KEYWORDS):
        result.add("exif.generator_software", f"EXIF Software names an AI generator: {software}",
                   software=software, keyword=kw)
    elif kw := match_any(software, EDITOR_KEYWORDS):
        result.add("exif.editor_software", f"EXIF Software names an image editor: {software}",
                   software=software, keyword=kw)
    for tag in (T.ImageDescription, T.Artist, T.UserComment):
        val = exif.get(tag) or sub.get(tag)
        if isinstance(val, bytes):
            val = val.decode("utf-8", "replace")
        if isinstance(val, str) and (kw := match_any(val, GENERATOR_KEYWORDS)):
            result.add("exif.generator_software", f"EXIF text field mentions an AI generator: {val[:120]}",
                       field=ExifTags.TAGS.get(tag, str(tag)), keyword=kw)
            break

    # --- camera claim vs capture fields
    capture = {k: sub.get(t) for k, t in _CAPTURE_TAGS.items() if sub.get(t) is not None}
    has_makernote = T.MakerNote in sub
    f.update(capture_fields=sorted(capture), has_makernote=has_makernote,
             lens_model=str(sub.get(T.LensModel, "")) or None)
    if (make or model) and not capture:
        result.add("exif.camera_without_capture_fields",
                   "Camera make/model present but no exposure/aperture/ISO/focal length (hand-written or rewritten EXIF?)",
                   make=make, model=model)
    elif capture and not (make or model):
        result.add("exif.capture_fields_without_camera", "Exposure data present but no camera make/model")

    # --- dimensions vs pixels (handles EXIF orientation 5-8, which swap axes)
    px, py = sub.get(T.ExifImageWidth), sub.get(T.ExifImageHeight)
    orient = exif.get(T.Orientation, 1)
    if isinstance(px, int) and isinstance(py, int) and px > 0 and py > 0:
        dims = {(px, py), (py, px)} if orient in (5, 6, 7, 8) else {(px, py)}
        f["exif_dims_match"] = (width, height) in dims
        if (width, height) not in dims:
            result.add("exif.dimension_mismatch",
                       "Recorded pixel dimensions don't match the image (resized or cropped after capture)",
                       exif_dims=[px, py], actual=[width, height])

    # --- dates
    dt_orig = _parse_exif_dt(sub.get(T.DateTimeOriginal))
    dt_digi = _parse_exif_dt(sub.get(T.DateTimeDigitized))
    dt_mod = _parse_exif_dt(exif.get(T.DateTime))
    f.update(datetime_original=dt_orig.isoformat() if dt_orig else None,
             datetime_modified=dt_mod.isoformat() if dt_mod else None)
    capture_dt = dt_orig or dt_digi
    if capture_dt and dt_mod and (dt_mod - capture_dt) > timedelta(minutes=2) and software:
        result.add("exif.modified_after_capture", "File was re-saved by software after capture",
                   capture=capture_dt.isoformat(), modified=dt_mod.isoformat(), software=software)
    if capture_dt and dt_mod and (capture_dt - dt_mod) > timedelta(minutes=2):
        result.add("exif.date_order_inconsistent", "Capture date is after the modification date",
                   capture=capture_dt.isoformat(), modified=dt_mod.isoformat())
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    for name, dt in (("capture", capture_dt), ("modified", dt_mod)):
        if dt and dt > now + timedelta(days=1):
            result.add("exif.future_date", f"EXIF {name} date is in the future", value=dt.isoformat())
        if dt and dt.year < 1995:
            result.add("exif.implausible_date", f"EXIF {name} date predates consumer digital cameras",
                       value=dt.isoformat())
    if capture_dt and ctx.claim_date and capture_dt.date() > ctx.claim_date + timedelta(days=1):
        result.add("exif.capture_after_claim", "Photo was taken after the claim was filed",
                   capture=capture_dt.date().isoformat(), claim=ctx.claim_date.isoformat())
    if capture_dt and ctx.order_date and capture_dt.date() < ctx.order_date - timedelta(days=1):
        result.add("exif.capture_before_order", "Photo was taken before the item was ordered or delivered",
                   capture=capture_dt.date().isoformat(), order=ctx.order_date.isoformat())

    # --- GPS sanity (whether the location fits the claim needs the delivery address)
    if gps:
        lat = _gps_deg(gps.get(2), gps.get(1))
        lon = _gps_deg(gps.get(4), gps.get(3))
        f.update(gps_present=True, gps_lat=lat, gps_lon=lon)
        if lat is not None and lon is not None:
            if not (-90 <= lat <= 90 and -180 <= lon <= 180) or (abs(lat) < 1e-6 and abs(lon) < 1e-6):
                result.add("exif.invalid_gps", "GPS coordinates are invalid or null island (0,0)", lat=lat, lon=lon)
    else:
        f["gps_present"] = False

    # --- a fully consistent camera record. Copying one takes effort but is possible,
    # so this lowers suspicion only a little.
    if make and model and len(capture) >= 3 and capture_dt and has_makernote and not result.findings:
        result.add("exif.consistent_camera_record",
                   "Camera EXIF is complete and internally consistent (weak evidence of a real capture)",
                   make=make, model=model)

    _exiftool(path, result, use_exiftool)
    return result


def _exiftool(path: str, result: StageResult, enabled: bool) -> None:
    tool = shutil.which("exiftool") if enabled else None
    result.features["exiftool_used"] = bool(tool)
    if not tool:
        return
    try:
        proc = subprocess.run([tool, "-j", "-G1", "-a", "-Warning", "-Error", "-MakerNotes:all", path],
                              capture_output=True, text=True, timeout=30)
        data = json.loads(proc.stdout)[0] if proc.stdout.strip() else {}
    except (subprocess.TimeoutExpired, json.JSONDecodeError, IndexError):
        return
    warnings = [str(v) for k, v in data.items() if k.endswith(":Warning") or k.endswith(":Error")]
    result.features["exiftool_warnings"] = warnings
    if warnings:
        result.add("exif.exiftool_warning", "exiftool reports structural metadata problems", warnings=warnings[:10])
