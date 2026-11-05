"""Metadata triage: provenance credentials, EXIF consistency, file structure."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from ..intake import verify_unchanged
from ..signals import StageResult
from .exif_check import ClaimContext, check_exif
from .provenance import check_provenance
from .structure import check_structure

__all__ = ["ClaimContext", "screen_metadata", "check_exif", "check_provenance", "check_structure"]


def screen_metadata(path: str | Path, expected_sha256: str | None = None, ctx: ClaimContext | None = None,
                    use_exiftool: bool = True) -> list[StageResult]:
    """Run every metadata check on one file. Returns one StageResult per stage.
    If `expected_sha256` is given, re-hashes first, so analysis never runs on a file
    that changed since intake without that being flagged."""
    path = str(path)
    results: list[StageResult] = []
    if expected_sha256:
        results.append(verify_unchanged(path, expected_sha256))
    with open(path, "rb") as f:
        data = f.read()

    results.append(_safe("provenance", lambda: check_provenance(path, data)))
    exif = _safe("exif", lambda: check_exif(path, ctx, use_exiftool=use_exiftool))
    results.append(exif)
    make = exif.features.get("make")
    results.append(_safe("structure", lambda: check_structure(path, data, exif_make=make)))
    return results


def _safe(stage: Any, fn: Any) -> StageResult:
    try:
        return fn()
    except Exception as e:  # noqa: BLE001 - one broken check shouldn't sink the whole screen
        return StageResult(stage=stage, ran=False, error=f"{type(e).__name__}: {e}")
