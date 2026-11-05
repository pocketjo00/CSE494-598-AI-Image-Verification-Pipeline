"""Stage 1: intake and chain of custody.

For each submitted image:
  * SHA-256 the original bytes before anything else reads the file
  * sniff the real container format from magic bytes (the extension is untrusted)
  * check that the image actually decodes
  * optionally copy it into a read-only, content-addressed evidence store
  * append an entry to a hash-chained custody log

Downstream stages call `verify_unchanged()` before analysis, so any change to
the file after intake shows up as a custody break.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from PIL import Image

from .signals import StageResult

# Refuse absurd images rather than letting a decompression bomb eat memory.
Image.MAX_IMAGE_PIXELS = 200_000_000

_CHUNK = 1 << 20

_EXT_FORMATS = {
    ".jpg": "jpeg", ".jpeg": "jpeg", ".jpe": "jpeg", ".png": "png", ".webp": "webp",
    ".gif": "gif", ".tif": "tiff", ".tiff": "tiff", ".bmp": "bmp", ".heic": "heif",
    ".heif": "heif", ".avif": "avif",
}


def sha256_file(path: str | os.PathLike) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(_CHUNK):
            h.update(chunk)
    return h.hexdigest()


def sniff_format(head: bytes) -> str:
    if head.startswith(b"\xff\xd8\xff"):
        return "jpeg"
    if head.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "webp"
    if head[:6] in (b"GIF87a", b"GIF89a"):
        return "gif"
    if head[:4] in (b"II*\x00", b"MM\x00*"):
        return "tiff"
    if head[:2] == b"BM":
        return "bmp"
    if head[4:8] == b"ftyp":
        brand = head[8:12]
        if brand in (b"avif", b"avis"):
            return "avif"
        if brand in (b"heic", b"heix", b"hevc", b"hevx", b"mif1", b"msf1"):
            return "heif"
    return "unknown"


@dataclass
class IntakeRecord:
    sha256: str
    size_bytes: int
    original_path: str
    original_name: str
    extension: str
    sniffed_format: str
    received_at: str
    width: int | None = None
    height: int | None = None
    mode: str | None = None
    decode_ok: bool = False
    decode_error: str | None = None
    stored_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def intake_file(path: str | os.PathLike, store_dir: str | os.PathLike | None = None) -> tuple[IntakeRecord, StageResult]:
    path = Path(path)
    digest = sha256_file(path)   # hash first, before any parser touches the file
    with open(path, "rb") as f:
        head = f.read(32)
    ext = path.suffix.lower()
    rec = IntakeRecord(
        sha256=digest,
        size_bytes=path.stat().st_size,
        original_path=str(path),
        original_name=path.name,
        extension=ext,
        sniffed_format=sniff_format(head),
        received_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
    )
    result = StageResult(stage="intake", ran=True)

    try:
        with Image.open(path) as im:
            rec.width, rec.height, rec.mode = im.width, im.height, im.mode
            im.load()  # full decode catches truncated or corrupt files that verify() misses
        rec.decode_ok = True
    except Exception as e:  # noqa: BLE001 - any decoder failure is a finding, not a crash
        rec.decode_error = f"{type(e).__name__}: {e}"
        result.add("intake.decode_failed", "Image could not be fully decoded", route_override="review",
                   error=rec.decode_error)

    claimed = _EXT_FORMATS.get(ext)
    if claimed and rec.sniffed_format != "unknown" and claimed != rec.sniffed_format:
        result.add("intake.extension_mismatch",
                   f"Extension says {claimed} but the bytes are {rec.sniffed_format}",
                   extension=ext, actual=rec.sniffed_format)

    if store_dir is not None:
        rec.stored_path = str(_store(path, digest, Path(store_dir), rec.sniffed_format))

    result.features.update(
        size_bytes=rec.size_bytes, sniffed_format=rec.sniffed_format, width=rec.width,
        height=rec.height, mode=rec.mode, decode_ok=rec.decode_ok,
    )
    return rec, result


def _store(src: Path, digest: str, store_dir: Path, fmt: str) -> Path:
    """Content-addressed, read-only copy: <store>/ab/cd/abcd...<ext>."""
    dest = store_dir / digest[:2] / digest[2:4] / f"{digest}.{fmt if fmt != 'unknown' else 'bin'}"
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".tmp")
        shutil.copyfile(src, tmp)
        if sha256_file(tmp) != digest:
            tmp.unlink()
            raise IOError(f"Copy of {src} doesn't match its intake hash")
        os.chmod(tmp, 0o444)
        tmp.replace(dest)
    return dest


def verify_unchanged(path: str | os.PathLike, expected_sha256: str) -> StageResult:
    """Re-hash before analysis. A mismatch means custody is broken, so route to a human."""
    result = StageResult(stage="intake", ran=True)
    actual = sha256_file(path)
    result.features["custody_hash_ok"] = actual == expected_sha256
    if actual != expected_sha256:
        result.add("intake.hash_mismatch", "File changed since intake; chain of custody broken",
                   route_override="review", expected=expected_sha256, actual=actual)
    return result


class CustodyLog:
    """Append-only JSONL log. Each entry stores the hash of the previous entry,
    so editing or deleting a past line breaks the chain and `verify()` catches it."""

    GENESIS = "0" * 64

    def __init__(self, path: str | os.PathLike):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._last = self._tail_hash()

    @staticmethod
    def _entry_hash(entry: dict[str, Any]) -> str:
        body = {k: v for k, v in entry.items() if k != "entry_hash"}
        return hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False).encode()).hexdigest()

    def _tail_hash(self) -> str:
        if not self.path.exists() or self.path.stat().st_size == 0:
            return self.GENESIS
        with open(self.path, "rb") as f:
            # read the last line without loading the whole file
            f.seek(0, os.SEEK_END)
            pos = f.tell() - 1
            while pos > 0:
                f.seek(pos - 1)
                if f.read(1) == b"\n":
                    break
                pos -= 1
            f.seek(max(pos, 0))
            return json.loads(f.readline())["entry_hash"]

    def append(self, event: str, sha256: str, actor: str = "pipeline", **details: Any) -> dict[str, Any]:
        entry = {
            "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "event": event,
            "sha256": sha256,
            "actor": actor,
            "details": details,
            "prev_hash": self._last,
        }
        entry["entry_hash"] = self._entry_hash(entry)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        self._last = entry["entry_hash"]
        return entry

    def verify(self) -> tuple[bool, int | None]:
        """Returns (ok, first_bad_line_number)."""
        prev = self.GENESIS
        if not self.path.exists():
            return True, None
        with open(self.path, encoding="utf-8") as f:
            for i, line in enumerate(f, 1):
                entry = json.loads(line)
                if entry["prev_hash"] != prev or self._entry_hash(entry) != entry["entry_hash"]:
                    return False, i
                prev = entry["entry_hash"]
        return True, None
