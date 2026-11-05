"""FraudBench (TristanYan/FraudBench on Hugging Face) -> one manifest row per image.

On-disk layout:
    <Category>/Positive/Review_NNN/Image_NNN_KK.jpg   real, undamaged  (+ MetaReview_NNN.json)
    <Category>/Negative/Review_NNN/Image_NNN_KK.jpg   real, damaged    (+ MetaReview_NNN.json)
    <Category>/DeepFake/<generator>/Review_NNN/Image_NNN_KK.jpg
                                                      fake damage edited onto Positive/Review_NNN/Image_NNN_KK
    <Category>/DeepFake/Metadata/Edit_NNN.json        damage type, edit prompt, reviewer comment

`source_group` ties every fake to the real review it was made from. Pass it as
`groups=` to GroupShuffleSplit so a fake and its original never land in
different splits.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}

GENERATORS = ("gpt-image-2", "grok-imagine-image", "nano-banana-2", "qwen-image-2.0-pro",
              "qwen-image-edit-max", "wan2.7-image-pro")

_FOOD = {"Delivery, Pickup & Dine-Out", "Grocery & Gourmet Food"}
_TRAVEL = {"Hotels & Accommodations"}

MANIFEST_FIELDS = [
    "image_id", "rel_path", "label", "y", "subclass", "generator", "category", "scenario",
    "review_id", "source_group", "source_image", "damage_type", "review_title", "review_text",
    "rating", "review_date", "verified_purchase", "user_id",
]

_REVIEW_RE = re.compile(r"Review_(\d+)")


def scenario_for(category: str) -> str:
    if category in _FOOD:
        return "food"
    if category in _TRAVEL:
        return "travel"
    return "e-commerce"


@dataclass
class _ReviewMeta:
    title: str = ""
    text: str = ""
    rating: Any = ""
    date: str = ""
    verified: Any = ""
    user_id: str = ""


def _load_json(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def _review_meta(review_dir: Path) -> _ReviewMeta:
    metas = list(review_dir.glob("MetaReview_*.json"))
    if not metas:
        return _ReviewMeta()
    d = _load_json(metas[0])
    return _ReviewMeta(title=d.get("title", ""), text=d.get("text", ""), rating=d.get("rating", ""),
                       date=d.get("date", ""), verified=d.get("verified_purchase", ""),
                       user_id=d.get("user_id", ""))


def _edit_meta(meta_dir: Path, review_id: str) -> dict[str, dict[str, Any]]:
    """image filename -> per_image entry from Edit_NNN.json."""
    num = _REVIEW_RE.search(review_id)
    if not num:
        return {}
    d = _load_json(meta_dir / f"Edit_{num.group(1)}.json")
    return {p.get("image"): p for p in d.get("per_image", []) if p.get("image")}


def iter_fraudbench(root: str | Path) -> Iterator[dict[str, Any]]:
    root = Path(root)
    for cat_dir in sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith(".")):
        category = cat_dir.name
        scen = scenario_for(category)
        review_cache: dict[tuple[str, str], _ReviewMeta] = {}

        def meta_for(kind: str, review_id: str) -> _ReviewMeta:
            key = (kind, review_id)
            if key not in review_cache:
                review_cache[key] = _review_meta(cat_dir / kind / review_id)
            return review_cache[key]

        for kind, subclass in (("Positive", "real_undamaged"), ("Negative", "real_damaged")):
            for img in sorted((cat_dir / kind).glob("Review_*/*")):
                if img.suffix.lower() not in IMAGE_EXTS:
                    continue
                review_id = img.parent.name
                m = meta_for(kind, review_id)
                rel = img.relative_to(root).as_posix()
                yield {
                    "image_id": rel.rsplit(".", 1)[0], "rel_path": rel, "label": "real", "y": 0,
                    "subclass": subclass, "generator": "", "category": category, "scenario": scen,
                    "review_id": review_id, "source_group": f"{category}|{kind}|{review_id}",
                    "source_image": rel, "damage_type": "", "review_title": m.title, "review_text": m.text,
                    "rating": m.rating, "review_date": m.date, "verified_purchase": m.verified,
                    "user_id": m.user_id,
                }

        deepfake = cat_dir / "DeepFake"
        if not deepfake.is_dir():
            continue
        edit_cache: dict[str, dict[str, dict[str, Any]]] = {}
        for gen_dir in sorted(p for p in deepfake.iterdir() if p.is_dir() and p.name != "Metadata"):
            for img in sorted(gen_dir.glob("Review_*/*")):
                if img.suffix.lower() not in IMAGE_EXTS:
                    continue
                review_id = img.parent.name
                if review_id not in edit_cache:
                    edit_cache[review_id] = _edit_meta(deepfake / "Metadata", review_id)
                edit = edit_cache[review_id].get(img.name) or edit_cache[review_id].get(img.stem + ".jpg") or {}
                src = cat_dir / "Positive" / review_id / img.name
                if not src.exists():   # the generator may have changed the extension (png <-> jpg)
                    cands = list((cat_dir / "Positive" / review_id).glob(img.stem + ".*"))
                    src = cands[0] if cands else src
                m = meta_for("Positive", review_id)
                rel = img.relative_to(root).as_posix()
                yield {
                    "image_id": rel.rsplit(".", 1)[0], "rel_path": rel, "label": "fake", "y": 1,
                    "subclass": "fake_damaged", "generator": gen_dir.name, "category": category,
                    "scenario": scen, "review_id": review_id,
                    "source_group": f"{category}|Positive|{review_id}",
                    "source_image": src.relative_to(root).as_posix(),
                    "damage_type": edit.get("damage", ""), "review_title": "",
                    "review_text": edit.get("reviewer_comment", ""),
                    # The fake's claim inherits the date and user of the review it was built from
                    "rating": "", "review_date": m.date, "verified_purchase": "", "user_id": m.user_id,
                }
