"""Stage 2a: provenance credentials.

  * C2PA / Content Credentials manifests, read with c2pa-python if it's
    installed, otherwise c2patool. If neither is available, a raw byte scan
    can still tell that a manifest is present.
  * IPTC DigitalSourceType and CreatorTool in the XMP packet
  * Generator parameters left in PNG text chunks or JPEG comments
    (Stable Diffusion WebUI, ComfyUI, InvokeAI...)

SynthID and other invisible watermarks need the vendor's detector, so this
module doesn't check for them. Google-generated images usually carry C2PA
and IPTC markers as well, and those are checked here.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
from typing import Any

from PIL import Image

from ..signals import StageResult
from .keywords import (AI_SOURCE_TYPES, CAPTURE_SOURCE_TYPES, COMPOSITE_AI_SOURCE_TYPES, EDITOR_KEYWORDS,
                       GENERATOR_KEYWORDS, GENERATOR_PARAM_KEYS, match_any)

_XMP_RE = re.compile(rb"<x:xmpmeta.*?</x:xmpmeta>", re.S)
_SOURCE_TYPE_RE = re.compile(r"DigitalSourceType[^>]*?(?:=\"|>)\s*([^\"<\s]+)", re.I)
_CREATOR_TOOL_RE = re.compile(r"CreatorTool(?:=\"([^\"]*)\"|>([^<]*)<)", re.I)
_SOFTWARE_AGENT_RE = re.compile(r"softwareAgent(?:=\"([^\"]*)\"|>([^<]*)<)", re.I)


def check_provenance(path: str, data: bytes | None = None) -> StageResult:
    result = StageResult(stage="provenance", ran=True)
    if data is None:
        with open(path, "rb") as f:
            data = f.read()

    _check_c2pa(path, data, result)
    _check_xmp(data, result)
    _check_text_chunks(path, result)
    return result


# --------------------------------------------------------------------- C2PA

def _read_c2pa(path: str) -> tuple[dict[str, Any] | None, str]:
    """Returns (manifest_store_json, reader_used). reader_used is 'none' if no reader is installed."""
    try:
        import c2pa  # type: ignore
        reader = c2pa.Reader.try_create(path)
        if reader is None:
            return None, "c2pa-python"
        with reader:
            return json.loads(reader.json()), "c2pa-python"
    except ImportError:
        pass
    except Exception as e:  # noqa: BLE001 - a malformed manifest is itself a finding
        return {"_error": f"{type(e).__name__}: {e}"}, "c2pa-python"

    tool = shutil.which("c2patool")
    if tool:
        proc = subprocess.run([tool, path], capture_output=True, text=True, timeout=60)
        if proc.returncode == 0 and proc.stdout.strip().startswith("{"):
            return json.loads(proc.stdout), "c2patool"
        if "No claim found" in proc.stderr or "ManifestNotFound" in proc.stderr:
            return None, "c2patool"
        return {"_error": proc.stderr.strip()[:500]}, "c2patool"
    return None, "none"


def _check_c2pa(path: str, data: bytes, result: StageResult) -> None:
    # Cheap presence test: C2PA lives in JUMBF boxes labelled "c2pa".
    raw_present = b"jumb" in data and b"c2pa" in data
    store, reader = _read_c2pa(path)
    result.features.update(c2pa_raw_marker=raw_present, c2pa_reader=reader)

    if store is None:
        result.features["c2pa_present"] = raw_present and reader == "none"
        if raw_present and reader == "none":
            result.add("provenance.c2pa_unverified",
                       "C2PA data present but no reader installed (pip install c2pa-python)")
        return

    if "_error" in store:
        result.features["c2pa_present"] = True
        result.add("provenance.c2pa_integrity_failure", "C2PA data present but could not be parsed",
                   route_override="review", error=store["_error"])
        return

    result.features["c2pa_present"] = True
    state = store.get("validation_state")  # "Trusted" | "Valid" | "Invalid" (newer SDKs)
    errors = _validation_errors(store)
    valid = (state in ("Valid", "Trusted")) if state else not errors
    result.features.update(c2pa_validation_state=state or ("Valid" if valid else "Invalid"),
                           c2pa_trusted=state == "Trusted")

    active = store.get("active_manifest")
    manifest = store.get("manifests", {}).get(active, {}) if active else {}
    generator = _claim_generator(manifest)
    source_types, actions = _actions(store)
    result.features.update(c2pa_claim_generator=generator, c2pa_source_types=sorted(source_types),
                           c2pa_actions=sorted(actions))

    # Split validation failures in two:
    #   integrity: hashes or signature don't match, so the pixels changed after signing (or it's forged)
    #   credential: the signer's certificate is untrusted or expired, a trust-list problem, not tampering
    integrity_errs = [e for e in errors if not e.startswith(("signingCredential.", "timeStamp."))]
    credential_errs = [e for e in errors if e.startswith(("signingCredential.", "timeStamp."))]
    integrity_ok = not integrity_errs
    result.features.update(c2pa_integrity_ok=integrity_ok, c2pa_credential_ok=not credential_errs)
    if integrity_errs:
        result.add("provenance.c2pa_integrity_failure",
                   "C2PA hashes/signature don't match the file: modified after signing, or a forged manifest",
                   route_override="review", errors=sorted(set(integrity_errs))[:10])
    if credential_errs:
        result.add("provenance.c2pa_untrusted_signer",
                   "C2PA signer certificate is untrusted or expired (trust-list issue, not tampering)",
                   errors=sorted(set(credential_errs))[:10])

    ai_full = any(s.endswith(t) for s in source_types for t in AI_SOURCE_TYPES if t not in COMPOSITE_AI_SOURCE_TYPES)
    ai_comp = any(s.endswith(t) for s in source_types for t in COMPOSITE_AI_SOURCE_TYPES)
    gen_kw = match_any(generator, GENERATOR_KEYWORDS)

    # The asymmetry matters. Nobody forges a manifest to make a real photo look AI-made,
    # so an AI declaration counts even with an untrusted signer. An authenticity
    # claim ("camera capture") is what a fraudster would forge, so it only counts
    # when the manifest validates fully.
    if ai_full or (gen_kw and not ai_comp):
        result.add("provenance.c2pa_ai_generated",
                   "Content Credentials declare the image AI-generated",
                   route_override="reject" if integrity_ok else "review",
                   claim_generator=generator, source_types=sorted(source_types), validation_state=state)
    elif ai_comp:
        result.add("provenance.c2pa_ai_edited",
                   "Content Credentials declare AI edits (composite with generated content)",
                   route_override="review", claim_generator=generator, validation_state=state)
    elif any(s.endswith(t) for s in source_types for t in CAPTURE_SOURCE_TYPES) and valid:
        result.add("provenance.c2pa_capture",
                   "Signed Content Credentials show a camera capture",
                   claim_generator=generator, trusted=state == "Trusted")

    edit_actions = actions - {"c2pa.created", "c2pa.opened"}
    if edit_actions and not (ai_full or ai_comp):
        result.add("provenance.c2pa_edited", "Content Credentials record edits",
                   actions=sorted(edit_actions), claim_generator=generator)


def _validation_errors(store: dict[str, Any]) -> list[str]:
    errs = [s.get("code", "") for s in store.get("validation_status", []) or []]
    vr = store.get("validation_results") or {}
    for key in ("activeManifest", "active_manifest"):
        for s in (vr.get(key) or {}).get("failure", []) or []:
            errs.append(s.get("code", ""))
    return [e for e in errs if e]


def _claim_generator(manifest: dict[str, Any]) -> str | None:
    if manifest.get("claim_generator"):
        return str(manifest["claim_generator"])
    info = manifest.get("claim_generator_info") or []
    if isinstance(info, dict):
        info = [info]
    names = [f"{i.get('name', '')} {i.get('version', '')}".strip() for i in info if isinstance(i, dict)]
    return "; ".join(n for n in names if n) or None


def _actions(store: dict[str, Any]) -> tuple[set[str], set[str]]:
    """Collect digitalSourceType URIs and action names across all manifests (ingredients included)."""
    source_types: set[str] = set()
    actions: set[str] = set()
    for m in (store.get("manifests") or {}).values():
        for a in m.get("assertions", []) or []:
            label = a.get("label", "")
            if label.startswith("c2pa.actions"):
                for act in (a.get("data") or {}).get("actions", []) or []:
                    if act.get("action"):
                        actions.add(act["action"])
                    if act.get("digitalSourceType"):
                        source_types.add(str(act["digitalSourceType"]).lower())
            # IPTC/XMP-style assertions sometimes carry the source type too
            blob = json.dumps(a.get("data", {})).lower()
            for t in AI_SOURCE_TYPES + CAPTURE_SOURCE_TYPES:
                if f"digitalsourcetype/{t}" in blob:
                    source_types.add(f"http://cv.iptc.org/newscodes/digitalsourcetype/{t}")
    return source_types, actions


# ---------------------------------------------------------------------- XMP

def _check_xmp(data: bytes, result: StageResult) -> None:
    m = _XMP_RE.search(data)
    result.features["xmp_present"] = bool(m)
    if not m:
        return
    xmp = m.group(0).decode("utf-8", "replace")

    src = [s.lower() for s in _SOURCE_TYPE_RE.findall(xmp)]
    result.features["xmp_digital_source_type"] = src[0] if src else None
    if any(s.rstrip("/").endswith(t) for s in src for t in AI_SOURCE_TYPES):
        result.add("provenance.xmp_ai_source_type",
                   "XMP IPTC DigitalSourceType marks the image as AI-generated", value=src)

    tools = [a or b for a, b in _CREATOR_TOOL_RE.findall(xmp)] + [a or b for a, b in _SOFTWARE_AGENT_RE.findall(xmp)]
    tools = [t.strip() for t in tools if t.strip()]
    result.features["xmp_creator_tool"] = tools[0] if tools else None
    for t in tools:
        if kw := match_any(t, GENERATOR_KEYWORDS):
            result.add("provenance.xmp_generator_tool", f"XMP names an AI generator: {t}", tool=t, keyword=kw)
            break
    else:
        for t in tools:
            if kw := match_any(t, EDITOR_KEYWORDS):
                result.add("provenance.xmp_editor_tool", f"XMP names an image editor: {t}", tool=t, keyword=kw)
                break

    has_history = "xmpMM:History" in xmp or "stEvt:action" in xmp
    result.features["xmp_has_history"] = has_history
    if has_history and re.search(r"stEvt:action[=>\"]+\s*(saved|converted|derived|edited)", xmp):
        result.add("provenance.xmp_edit_history", "XMP records an edit/save history")


# ------------------------------------------------------- text chunks / comments

def _check_text_chunks(path: str, result: StageResult) -> None:
    try:
        with Image.open(path) as im:
            info = dict(im.info)
            text = dict(getattr(im, "text", {}) or {}) if im.format == "PNG" else {}
    except Exception:  # noqa: BLE001 - decode problems are reported by intake
        return
    info.update(text)
    keys = {str(k).lower(): v for k, v in info.items() if isinstance(v, (str, bytes))}

    hits = [k for k in GENERATOR_PARAM_KEYS if k in keys]
    comment = keys.get("comment")
    if isinstance(comment, bytes):
        comment = comment.decode("utf-8", "replace")
    if comment and re.search(r"(steps:\s*\d+|sampler|cfg scale|seed:\s*\d+)", comment, re.I):
        hits.append("comment")

    result.features["generator_param_keys"] = hits
    if hits:
        sample = str(keys[hits[0]])[:300]
        result.add("provenance.generator_params",
                   "Generation parameters (prompt/workflow) are embedded in the file", keys=hits, sample=sample)

    sw = keys.get("software")
    if isinstance(sw, str) and (kw := match_any(sw, GENERATOR_KEYWORDS)):
        result.add("provenance.xmp_generator_tool", f"Text chunk names an AI generator: {sw}", tool=sw, keyword=kw)
