"""Command line: python -m pipeline <command>

  download        fetch FraudBench from Hugging Face (all of it, or chosen categories)
  intake          hash, sniff, and decode every image; write manifest.csv and the custody log
  screen          run metadata triage on the manifest; write signals.jsonl, features.csv, audit.md
  verify-custody  check the custody log's hash chain

Step 3 (classifier), see pipeline/classifier/commands.py:
  normalize, split, embed, train-probe, import-preds, analyze, report
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from pathlib import Path
from typing import Any

from .datasets.fraudbench import MANIFEST_FIELDS, iter_fraudbench
from .intake import CustodyLog, intake_file
from .metadata import ClaimContext, screen_metadata
from .risk import DEFAULT_WEIGHTS, RiskConfig, assess, finding_vector
from .signals import Finding, StageResult

INTAKE_FIELDS = ["sha256", "size_bytes", "sniffed_format", "width", "height", "mode", "decode_ok",
                 "decode_error", "stored_path", "received_at"]


# ------------------------------------------------------------------ download

def cmd_download(a: argparse.Namespace) -> None:
    from huggingface_hub import snapshot_download
    patterns = [f"{c}/**" for c in a.categories] + ["README.md"] if a.categories else None
    path = snapshot_download(repo_id="TristanYan/FraudBench", repo_type="dataset", local_dir=a.out,
                             allow_patterns=patterns, max_workers=8)
    print(f"Downloaded to {path}")


# -------------------------------------------------------------------- intake

def _intake_one(args: tuple[str, str | None]) -> dict[str, Any]:
    path, store = args
    rec, res = intake_file(path, store_dir=store)
    d = rec.to_dict()
    d["intake_findings"] = [f.code for f in res.findings]
    return d


def cmd_intake(a: argparse.Namespace) -> None:
    root = Path(a.root)
    rows = list(iter_fraudbench(root))
    if a.limit:
        rows = rows[: a.limit]
    print(f"Found {len(rows)} images under {root}")
    jobs = [(str(root / r["rel_path"]), a.store) for r in rows]
    log = CustodyLog(a.custody)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    with ProcessPoolExecutor(max_workers=a.workers) as ex, open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=MANIFEST_FIELDS + INTAKE_FIELDS + ["intake_findings"])
        w.writeheader()
        for i, (row, rec) in enumerate(zip(rows, ex.map(_intake_one, jobs, chunksize=16)), 1):
            log.append("intake", rec["sha256"], source="FraudBench", rel_path=row["rel_path"],
                       label=row["label"], size_bytes=rec["size_bytes"], stored_path=rec["stored_path"])
            row.update({k: rec[k] for k in INTAKE_FIELDS})
            row["intake_findings"] = ";".join(rec["intake_findings"])
            w.writerow(row)
            if i % 500 == 0:
                print(f"  {i}/{len(rows)}")

    dup = Counter(r["sha256"] for r in rows)
    dups = {h: c for h, c in dup.items() if c > 1}
    by = Counter(r["subclass"] for r in rows)
    print(f"Wrote {out}  ({dict(by)})")
    print(f"Custody log: {a.custody}")
    if dups:
        print(f"WARNING: {len(dups)} byte-identical files appear more than once (check for duplicates across splits)")
    bad = [r["rel_path"] for r in rows if r["decode_ok"] is False]
    if bad:
        print(f"WARNING: {len(bad)} files failed to decode, e.g. {bad[:3]}")


# -------------------------------------------------------------------- screen

def _parse_date(s: str) -> date | None:
    try:
        return date.fromisoformat(s[:10]) if s else None
    except ValueError:
        return None


def _screen_one(args: tuple[dict[str, str], str, bool]) -> dict[str, Any]:
    row, root, use_exiftool = args
    path = Path(root) / row["rel_path"]
    ctx = ClaimContext(claim_date=_parse_date(row.get("review_date", "")))
    stages = screen_metadata(path, expected_sha256=row.get("sha256") or None, ctx=ctx, use_exiftool=use_exiftool)
    # Carry the findings recorded at intake (extension mismatch, decode failure) into the risk score
    intake_codes = [c for c in (row.get("intake_findings") or "").split(";") if c]
    if intake_codes:
        stages.insert(0, StageResult(stage="intake", ran=True, findings=[
            Finding(c, "intake", "Recorded at intake", {},
                    "review" if c == "intake.decode_failed" else None) for c in intake_codes]))
    risk = assess(stages)
    return {
        "image_id": row["image_id"], "sha256": row.get("sha256"), "label": row["label"],
        "subclass": row["subclass"], "generator": row["generator"],
        "size_bytes": int(row["size_bytes"]) if row.get("size_bytes") else None,
        "stages": [s.to_dict() for s in stages], "risk": risk.to_dict(),
    }


def _flat_features(rec: dict[str, Any]) -> dict[str, Any]:
    flat: dict[str, Any] = {}
    for s in rec["stages"]:
        for k, v in s["features"].items():
            flat[f"{s['stage']}.{k}"] = json.dumps(v) if isinstance(v, (list, dict)) else v
        if s.get("error"):
            flat[f"{s['stage']}.error"] = s["error"]
    return flat


def cmd_screen(a: argparse.Namespace) -> None:
    with open(a.manifest, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    if a.limit:
        rows = rows[: a.limit]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = RiskConfig.from_json(a.risk_config) if a.risk_config else RiskConfig()
    log = CustodyLog(a.custody) if a.custody else None

    jobs = [(r, a.root, not a.no_exiftool) for r in rows]
    records: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=a.workers) as ex, open(out / "signals.jsonl", "w", encoding="utf-8") as sj:
        for i, rec in enumerate(ex.map(_screen_one, jobs, chunksize=8), 1):
            if a.risk_config:   # rescore with the custom config
                rec["risk"] = assess([StageResult.from_dict(s) for s in rec["stages"]], config=cfg).to_dict()
            sj.write(json.dumps(rec, default=str) + "\n")
            records.append(rec)
            if log:
                log.append("metadata_screen", rec["sha256"] or "", route=rec["risk"]["route"],
                           metadata_logit=rec["risk"]["metadata_logit"])
            if i % 500 == 0:
                print(f"  {i}/{len(rows)}")

    # features.csv: manifest keys + flat features + finding indicators + risk output
    flats = [_flat_features(r) for r in records]
    feat_cols = sorted({k for f in flats for k in f})
    codes = sorted(set(DEFAULT_WEIGHTS) | {f["code"] for r in records for s in r["stages"] for f in s["findings"]})
    key_cols = ["image_id", "sha256", "label", "subclass", "generator"]
    with open(out / "features.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(key_cols + feat_cols + [f"f:{c}" for c in codes] + ["meta_logit", "meta_score", "route"])
        for rec, flat in zip(records, flats):
            vec = finding_vector([StageResult.from_dict(s) for s in rec["stages"]], codes)
            w.writerow([rec[k] for k in key_cols] + [flat.get(c, "") for c in feat_cols]
                       + [vec[c] for c in codes]
                       + [rec["risk"]["metadata_logit"], rec["risk"]["score"], rec["risk"]["route"]])

    report = audit_report(records)
    (out / "audit.md").write_text(report, encoding="utf-8")
    print(report)
    print(f"\nWrote {out/'signals.jsonl'}, {out/'features.csv'}, {out/'audit.md'}")


# --------------------------------------------------------------------- audit

def audit_report(records: list[dict[str, Any]]) -> str:
    """Firing rate of every finding and the key structural features, per subclass and per generator.
    A large real/fake gap on a dataset artifact (format, size, quality) is a shortcut
    the classifier could learn. Normalize those away before training."""
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        groups[r["subclass"]].append(r)
        if r["generator"]:
            groups[f"gen:{r['generator']}"].append(r)
    names = [g for g in ("real_undamaged", "real_damaged", "fake_damaged") if g in groups] + \
        sorted(g for g in groups if g.startswith("gen:"))

    def feat(r: dict[str, Any], stage: str, key: str) -> Any:
        for s in r["stages"]:
            if s["stage"] == stage:
                return s["features"].get(key)
        return None

    lines = ["# Metadata screen audit", "", f"Images screened: {len(records)}", ""]
    lines += ["## Finding firing rates", "",
              "| finding | " + " | ".join(names) + " | real/fake gap |",
              "|---" * (len(names) + 2) + "|"]
    codes = sorted({f["code"] for r in records for s in r["stages"] for f in s["findings"]})
    for c in codes:
        rates = {}
        for g in names:
            rs = groups[g]
            rates[g] = sum(any(f["code"] == c for s in r["stages"] for f in s["findings"]) for r in rs) / len(rs)
        real = [rates[g] for g in ("real_undamaged", "real_damaged") if g in rates]
        gap = (rates.get("fake_damaged", 0) - statistics.mean(real)) if real and "fake_damaged" in rates else 0
        flag = " ⚠" if abs(gap) >= 0.3 else ""
        lines.append(f"| `{c}` | " + " | ".join(f"{rates[g]:.0%}" for g in names) + f" | {gap:+.0%}{flag} |")

    lines += ["", "## Structural features (shortcut check)", "",
              "| feature | " + " | ".join(names) + " |", "|---" * (len(names) + 1) + "|"]

    def row(label: str, fn) -> None:
        lines.append(f"| {label} | " + " | ".join(fn(groups[g]) for g in names) + " |")

    def pct(pred):
        return lambda rs: f"{sum(1 for r in rs if pred(r)) / len(rs):.0%}"

    def median(stage, key):
        def f(rs):
            vals = [v for r in rs if isinstance(v := feat(r, stage, key), (int, float)) and not isinstance(v, bool)]
            return f"{statistics.median(vals):g}" if vals else "–"
        return f

    def top(stage, key, k=2):
        def f(rs):
            c = Counter(str(feat(r, stage, key)) for r in rs).most_common(k)
            return ", ".join(f"{v} ({n / len(rs):.0%})" for v, n in c)
        return f

    row("format", top("structure", "format"))
    row("EXIF present", pct(lambda r: feat(r, "exif", "exif_present")))
    row("XMP present", pct(lambda r: feat(r, "provenance", "xmp_present")))
    row("C2PA present", pct(lambda r: feat(r, "provenance", "c2pa_present")))
    row("ICC profile", pct(lambda r: feat(r, "structure", "icc_present")))
    row("JPEG quality (median est.)", median("structure", "jpeg_quality_est"))
    row("standard IJG tables", pct(lambda r: feat(r, "structure", "jpeg_ijg_exact")))
    row("chroma subsampling", top("structure", "jpeg_subsampling"))
    row("progressive JPEG", pct(lambda r: feat(r, "structure", "jpeg_progressive")))
    row("APP segments", top("structure", "jpeg_app_segments", 1))
    row("megapixels (median)", median("structure", "megapixels"))
    row("width (median)", median("structure", "width"))
    row("aspect (median)", median("structure", "aspect"))
    row("double-compression score (median)", median("structure", "dq_score"))
    def size_median(rs):
        vals = [r["size_bytes"] for r in rs if r.get("size_bytes")]
        return f"{statistics.median(vals) / 1024:.0f} KB" if vals else "–"
    row("file size (median)", size_median)

    routes = Counter((r["subclass"], r["risk"]["route"]) for r in records)
    lines += ["", "## Metadata-only routing", "", "| subclass | route | n |", "|---|---|---|"]
    for (sc, rt), n in sorted(routes.items()):
        lines.append(f"| {sc} | {rt} | {n} |")
    lines += ["", "⚠ = real/fake gap of 30 points or more. If the feature is a dataset artifact "
              "(format, size, encoder) rather than evidence, normalize it before training the classifier."]
    return "\n".join(lines)


# ------------------------------------------------------------ verify custody

def cmd_verify(a: argparse.Namespace) -> None:
    ok, bad = CustodyLog(a.custody).verify()
    print("Custody chain OK" if ok else f"Custody chain BROKEN at line {bad}")
    sys.exit(0 if ok else 1)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m pipeline", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    workers = max(1, (os.cpu_count() or 2) - 1)

    d = sub.add_parser("download", help="download FraudBench from Hugging Face")
    d.add_argument("--out", default="data/raw/FraudBench")
    d.add_argument("--categories", nargs="*", help='e.g. "All Beauty" Electronics (default: everything)')
    d.set_defaults(fn=cmd_download)

    i = sub.add_parser("intake", help="hash + manifest + custody log")
    i.add_argument("--root", default="data/raw/FraudBench")
    i.add_argument("--out", default="data/manifest.csv")
    i.add_argument("--custody", default="data/custody/custody_log.jsonl")
    i.add_argument("--store", default=None, help="copy originals into a read-only content-addressed store here")
    i.add_argument("--limit", type=int, default=0)
    i.add_argument("--workers", type=int, default=workers)
    i.set_defaults(fn=cmd_intake)

    s = sub.add_parser("screen", help="metadata triage over the manifest")
    s.add_argument("--manifest", default="data/manifest.csv")
    s.add_argument("--root", default="data/raw/FraudBench")
    s.add_argument("--out", default="data/screen")
    s.add_argument("--custody", default="data/custody/custody_log.jsonl", help="'' to skip logging")
    s.add_argument("--risk-config", default=None, help="JSON overrides for pipeline.risk.RiskConfig")
    s.add_argument("--no-exiftool", action="store_true")
    s.add_argument("--limit", type=int, default=0)
    s.add_argument("--workers", type=int, default=workers)
    s.set_defaults(fn=cmd_screen)

    v = sub.add_parser("verify-custody", help="check the custody log hash chain")
    v.add_argument("--custody", default="data/custody/custody_log.jsonl")
    v.set_defaults(fn=cmd_verify)

    from .classifier.commands import register
    register(sub, workers)

    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
