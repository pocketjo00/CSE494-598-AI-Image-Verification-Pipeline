import io
import json
from datetime import date
from pathlib import Path

import piexif
import pytest
from PIL import Image, ImageDraw, PngImagePlugin

from pipeline.datasets.fraudbench import iter_fraudbench
from pipeline.intake import CustodyLog, intake_file, sniff_format, verify_unchanged
from pipeline.metadata import ClaimContext, screen_metadata
from pipeline.metadata.exif_check import check_exif
from pipeline.metadata.provenance import check_provenance
from pipeline.metadata.structure import check_structure, estimate_jpeg_quality
from pipeline.risk import RiskConfig, assess
from pipeline.signals import StageResult


def codes(result):
    return {f.code for f in result.findings}


def photo(w=640, h=480, seed=0):
    """Synthetic image with enough texture for JPEG statistics to be meaningful."""
    import random
    rnd = random.Random(seed)
    im = Image.new("RGB", (w, h))
    d = ImageDraw.Draw(im)
    for _ in range(300):
        x, y = rnd.randrange(w), rnd.randrange(h)
        d.ellipse([x, y, x + rnd.randrange(10, 80), y + rnd.randrange(10, 80)],
                  fill=tuple(rnd.randrange(256) for _ in range(3)))
    im = im.effect_spread(2)
    return im


def camera_exif(make="Canon", model="EOS R6", software=None, dto="2024:03:01 10:00:00",
                dt=None, thumb=None, w=640, h=480):
    zeroth = {piexif.ImageIFD.Make: make, piexif.ImageIFD.Model: model}
    if software:
        zeroth[piexif.ImageIFD.Software] = software
    if dt:
        zeroth[piexif.ImageIFD.DateTime] = dt
    exif = {
        piexif.ExifIFD.DateTimeOriginal: dto,
        piexif.ExifIFD.ExposureTime: (1, 125),
        piexif.ExifIFD.FNumber: (28, 10),
        piexif.ExifIFD.ISOSpeedRatings: 400,
        piexif.ExifIFD.FocalLength: (50, 1),
        piexif.ExifIFD.PixelXDimension: w,
        piexif.ExifIFD.PixelYDimension: h,
        piexif.ExifIFD.MakerNote: b"\x00" * 16,
    }
    d = {"0th": zeroth, "Exif": exif, "GPS": {}, "1st": {}, "thumbnail": None}
    if thumb is not None:
        b = io.BytesIO()
        thumb.save(b, "JPEG", quality=80)
        d["thumbnail"] = b.getvalue()
        d["1st"] = {piexif.ImageIFD.Compression: 6}
    return piexif.dump(d)


# ------------------------------------------------------------------ intake

def test_intake_hash_sniff_and_mismatch(tmp_path):
    p = tmp_path / "x.jpg"
    photo().save(p.with_suffix(".png"), "PNG")
    p.with_suffix(".png").rename(p)          # PNG bytes with a .jpg name
    rec, res = intake_file(p, store_dir=tmp_path / "store")
    assert rec.sniffed_format == "png" and rec.decode_ok
    assert "intake.extension_mismatch" in codes(res)
    assert Path(rec.stored_path).exists() and len(rec.sha256) == 64
    assert verify_unchanged(p, rec.sha256).findings == []
    p.write_bytes(p.read_bytes() + b"x")
    bad = verify_unchanged(p, rec.sha256)
    assert bad.findings[0].code == "intake.hash_mismatch" and bad.findings[0].route_override == "review"


def test_intake_truncated(tmp_path):
    p = tmp_path / "t.jpg"
    photo().save(p, "JPEG")
    p.write_bytes(p.read_bytes()[:2000])
    rec, res = intake_file(p)
    assert not rec.decode_ok and "intake.decode_failed" in codes(res)


def test_sniff():
    assert sniff_format(b"\xff\xd8\xff\xe0") == "jpeg"
    assert sniff_format(b"RIFF\0\0\0\0WEBPVP8 ") == "webp"


def test_custody_chain_detects_tampering(tmp_path):
    log = CustodyLog(tmp_path / "c.jsonl")
    for i in range(3):
        log.append("intake", f"{i:064d}", n=i)
    assert log.verify() == (True, None)
    log2 = CustodyLog(tmp_path / "c.jsonl")          # reopening continues the chain
    log2.append("screen", "f" * 64)
    assert log2.verify() == (True, None)
    lines = (tmp_path / "c.jsonl").read_text().splitlines()
    e = json.loads(lines[1]); e["details"]["n"] = 99
    lines[1] = json.dumps(e)
    (tmp_path / "c.jsonl").write_text("\n".join(lines) + "\n")
    assert log2.verify() == (False, 2)


# -------------------------------------------------------------- provenance

def test_png_generator_params(tmp_path):
    p = tmp_path / "sd.png"
    info = PngImagePlugin.PngInfo()
    info.add_text("parameters", "a damaged box, Steps: 30, Sampler: Euler a, CFG scale: 7, Seed: 1")
    photo(1024, 1024).save(p, "PNG", pnginfo=info)
    r = check_provenance(str(p))
    assert "provenance.generator_params" in codes(r)
    s = check_structure(str(p))
    assert {"structure.generator_resolution", "structure.lossless_format"} <= codes(s)


def test_xmp_digital_source_type(tmp_path):
    p = tmp_path / "ai.jpg"
    xmp = (b'<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
           b'<rdf:Description xmlns:Iptc4xmpExt="http://iptc.org/std/Iptc4xmpExt/2008-02-29/" '
           b'xmlns:xmp="http://ns.adobe.com/xap/1.0/" xmp:CreatorTool="Adobe Firefly" '
           b'Iptc4xmpExt:DigitalSourceType="http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia"/>'
           b'</rdf:RDF></x:xmpmeta>')
    photo().save(p, "JPEG", xmp=xmp)
    r = check_provenance(str(p))
    assert {"provenance.xmp_ai_source_type", "provenance.xmp_generator_tool"} <= codes(r)
    assert r.features["c2pa_present"] is False


# -------------------------------------------------------------------- exif

def test_exif_absent_is_neutral(tmp_path):
    p = tmp_path / "n.jpg"
    photo().save(p, "JPEG", quality=85)
    r = check_exif(str(p), use_exiftool=False)
    assert codes(r) == {"exif.absent"}
    assert assess([r]).metadata_logit == 0.0


def test_exif_consistent_camera(tmp_path):
    p = tmp_path / "c.jpg"
    photo().save(p, "JPEG", exif=camera_exif())
    r = check_exif(str(p), ClaimContext(claim_date=date(2024, 3, 5)), use_exiftool=False)
    assert codes(r) == {"exif.consistent_camera_record"}


def test_exif_inconsistencies(tmp_path):
    p = tmp_path / "e.jpg"
    photo(800, 600).save(p, "JPEG", exif=camera_exif(software="Adobe Photoshop 25.0",
                                                     dto="2024:06:01 10:00:00", dt="2024:06:02 09:00:00"))
    r = check_exif(str(p), ClaimContext(claim_date=date(2024, 5, 1), order_date=date(2024, 4, 1)),
                   use_exiftool=False)
    assert {"exif.editor_software", "exif.dimension_mismatch", "exif.modified_after_capture",
            "exif.capture_after_claim"} <= codes(r)


def test_exif_generator_software_and_bare_camera(tmp_path):
    p = tmp_path / "g.jpg"
    ex = piexif.dump({"0th": {piexif.ImageIFD.Make: "Apple", piexif.ImageIFD.Software: "ChatGPT gpt-image-1"}})
    photo().save(p, "JPEG", exif=ex)
    r = check_exif(str(p), use_exiftool=False)
    assert {"exif.generator_software", "exif.camera_without_capture_fields"} <= codes(r)


# --------------------------------------------------------------- structure

@pytest.mark.parametrize("q", [50, 75, 90, 95])
def test_quality_estimate_matches_pillow(tmp_path, q):
    b = io.BytesIO()
    photo().save(b, "JPEG", quality=q)
    est, exact, _ = estimate_jpeg_quality(Image.open(b).quantization)
    assert est == q and exact


def test_ijg_tables_with_camera_claim(tmp_path):
    p = tmp_path / "c.jpg"
    photo().save(p, "JPEG", quality=92, exif=camera_exif())
    s = check_structure(str(p), exif_make="Canon")
    assert "structure.ijg_tables_with_camera_claim" in codes(s)
    assert s.features["jpeg_quality_est"] == 92


def test_thumbnail_mismatch(tmp_path):
    original, edited = photo(seed=1), photo(seed=2)
    p = tmp_path / "t.jpg"
    edited.save(p, "JPEG", exif=camera_exif(thumb=original.resize((160, 120))))
    s = check_structure(str(p))
    assert "structure.thumbnail_mismatch" in codes(s)

    q = tmp_path / "ok.jpg"
    original.save(q, "JPEG", exif=camera_exif(thumb=original.resize((160, 120))))
    s2 = check_structure(str(q))
    assert s2.features["exif_thumbnail_present"] and "structure.thumbnail_mismatch" not in codes(s2)

    c = tmp_path / "crop.jpg"
    original.crop((0, 0, 320, 480)).save(c, "JPEG", exif=camera_exif(thumb=original.resize((160, 120))))
    assert "structure.thumbnail_aspect_mismatch" in codes(check_structure(str(c)))


def test_double_compression_feature(tmp_path):
    pytest.importorskip("jpegio")
    single, double = tmp_path / "s.jpg", tmp_path / "d.jpg"
    im = photo(1024, 768)
    im.save(single, "JPEG", quality=90)
    b = io.BytesIO(); im.save(b, "JPEG", quality=60)
    Image.open(b).save(double, "JPEG", quality=90)
    s1 = check_structure(str(single)).features["dq_score"]
    s2 = check_structure(str(double)).features["dq_score"]
    assert s1 is not None and s2 is not None and s2 > s1


# ------------------------------------------------------------------- risk

def test_risk_routing(tmp_path):
    p = tmp_path / "n.jpg"
    photo().save(p, "JPEG")
    stages = screen_metadata(p, use_exiftool=False)
    a = assess(stages)
    assert a.route == "pending_classifier"           # metadata alone never approves
    assert assess(stages, classifier_prob=0.02).route == "auto_approve"
    assert assess(stages, classifier_prob=0.99).route == "human_review"     # classifier alone can't auto-reject
    assert assess(stages, classifier_prob=0.99, config=RiskConfig(classifier_can_reject=True)).route == "reject"
    assert assess(stages, classifier_prob=0.6).route == "human_review"


def test_reject_needs_meaningful_corroboration():
    def stages(*codes):
        r = StageResult(stage="t", ran=True)
        for c in codes:
            r.add(c, c)
        return [r]
    weak = stages("structure.editor_segments")                                    # 0.5: seen on honest photos
    medium = stages("intake.extension_mismatch", "structure.lossless_format", "structure.generator_resolution")  # 1.0
    assert assess(weak, classifier_prob=0.99).route == "human_review"
    assert assess(medium, classifier_prob=0.99).route == "reject"
    assert assess(weak, classifier_prob=0.99, config=RiskConfig(min_reject_metadata=0.5)).route == "reject"


def test_uncalibrated_classifier_never_routes_automatically():
    r = StageResult(stage="t", ran=True)
    r.add("intake.extension_mismatch", "x")
    cfg = RiskConfig(classifier_calibrated=False)
    for p in (0.001, 0.5, 0.999):
        assert assess([r], classifier_prob=p, config=cfg).route == "human_review"
    r.add("provenance.c2pa_ai_generated", "x", route_override="reject")
    assert assess([r], classifier_prob=0.001, config=cfg).route == "reject"        # forced routes still apply


def test_risk_metadata_credit_is_capped(tmp_path):
    p = tmp_path / "c.jpg"
    photo().save(p, "JPEG", exif=camera_exif())
    cfg = RiskConfig(weights={"exif.consistent_camera_record": -5.0})
    a = assess(screen_metadata(p, use_exiftool=False), config=cfg)
    assert a.metadata_logit == -cfg.max_metadata_credit


def test_risk_strong_metadata_goes_to_review_before_classifier(tmp_path):
    p = tmp_path / "sd.png"
    info = PngImagePlugin.PngInfo(); info.add_text("parameters", "Steps: 20, Seed: 3")
    photo(1024, 1024).save(p, "PNG", pnginfo=info)
    assert assess(screen_metadata(p, use_exiftool=False)).route == "human_review"


def test_risk_config_roundtrip(tmp_path):
    cfg = RiskConfig(prior_logodds=-2.0, weights={"exif.editor_software": 1.5})
    cfg.to_json(tmp_path / "r.json")
    back = RiskConfig.from_json(tmp_path / "r.json")
    assert back.prior_logodds == -2.0 and back.weights["exif.editor_software"] == 1.5
    assert "provenance.generator_params" in back.weights


# --------------------------------------------------------------- manifest

def test_fraudbench_manifest(tmp_path):
    cat = tmp_path / "All Beauty"
    for kind in ("Positive", "Negative"):
        d = cat / kind / "Review_001"; d.mkdir(parents=True)
        photo().save(d / "Image_001_01.jpg", "JPEG")
        (d / "MetaReview_001.json").write_text(json.dumps(
            {"title": "t", "text": f"{kind} text", "rating": 5.0, "date": "2021-05-24", "user_id": "U1"}))
    for gen in ("gpt-image-2", "nano-banana-2"):
        d = cat / "DeepFake" / gen / "Review_001"; d.mkdir(parents=True)
        photo().save(d / "Image_001_01.jpg", "JPEG")
    md = cat / "DeepFake" / "Metadata"; md.mkdir()
    (md / "Edit_001.json").write_text(json.dumps({"per_image": [
        {"image": "Image_001_01.jpg", "damage": "leaking", "reviewer_comment": "it leaked"}]}))

    rows = list(iter_fraudbench(tmp_path))
    by = {r["subclass"]: r for r in rows}
    assert len(rows) == 4 and {r["subclass"] for r in rows} == {"real_undamaged", "real_damaged", "fake_damaged"}
    fakes = [r for r in rows if r["label"] == "fake"]
    assert all(r["source_group"] == by["real_undamaged"]["source_group"] for r in fakes)
    assert all(r["source_image"] == by["real_undamaged"]["rel_path"] for r in fakes)
    assert fakes[0]["damage_type"] == "leaking" and fakes[0]["review_text"] == "it leaked"
    assert by["real_damaged"]["source_group"] != by["real_undamaged"]["source_group"]
    assert by["real_undamaged"]["scenario"] == "e-commerce"


# ------------------------------------------- real C2PA (needs downloaded data)

FB = Path(__file__).resolve().parents[1] / "data/raw/FraudBench/All Beauty/DeepFake"


@pytest.mark.skipif(not FB.exists(), reason="run `python -m pipeline download --categories 'All Beauty'` first")
@pytest.mark.parametrize("gen", ["gpt-image-2", "nano-banana-2"])
def test_real_c2pa_ai_manifest(gen):
    pytest.importorskip("c2pa")
    img = next((FB / gen).glob("Review_*/*.jpg"))
    r = check_provenance(str(img))
    assert "provenance.c2pa_ai_generated" in codes(r)
    assert "provenance.c2pa_integrity_failure" not in codes(r)


def test_pipeline_eval_grading_flags_and_ablation():
    import pandas as pd
    from pipeline.pipeline_eval import build_cases, headline, outcome, wrong_but_flagged
    assert outcome(0, "reject") == "wrongful_rejection" and outcome(1, "auto_approve") == "missed"
    assert outcome(1, "human_review") == "caught_review" and outcome(0, "auto_approve") == "correct"

    def st(stage, *codes, override=None):
        r = StageResult(stage=stage, ran=True)
        for c in codes:
            r.add(c, c, route_override=override)
        return r
    signals = {"honest": [st("intake"), st("structure")],
               "fake_png": [st("intake", "intake.extension_mismatch"), st("structure", "structure.lossless_format")],
               "fake_c2pa": [st("intake"), st("provenance", "provenance.c2pa_ai_generated", override="reject")],
               "intact": [st("intake"), st("structure")]}
    pairs = pd.DataFrame([
        {"image_id": "honest", "pair_type": "honest", "flagged": 0, "p_inconsistent": .1},
        {"image_id": "fake_png", "pair_type": "consistent_fake", "flagged": 0, "p_inconsistent": .2},
        {"image_id": "fake_c2pa", "pair_type": "consistent_fake", "flagged": 0, "p_inconsistent": .2},
        {"image_id": "intact", "pair_type": "no_damage_shown", "flagged": 1, "p_inconsistent": .9}])
    pairs = pairs.assign(image_subclass="x", generator="", category="c")
    preds = pd.DataFrame({"image_id": ["honest", "fake_png", "fake_c2pa", "intact"], "p": [.01, .97, .3, .01]})
    c = build_cases(pairs, preds, signals, RiskConfig()).set_index("image_id")
    assert c.loc["honest", "route"] == "auto_approve" and c.loc["honest", "n_steps_flagged"] == 0
    assert c.loc["fake_c2pa", "decided_by"] == "forced_reject" and c.loc["fake_c2pa", "flag_metadata"] == 1
    assert c.loc["fake_png", "flag_intake"] == 1 and c.loc["fake_png", "flag_classifier"] == 1
    # the intact photo looks clean to every image check; only the claim check blocks its approval
    assert c.loc["intact", "route"] == "human_review" and c.loc["intact", "decided_by"] == "approve_blocked_by_claim"
    assert c.loc["intact", "route_without_claim"] == "auto_approve"
    h = headline(c.reset_index())
    assert h["legit_wrongfully_rejected"] == 0 and h["fraud_missed"] == 0
    assert wrong_but_flagged(c.reset_index()).n.sum() == 0


def test_claim_term_moves_approvals_to_review_but_never_rejects():
    r = StageResult(stage="structure", ran=True)
    r.add("structure.generator_resolution", "x")                     # corroborating metadata (>= 1.0 below)
    cfg = RiskConfig(claim_weight=3.0, weights={**RiskConfig().weights, "structure.generator_resolution": 1.2})   # sigmoid(1.2) = 0.77 < 0.90
    clean = [StageResult(stage="structure", ran=True)]
    assert assess(clean, classifier_prob=0.01, config=cfg).route == "auto_approve"
    a = assess(clean, classifier_prob=0.01, config=cfg, claim_prob=0.99)
    assert a.route == "human_review" and any(c["code"] == "claim.prob" for c in a.contributions)
    assert assess(clean, classifier_prob=0.01, config=cfg, claim_prob=0.2).route == "auto_approve"   # one-sided
    # metadata corroborates and the claim term pushes the score past 0.90, but it must not reject
    b = assess([r], classifier_prob=0.5, config=cfg, claim_prob=0.999)
    assert b.score >= cfg.reject_above and b.route == "human_review"
    assert assess([r], classifier_prob=0.999, config=cfg).route == "reject"   # rejection still possible without it
