import io
import json

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from pipeline.classifier.evaluate import binary_metrics, grouped_metrics, layer_catch_table
from pipeline.classifier.export import export_images
from pipeline.classifier.preprocess import (PERTURBATIONS, load_normalized, normalize, normalize_bytes,
                                            normalized_bytes_from_path, normalized_path)
from pipeline.classifier.probe import ScoreCalibrator, train_probe
from pipeline.classifier.runs import rebuild_index, write_run
from pipeline.classifier.splits import make_splits

from .test_pipeline import photo

GENS = ["g1", "g2", "g3"]


def fake_rows(n_groups=60, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for g in range(n_groups):
        grp = f"cat|Positive|Review_{g:03d}"
        rows.append({"image_id": f"real_{g}", "y": "0", "label": "real", "subclass": "real_undamaged",
                     "generator": "", "source_group": grp, "scenario": "e-commerce", "category": "cat"})
        for gen in GENS:
            rows.append({"image_id": f"{gen}_{g}", "y": "1", "label": "fake", "subclass": "fake_damaged",
                         "generator": gen, "source_group": grp, "scenario": "e-commerce", "category": "cat"})
        rows.append({"image_id": f"dmg_{g}", "y": "0", "label": "real", "subclass": "real_damaged", "generator": "",
                     "source_group": f"cat|Negative|Review_{g:03d}", "scenario": "e-commerce", "category": "cat"})
    rng.shuffle(rows)
    return rows


def test_splits_keep_groups_together():
    rows = fake_rows()
    split = make_splits(rows, seed=1)
    by_group = {}
    for r in rows:
        by_group.setdefault(r["source_group"], set()).add(split[r["image_id"]])
    assert all(len(s) == 1 for s in by_group.values())
    counts = pd.Series(split).value_counts(normalize=True)
    assert 0.6 < counts["train"] < 0.8 and set(counts.index) == {"train", "val", "test"}


def test_normalize_is_identical_on_disk_and_in_memory(tmp_path):
    im = photo(900, 700)
    p = tmp_path / "n.jpg"
    p.write_bytes(normalize_bytes(im))
    a = np.asarray(Image.open(p).convert("RGB"))
    b = np.asarray(normalize(im))
    assert a.shape == b.shape and (a == b).all()
    assert a.shape[:2] == (512, 512)
    assert not Image.open(p).info.get("exif")


def test_normalize_hides_format():
    im = photo(1024, 1024)
    png, jpg = io.BytesIO(), io.BytesIO()
    im.save(png, "PNG")
    im.save(jpg, "JPEG", quality=75)
    a = normalize_bytes(Image.open(png))
    b = normalize_bytes(Image.open(jpg))
    assert a[:3] == b[:3] == b"\xff\xd8\xff"            # both now JPEG
    assert Image.open(io.BytesIO(a)).size == Image.open(io.BytesIO(b)).size == (512, 512)


def test_normalize_hides_aspect_ratio():
    for w, h in ((683, 512), (677, 512), (512, 1300), (900, 900)):
        assert Image.open(io.BytesIO(normalize_bytes(photo(w, h)))).size == (512, 512)


@pytest.mark.parametrize("name", list(PERTURBATIONS))
def test_perturbations_run(name):
    out = PERTURBATIONS[name](photo(400, 300))
    assert out.size[0] > 0


def test_probe_learns_and_calibrates():
    rng = np.random.default_rng(0)
    def data(n):
        y = rng.integers(0, 2, n)
        X = rng.normal(size=(n, 32)) + y[:, None] * 0.8
        return X, y
    Xtr, ytr = data(400)
    Xva, yva = data(200)
    Xte, yte = data(400)
    probe = train_probe(Xtr, ytr, Xva, yva)
    p = probe.predict_proba(Xte)
    m = binary_metrics(yte, p, 0.5)
    assert m["auroc"] > 0.9 and 0 <= p.min() and p.max() <= 1
    pv = probe.predict_proba(Xva)
    assert (pv[yva == 0] >= probe.threshold_fpr5).mean() <= 0.06   # ~5% FPR on val reals


def test_grouped_metrics_and_layer_table():
    rows = fake_rows(10)
    y = np.array([int(r["y"]) for r in rows])
    p = np.where(y == 1, 0.8, 0.2)
    m = pd.DataFrame(grouped_metrics("test@0.5", rows, p, 0.5))
    assert m[(m.group == "overall") & (m.metric == "balanced_accuracy")].value.iloc[0] == 1.0
    assert m[(m.group == "generator=g1") & (m.metric == "auroc")].value.iloc[0] == 1.0   # g1 vs all reals
    lrows = [{**r, "y": int(r["y"]), "meta_flag": int(r["generator"] == "g1"), "clf_flag": int(r["y"] == "1"),
              "final_route": "reject" if r["y"] == "1" else "auto_approve"} for r in rows]
    t = {r["group"]: r for r in layer_catch_table(lrows)}
    assert t["generator=g1"]["both_pct"] == 1.0 and t["generator=g2"]["classifier_only_pct"] == 1.0
    assert t["subclass=real_damaged"]["final_correct_pct"] == 1.0


def test_run_records_and_cross_run_index(tmp_path):
    rows = fake_rows(10)
    y = np.array([int(r["y"]) for r in rows])
    p = np.clip(y * 0.7 + 0.15 + np.random.default_rng(0).normal(0, 0.1, len(y)), 0, 1)
    metrics = pd.DataFrame(grouped_metrics("test@0.5", rows, p, 0.5) + grouped_metrics("logo:g1", rows, p, 0.5))
    pred = pd.DataFrame([{**r, "y": int(r["y"]), "split": "test", "rel_path": r["image_id"], "p": pv,
                          "pred": int(pv >= 0.5), "damage_type": ""} for r, pv in zip(rows, p)])
    for k in range(2):
        d = tmp_path / f"2026010{k}-000000_probe_test"
        d.mkdir()
        write_run(d, {"model": "linear_probe", "backbone": "x", "C": 0.1, "n_test": len(rows)}, pred, metrics,
                  pd.DataFrame())
        assert {"config.json", "predictions.csv", "metrics.csv", "results.xlsx", "summary.md"} <= {f.name for f in d.iterdir()}
        assert json.loads((d / "config.json").read_text())["run_id"] == d.name
    idx = rebuild_index(tmp_path)
    assert len(idx) == 2 and idx["test_auroc"].notna().all()
    assert (tmp_path / "all_runs.xlsx").exists() and "Results across all runs" in (tmp_path / "SUMMARY.md").read_text()
    sheets = pd.ExcelFile(tmp_path / idx.run_id[0] / "results.xlsx").sheet_names
    assert sheets[0] == "Summary" and "Predictions" in sheets and "Layer catches" in sheets


def test_score_calibrator_is_monotonic_and_balanced():
    rng = np.random.default_rng(0)
    y = np.r_[np.zeros(100, int), np.ones(300, int)]                 # 3:1 like FraudBench
    raw = 1 / (1 + np.exp(-(rng.normal(0, 1, 400) + 2.5 * y + 3)))  # overconfident: most scores near 1
    cal = ScoreCalibrator().fit(raw, y)
    p = cal.transform(raw)
    assert (np.diff(p[np.argsort(raw)]) >= -1e-12).all()             # order kept, so AUROC unchanged
    assert binary_metrics(y, p, 0.5)["auroc"] == binary_metrics(y, raw, 0.5)["auroc"]
    assert abs(p[y == 0].mean() - (1 - p[y == 1].mean())) < 0.1       # balanced: no 3:1 prior baked in
    assert (p[y == 0] >= cal.threshold_fpr5).mean() <= 0.06


def test_export_matches_what_the_probe_sees(tmp_path):
    raw, norm = tmp_path / "raw", tmp_path / "norm"
    rows, split = [], {}
    for k, s in enumerate(["val", "test", "train"]):
        p = raw / f"img{k}.png"
        p.parent.mkdir(exist_ok=True)
        photo(700 + 50 * k, 500).save(p)
        rows.append({"image_id": f"cat/Positive/Review_00{k}/Image_{k}", "rel_path": p.name, "y": str(k % 2),
                     "generator": ""})
        split[rows[-1]["image_id"]] = s
    pre = normalized_path(norm, rows[0]["image_id"])               # one image already normalized on disk
    pre.parent.mkdir(parents=True)
    pre.write_bytes(normalized_bytes_from_path(raw / rows[0]["rel_path"]))
    out = tmp_path / "x.zip"
    counts = export_images(rows, split, raw, norm, out, perturbations=("jpeg_q70", "crop_80"), workers=1)
    assert counts == {"clean": 2, "jpeg_q70": 1, "crop_80": 1}       # train skipped; perturbations on test only
    import zipfile
    with zipfile.ZipFile(out) as z:
        idx = list(pd.read_csv(z.open("index.csv")).itertuples())
        for r in idx:
            got = np.asarray(Image.open(z.open(r.file)).convert("RGB"))
            src = next(x for x in rows if x["image_id"] == r.image_id)
            pert = None if r.condition == "clean" else r.condition
            want = np.asarray(load_normalized(raw / src["rel_path"], pert))
            assert got.shape == (512, 512, 3) and (got == want).all()


def test_score_calibrator_never_flips_a_detector():
    rng = np.random.default_rng(1)
    y = np.r_[np.zeros(200, int), np.ones(200, int)]
    raw = 1 / (1 + np.exp(-(rng.normal(0, 1, 400) - 0.5 * y)))       # slightly backwards detector
    cal = ScoreCalibrator().fit(raw, y)
    assert not cal.applied and np.allclose(cal.transform(raw), raw)  # passed through, AUROC stays < 0.5


def _stages(*codes):
    from pipeline.signals import StageResult
    r = StageResult(stage="t", ran=True)
    for c in codes:
        r.add(c, c)
    return [r]


def test_fusion_fit_respects_locks_signs_and_targets():
    from pipeline.classifier.fusion import MAX_FITTED_WEIGHT, fit_fusion, route_summary, routes, tune_thresholds
    from pipeline.risk import DEFAULT_WEIGHTS
    rng = np.random.default_rng(0)
    S, p, y = [], [], []
    for k in range(600):
        fake = k % 4 != 0                                            # 3:1 like FraudBench
        codes = []
        if fake and rng.random() < 0.6:
            codes.append("intake.extension_mismatch")                # separates perfectly: must hit the cap, not blow up
        if not fake and rng.random() < 0.7:
            codes.append("structure.double_compression")             # locked at 0
        if not fake and rng.random() < 0.1:
            codes.append("structure.editor_segments")                # reals only: sign constraint keeps it >= 0
        S.append(_stages(*codes))
        p.append(float(np.clip(rng.normal(0.75 if fake else 0.3, 0.15), 0.01, 0.99)))
        y.append(int(fake))
    p, y = np.array(p), np.array(y)
    cfg, info = fit_fusion(S, p, y)
    assert cfg.weights["structure.double_compression"] == DEFAULT_WEIGHTS["structure.double_compression"]
    assert "structure.double_compression" in info["locked_codes_firing_on_val"]
    assert 0 < cfg.weights["intake.extension_mismatch"] <= MAX_FITTED_WEIGHT
    assert cfg.weights["structure.editor_segments"] == 0.0
    assert cfg.weights["exif.future_date"] == DEFAULT_WEIGHTS["exif.future_date"]   # never fired: untouched
    assert cfg.classifier_weight > 0
    tuned, _ = tune_thresholds(S, p, y, cfg, max_fake_approve=0.02)
    sub = np.where(y == 1, "fake_damaged", "real_undamaged")
    s = route_summary(sub, routes(S, p, tuned))
    assert s["fakes_auto_approved"] <= 0.02 and s["reals_rejected"] == 0.0
    assert tuned.reject_above >= 0.90 and tuned.approve_below < tuned.reject_above


def test_claim_pairs_are_fair_and_stay_in_their_split():
    from pipeline.claims import PAIR_LABEL, build_pairs
    rows, split = [], {}
    for k, cat in enumerate(["Books", "Books", "Toys", "Toys"]):
        src = {"image_id": f"{cat}/Positive/Review_{k}/Image_{k}", "subclass": "real_undamaged", "category": cat,
               "review_text": "Love it, five stars!", "review_title": "Great", "rating": "5"}
        rows.append(src)
        for gen in ("g1", "g2"):     # fakes from one source share the edit prompt
            rows.append({"image_id": f"{cat}/DeepFake/{gen}/Review_{k}/Image_{k}", "subclass": "fake_damaged",
                         "category": cat, "generator": gen, "source_image": src["image_id"] + ".jpg",
                         "review_text": f"Arrived cracked ({k})", "review_title": "", "rating": ""})
        rows.append({"image_id": f"{cat}/Negative/Review_{k}/Image_{k}", "subclass": "real_damaged", "category": cat,
                     "review_text": f"Box was crushed {k}", "review_title": "Bad", "rating": "1"})
        for r in rows[-4:]:
            split[r["image_id"]] = "train" if k % 2 == 0 else "test"
    pairs = build_pairs(rows, split)
    kinds = {p["pair_type"] for p in pairs}
    assert kinds == set(PAIR_LABEL)
    assert all(p["label"] == PAIR_LABEL[p["pair_type"]] for p in pairs)
    assert all(split[p["image_id"]] == p["split"] for p in pairs)                 # image and claim in one split
    nd = [p for p in pairs if p["pair_type"] == "no_damage_shown"]
    assert len(nd) == 4 and all(p["image_subclass"] == "real_undamaged" for p in nd)  # once per source + claim
    assert all(p["category"] != p["claim_category"] for p in pairs if p["pair_type"] == "wrong_item")
    assert not any("five stars" in p["claim"] for p in pairs)                     # positive reviews are not claims


def test_claim_model_flags_mismatch_and_blocks_auto_approve():
    from pipeline.claims import ClaimFeaturizer, ClaimModel
    from pipeline.risk import RiskConfig, assess
    rng = np.random.default_rng(0)
    d = 16
    intact, damage = np.eye(d)[:1], np.eye(d)[1:2]
    feat = ClaimFeaturizer(intact=intact, damage=damage, distractors={"*": rng.normal(size=(20, d))})
    claim = np.eye(d)[1] + np.eye(d)[2]
    match = [np.eye(d)[1] + np.eye(d)[2] + rng.normal(0, .2, d) for _ in range(50)]     # damaged, on topic
    miss = [np.eye(d)[0] + np.eye(d)[5] + rng.normal(0, .2, d) for _ in range(50)]      # intact, off topic
    X = np.stack([feat.features(v, claim, "x") for v in match + miss])
    y = np.r_[np.zeros(50), np.ones(50)].astype(int)
    m = ClaimModel(feat).fit(X, y)
    m.set_threshold(m.predict_proba(X[:50]), 0.05)                                  # <= 5% of matching claims flagged
    assert m.score(miss[0], claim)[1] and not m.score(match[0], claim)[1]
    from pipeline.signals import StageResult
    r = StageResult(stage="claim", ran=True)
    r.add("claim.inconsistent", "mismatch", route_override="no_auto_approve")
    assert assess([r], classifier_prob=0.001, config=RiskConfig()).route == "human_review"
    assert assess([StageResult(stage="claim", ran=True)], classifier_prob=0.001).route == "auto_approve"
