"""Step 3 commands, wired into `python -m pipeline`.

  normalize     write identical, metadata-free re-encodes of every image  -> data/normalized/
  split         grouped 70/15/15 train/val/test                            -> data/splits.csv
  embed         frozen-backbone embeddings (+ robustness variants)         -> data/embeddings/
  train-probe   train + calibrate + evaluate a linear probe                -> runs/<run_id>/
  export-images package normalized images for an outside detector            -> data/export/*.zip
  import-preds  evaluate an outside model's predictions (CO-SPY etc.)      -> runs/<run_id>/
  fit-fusion    fit fusion weights + thresholds on val for an existing run -> runs/<run_id>/
  claim-check   Stage 4: train/evaluate photo-claim consistency (CLIP)    -> runs/claims/<run_id>/
  evaluate-pipeline  Step 5: all four stages + routing, per-step attribution -> runs/pipeline/<run_id>/
  fit-claim-weight   fit the Stage 4 claim weight in the risk score on val     -> a risk config JSON
  analyze       one or more images, no labels: intake + metadata + classifier + route
  report        rebuild runs/runs_index.csv, runs/all_runs.xlsx, runs/SUMMARY.md
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from ..risk import RiskConfig, assess
from ..signals import StageResult

DATA = Path("data")


def _read_csv(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _norm_index(path: Path) -> dict[str, dict]:
    if not path.exists():
        raise SystemExit(f"{path} not found. Run `python -m pipeline normalize` first.")
    return {r["image_id"]: r for r in _read_csv(path)}


# ------------------------------------------------------------- normalize

def cmd_normalize(a: argparse.Namespace) -> None:
    from .preprocess import NORM_VERSION, normalize_dataset
    rows = [r for r in _read_csv(Path(a.manifest)) if r.get("decode_ok") in ("True", "true", "1", True)]
    print(f"Normalizing {len(rows)} images ({NORM_VERSION}) -> {a.out}/{NORM_VERSION}/")
    out = normalize_dataset(rows, Path(a.root), Path(a.out), a.workers)
    idx = Path(a.out) / "index.csv"
    with open(idx, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    bad = [r for r in out if r["norm_error"]]
    print(f"Wrote {idx}" + (f"  ({len(bad)} failed, e.g. {bad[0]['image_id']}: {bad[0]['norm_error']})" if bad else ""))


# ----------------------------------------------------------------- split

def cmd_split(a: argparse.Namespace) -> None:
    from .splits import make_splits, split_table, write_splits
    rows = _read_csv(Path(a.manifest))
    split = make_splits(rows, val=a.val, test=a.test, seed=a.seed)
    write_splits(Path(a.out), rows, split, a.seed)
    print(split_table(rows, split))
    print(f"Wrote {a.out}  (no source group spans two splits)")


# ----------------------------------------------------------------- embed

def cmd_embed(a: argparse.Namespace) -> None:
    from .embed import Embedder, cache_path, clean_items, embed_items, perturbed_items
    from .preprocess import PERTURBATIONS
    from .splits import read_splits
    rows = _read_csv(Path(a.manifest))
    norm = _norm_index(Path(a.normalized) / "index.csv")
    rows = [r for r in rows if r["image_id"] in norm and not norm[r["image_id"]]["norm_error"]]
    emb = Embedder(a.backbone)
    root = Path(a.embeddings)
    embed_items(emb, clean_items(rows, {k: v["norm_path"] for k, v in norm.items()}),
                cache_path(root, a.backbone, None), a.batch_size)
    if a.robustness:
        split = read_splits(Path(a.splits))
        test = [r for r in rows if split.get(r["image_id"]) == "test"]
        for pert in (a.perturbations or list(PERTURBATIONS)):
            embed_items(emb, perturbed_items(test, Path(a.root), pert), cache_path(root, a.backbone, pert), a.batch_size)
    print("Embeddings up to date.")


# ------------------------------------------------- shared evaluation logic

def _load_signals(path: Path) -> dict[str, list[StageResult]]:
    if not path.exists():
        return {}
    out = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            out[r["image_id"]] = [StageResult.from_dict(s) for s in r["stages"]]
    return out


def evaluate_predictions(rows: list[dict], split: dict[str, str], p: dict[str, float],
                         robust_p: dict[str, dict[str, float]], thr5: float | None,
                         signals: dict[str, list[StageResult]], risk_cfg: RiskConfig):
    """Builds the predictions table, test metrics, robustness metrics and the layer-catch table."""
    import pandas as pd
    from .evaluate import grouped_metrics, layer_catch_table, _safe_auc

    rows = [r for r in rows if r["image_id"] in p]
    test = [r for r in rows if split.get(r["image_id"]) == "test"]
    val = [r for r in rows if split.get(r["image_id"]) == "val"]
    pt = np.array([p[r["image_id"]] for r in test])
    metrics: list[dict] = []
    metrics += grouped_metrics("test@0.5", test, pt, 0.5)
    if thr5 is not None:
        metrics += grouped_metrics("test@fpr5", test, pt, thr5)
    if val:
        metrics += grouped_metrics("val@0.5", val, np.array([p[r["image_id"]] for r in val]), 0.5, group_keys=())
    for pert, pp in sorted(robust_p.items()):
        sub = [r for r in test if r["image_id"] in pp]
        if sub:
            metrics += grouped_metrics(f"robust:{pert}", sub, np.array([pp[r["image_id"]] for r in sub]), 0.5,
                                       group_keys=("subclass", "generator"))

    pred_rows, layer_rows = [], []
    for r in rows:
        i = r["image_id"]
        pr = float(p[i])
        d: dict[str, Any] = {
            "image_id": i, "rel_path": r["rel_path"], "split": split.get(i, ""), "y": int(r["y"]),
            "label": r["label"], "subclass": r["subclass"], "generator": r["generator"], "category": r["category"],
            "scenario": r["scenario"], "damage_type": r["damage_type"],
            "review_text": (r.get("review_text") or "")[:200],
            "p": pr, "pred": int(pr >= 0.5), "pred_fpr5": int(pr >= thr5) if thr5 is not None else None,
        }
        d["correct"] = int(d["pred"] == d["y"])
        for pert, pp in robust_p.items():
            if i in pp:
                d[f"p_{pert}"] = float(pp[i])
        if d["split"] == "test" and i in signals:
            stages = signals[i]
            meta = assess(stages, config=risk_cfg)
            final = assess(stages, classifier_prob=pr, config=risk_cfg)
            d.update(meta_logit=meta.metadata_logit, meta_route=meta.route,
                     meta_flag=int(meta.metadata_logit > 0 or bool(meta.overrides)), clf_flag=d["pred"],
                     final_score=final.score, final_route=final.route,
                     final_top_reason=final.contributions[0]["code"] if final.contributions else "")
            layer_rows.append(d)
        pred_rows.append(d)

    if layer_rows:
        y = np.array([d["y"] for d in layer_rows])
        flagged = np.array([float(d["final_route"] != "auto_approve") for d in layer_rows])
        metrics += grouped_metrics("pipeline", layer_rows, flagged, 0.5, group_keys=("subclass", "generator"))
        auc = _safe_auc(y, np.array([d["final_score"] for d in layer_rows]))
        if auc is not None:
            metrics.append({"eval_set": "pipeline", "group": "overall", "metric": "score_auroc", "value": auc,
                            "n": len(layer_rows), "threshold": None})
    layer = pd.DataFrame(layer_catch_table(layer_rows)) if layer_rows else pd.DataFrame()
    return pd.DataFrame(pred_rows), metrics, layer


# ----------------------------------------------------------- train-probe

def cmd_train_probe(a: argparse.Namespace) -> None:
    import joblib
    import pandas as pd
    from .embed import cache_path, load_cache
    from .evaluate import grouped_metrics
    from .preprocess import NORM_VERSION, PERTURBATIONS, shortcut_check
    from .probe import train_probe
    from .runs import new_run_dir, rebuild_index, write_run
    from .splits import read_splits

    manifest = _read_csv(Path(a.manifest))
    split = read_splits(Path(a.splits))
    norm = _norm_index(Path(a.normalized) / "index.csv")
    emb = load_cache(cache_path(Path(a.embeddings), a.backbone, None))
    rows = [r for r in manifest if r["image_id"] in emb and r["image_id"] in split]
    missing = len([r for r in manifest if r["image_id"] in norm and r["image_id"] not in emb])
    if not rows:
        raise SystemExit(f"No embeddings for {a.backbone}. Run `python -m pipeline embed --backbone {a.backbone}` first.")
    if missing:
        print(f"WARNING: {missing} normalized images have no embedding yet; they're left out of this run.")

    def XY(sel):
        return np.stack([emb[r["image_id"]] for r in sel]), np.array([int(r["y"]) for r in sel])

    tr = [r for r in rows if split[r["image_id"]] == "train"]
    va = [r for r in rows if split[r["image_id"]] == "val"]
    te = [r for r in rows if split[r["image_id"]] == "test"]
    Xtr, ytr = XY(tr)
    Xva, yva = XY(va)
    print(f"Training linear probe on {a.backbone}: {len(tr)} train / {len(va)} val / {len(te)} test")
    probe = train_probe(Xtr, ytr, Xva, yva, C=a.C)
    print(f"  C={probe.C}  val AUROC by C: {({k: round(v, 4) for k, v in probe.val_auroc_by_C.items()})}")

    Xall, _ = XY(rows)
    p = dict(zip([r["image_id"] for r in rows], probe.predict_proba(Xall).tolist()))

    robust_p = {}
    for pert in PERTURBATIONS:
        c = load_cache(cache_path(Path(a.embeddings), a.backbone, pert))
        ids = [r["image_id"] for r in te if r["image_id"] in c]
        if ids:
            robust_p[pert] = dict(zip(ids, probe.predict_proba(np.stack([c[i] for i in ids])).tolist()))

    risk_cfg = RiskConfig.from_json(a.risk_config) if a.risk_config else RiskConfig()
    signals = _load_signals(Path(a.signals))
    if not signals:
        print(f"WARNING: {a.signals} not found; skipping the full-pipeline / layer analysis. Run `python -m pipeline screen`.")
    pred, metrics, layer = evaluate_predictions(rows, split, p, robust_p, probe.threshold_fpr5, signals, risk_cfg)

    # Leave one generator out: retrain without G's fakes, test on test reals + G's test fakes
    gens = sorted({r["generator"] for r in rows if r["generator"]})
    logo_p: dict[str, float] = {}
    if not a.no_logo:
        for g in gens:
            keep = lambda sel: [r for r in sel if r["generator"] != g]   # noqa: E731
            pr = train_probe(*XY(keep(tr)), *XY(keep(va)), C=probe.C)
            sub = [r for r in te if r["y"] == "0" or r["generator"] == g]
            ps = pr.predict_proba(XY(sub)[0])
            metrics += grouped_metrics(f"logo:{g}", sub, ps, 0.5, group_keys=("subclass", "generator"))
            logo_p.update({r["image_id"]: float(v) for r, v in zip(sub, ps) if r["generator"] == g})
            print(f"  held out {g}: TPR {np.mean(ps[[r['generator'] == g for r in sub]] >= 0.5):.1%}")
        pred["p_logo_heldout"] = pred.image_id.map(logo_p)

    sc = shortcut_check(manifest, list(norm.values()), split) if not a.no_shortcut_check else {}

    run_dir = new_run_dir(Path(a.runs), f"probe_{a.backbone}" + (f"_{a.tag}" if a.tag else ""))
    joblib.dump({"probe": probe, "backbone": a.backbone, "norm_version": NORM_VERSION}, run_dir / "probe.joblib")
    config = {
        "model": "linear_probe", "backbone": a.backbone, "norm_version": NORM_VERSION, "C": probe.C,
        "val_auroc_by_C": probe.val_auroc_by_C, "threshold_fpr5": probe.threshold_fpr5,
        "split_seed": _split_seed(Path(a.splits)), "n_train": len(tr), "n_val": len(va), "n_test": len(te),
        "perturbations": sorted(robust_p), "logo": not a.no_logo, "risk_config": a.risk_config or "default", **_policy(risk_cfg),
        "shortcut_auroc_raw": sc.get("raw"), "shortcut_auroc_normalized": sc.get("normalized"), "notes": a.notes or "",
    }
    write_run(run_dir, config, pred, pd.DataFrame(metrics), layer)
    rebuild_index(Path(a.runs))
    print((run_dir / "summary.md").read_text())
    print(f"Run saved to {run_dir}/ (results.xlsx, summary.md, predictions.csv, metrics.csv)")
    print(f"Cross-run summary: {a.runs}/SUMMARY.md and {a.runs}/all_runs.xlsx")


def _policy(cfg: RiskConfig) -> dict[str, Any]:
    """The routing rules a run was scored under, so runs with different policies stay comparable."""
    return {"policy_approve_below": cfg.approve_below, "policy_reject_above": cfg.reject_above,
            "policy_classifier_can_reject": cfg.classifier_can_reject,
            "policy_min_reject_metadata": cfg.min_reject_metadata,
            "policy_classifier_calibrated": cfg.classifier_calibrated}


def _split_seed(path: Path) -> Any:
    with open(path, newline="", encoding="utf-8") as fh:
        first = next(csv.DictReader(fh), {})
    return first.get("seed")


# ---------------------------------------------------------- import-preds

def cmd_import_preds(a: argparse.Namespace) -> None:
    """Evaluate predictions from an outside detector (e.g. CO-SPY run in Colab).
    The CSV needs `image_id` and a probability column. Optional `<col>_<perturbation>`
    columns are scored as robustness sets."""
    import pandas as pd
    from .preprocess import PERTURBATIONS
    from .probe import ScoreCalibrator, fpr5_threshold
    from .runs import new_run_dir, rebuild_index, write_run
    from .splits import read_splits

    manifest = _read_csv(Path(a.manifest))
    split = read_splits(Path(a.splits))
    df = pd.read_csv(a.preds)
    p = dict(zip(df.image_id, df[a.prob_col].astype(float)))
    # Perturbed scores usually exist for test only, so blank cells (other splits) are skipped.
    robust_p = {pert: {i: float(v) for i, v in zip(df.image_id, df[f"{a.prob_col}_{pert}"]) if pd.notna(v)}
                for pert in PERTURBATIONS if f"{a.prob_col}_{pert}" in df}
    missing = [k for k, v in p.items() if not np.isfinite(v)]
    if missing:
        raise SystemExit(f"{len(missing)} predictions are NaN/inf, e.g. {missing[:3]}")
    val = [r for r in manifest if split.get(r["image_id"]) == "val" and r["image_id"] in p]
    calib: dict[str, Any] = {"calibration": "none"}
    thr5 = None
    if not a.no_calibrate:
        # Outside detectors aren't calibrated for our data, and risk.py adds logit(p) to the
        # metadata evidence, so map their scores to "P(AI) at 50/50" on val first, like the probe.
        if len({r["y"] for r in val}) < 2:
            raise SystemExit("Calibration needs val predictions for both classes (or pass --no-calibrate).")
        cal = ScoreCalibrator().fit(np.array([p[r["image_id"]] for r in val]), np.array([int(r["y"]) for r in val]))
        ids = list(p)
        p = dict(zip(ids, cal.transform(np.array([p[i] for i in ids])).tolist()))
        robust_p = {k: dict(zip(list(v), cal.transform(np.array(list(v.values()))).tolist())) for k, v in robust_p.items()}
        thr5 = cal.threshold_fpr5
        calib = ({"calibration": "platt_on_val_logit_balanced", "platt_coef": cal.coef, "platt_intercept": cal.intercept}
                 if cal.applied else {"calibration": "skipped_nonpositive_slope"})
        if not cal.applied:
            print("  note: the detector's val scores don't rank fakes above reals (Platt slope <= 0), "
                  "so its raw probabilities are used unchanged")
    elif any(r["y"] == "0" for r in val):
        thr5 = fpr5_threshold(np.array([p[r["image_id"]] for r in val if r["y"] == "0"]))
    risk_cfg = RiskConfig(classifier_calibrated=calib["calibration"].startswith("platt"))
    pred, metrics, layer = evaluate_predictions(manifest, split, p, robust_p, thr5, _load_signals(Path(a.signals)),
                                                risk_cfg)
    run_dir = new_run_dir(Path(a.runs), f"external_{a.name}")
    n = {s: int((pred.split == s).sum()) for s in ("train", "val", "test")}
    write_run(run_dir, {"model": a.name, "backbone": "external", "norm_version": a.norm_version,
                        "threshold_fpr5": thr5, "split_seed": _split_seed(Path(a.splits)),
                        "n_train": n["train"], "n_val": n["val"], "n_test": n["test"],
                        "source_file": str(a.preds), **calib, **_policy(risk_cfg), "notes": a.notes or ""}, pred, pd.DataFrame(metrics), layer)
    rebuild_index(Path(a.runs))
    print((run_dir / "summary.md").read_text())


# --------------------------------------------------------- export-images

def cmd_export_images(a: argparse.Namespace) -> None:
    from .export import export_images
    from .preprocess import PERTURBATIONS
    from .splits import read_splits
    perts = list(PERTURBATIONS) if a.perturbations is None else a.perturbations
    rows = _read_csv(Path(a.manifest))
    counts = export_images(rows, read_splits(Path(a.splits)), Path(a.root), Path(a.normalized), Path(a.out),
                           splits=tuple(a.splits_to_export), perturbations=tuple(perts),
                           workers=a.workers)
    size = Path(a.out).stat().st_size / 1e6
    print(f"Wrote {a.out} ({size:.0f} MB): " + ", ".join(f"{k} {v}" for k, v in counts.items()))


# ------------------------------------------------------------ fit-fusion

def cmd_fit_fusion(a: argparse.Namespace) -> None:
    """Fit the risk-fusion weights and thresholds on val, using an existing run's
    classifier scores, then compare hand-set vs fitted routing on test. The test set
    is also re-scored with the file-format findings removed, to show how much of any
    gain depends on FraudBench's file-format quirks."""
    import pandas as pd
    from .fusion import FORMAT_ARTIFACTS, fit_fusion, route_summary, routes, tune_thresholds
    from .preprocess import PERTURBATIONS
    from .runs import new_run_dir, rebuild_index, write_run
    from .splits import read_splits

    src = Path(a.run)
    src_cfg = json.loads((src / "config.json").read_text())
    if src_cfg.get("calibration", "platt").startswith("skipped") or src_cfg.get("calibration") == "none":
        raise SystemExit("Fusion needs a calibrated classifier; this run's scores aren't calibrated.")
    pred = pd.read_csv(src / "predictions.csv")
    signals = _load_signals(Path(a.signals))
    pred = pred[pred.image_id.isin(signals)]
    v, t = pred[pred.split == "val"], pred[pred.split == "test"]
    if v.empty or t.empty:
        raise SystemExit("The run needs val and test predictions.")
    stages = lambda df: [signals[i] for i in df.image_id]
    base = RiskConfig.from_json(a.risk_config) if a.risk_config else RiskConfig()

    fitted, info = fit_fusion(stages(v), v.p.values, v.y.values, base, l2=a.l2)
    tuned, targets = tune_thresholds(stages(v), v.p.values, v.y.values, fitted, max_fake_approve=a.max_fake_approve,
                                     drop=FORMAT_ARTIFACTS if a.tune_for_resaved else ())

    comp = []
    for policy, cfg in (("hand-set", base), ("fitted", tuned)):
        for scenario, drop in (("as submitted", ()), ("re-saved as JPEG, resized", FORMAT_ARTIFACTS)):
            for name, df in (("val", v), ("test", t)):
                comp.append({"policy": policy, "scenario": scenario, "split": name,
                             **route_summary(df.subclass.values, routes(stages(df), df.p.values, cfg, drop))})
    comp = pd.DataFrame(comp)

    manifest = _read_csv(Path(a.manifest))
    split = read_splits(Path(a.splits))
    p = dict(zip(pred.image_id, pred.p.astype(float)))
    robust_p = {k: {i: float(x) for i, x in zip(pred.image_id, pred[f"p_{k}"]) if pd.notna(x)}
                for k in PERTURBATIONS if f"p_{k}" in pred}
    out_pred, metrics, layer = evaluate_predictions(manifest, split, p, robust_p, src_cfg.get("threshold_fpr5"),
                                                    signals, tuned)
    run_dir = new_run_dir(Path(a.runs), f"fusion{'_robust' if a.tune_for_resaved else ''}_{src_cfg.get('backbone', 'x')}")
    tuned.to_json(run_dir / "risk_config.json")
    n = {s: int((out_pred.split == s).sum()) for s in ("train", "val", "test")}
    fitted_w = {c: tuned.weights[c] for c in info["fitted_codes"]}
    write_run(run_dir, {**{k: src_cfg.get(k) for k in ("model", "backbone", "C", "norm_version", "split_seed",
                                                         "threshold_fpr5", "calibration")},
                        "source_run": src.name, "n_train": n["train"], "n_val": n["val"], "n_test": n["test"],
                        "fusion": "fitted_on_val", **info, "fitted_weights": fitted_w,
                        "classifier_weight": tuned.classifier_weight, "prior_logodds": tuned.prior_logodds,
                        **{f"target_{k}": x for k, x in targets.items()}, **_policy(tuned),
                        "notes": a.notes or f"fusion weights + thresholds fitted on val for {src.name}"},
              out_pred, pd.DataFrame(metrics), layer)
    comp.to_csv(run_dir / "fusion_comparison.csv", index=False)

    pct = lambda x: f"{100 * x:.1f}%"
    L = ["", "## Fusion fitted on val", "",
         f"Classifier scores from `{src.name}`. Fitted weights: "
         + ", ".join(f"`{c}` {w:+.2f}" for c, w in fitted_w.items())
         + f"; classifier weight {tuned.classifier_weight:.2f}, prior {tuned.prior_logodds:+.2f}. "
         f"Thresholds tuned on val{' as if every fake were re-saved as JPEG' if a.tune_for_resaved else ''}: "
         f"approve ≤ {tuned.approve_below}, reject ≥ {tuned.reject_above}. "
         "Locked at hand-set values: " + ", ".join(f"`{c}`" for c in info["locked_codes_firing_on_val"]) + ".", "",
         "| policy | scenario | honest auto-approved | honest to review | honest rejected | fakes rejected | "
         "fakes to review | fakes auto-approved |", "|---|---|---|---|---|---|---|---|"]
    for _, r in comp[comp.split == "test"].iterrows():
        L.append(f"| {r.policy} | {r.scenario} | {pct(r.reals_auto_approved)} | {pct(r.reals_to_review)} | "
                 f"{pct(r.reals_rejected)} | {pct(r.fakes_rejected)} | {pct(r.fakes_to_review)} | {pct(r.fakes_auto_approved)} |")
    L += ["", "Test split. \"Re-saved\" drops findings a fraudster removes by saving the image as a JPEG at a "
          "different size: " + ", ".join(f"`{c}`" for c in FORMAT_ARTIFACTS) + ".", ""]
    with open(run_dir / "summary.md", "a", encoding="utf-8") as fh:
        fh.write("\n".join(L))
    rebuild_index(Path(a.runs))
    print("\n".join(L))
    print(f"Run saved to {run_dir}/ (risk_config.json, fusion_comparison.csv, results.xlsx, summary.md)")


# ----------------------------------------------------------- claim-check

def cmd_claim_check(a: argparse.Namespace) -> None:
    """Stage 4: fit the photo/claim consistency model on train pairs, set its threshold on
    val honest claims, and evaluate every pair type on test."""
    import joblib
    import pandas as pd
    from datetime import datetime
    from sklearn.metrics import roc_auc_score
    from ..claims import (DAMAGE_PROMPTS, FEATURES, INTACT_PROMPTS, ClaimModel, build_pairs, encode_texts,
                          make_featurizer, text_key)
    from .embed import Embedder, cache_path, load_cache
    from .runs import git_commit
    from .splits import read_splits

    rows = _read_csv(Path(a.manifest))
    split = read_splits(Path(a.splits))
    pairs = pd.DataFrame(build_pairs(rows, split, seed=a.seed))
    img = load_cache(cache_path(Path(a.embeddings), a.backbone, None))
    pairs = pairs[pairs.image_id.isin(img)].reset_index(drop=True)
    if pairs.empty:
        raise SystemExit(f"No image embeddings for {a.backbone}. Run `python -m pipeline embed --backbone {a.backbone}`.")
    emb = Embedder(a.backbone)
    texts = encode_texts(emb, list(pairs.claim.unique()) + list(INTACT_PROMPTS) + list(DAMAGE_PROMPTS),
                         Path(a.embeddings) / a.backbone / "claim_texts.npz")
    tr = pairs[pairs.split == "train"]
    feat = make_featurizer(texts, list(zip(tr.claim, tr.claim_category)))
    rng = np.random.default_rng(a.seed)
    X = np.stack([feat.features(img[i], texts[text_key(c)], cat, rng)
                  for i, c, cat in zip(pairs.image_id, pairs.claim, pairs.claim_category)])
    for k, name in enumerate(FEATURES):
        pairs[name] = X[:, k]
    trm = (pairs.split == "train").values
    m = ClaimModel(feat, backbone=a.backbone).fit(X[trm], pairs.label.values[trm], pairs.pair_type.values[trm])
    pairs["p_inconsistent"] = m.predict_proba(X)
    val_honest = pairs[(pairs.split == "val") & (pairs.pair_type == "honest")].p_inconsistent.values
    m.set_threshold(val_honest, a.max_false_flag)
    pairs["flagged"] = (pairs.p_inconsistent >= m.threshold).astype(int)

    metrics = []
    for s in ("val", "test"):
        d = pairs[pairs.split == s]
        for kind, g in d.groupby("pair_type"):
            metrics.append({"split": s, "group": f"pair_type={kind}", "metric": "flag_rate", "value": g.flagged.mean(), "n": len(g)})
        honest = d[d.pair_type == "honest"]
        for kind in ("no_damage_shown", "wrong_item", "consistent_fake"):
            g = d[d.pair_type == kind]
            if len(g) and len(honest):
                yy = np.r_[np.zeros(len(honest)), np.ones(len(g))]
                metrics.append({"split": s, "group": f"{kind} vs honest", "metric": "auroc",
                                "value": roc_auc_score(yy, np.r_[honest.p_inconsistent, g.p_inconsistent]), "n": len(yy)})
                for name in FEATURES:   # zero-shot: each raw feature alone (lower = less consistent)
                    metrics.append({"split": s, "group": f"{kind} vs honest", "metric": f"auroc_zero_shot_{name}",
                                    "value": roc_auc_score(yy, -np.r_[honest[name], g[name]]), "n": len(yy)})
        fakes = d[d.pair_type == "consistent_fake"]
        for gen, g in fakes.groupby("generator"):
            metrics.append({"split": s, "group": f"consistent_fake generator={gen}", "metric": "flag_rate",
                            "value": g.flagged.mean(), "n": len(g)})
    metrics = pd.DataFrame(metrics)

    run_dir = Path(a.runs) / "claims" / f"{datetime.now():%Y%m%d-%H%M%S}_claims_{a.backbone}"
    run_dir.mkdir(parents=True)
    coefs = dict(zip(FEATURES, m.model[-1].coef_[0].round(4).tolist()))
    cfg = {"run_id": run_dir.name, "created": datetime.now().isoformat(timespec="seconds"), "git_commit": git_commit(),
           "stage": "claim_consistency", "backbone": a.backbone, "threshold": m.threshold,
           "max_false_flag_on_val_honest": a.max_false_flag, "features": list(FEATURES), "coef": coefs,
           "n_pairs": {f"{sp}:{k}": int(n) for (sp, k), n in pairs.groupby(["split", "pair_type"]).size().items()},
           "notes": a.notes}
    (run_dir / "config.json").write_text(json.dumps(cfg, indent=2, default=float))
    joblib.dump(m, run_dir / "claim_model.joblib")
    pairs.drop(columns=["claim"]).assign(claim=pairs.claim.str.slice(0, 300)).to_csv(run_dir / "pairs.csv", index=False)
    metrics.to_csv(run_dir / "metrics.csv", index=False)

    t = metrics[metrics.split == "test"]
    get = lambda g, k: t[(t.group == g) & (t.metric == k)].value
    pct = lambda x: f"{100 * float(x.iloc[0]):.1f}%" if len(x) else "–"
    num = lambda x: f"{float(x.iloc[0]):.3f}" if len(x) else "–"
    L = [f"# Claim consistency run {run_dir.name}", "",
         f"- **Model:** logistic regression on CLIP `{a.backbone}` similarity features {list(FEATURES)}, coef {coefs}",
         f"- **Threshold:** p(inconsistent) ≥ {m.threshold:.3f}, set to flag ≤ {a.max_false_flag:.0%} of val honest claims",
         f"- **Commit:** {cfg['git_commit']}", "",
         "## Test: how often each pair type is flagged", "",
         "| pair type | should be | n | flagged | AUROC vs honest | zero-shot AUROC (s_claim_rel) |", "|---|---|---|---|---|---|"]
    for kind, should in (("honest", "passed"), ("consistent_fake", "passed (made to match)"),
                         ("no_damage_shown", "flagged"), ("wrong_item", "flagged")):
        fr = t[(t.group == f"pair_type={kind}") & (t.metric == "flag_rate")]
        L.append(f"| {kind} | {should} | {int(fr.n.iloc[0]) if len(fr) else 0} | {pct(fr.value)} | "
                 f"{num(get(f'{kind} vs honest', 'auroc')) if kind != 'honest' else '–'} | "
                 f"{num(get(f'{kind} vs honest', 'auroc_zero_shot_s_claim_rel')) if kind != 'honest' else '–'} |")
    (run_dir / "summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"\nRun saved to {run_dir}/ (claim_model.joblib, pairs.csv, metrics.csv, summary.md)")


def cmd_evaluate_pipeline(a: argparse.Namespace) -> None:
    """Step 5: route every test photo+claim case through all four stages under one risk policy,
    then report routing, outcomes, per-step flags, wrong-but-flagged attribution and ablations."""
    import pandas as pd
    from datetime import datetime
    from ..pipeline_eval import (ablation_table, build_cases, combination_table, decided_by_table, headline,
                                 routing_table, step_flag_table, step_signal_auroc, unique_catches, wrong_but_flagged)
    from ..risk import ROUTING_RULES
    from .runs import git_commit

    probe_run = Path(a.probe_run)
    claims_run = Path(a.claims_run) if a.claims_run else _latest_claim_model(Path(a.runs)).parent
    cfg = RiskConfig.from_json(a.risk_config) if a.risk_config else RiskConfig()
    pairs = pd.read_csv(claims_run / "pairs.csv")
    pairs = pairs[pairs.split == a.split]
    preds = pd.read_csv(probe_run / "predictions.csv")
    cases = build_cases(pairs, preds, _load_signals(Path(a.signals)), cfg)
    tables = {
        "Headline": pd.DataFrame([headline(cases)]),
        "Routing": routing_table(cases),
        "Step flags": step_flag_table(cases),
        "Step signal AUROC": step_signal_auroc(cases),
        "Wrong but flagged": wrong_but_flagged(cases),
        "Unique catches": unique_catches(cases),
        "Ablation": ablation_table(cases),
        "Decided by": decided_by_table(cases),
        "Step combinations": combination_table(cases),
    }
    run_dir = Path(a.runs) / "pipeline" / f"{datetime.now():%Y%m%d-%H%M%S}_pipeline_eval"
    run_dir.mkdir(parents=True)
    config = {"run_id": run_dir.name, "created": datetime.now().isoformat(timespec="seconds"),
              "git_commit": git_commit(), "split": a.split, "probe_run": probe_run.name, "claims_run": claims_run.name,
              "risk_config": a.risk_config or "default (hand-set)", **_policy(cfg),
              "n_cases": cases.case_type.value_counts().to_dict(), "notes": a.notes}
    (run_dir / "config.json").write_text(json.dumps(config, indent=2, default=str))
    cases.to_csv(run_dir / "cases.csv", index=False)
    with pd.ExcelWriter(run_dir / "results.xlsx") as xw:
        for name, t in tables.items():
            t.to_excel(xw, sheet_name=name[:31], index=False)
        cases.to_excel(xw, sheet_name="Cases", index=False)
        pd.DataFrame([{"rule": k, "meaning": v} for k, v in ROUTING_RULES.items()]).to_excel(xw, sheet_name="Routing rules", index=False)
        pd.DataFrame([{"key": k, "value": str(v)} for k, v in config.items()]).to_excel(xw, sheet_name="Config", index=False)

    def md(t: pd.DataFrame) -> str:
        t = t.copy()
        for col in t.columns:
            if t[col].dtype.kind == "f":
                t[col] = t[col].map(lambda x: "–" if pd.isna(x) else (f"{x:.3f}" if "auroc" in str(col).lower() or "(" in str(col) or "score" in str(col) else f"{100 * x:.1f}%"))
        return "| " + " | ".join(map(str, t.columns)) + " |\n|" + "---|" * len(t.columns) + "\n" + "\n".join(
            "| " + " | ".join(map(str, r)) + " |" for r in t.itertuples(index=False))
    L = [f"# Pipeline evaluation {run_dir.name}", "",
         f"- **Cases:** {a.split} photo+claim cases from `{claims_run.name}`, classifier scores from `{probe_run.name}`",
         f"- **Policy:** `{config['risk_config']}` (approve ≤ {cfg.approve_below}, reject ≥ {cfg.reject_above}, "
         f"metadata ≥ {cfg.min_reject_metadata} to corroborate a reject)", f"- **Commit:** {config['git_commit']}", ""]
    for name, t in tables.items():
        if name != "Step combinations":
            L += [f"## {name}", "", md(t), ""]
    L += ["## Step combinations (top 10 per class)", "",
          md(tables["Step combinations"].groupby("cases").head(10)), ""]
    (run_dir / "summary.md").write_text("\n".join(L))
    print("\n".join(L))
    print(f"Run saved to {run_dir}/ (cases.csv, results.xlsx, summary.md)")


def cmd_fit_claim_weight(a: argparse.Namespace) -> None:
    """Fit w_claim on val photo+claim cases with everything else in the policy held fixed,
    then write the policy with the claim term to --out."""
    import pandas as pd
    from dataclasses import replace
    from ..pipeline_eval import build_cases, routing_table
    from .fusion import fit_claim_weight

    claims_run = Path(a.claims_run) if a.claims_run else _latest_claim_model(Path(a.runs)).parent
    base = RiskConfig.from_json(a.risk_config)
    pairs = pd.read_csv(claims_run / "pairs.csv")
    preds = pd.read_csv(Path(a.probe_run) / "predictions.csv")
    signals = _load_signals(Path(a.signals))
    v = build_cases(pairs[pairs.split == "val"], preds, signals, replace(base, claim_weight=0.0))
    w = round(fit_claim_weight(v.risk_logit.values, v.p_claim_inconsistent.values, v.fraud.values), 4)
    new = replace(base, claim_weight=w)
    after = build_cases(pairs[pairs.split == "val"], preds, signals, new)
    print(f"w_claim = {w} (fitted on {len(v)} val cases from {claims_run.name})")
    for name, c in (("before", v), ("after", after)):
        print(f"\nval routing {name}:\n" + routing_table(c).round(3).to_string(index=False))
    new.to_json(a.out)
    print(f"\nWrote {a.out}")


def _latest_claim_model(runs: Path) -> Path | None:
    c = sorted((runs / "claims").glob("*/claim_model.joblib"))
    return c[-1] if c else None


# --------------------------------------------------------------- analyze

def _latest_probe(runs: Path) -> Path:
    cands = sorted(runs.glob("*/probe.joblib"))
    if not cands:
        raise SystemExit("No trained probe found. Run `python -m pipeline train-probe` first, or pass --run.")
    return cands[-1].parent


def cmd_analyze(a: argparse.Namespace) -> None:
    """Score images with no labels and no review data: intake -> metadata -> classifier -> route."""
    import joblib
    from PIL import Image
    from ..intake import CustodyLog, intake_file
    from ..metadata import ClaimContext, screen_metadata
    from .embed import Embedder
    from .preprocess import normalize

    run = Path(a.run) if a.run else _latest_probe(Path(a.runs))
    bundle = joblib.load(run / "probe.joblib")
    probe, emb = bundle["probe"], Embedder(bundle["backbone"])
    cfg = RiskConfig.from_json(a.risk_config) if a.risk_config else RiskConfig()
    ctx = ClaimContext(claim_date=_date(a.claim_date), order_date=_date(a.order_date))
    log = CustodyLog(a.custody) if a.custody else None
    results = []
    for path in a.images:
        rec, intake_res = intake_file(path)
        if log:
            log.append("intake", rec.sha256, source="analyze", path=str(path))
        stages = [intake_res] + screen_metadata(path, expected_sha256=rec.sha256, ctx=ctx)
        prob = None
        if rec.decode_ok:
            with Image.open(path) as im:
                im.load()
                prob = float(probe.predict_proba(emb([normalize(im)]))[0])
            stages.append(StageResult(stage="classifier", ran=True,
                                      features={"p_ai": prob, "model_run": run.name, "backbone": bundle["backbone"]}))
            if a.claim:
                cm_path = _latest_claim_model(Path(a.runs))
                if cm_path is None:
                    print("  note: no claim model found (run `python -m pipeline claim-check`); skipping Stage 4")
                else:
                    cm = joblib.load(cm_path)
                    cemb = emb if cm.backbone == bundle["backbone"] else Embedder(cm.backbone)
                    with Image.open(path) as im:
                        im.load()
                        ivec = cemb([normalize(im)])[0]
                    p_inc, flagged = cm.score(ivec, cemb.encode_text([a.claim])[0])
                    cr = StageResult(stage="claim", ran=True, features={"p_inconsistent": p_inc, "model_run": cm_path.parent.name})
                    if flagged:
                        cr.add("claim.inconsistent", f"Photo doesn't appear to match the claim (p={p_inc:.2f})",
                               route_override="no_auto_approve", p_inconsistent=p_inc)
                    stages.append(cr)
        p_claim = next((s.features.get("p_inconsistent") for s in stages if s.stage == "claim"), None)
        risk = assess(stages, classifier_prob=prob, config=cfg, claim_prob=p_claim)
        if log:
            log.append("analyze", rec.sha256, route=risk.route, score=risk.score, classifier_prob=prob, model_run=run.name)
        results.append({"path": str(path), "sha256": rec.sha256, "classifier_prob": prob, **risk.to_dict(),
                        "stages": [s.to_dict() for s in stages]})

    if a.json:
        print(json.dumps(results, indent=2, default=str))
        return
    for r in results:
        print(f"\n{r['path']}\n  route: {r['route'].upper()}   risk {r['score']:.3f}   "
              f"classifier p(AI) = {'n/a' if r['classifier_prob'] is None else f'{r['classifier_prob']:.3f}'}   "
              f"(model {run.name})")
        for c in r["contributions"]:
            if c["weight"]:
                print(f"    {c['weight']:+.2f}  {c['code']}: {c['message']}")
        for reason in r["reasons"]:
            print(f"    forced: {reason}")


def _date(s: str | None):
    from datetime import date
    return date.fromisoformat(s) if s else None


# ---------------------------------------------------------------- report

def cmd_report(a: argparse.Namespace) -> None:
    from .runs import rebuild_index
    idx = rebuild_index(Path(a.runs))
    print(f"{len(idx)} run(s) indexed -> {a.runs}/runs_index.csv, all_runs.xlsx, SUMMARY.md")
    print((Path(a.runs) / "SUMMARY.md").read_text() if len(idx) else "")


# -------------------------------------------------------------- register

def register(sub: argparse._SubParsersAction, workers: int) -> None:
    def common(p, splits=True):
        p.add_argument("--manifest", default=str(DATA / "manifest.csv"))
        p.add_argument("--root", default=str(DATA / "raw/FraudBench"))
        p.add_argument("--normalized", default=str(DATA / "normalized"))
        p.add_argument("--embeddings", default=str(DATA / "embeddings"))
        if splits:
            p.add_argument("--splits", default=str(DATA / "splits.csv"))

    n = sub.add_parser("normalize", help="identical metadata-free re-encode of every image (removes shortcuts)")
    n.add_argument("--manifest", default=str(DATA / "manifest.csv"))
    n.add_argument("--root", default=str(DATA / "raw/FraudBench"))
    n.add_argument("--out", default=str(DATA / "normalized"))
    n.add_argument("--workers", type=int, default=workers)
    n.set_defaults(fn=cmd_normalize)

    s = sub.add_parser("split", help="grouped train/val/test split")
    s.add_argument("--manifest", default=str(DATA / "manifest.csv"))
    s.add_argument("--out", default=str(DATA / "splits.csv"))
    s.add_argument("--val", type=float, default=0.15)
    s.add_argument("--test", type=float, default=0.15)
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(fn=cmd_split)

    e = sub.add_parser("embed", help="compute frozen-backbone embeddings")
    common(e)
    e.add_argument("--backbone", default="clip-vit-l14", choices=["clip-vit-l14", "clip-vit-b16", "dinov2-vitb14"])
    e.add_argument("--robustness", action="store_true", help="also embed perturbed versions of the test split")
    e.add_argument("--perturbations", nargs="*")
    e.add_argument("--batch-size", type=int, default=16)
    e.set_defaults(fn=cmd_embed)

    t = sub.add_parser("train-probe", help="train, calibrate and evaluate a linear probe; writes runs/<run_id>/")
    common(t)
    t.add_argument("--backbone", default="clip-vit-l14")
    t.add_argument("--C", type=float, default=None, help="fix the regularization (default: pick on val)")
    t.add_argument("--signals", default=str(DATA / "screen/signals.jsonl"))
    t.add_argument("--risk-config", default=None)
    t.add_argument("--runs", default="runs")
    t.add_argument("--tag", default="")
    t.add_argument("--notes", default="")
    t.add_argument("--no-logo", action="store_true", help="skip leave-one-generator-out")
    t.add_argument("--no-shortcut-check", action="store_true")
    t.set_defaults(fn=cmd_train_probe)

    x = sub.add_parser("export-images", help="zip normalized (+ perturbed) images for an outside detector")
    x.add_argument("--manifest", default=str(DATA / "manifest.csv"))
    x.add_argument("--splits", default=str(DATA / "splits.csv"))
    x.add_argument("--root", default=str(DATA / "raw/FraudBench"))
    x.add_argument("--normalized", default=str(DATA / "normalized"))
    x.add_argument("--out", default=str(DATA / "export/fraudbench_norm_v2.zip"))
    x.add_argument("--splits-to-export", nargs="+", default=["val", "test"],
                   help="val is needed for calibration; add train only to fine-tune")
    x.add_argument("--perturbations", nargs="*", default=None, help="test-split robustness sets (default: all)")
    x.add_argument("--workers", type=int, default=workers)
    x.set_defaults(fn=cmd_export_images)

    ff = sub.add_parser("fit-fusion", help="fit risk-fusion weights + thresholds on val for an existing run")
    ff.add_argument("--run", required=True, help="run folder whose classifier scores to use")
    ff.add_argument("--manifest", default=str(DATA / "manifest.csv"))
    ff.add_argument("--splits", default=str(DATA / "splits.csv"))
    ff.add_argument("--signals", default=str(DATA / "screen/signals.jsonl"))
    ff.add_argument("--risk-config", default=None, help="starting/locked weights (default: hand-set)")
    ff.add_argument("--l2", type=float, default=1.0)
    ff.add_argument("--max-fake-approve", type=float, default=0.02, help="val fakes allowed to auto-approve")
    ff.add_argument("--plain-thresholds", dest="tune_for_resaved", action="store_false",
                    help="tune thresholds on the files as submitted. The default (robust) tunes as if every image "
                         "were re-saved as JPEG, so a fraudster can't buy auto-approval by stripping format clues")
    ff.add_argument("--runs", default="runs")
    ff.add_argument("--notes", default="")
    ff.set_defaults(fn=cmd_fit_fusion)

    cc = sub.add_parser("claim-check", help="Stage 4: photo/claim consistency (train on train, threshold on val, test)")
    cc.add_argument("--backbone", default="clip-vit-l14", choices=["clip-vit-l14", "clip-vit-b16"])
    cc.add_argument("--manifest", default=str(DATA / "manifest.csv"))
    cc.add_argument("--splits", default=str(DATA / "splits.csv"))
    cc.add_argument("--embeddings", default=str(DATA / "embeddings"))
    cc.add_argument("--max-false-flag", type=float, default=0.05, help="share of val honest claims allowed to be flagged")
    cc.add_argument("--seed", type=int, default=0)
    cc.add_argument("--runs", default="runs")
    cc.add_argument("--notes", default="")
    cc.set_defaults(fn=cmd_claim_check)

    ep = sub.add_parser("evaluate-pipeline", help="Step 5: route all test photo+claim cases through all four stages")
    ep.add_argument("--probe-run", required=True, help="run folder with classifier predictions.csv")
    ep.add_argument("--claims-run", default=None, help="Stage 4 run folder (default: latest under runs/claims)")
    ep.add_argument("--risk-config", default="configs/risk_final.json")
    ep.add_argument("--signals", default=str(DATA / "screen/signals.jsonl"))
    ep.add_argument("--split", default="test", choices=["val", "test"])
    ep.add_argument("--runs", default="runs")
    ep.add_argument("--notes", default="")
    ep.set_defaults(fn=cmd_evaluate_pipeline)

    fc = sub.add_parser("fit-claim-weight", help="fit the Stage 4 claim weight in the risk score on val")
    fc.add_argument("--probe-run", required=True)
    fc.add_argument("--claims-run", default=None)
    fc.add_argument("--risk-config", default="configs/risk_final.json", help="policy to extend (all else held fixed)")
    fc.add_argument("--out", default="configs/risk_final.json")
    fc.add_argument("--signals", default=str(DATA / "screen/signals.jsonl"))
    fc.add_argument("--runs", default="runs")
    fc.set_defaults(fn=cmd_fit_claim_weight)

    i = sub.add_parser("import-preds", help="evaluate an external detector's predictions CSV")
    i.add_argument("--name", required=True)
    i.add_argument("--preds", required=True)
    i.add_argument("--prob-col", default="prob")
    i.add_argument("--norm-version", default="norm_v2")
    i.add_argument("--manifest", default=str(DATA / "manifest.csv"))
    i.add_argument("--splits", default=str(DATA / "splits.csv"))
    i.add_argument("--signals", default=str(DATA / "screen/signals.jsonl"))
    i.add_argument("--runs", default="runs")
    i.add_argument("--notes", default="")
    i.add_argument("--no-calibrate", action="store_true", help="use the detector's probabilities as-is")
    i.set_defaults(fn=cmd_import_preds)

    an = sub.add_parser("analyze", help="score single images with no labels: metadata + classifier + route")
    an.add_argument("images", nargs="+")
    an.add_argument("--run", default=None, help="run folder with probe.joblib (default: latest)")
    an.add_argument("--runs", default="runs")
    an.add_argument("--claim", default=None, help="the customer's claim text; enables Stage 4 claim consistency")
    an.add_argument("--claim-date", default=None, help="YYYY-MM-DD, enables the capture-after-claim check")
    an.add_argument("--order-date", default=None, help="YYYY-MM-DD, enables the capture-before-order check")
    an.add_argument("--risk-config", default=None)
    an.add_argument("--custody", default=None, help="append intake/analyze events to this custody log")
    an.add_argument("--json", action="store_true")
    an.set_defaults(fn=cmd_analyze)

    r = sub.add_parser("report", help="rebuild the cross-run index, workbook and summary")
    r.add_argument("--runs", default="runs")
    r.set_defaults(fn=cmd_report)
