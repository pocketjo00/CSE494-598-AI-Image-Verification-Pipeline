"""Fit the risk-fusion weights and routing thresholds on the validation split.

The fused score is a logistic model:

    logit(risk) = prior + sum_i w_i * finding_i + w_clf * logit(p_classifier)

so its weights can be fitted by logistic regression on val. A plain fit is unsafe on
FraudBench, though: several findings separate the classes perfectly only because of
how the dataset was built (four generators saved PNG bytes under .jpg names; only real
photos went through a marketplace recompressor). An unconstrained fit would put the
risk score on those artifacts. So the fit is constrained:

  * Policy-locked codes keep their hand-set weight. These are the double-compression
    and missing-EXIF features (0, so honest customers aren't penalised for how a
    platform handled their upload) and the C2PA codes (signed vendor evidence that
    already forces a route). Codes that never fire on val also keep their hand-set
    weight, because there's no data to fit them.
  * Sign constraints: suspicious findings get w >= 0, authenticity findings w <= 0.
    Every fitted weight is capped at |w| <= MAX_FITTED_WEIGHT.
  * Balanced class weights, so the fitted prior means 50/50, matching the probe's
    calibration. The deployment base rate stays in prior_logodds.

Thresholds are then tuned on val against explicit targets. reject_above is never set
below the hand-set 0.90, and is raised if any val real photo would be rejected.
approve_below is the largest value that auto-approves at most `max_fake_approve` of
val fakes.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Iterable

import numpy as np

from ..risk import DEFAULT_WEIGHTS, RiskConfig, assess
from ..signals import StageResult

LOCKED = {
    "structure.double_compression", "exif.absent",
    "provenance.c2pa_ai_generated", "provenance.c2pa_ai_edited", "provenance.c2pa_untrusted_signer",
    "provenance.c2pa_integrity_failure", "provenance.c2pa_unverified", "provenance.c2pa_edited",
    "provenance.c2pa_capture", "intake.hash_mismatch",
}
AUTHENTICITY = {code for code, w in DEFAULT_WEIGHTS.items() if w < 0}
MAX_FITTED_WEIGHT = 4.0
# Findings that only exist because of how a file was saved. A fraudster removes all of them
# by re-saving the image as a JPEG at a different size, so the stress test drops them.
FORMAT_ARTIFACTS = ("intake.extension_mismatch", "structure.lossless_format", "structure.generator_resolution")


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def _codes(stages: list[StageResult]) -> set[str]:
    return {f.code for s in stages for f in s.findings}


def fit_fusion(stages: list[list[StageResult]], p: np.ndarray, y: np.ndarray, base: RiskConfig | None = None,
               l2: float = 1.0) -> tuple[RiskConfig, dict]:
    """Constrained logistic fit of finding weights, classifier weight and prior on val."""
    from scipy.optimize import minimize

    base = base or RiskConfig()
    y = np.asarray(y, dtype=float)
    present = [_codes(s) for s in stages]
    fired = set().union(*present) if present else set()
    free = sorted(c for c in fired if c in base.weights and c not in LOCKED)
    X = np.array([[float(c in pr) for c in free] for pr in present]).reshape(len(present), len(free))
    # Locked codes still contribute to every image's score, as a fixed offset.
    offset = np.array([sum(base.weights.get(c, 0.0) for c in pr if c not in free) for pr in present])
    lp = _logit(p)
    sw = np.where(y == 1, len(y) / (2 * y.sum()), len(y) / (2 * (len(y) - y.sum())))

    def loss(theta: np.ndarray) -> tuple[float, np.ndarray]:
        w, wc, b = theta[:len(free)], theta[-2], theta[-1]
        z = X @ w + wc * lp + b + offset
        q = 1 / (1 + np.exp(-z))
        ll = -(sw * (y * np.log(q + 1e-12) + (1 - y) * np.log(1 - q + 1e-12))).sum() / sw.sum()
        g = sw * (q - y) / sw.sum()
        grad = np.r_[X.T @ g + l2 * w / len(y), (g * lp).sum(), g.sum()]
        return ll + 0.5 * l2 * (w @ w) / len(y), grad

    bounds = [(-MAX_FITTED_WEIGHT, 0.0) if c in AUTHENTICITY else (0.0, MAX_FITTED_WEIGHT) for c in free]
    bounds += [(0.0, None), (None, None)]          # classifier weight >= 0; prior free
    x0 = np.r_[[base.weights[c] for c in free], base.classifier_weight, base.prior_logodds]
    res = minimize(loss, x0, jac=True, method="L-BFGS-B", bounds=bounds)
    if not res.success:
        raise RuntimeError(f"fusion fit did not converge: {res.message}")
    w = dict(base.weights)
    w.update({c: round(float(v), 4) for c, v in zip(free, res.x[:len(free)])})
    cfg = replace(base, weights=w, classifier_weight=round(float(res.x[-2]), 4),
                  prior_logodds=round(float(res.x[-1]), 4))
    info = {"fitted_codes": free, "locked_codes_firing_on_val": sorted(fired & LOCKED),
            "val_log_loss": round(float(res.fun), 5), "l2": l2, "max_fitted_weight": MAX_FITTED_WEIGHT}
    return cfg, info


def routes(stages: Iterable[list[StageResult]], p: Iterable[float], cfg: RiskConfig,
           drop: tuple[str, ...] = ()) -> list[str]:
    out = []
    for s, pr in zip(stages, p):
        if drop:
            s = [StageResult(stage=r.stage, ran=r.ran, findings=[f for f in r.findings if f.code not in drop],
                             features=r.features, error=r.error) for r in s]
        out.append(assess(s, classifier_prob=float(pr), config=cfg).route)
    return out


def tune_thresholds(stages: list[list[StageResult]], p: np.ndarray, y: np.ndarray, cfg: RiskConfig,
                    max_fake_approve: float = 0.02, max_real_reject: float = 0.0,
                    reject_floor: float = 0.90, drop: tuple[str, ...] = ()) -> tuple[RiskConfig, dict]:
    """`drop` tunes as if those findings were absent on every image (e.g. FORMAT_ARTIFACTS:
    assume every fraudster re-saves as JPEG), which makes the approve threshold robust to it."""
    y = np.asarray(y)
    reject = reject_floor
    for t in np.r_[np.arange(reject_floor, 0.99, 0.01), 0.995, 0.999]:
        r = np.array(routes(stages, p, replace(cfg, reject_above=float(t)), drop))
        reject = float(t)
        if (r[y == 0] == "reject").mean() <= max_real_reject:
            break
    approve = 0.01
    for t in np.arange(0.01, 0.51, 0.01):
        r = np.array(routes(stages, p, replace(cfg, approve_below=float(t), reject_above=reject), drop))
        if (r[y == 1] == "auto_approve").mean() <= max_fake_approve:
            approve = float(t)
        else:
            break
    tuned = replace(cfg, approve_below=round(approve, 3), reject_above=round(reject, 3))
    return tuned, {"max_fake_approve": max_fake_approve, "max_real_reject": max_real_reject,
                   "reject_floor": reject_floor, "tuned_without": list(drop)}


def route_summary(subclass: np.ndarray, route: list[str]) -> dict[str, float]:
    """Headline routing numbers for one policy on one set of images."""
    subclass, route = np.asarray(subclass), np.asarray(route)
    fake, real = subclass == "fake_damaged", subclass != "fake_damaged"
    return {
        "reals_auto_approved": float((route[real] == "auto_approve").mean()),
        "reals_to_review": float((route[real] == "human_review").mean()),
        "reals_rejected": float((route[real] == "reject").mean()),
        "fakes_rejected": float((route[fake] == "reject").mean()),
        "fakes_to_review": float((route[fake] == "human_review").mean()),
        "fakes_auto_approved": float((route[fake] == "auto_approve").mean()),
        "pipeline_balanced_acc": float(((route[fake] != "auto_approve").mean() + (route[real] == "auto_approve").mean()) / 2),
        "review_load": float((route == "human_review").mean()),
    }


def fit_claim_weight(base_logit: np.ndarray, p_claim: np.ndarray, fraud: np.ndarray, max_weight: float = 5.0) -> float:
    """Fit w_claim >= 0 for the one-sided claim term on val photo+claim cases, holding the
    rest of the score (prior + metadata + classifier) fixed as an offset. Honest claims and
    fraud each get half of the total weight."""
    from scipy.optimize import minimize_scalar
    f = np.maximum(0.0, _logit(p_claim))
    y = np.asarray(fraud, dtype=float)
    w = np.where(y == 0, 0.5 / max(1, (y == 0).sum()), 0.5 / max(1, (y == 1).sum()))

    def nll(wc: float) -> float:
        q = 1 / (1 + np.exp(-(base_logit + wc * f)))
        return float(-(w * (y * np.log(q + 1e-12) + (1 - y) * np.log(1 - q + 1e-12))).sum())
    return float(minimize_scalar(nll, bounds=(0.0, max_weight), method="bounded").x)
