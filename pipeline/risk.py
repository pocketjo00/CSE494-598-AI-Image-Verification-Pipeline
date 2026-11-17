"""Risk-score fusion and routing.

Each finding code maps to a log-likelihood ratio (LLR): positive pushes toward
"AI-generated or manipulated", negative toward "authentic". The fused score is

    logit(risk) = prior_logodds + clip(sum(metadata LLRs)) + w_clf * logit(p_classifier)

which matches a logistic-regression combiner. The hand-set weights below are a
starting point. Once the FraudBench validation split has been screened, refit
them with `fit_weights()` (or plain sklearn LogisticRegression on the finding
indicator columns) and load them with `RiskConfig.from_json()`.

Two policy rules follow from the triage notes:
  * Metadata can lower suspicion only a little (`max_metadata_credit`), because
    present metadata is easy to forge and missing metadata proves nothing.
  * Without the classifier score, an image is never auto-approved. The route is
    "pending_classifier" unless a finding overrides it.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable

from .signals import Finding, StageResult

DEFAULT_WEIGHTS: dict[str, float] = {
    # intake
    "intake.decode_failed": 0.5,
    "intake.extension_mismatch": 0.3,
    "intake.hash_mismatch": 0.0,                # forces review via route_override, no score effect
    # provenance
    "provenance.c2pa_ai_generated": 6.0,
    "provenance.c2pa_ai_edited": 4.0,
    "provenance.c2pa_integrity_failure": 1.5,
    "provenance.c2pa_untrusted_signer": 0.0,    # certificate trust issue, not evidence of tampering
    "provenance.c2pa_unverified": 0.3,
    "provenance.c2pa_edited": 0.5,
    "provenance.c2pa_capture": -1.5,
    "provenance.xmp_ai_source_type": 4.0,
    "provenance.generator_params": 5.0,
    "provenance.xmp_generator_tool": 3.0,
    "provenance.xmp_editor_tool": 0.5,
    "provenance.xmp_edit_history": 0.3,
    # exif
    "exif.absent": 0.0,                         # missing metadata proves nothing
    "exif.generator_software": 4.0,
    "exif.editor_software": 0.7,
    "exif.camera_without_capture_fields": 0.8,
    "exif.capture_fields_without_camera": 0.3,
    "exif.dimension_mismatch": 0.4,
    "exif.modified_after_capture": 0.4,
    "exif.date_order_inconsistent": 1.0,
    "exif.future_date": 1.0,
    "exif.implausible_date": 0.5,
    "exif.capture_after_claim": 2.0,
    "exif.capture_before_order": 2.0,
    "exif.invalid_gps": 0.5,
    "exif.exiftool_warning": 0.3,
    "exif.consistent_camera_record": -0.3,
    # structure
    "structure.generator_resolution": 0.4,
    "structure.lossless_format": 0.3,
    "structure.editor_segments": 0.5,
    "structure.ijg_tables_with_camera_claim": 0.4,
    "structure.thumbnail_mismatch": 2.0,
    "structure.thumbnail_aspect_mismatch": 1.0,
    "structure.thumbnail_corrupt": 0.5,
    # Feature only. On FraudBench it fires on 46-85% of *real* photos and on 0% of fakes,
    # because every marketplace upload is recompressed. Weighting it would penalise
    # honest customers. Keep it for human reviewers and for fitted fusion.
    "structure.double_compression": 0.0,
    # claim consistency (Stage 4). Not evidence of AI generation, so no score effect;
    # it blocks auto-approval through route_override="no_auto_approve".
    "claim.inconsistent": 0.0,
}


@dataclass
class RiskConfig:
    weights: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_WEIGHTS))
    # Prior odds that a submission is fraudulent. 0.0 means 50/50. For deployment,
    # set it to the real base rate, e.g. logit(0.05) = -2.94.
    prior_logodds: float = 0.0
    classifier_weight: float = 1.0
    max_metadata_credit: float = 1.0           # metadata can lower the logit by at most this much
    max_metadata_penalty: float = 8.0
    approve_below: float = 0.20
    reject_above: float = 0.90                 # set high: falsely accusing an honest customer costs the most
    # False (default): the classifier can send an image to human review but can't
    # auto-reject unless metadata also points to fraud. True lets it reject alone.
    classifier_can_reject: bool = False
    # How much metadata evidence (summed LLR) counts as corroboration for a classifier-backed
    # reject. 1.0 means metadata alone puts the odds of fraud at e:1 (~73%) or more. On
    # FraudBench a single weak finding (e.g. editor segments, 0.5) appears on honest photos,
    # and with an overconfident classifier that was enough to reject real customers.
    min_reject_metadata: float = 1.0
    # False for a detector whose scores were not calibrated on our val split (e.g. an outside
    # model imported as-is). Its probability isn't a likelihood we can add to the evidence,
    # so it may send images to review but never auto-approve or auto-reject.
    classifier_calibrated: bool = True

    @classmethod
    def from_json(cls, path: str | Path) -> "RiskConfig":
        d = json.loads(Path(path).read_text())
        cfg = cls()
        weights = {**cfg.weights, **d.pop("weights", {})}
        cfg = cls(**{**asdict(cfg), **d})
        cfg.weights = weights
        return cfg

    def to_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2))


@dataclass
class RiskAssessment:
    score: float                     # P(fraudulent | evidence so far), 0-1
    logit: float
    route: str                       # auto_approve | human_review | reject | pending_classifier
    metadata_logit: float
    classifier_prob: float | None
    contributions: list[dict[str, Any]]
    overrides: list[str]
    reasons: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _sigmoid(x: float) -> float:
    return 1 / (1 + math.exp(-x)) if x >= 0 else math.exp(x) / (1 + math.exp(x))


def _logit(p: float, eps: float = 1e-4) -> float:
    p = min(max(p, eps), 1 - eps)
    return math.log(p / (1 - p))


def assess(stages: Iterable[StageResult], classifier_prob: float | None = None,
           config: RiskConfig | None = None) -> RiskAssessment:
    cfg = config or RiskConfig()
    findings: list[Finding] = [f for s in stages for f in s.findings]

    contributions = []
    seen: set[str] = set()
    meta = 0.0
    for f in findings:
        if f.code in seen:             # count each code once, even if several sub-checks raised it
            continue
        seen.add(f.code)
        w = cfg.weights.get(f.code, 0.0)
        meta += w
        contributions.append({"code": f.code, "weight": w, "message": f.message})
    meta = max(-cfg.max_metadata_credit, min(cfg.max_metadata_penalty, meta))

    logit = cfg.prior_logodds + meta
    if classifier_prob is not None:
        clf = cfg.classifier_weight * _logit(classifier_prob)
        logit += clf
        contributions.append({"code": "classifier.prob", "weight": round(clf, 4),
                              "message": f"AI-image classifier p={classifier_prob:.3f}"})
    score = _sigmoid(logit)

    overrides = [f.route_override for f in findings if f.route_override]
    reasons = [f"{f.code}: {f.message}" for f in findings if f.route_override]
    if "reject" in overrides:
        route = "reject"
    elif "review" in overrides:
        route = "human_review"
    elif classifier_prob is None:
        route = "pending_classifier"
        if score >= cfg.reject_above:
            route = "human_review"     # strong metadata evidence: send to a person now
            reasons.append("Metadata alone exceeds the reject threshold")
    elif not cfg.classifier_calibrated:
        route = "human_review"
        reasons.append("Classifier is not calibrated for this data; it can't approve or reject automatically")
    elif score >= cfg.reject_above:
        route = "reject"
        if not cfg.classifier_can_reject and meta < cfg.min_reject_metadata:
            # The classifier carries the decision. Its errors land on honest customers,
            # so a person decides instead of an automatic rejection.
            route = "human_review"
            reasons.append("Classifier exceeds the reject threshold, but metadata evidence "
                           f"({meta:.2f}) is below the corroboration minimum ({cfg.min_reject_metadata})")
    elif score <= cfg.approve_below:
        route = "auto_approve"
    else:
        route = "human_review"

    if route == "auto_approve" and "no_auto_approve" in overrides:
        route = "human_review"
    contributions.sort(key=lambda c: -abs(c["weight"]))
    return RiskAssessment(score=round(score, 4), logit=round(logit, 4), route=route,
                          metadata_logit=round(meta, 4), classifier_prob=classifier_prob,
                          contributions=contributions, overrides=overrides, reasons=reasons)


def finding_vector(stages: Iterable[StageResult], codes: list[str] | None = None) -> dict[str, int]:
    """One 0/1 indicator per finding code. These are the inputs for fitting fusion weights."""
    codes = codes or sorted(DEFAULT_WEIGHTS)
    present = {f.code for s in stages for f in s.findings}
    return {c: int(c in present) for c in codes}


def fit_weights(rows: list[dict[str, int]], labels: list[int], l2: float = 1.0) -> dict[str, float]:
    """Fit LLR weights by L2-regularised logistic regression (requires scikit-learn).
    Use the *validation* split. Codes that never fire keep weight 0."""
    from sklearn.linear_model import LogisticRegression  # type: ignore
    codes = sorted(rows[0])
    X = [[r[c] for c in codes] for r in rows]
    model = LogisticRegression(C=1 / l2, class_weight="balanced", max_iter=1000).fit(X, labels)
    return {c: round(float(w), 4) for c, w in zip(codes, model.coef_[0])}
