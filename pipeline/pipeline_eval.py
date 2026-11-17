"""Step 5: end-to-end evaluation of the risk score and routing.

Each test case is a photo plus a claim, run through all four stages under one risk
policy, and routed to auto_approve, human_review or reject.

Cases come from the Stage 4 test pairs:
  honest           real damaged photo + its own complaint      legit
  ai_fake          AI fake + the claim it was made to match     fraud (AI image)
  no_damage_shown  real intact photo + a damage claim           fraud (claim)
  wrong_item       a claim + a photo of another product         fraud (claim; the photo is an AI fake 83% of the time)

Outcome grading:
  legit:  auto_approve = correct; human_review = unnecessary review; reject = WRONGFUL REJECTION
  fraud:  reject = caught automatically; human_review = caught by review; auto_approve = MISSED

Per-step attribution. Each step's own flag:
  intake      any intake finding with positive weight, or a forced route (e.g. PNG saved as .jpg)
  metadata    provenance/EXIF/structure findings: positive summed weight, or a forced route
  classifier  calibrated p(AI) >= 0.5
  claim       Stage 4 flags the photo/claim pair
These say which steps had the right signal, including when the final route was wrong.
Ablations re-route every case with one step removed, to measure what each step
contributes to the final decision.
"""
from __future__ import annotations

from itertools import product

import numpy as np
import pandas as pd

from .risk import RiskConfig, assess
from .signals import StageResult

STEPS = ("intake", "metadata", "classifier", "claim")
CASE_TYPES = {"honest": "honest", "consistent_fake": "ai_fake", "no_damage_shown": "no_damage_shown",
              "wrong_item": "wrong_item"}
FRAUD = {"honest": 0, "ai_fake": 1, "no_damage_shown": 1, "wrong_item": 1}


def _split_stages(stages: list[StageResult]) -> tuple[list[StageResult], list[StageResult]]:
    return [s for s in stages if s.stage == "intake"], [s for s in stages if s.stage != "intake"]


def _flag(stages: list[StageResult], cfg: RiskConfig) -> bool:
    fs = [f for s in stages for f in s.findings]
    return any(f.route_override for f in fs) or sum(cfg.weights.get(c, 0.0) for c in {f.code for f in fs}) > 0


def _claim_stage(flagged: bool, p: float) -> StageResult:
    r = StageResult(stage="claim", ran=True, features={"p_inconsistent": p})
    if flagged:
        r.add("claim.inconsistent", f"Photo doesn't appear to match the claim (p={p:.2f})",
              route_override="no_auto_approve", p_inconsistent=p)
    return r


def route_case(stages: list[StageResult], p_ai: float | None, claim_flag: bool, p_claim: float, cfg: RiskConfig,
               drop: str | None = None):
    intake, meta = _split_stages(stages)
    use = (intake if drop != "intake" else []) + (meta if drop != "metadata" else [])
    if drop != "claim":
        use = use + [_claim_stage(claim_flag, p_claim)]
    return assess(use, classifier_prob=None if drop == "classifier" else p_ai, config=cfg,
                  claim_prob=None if drop == "claim" else p_claim)


def outcome(fraud: int, route: str) -> str:
    if fraud:
        return {"reject": "caught_auto", "auto_approve": "missed"}.get(route, "caught_review")
    return {"auto_approve": "correct", "reject": "wrongful_rejection"}.get(route, "unnecessary_review")


def build_cases(pairs: pd.DataFrame, preds: pd.DataFrame, signals: dict[str, list[StageResult]], cfg: RiskConfig,
                clf_threshold: float = 0.5) -> pd.DataFrame:
    """pairs: Stage 4 pairs (test split); preds: classifier predictions with image_id, p."""
    p_ai = dict(zip(preds.image_id, preds.p.astype(float)))
    rows = []
    for r in pairs.itertuples(index=False):
        if r.image_id not in signals or r.image_id not in p_ai:
            continue
        stages, pa = signals[r.image_id], p_ai[r.image_id]
        intake, meta = _split_stages(stages)
        kind = CASE_TYPES[r.pair_type]
        a = route_case(stages, pa, bool(r.flagged), float(r.p_inconsistent), cfg)
        row = {"image_id": r.image_id, "case_type": kind, "fraud": FRAUD[kind], "image_subclass": r.image_subclass,
               "generator": r.generator if isinstance(r.generator, str) else "", "category": r.category,
               "flag_intake": int(_flag(intake, cfg)), "flag_metadata": int(_flag(meta, cfg)),
               "flag_classifier": int(pa >= clf_threshold), "flag_claim": int(r.flagged),
               "p_ai": pa, "p_claim_inconsistent": float(r.p_inconsistent),
               "risk_score": a.score, "risk_logit": a.logit, "metadata_logit": a.metadata_logit, "route": a.route,
               "decided_by": a.decided_by}
        row["outcome"] = outcome(row["fraud"], a.route)
        row["final_correct"] = int(row["outcome"] in ("correct", "caught_auto", "caught_review"))
        row["n_steps_flagged"] = sum(row[f"flag_{s}"] for s in STEPS)
        for s in STEPS:
            ab = route_case(stages, pa, bool(r.flagged), float(r.p_inconsistent), cfg, drop=s)
            row[f"route_without_{s}"] = ab.route
        rows.append(row)
    return pd.DataFrame(rows)


def _rate(x) -> float:
    x = np.asarray(x, dtype=float)
    return float(x.mean()) if len(x) else float("nan")


def routing_table(c: pd.DataFrame) -> pd.DataFrame:
    t = pd.crosstab(c.case_type, c.route, normalize="index")
    for r in ("auto_approve", "human_review", "reject"):
        if r not in t:
            t[r] = 0.0
    t = t[["auto_approve", "human_review", "reject"]]
    t.insert(0, "n", c.case_type.value_counts())
    return t.reindex([k for k in FRAUD if k in t.index]).reset_index()


def headline(c: pd.DataFrame, route_col: str = "route") -> dict[str, float]:
    legit, fraud = c[c.fraud == 0], c[c.fraud == 1]
    r_l, r_f = legit[route_col], fraud[route_col]
    return {
        "legit_auto_approved": _rate(r_l == "auto_approve"),
        "legit_to_review": _rate(r_l.isin(["human_review", "pending_classifier"])),
        "legit_wrongfully_rejected": _rate(r_l == "reject"),
        "fraud_rejected": _rate(r_f == "reject"),
        "fraud_to_review": _rate(r_f.isin(["human_review", "pending_classifier"])),
        "fraud_missed": _rate(r_f == "auto_approve"),
        "balanced_accuracy": (_rate(r_l == "auto_approve") + _rate(r_f != "auto_approve")) / 2,
        "review_load": _rate(c[route_col].isin(["human_review", "pending_classifier"])),
    }


def step_flag_table(c: pd.DataFrame) -> pd.DataFrame:
    """How often each step flags each case type (detection on fraud types, false flags on honest)."""
    out = []
    for kind, g in c.groupby("case_type"):
        out.append({"case_type": kind, "n": len(g), **{s: _rate(g[f"flag_{s}"]) for s in STEPS},
                    "any_step": _rate(g.n_steps_flagged > 0)})
    return pd.DataFrame(out).set_index("case_type").reindex([k for k in FRAUD if k in set(c.case_type)]).reset_index()


def wrong_but_flagged(c: pd.DataFrame) -> pd.DataFrame:
    """For each kind of wrong final decision, the share in which each step flagged the case.
    For missed fraud: which steps had the right signal but were overruled or too weak.
    For honest claims sent to review or rejected: which steps raised the false alarm."""
    out = []
    for name, sel in (("fraud missed (auto-approved)", c.outcome == "missed"),
                      ("honest claim sent to review", c.outcome == "unnecessary_review"),
                      ("honest claim rejected", c.outcome == "wrongful_rejection")):
        g = c[sel]
        out.append({"error": name, "n": len(g), **{s: _rate(g[f"flag_{s}"]) for s in STEPS},
                    "any_step": _rate(g.n_steps_flagged > 0), "no_step": _rate(g.n_steps_flagged == 0)})
    return pd.DataFrame(out)


def unique_catches(c: pd.DataFrame) -> pd.DataFrame:
    """Fraud cases caught (not auto-approved) where exactly one step flagged: that step's unique contribution."""
    f = c[(c.fraud == 1) & (c.route != "auto_approve")]
    out = []
    for s in STEPS:
        only = (f[f"flag_{s}"] == 1) & (f.n_steps_flagged == 1)
        out.append({"step": s, "caught_fraud_flagged_only_by_this_step": int(only.sum()),
                    "share_of_caught_fraud": _rate(only)})
    return pd.DataFrame(out)


def combination_table(c: pd.DataFrame) -> pd.DataFrame:
    """Every combination of steps that flagged, with how the case ended up. Fraud and legit separately."""
    out = []
    for fraud, g in c.groupby("fraud"):
        for combo in product((0, 1), repeat=len(STEPS)):
            sel = np.all([g[f"flag_{s}"].values == v for s, v in zip(STEPS, combo)], axis=0)
            if not sel.any():
                continue
            gg = g[sel]
            out.append({"cases": "fraud" if fraud else "legit",
                        "steps_flagged": "+".join(s for s, v in zip(STEPS, combo) if v) or "none", "n": len(gg),
                        "share": len(gg) / len(g), "final_correct": _rate(gg.final_correct),
                        "auto_approve": _rate(gg.route == "auto_approve"), "human_review": _rate(gg.route == "human_review"),
                        "reject": _rate(gg.route == "reject")})
    return pd.DataFrame(out).sort_values(["cases", "n"], ascending=[True, False])


def ablation_table(c: pd.DataFrame) -> pd.DataFrame:
    rows = [{"pipeline": "all four steps", **headline(c)}]
    for s in STEPS:
        rows.append({"pipeline": f"without {s}", **headline(c, f"route_without_{s}")})
    return pd.DataFrame(rows)


def decided_by_table(c: pd.DataFrame) -> pd.DataFrame:
    t = pd.crosstab(c.decided_by, c.case_type)
    return t.reindex(columns=[k for k in FRAUD if k in t.columns], fill_value=0).reset_index()


def step_signal_auroc(c: pd.DataFrame) -> pd.DataFrame:
    """Threshold-free signal quality: AUROC of each step's raw score, fraud type vs honest claims.
    A step can rank fraud above honest claims well (high AUROC) even where its own threshold
    didn't flag the case. That is the "had the right signal" view."""
    from sklearn.metrics import roc_auc_score
    scores = {"intake+metadata (summed weight)": "metadata_logit", "classifier (p AI)": "p_ai",
              "claim (p inconsistent)": "p_claim_inconsistent", "fused risk score": "risk_score"}
    honest = c[c.case_type == "honest"]
    out = []
    for kind in ("ai_fake", "no_damage_shown", "wrong_item"):
        g = c[c.case_type == kind]
        if g.empty or honest.empty:
            continue
        y = np.r_[np.zeros(len(honest)), np.ones(len(g))]
        out.append({"fraud_type": kind, "n": len(g),
                    **{name: float(roc_auc_score(y, np.r_[honest[col], g[col]])) for name, col in scores.items()}})
    return pd.DataFrame(out)
