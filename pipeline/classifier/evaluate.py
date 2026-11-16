"""Metrics. Every function returns long-format rows:
{eval_set, group, metric, value, n}, so all runs can stack into one table.

Fakes outnumber reals about 3:1, so headline numbers are balanced accuracy and AUROC.
TNR on real_damaged gets its own row: flagging an honest customer's damage
photo is the expensive mistake.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Any, Iterable

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def _safe_auc(y: np.ndarray, p: np.ndarray) -> float | None:
    return float(roc_auc_score(y, p)) if len(set(y.tolist())) == 2 else None


def binary_metrics(y: np.ndarray, p: np.ndarray, thr: float) -> dict[str, float | None]:
    pred = (p >= thr).astype(int)
    pos, neg = y == 1, y == 0
    tpr = float(pred[pos].mean()) if pos.any() else None
    tnr = float(1 - pred[neg].mean()) if neg.any() else None
    out = {
        "auroc": _safe_auc(y, p),
        "avg_precision": float(average_precision_score(y, p)) if pos.any() and neg.any() else None,
        "accuracy": float((pred == y).mean()) if len(y) else None,
        "balanced_accuracy": (tpr + tnr) / 2 if tpr is not None and tnr is not None else None,
        "tpr_fake": tpr,
        "tnr_real": tnr,
        "tp": int((pred[pos] == 1).sum()), "fn": int((pred[pos] == 0).sum()),
        "tn": int((pred[neg] == 0).sum()), "fp": int((pred[neg] == 1).sum()),
    }
    return out


def grouped_metrics(eval_set: str, rows: list[dict[str, Any]], p: np.ndarray, thr: float,
                    group_keys: Iterable[str] = ("subclass", "generator", "scenario", "category")) -> list[dict]:
    """Overall metrics, then per group.

    Within a group that holds only one class (e.g. one generator's fakes) only
    TPR or TNR is defined. AUROC there is computed against *all* reals in the set,
    which answers "how well does the model separate generator G from real photos?"
    """
    y = np.array([int(r["y"]) for r in rows])
    out = []

    def emit(group: str, m: dict, n: int) -> None:
        for k, v in m.items():
            if v is not None:
                out.append({"eval_set": eval_set, "group": group, "metric": k, "value": v, "n": n, "threshold": thr})

    emit("overall", binary_metrics(y, p, thr), len(y))
    real_mask = y == 0
    for key in group_keys:
        buckets: dict[str, list[int]] = defaultdict(list)
        for i, r in enumerate(rows):
            if r.get(key):
                buckets[str(r[key])].append(i)
        for val, idx in sorted(buckets.items()):
            idx = np.array(idx)
            m = binary_metrics(y[idx], p[idx], thr)
            if key == "generator":       # generator vs. all reals
                sel = np.concatenate([idx, np.where(real_mask)[0]])
                m["auroc"] = _safe_auc(y[sel], p[sel])
            emit(f"{key}={val}", m, len(idx))
    return out


def layer_catch_table(rows: list[dict[str, Any]]) -> list[dict]:
    """Per subclass and generator: which layer flagged the image, and whether the
    final route was right. A fake counts as "caught" by a layer if that layer
    flagged it. A real counts as "wrongly flagged" in the same way. Each row
    needs meta_flag, clf_flag and final_route."""
    def bucket(r):
        m, c = r["meta_flag"], r["clf_flag"]
        return "both" if m and c else "metadata_only" if m else "classifier_only" if c else "neither"

    groups: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        groups[f"subclass={r['subclass']}"].append(r)
        if r["generator"]:
            groups[f"generator={r['generator']}"].append(r)
    out = []
    for g, rs in sorted(groups.items()):
        n = len(rs)
        is_fake = rs[0]["y"] == 1 or str(rs[0]["y"]) == "1"
        counts = defaultdict(int)
        for r in rs:
            counts[bucket(r)] += 1
            counts[f"route={r['final_route']}"] += 1
            final_ok = (r["final_route"] in ("reject", "human_review")) if is_fake else (r["final_route"] == "auto_approve")
            counts["final_correct"] += final_ok
            # "a layer caught it even though the final decision was wrong": the point of this table
            if not final_ok and (r["meta_flag"] or r["clf_flag"]):
                counts["final_wrong_but_a_layer_flagged"] += 1
        row = {"group": g, "n": n, "is_fake": is_fake}
        for k in ("metadata_only", "classifier_only", "both", "neither", "final_correct",
                  "final_wrong_but_a_layer_flagged", "route=auto_approve", "route=human_review", "route=reject",
                  "route=pending_classifier"):
            row[k] = counts.get(k, 0)
            row[f"{k}_pct"] = counts.get(k, 0) / n
        out.append(row)
    return out
