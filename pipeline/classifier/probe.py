"""Linear probe on frozen embeddings, plus calibration.

Model: L2-normalize -> standardize -> logistic regression (class_weight=balanced).
The regularization strength C is picked by AUROC on the validation split.

Calibration matters because risk.py adds logit(p) to the evidence sum. We fit a
Platt scaler on validation scores with *balanced* sample weights, so p means
"probability at a 50/50 prior". That keeps the base rate in one place,
RiskConfig.prior_logodds, instead of baking FraudBench's 3:1 fake ratio into p.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import Normalizer, StandardScaler

C_GRID = (0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0)


def _balanced_weights(y: np.ndarray) -> np.ndarray:
    pos, neg = y.sum(), len(y) - y.sum()
    return np.where(y == 1, len(y) / (2 * pos), len(y) / (2 * neg))


@dataclass
class Probe:
    C: float
    model: object = None
    platt: object = None
    val_auroc_by_C: dict = field(default_factory=dict)
    threshold_fpr5: float = 0.5        # calibrated-p threshold giving ~5% false positives on val reals

    def fit(self, Xtr: np.ndarray, ytr: np.ndarray) -> "Probe":
        self.model = make_pipeline(Normalizer(), StandardScaler(),
                                   LogisticRegression(C=self.C, class_weight="balanced", max_iter=5000))
        self.model.fit(Xtr, ytr)
        return self

    def decision(self, X: np.ndarray) -> np.ndarray:
        return self.model.decision_function(X)

    def calibrate(self, Xval: np.ndarray, yval: np.ndarray) -> "Probe":
        s = self.decision(Xval).reshape(-1, 1)
        self.platt = LogisticRegression(C=1e6).fit(s, yval, sample_weight=_balanced_weights(yval))
        p = self.predict_proba(Xval)
        reals = np.sort(p[yval == 0])
        if len(reals):
            self.threshold_fpr5 = float(reals[min(len(reals) - 1, int(np.ceil(0.95 * len(reals))))])
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        s = self.decision(X).reshape(-1, 1)
        return self.platt.predict_proba(s)[:, 1] if self.platt is not None else 1 / (1 + np.exp(-s[:, 0]))


def train_probe(Xtr: np.ndarray, ytr: np.ndarray, Xval: np.ndarray, yval: np.ndarray,
                C: float | None = None) -> Probe:
    """Pick C on val by AUROC (unless given), refit on train, calibrate on val."""
    scores = {}
    if C is None:
        for c in C_GRID:
            scores[c] = float(roc_auc_score(yval, Probe(c).fit(Xtr, ytr).decision(Xval)))
        C = max(scores, key=scores.get)
    probe = Probe(C, val_auroc_by_C=scores).fit(Xtr, ytr).calibrate(Xval, yval)
    return probe
