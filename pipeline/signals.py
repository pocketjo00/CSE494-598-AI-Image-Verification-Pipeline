"""Shared signal schema used by every pipeline stage.

Every check emits `Finding`s identified by a stable `code`. Checks never assign
weights themselves. All weighting happens in `pipeline.risk`, so the weights can
be tuned or fitted on the validation split without touching detection code.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

Stage = Literal["intake", "provenance", "exif", "structure", "classifier", "claim"]
# "no_auto_approve": the image may still be rejected on other evidence, but never auto-approved.
RouteOverride = Literal["reject", "review", "no_auto_approve"]


@dataclass
class Finding:
    code: str                      # stable id, e.g. "provenance.c2pa_ai_generated"
    stage: Stage
    message: str                   # human-readable explanation for reviewers
    evidence: dict[str, Any] = field(default_factory=dict)
    # Forces routing regardless of the fused score. Use only for findings that
    # are near-certain (signed AI manifest) or mean that analysis can't be
    # trusted (custody hash mismatch).
    route_override: RouteOverride | None = None


@dataclass
class StageResult:
    stage: Stage
    ran: bool                      # False if the check couldn't run (missing tool, not a JPEG...)
    findings: list[Finding] = field(default_factory=list)
    features: dict[str, Any] = field(default_factory=dict)  # flat values for audit / fusion training
    error: str | None = None

    def add(self, code: str, message: str, route_override: RouteOverride | None = None, **evidence: Any) -> None:
        self.findings.append(Finding(code, self.stage, message, evidence, route_override))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "StageResult":
        return cls(
            stage=d["stage"],
            ran=d["ran"],
            findings=[Finding(**f) for f in d.get("findings", [])],
            features=d.get("features", {}),
            error=d.get("error"),
        )
