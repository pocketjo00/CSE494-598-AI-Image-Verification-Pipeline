"""Stage 4: claim consistency. Does the photo show what the claim says?

This targets a different fraud from AI images: a claim that doesn't match its photo,
for example "it arrived cracked" with a photo of an intact item, or a photo of a
different product. An AI fake made to match its own claim *should* pass this check,
so Stage 4 complements the pixel classifier rather than replacing it.

Scoring uses CLIP. The photo and the claim text are embedded in the same space,
and three similarity features feed a small logistic model:
  s_claim      cos(photo, claim)
  s_claim_rel  s_claim minus the mean similarity to claims about *other* product
               categories (does this claim fit this photo better than claims in general?)
  s_damage_gap mean cos(photo, damage prompts) - mean cos(photo, intact prompts)

Only the claim text and the photo are used. FraudBench's titles, star ratings and
damage-type labels exist for some subclasses and not others, so they would give the
answer away.

Evaluation pairs, built inside each split so no source photo crosses splits:
  consistent_fake     fake image + its own damage claim        consistent (made to match)
  honest              real damaged photo + its own complaint   consistent (must not be flagged)
  no_damage_shown     original undamaged photo + the damage claim of a fake made from it
                                                               inconsistent
  wrong_item          a claim + a damaged photo from another product category
                                                               inconsistent
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

INTACT_PROMPTS = (
    "a photo of a product in perfect condition",
    "an intact, undamaged item",
    "a brand-new item with no damage",
    "a clean product in good condition",
)
DAMAGE_PROMPTS = (
    "a photo of a damaged product",
    "a broken, damaged item",
    "a product with visible damage",
    "a cracked, torn, dented or leaking item",
)
FEATURES = ("s_claim", "s_claim_rel", "s_damage_gap")
PAIR_LABEL = {"consistent_fake": 0, "honest": 0, "no_damage_shown": 1, "wrong_item": 1}   # 1 = inconsistent
N_DISTRACTORS = 16


def _id(rel_or_id: str) -> str:
    return rel_or_id.rsplit(".", 1)[0] if rel_or_id.lower().endswith((".jpg", ".jpeg", ".png", ".webp")) else rel_or_id


def build_pairs(rows: list[dict], split: dict[str, str], seed: int = 0) -> list[dict]:
    """Photo/claim pairs per split. Each pair: split, pair_type, label, image_id, claim, claim_category."""
    rng = np.random.default_rng(seed)
    by_id = {r["image_id"]: r for r in rows}
    out: list[dict] = []

    def add(r_img: dict, claim: str, claim_cat: str, kind: str, s: str) -> None:
        out.append({"split": s, "pair_type": kind, "label": PAIR_LABEL[kind], "image_id": r_img["image_id"],
                    "image_subclass": r_img["subclass"], "category": r_img["category"],
                    "generator": r_img.get("generator", ""), "claim": claim, "claim_category": claim_cat})

    claims_by_split: dict[str, list[tuple[str, str]]] = {}
    seen_source_claims: set[tuple[str, str]] = set()
    for r in rows:
        s, text = split.get(r["image_id"]), (r.get("review_text") or "").strip()
        if not s or not text:
            continue
        if r["subclass"] == "fake_damaged":
            add(r, text, r["category"], "consistent_fake", s)
            src = by_id.get(_id(r.get("source_image") or ""))
            # Fakes from one source share an edit prompt across generators, so pair each
            # distinct claim with the untouched original once.
            if src is not None and (src["image_id"], text) not in seen_source_claims:
                seen_source_claims.add((src["image_id"], text))
                add(src, text, r["category"], "no_damage_shown", s)
            claims_by_split.setdefault(s, []).append((text, r["category"]))
        elif r["subclass"] == "real_damaged":
            add(r, text, r["category"], "honest", s)
            claims_by_split.setdefault(s, []).append((text, r["category"]))

    # Wrong item: one per distinct claim, paired with a damaged photo from another category.
    damaged = {}
    for r in rows:
        if r["subclass"] in ("fake_damaged", "real_damaged") and split.get(r["image_id"]):
            damaged.setdefault(split[r["image_id"]], []).append(r)
    for s, claims in claims_by_split.items():
        pool = damaged.get(s, [])
        for text, cat in sorted(set(claims)):
            others = [r for r in pool if r["category"] != cat]
            if others:
                add(others[int(rng.integers(len(others)))], text, cat, "wrong_item", s)
    return out


def text_key(t: str) -> str:
    return hashlib.sha1(t.encode("utf-8")).hexdigest()


def encode_texts(embedder, texts: list[str], cache: Path) -> dict[str, np.ndarray]:
    """Text embeddings keyed by sha1(text), cached on disk next to the image embeddings."""
    have: dict[str, np.ndarray] = {}
    if cache.exists():
        d = np.load(cache, allow_pickle=False)
        have = dict(zip(d["keys"].tolist(), d["feats"]))
    todo = sorted({t for t in texts if text_key(t) not in have})
    if todo:
        print(f"  encoding {len(todo)} texts with {embedder.backbone}")
        for t, v in zip(todo, embedder.encode_text(todo)):
            have[text_key(t)] = v
        cache.parent.mkdir(parents=True, exist_ok=True)
        keys = sorted(have)
        np.savez(cache, keys=np.array(keys), feats=np.stack([have[k] for k in keys]).astype(np.float32))
    return have


def _unit(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


@dataclass
class ClaimFeaturizer:
    intact: np.ndarray                      # (k, d) unit vectors
    damage: np.ndarray
    distractors: dict[str, np.ndarray] = field(default_factory=dict)   # category -> claim vectors from OTHER categories

    def features(self, img: np.ndarray, claim: np.ndarray, claim_category: str,
                 rng: np.random.Generator | None = None) -> np.ndarray:
        img, claim = _unit(img), _unit(claim)
        s_claim = float(img @ claim)
        pool = self.distractors.get(claim_category, self.distractors.get("*"))
        if pool is not None and len(pool):
            rng = rng or np.random.default_rng(0)
            pick = pool[rng.choice(len(pool), size=min(N_DISTRACTORS, len(pool)), replace=False)]
            s_rel = s_claim - float((pick @ img).mean())
        else:
            s_rel = 0.0
        gap = float((self.damage @ img).mean() - (self.intact @ img).mean())
        return np.array([s_claim, s_rel, gap], dtype=np.float32)


def make_featurizer(text_vecs: dict[str, np.ndarray], claims: list[tuple[str, str]]) -> ClaimFeaturizer:
    """Distractor pools come from the training claims only."""
    by_cat: dict[str, list[np.ndarray]] = {}
    for t, cat in set(claims):
        by_cat.setdefault(cat, []).append(_unit(text_vecs[text_key(t)]))
    cats = sorted(by_cat)
    pools = {c: np.stack([v for o in cats if o != c for v in by_cat[o]]) for c in cats}
    pools["*"] = np.stack([v for c in cats for v in by_cat[c]])     # unknown category (single-image analysis)
    return ClaimFeaturizer(intact=_unit(np.stack([text_vecs[text_key(t)] for t in INTACT_PROMPTS])),
                           damage=_unit(np.stack([text_vecs[text_key(t)] for t in DAMAGE_PROMPTS])),
                           distractors=pools)


@dataclass
class ClaimModel:
    featurizer: ClaimFeaturizer
    model: object = None
    threshold: float = 0.5           # p(inconsistent) at or above this flags the claim
    backbone: str = ""

    def fit(self, X: np.ndarray, y: np.ndarray, pair_types: np.ndarray | None = None) -> "ClaimModel":
        """Each pair type gets equal total weight, so the large consistent_fake group doesn't
        drown out the no_damage_shown signal. (Picked on val over plain class balancing:
        more no-damage claims caught at the same honest flag rate.)"""
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        if pair_types is None:
            pos = y.mean()
            w = np.where(y == 1, 0.5 / pos, 0.5 / (1 - pos))
        else:
            kinds, counts = np.unique(pair_types, return_counts=True)
            per = dict(zip(kinds, len(y) / (len(kinds) * counts)))
            w = np.array([per[k] for k in pair_types])
        self.model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
        self.model.fit(X, y, logisticregression__sample_weight=w)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(np.atleast_2d(X))[:, 1]

    def set_threshold(self, p_honest: np.ndarray, max_false_flag: float = 0.05) -> "ClaimModel":
        """Flag at most `max_false_flag` of honest claims (on val)."""
        s = np.sort(np.asarray(p_honest))
        self.threshold = float(s[min(len(s) - 1, int(np.ceil((1 - max_false_flag) * len(s))))]) if len(s) else 0.5
        return self

    def score(self, img: np.ndarray, claim_vec: np.ndarray, claim_category: str = "") -> tuple[float, bool]:
        p = float(self.predict_proba(self.featurizer.features(img, claim_vec, claim_category))[0])
        return p, p >= self.threshold
