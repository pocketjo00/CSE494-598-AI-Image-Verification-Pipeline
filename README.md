# CSE494-598 AI Image Verification Pipeline

A layered pipeline that checks whether evidence images (e.g. refund-claim photos) are
AI-generated or manipulated. It's evaluated on [FraudBench](https://huggingface.co/datasets/TristanYan/FraudBench).

This repo implements **Stage 1, intake / chain of custody**, and **Stage 2, metadata triage**.
Both feed a shared risk score that the AI-image classifier (Stage 3) plugs into later.

```
submission ─► 1. intake ─────────► 2. metadata triage ─────────────► risk fusion ─► route
              SHA-256, sniff,      a. provenance  (C2PA, XMP, gen params)   ▲        auto_approve
              decode, custody log  b. EXIF consistency                      │        human_review
                                   c. file structure (qtables, thumbnail,   │        reject
                                      double compression, resolution)       │        pending_classifier
                                                         3. classifier ─────┘ (CO-SPY / ForgeLens / CLIP probe)
```

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
brew install exiftool        # optional; adds exiftool's structural warnings
```

## Usage

```bash
python -m pipeline download --categories "All Beauty"   # omit --categories for all 30 (~9k files)
python -m pipeline intake                                # -> data/manifest.csv + data/custody/custody_log.jsonl
python -m pipeline screen                                # -> data/screen/{signals.jsonl,features.csv,audit.md}
python -m pipeline verify-custody                        # checks the custody log's hash chain
pytest -q
```

Add `--store data/evidence` to `intake` to copy every original into a read-only, content-addressed store.

### Choosing categories

The pipeline isn't tied to "All Beauty". That's just the slice used for the first test run.
To work with other categories, pass any category names to `download`, or leave off `--categories` to get all 30:

```bash
python -m pipeline download --categories "Electronics" "Home & Kitchen" "Hotels & Accommodations"
python -m pipeline download                    # all categories (~9k images)
python -m pipeline intake                      # then rebuild the manifest...
python -m pipeline screen                      # ...and the screen reports
```

How it works:
- **Names must match the Hugging Face folder names exactly**, quotes included where needed, because many names contain spaces, commas or `&` (e.g. `"Arts, Crafts & Sewing"`). See the full list on the [dataset page](https://huggingface.co/datasets/TristanYan/FraudBench/tree/main).
- **Downloads add to what's there.** New categories go into `data/raw/FraudBench/` next to the ones already downloaded. Nothing gets deleted.
- **`intake` and `screen` process every category that's been downloaded.** The manifest builder goes through each category folder under `data/raw/FraudBench/` and fills in `category` and `scenario` for each image (e-commerce / food / travel). After downloading more, re-run `intake` then `screen`. `manifest.csv` and the `data/screen/` reports are rebuilt from scratch, and the custody log adds new entries rather than overwriting old ones.
- **To limit a run to certain categories**, delete or move the other folders out of `data/raw/FraudBench/`, or point `--root` at a folder that holds only the categories you want. There's no category filter on `intake` yet.
- `--limit N` on `intake` or `screen` processes only the first N images, which is useful for quick test runs.

## Outputs

| file | contents |
|---|---|
| `data/manifest.csv` | one row per image: `label`, `y`, `subclass` (real_undamaged / real_damaged / fake_damaged), `generator`, `category`, `scenario`, **`source_group`**, `source_image`, `damage_type`, review text/date, plus intake facts (`sha256`, format, size, decode status) |
| `data/custody/custody_log.jsonl` | append-only, hash-chained log of every intake and screen event |
| `data/screen/signals.jsonl` | full per-image results: every stage's findings, evidence and features, plus the risk assessment |
| `data/screen/features.csv` | flat table: features, one 0/1 column per finding code (`f:<code>`), metadata logit, route |
| `data/screen/audit.md` | firing rates per subclass and generator, plus a shortcut check of structural features |

**Splitting:** pass `source_group` as `groups=` to `GroupShuffleSplit`. Every fake shares the group of
the real photo it was edited from, so a fake and its original can't land in different splits.

## How the risk score works (`pipeline/risk.py`)

Each check emits **findings** with stable codes (e.g. `provenance.c2pa_ai_generated`) and no weights.
`risk.py` maps each code to a log-likelihood ratio and combines them:

```
logit(risk) = prior_logodds + clip(Σ metadata LLRs, -1, +8) + w · logit(p_classifier)
```

- **Metadata can only lower suspicion a little** (capped at −1), because present metadata is easy to forge and missing metadata proves nothing. `exif.absent` has weight 0.
- **Without the classifier score, nothing is auto-approved.** The route stays `pending_classifier` unless a finding forces `reject` (a C2PA manifest declaring AI generation) or `human_review` (custody hash mismatch, C2PA integrity failure, file won't decode).
- The weights are hand-set starting values. After screening the validation split, fit them with `risk.fit_weights()` on the `f:*` columns, save with `RiskConfig.to_json()`, and rerun `screen --risk-config weights.json`.

## Results on the "All Beauty" slice (230 images)

- **C2PA catches gpt-image-2 and nano-banana-2 outright.** Both attach Content Credentials declaring `trainedAlgorithmicMedia`. That's 56 of 168 fakes rejected on metadata alone, with **no real images flagged**. The signers' certificates aren't on the default trust list (`signingCredential.untrusted`). This is a trust-list problem, not tampering, and an AI self-declaration counts either way.
- **Dataset shortcuts to remove before training:** all real images are 75-quality libjpeg JPEGs with no EXIF. Four of the six generators produced **PNG bytes saved with a `.jpg` extension**, and the fakes are much larger files. A classifier trained on raw files would learn "PNG/large = fake". Re-encode both classes identically (and strip C2PA/XMP) before Stage 3.
- **Double compression is weighted 0.** It fires on 46–85% of real photos (marketplace recompression) and on 0% of fakes. On real refund photos it would mostly flag honest customers.
- None of the images carry EXIF, so the EXIF consistency checks can't be tested on FraudBench. They matter for live submissions that arrive straight from a phone.
