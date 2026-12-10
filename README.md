# CSE494-598 AI Image Verification Pipeline

A layered pipeline that checks whether evidence images (e.g. refund-claim photos) are
AI-generated or manipulated. It's evaluated on [FraudBench](https://huggingface.co/datasets/TristanYan/FraudBench).

This repo implements **Stage 1, intake / chain of custody**, **Stage 2, metadata triage**,
**Stage 3, the AI-image classifier** (a CLIP linear probe, plus a hook for evaluating outside detectors like CO-SPY) and
**Stage 4, photo/claim consistency**. All four feed one shared risk score that routes each image. A
[web demo](#web-demo) runs the whole pipeline on an uploaded image in the browser.

**Report:** [docs/Pipeline_Design_and_Methods_Report.pdf](docs/Pipeline_Design_and_Methods_Report.pdf) covers the design,
the changes made along the way and why, and the full-dataset results. The raw numbers behind it are in
[runs/SUMMARY.md](runs/SUMMARY.md), `runs/all_runs.xlsx` and each `runs/<run_id>/results.xlsx`.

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

## Web demo

A browser front end (`web/`) and a FastAPI server (`server.py`) that wrap the same pipeline code used for the
results. Upload a JPEG, PNG or WebP image. You can also type the customer's claim and the order and claim dates.
The page then shows:

- the routing recommendation (auto-approve, human review or reject) and the rule that decided it
- the combined risk score and the classifier's p(AI)
- every finding from intake, metadata, the classifier and the claim check, with its contribution to the score
- a downloadable JSON report

The server uses the final policy, [configs/risk_final.json](configs/risk_final.json), with the ViT-L/14 probe and
the Stage 4 v2 claim model.

### Run it locally (macOS / Linux)

```bash
# 1. Environment (or reuse the .venv from Setup and just run the pip line)
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-web.txt

# 2. Model files: copies of the trained models saved in the run folders
mkdir -p models
cp runs/20261117-095249_probe_clip-vit-l14/probe.joblib            models/probe.joblib
cp runs/claims/20261117-101338_claims_clip-vit-l14/claim_model.joblib models/claim_model.joblib

# 3. One-time: download CLIP ViT-L/14 (about 1.6 GB, into .model-cache/) and check that inference works
python prepare_models.py

# 4. Start the server, then open http://127.0.0.1:8000
python -m uvicorn server:app --host 127.0.0.1 --port 8000 --workers 1
```

Check that it is ready with `curl http://127.0.0.1:8000/api/health`. It should report `"mode": "full_pipeline"`.

### Run it locally (Windows, PowerShell)

Copy the two model files into `models\` as in step 2 above, then:

```powershell
.\setup.ps1     # creates .venv, installs requirements-web.txt, runs prepare_models.py
.\start.ps1     # serves http://127.0.0.1:8000
```

`.\setup.ps1 -PipelinePath <path to this repo>` copies the newest claim model from `runs\claims\` for you. It
does not copy the probe.

### Good to know

- **Metadata-only mode.** If `prepare_models.py` has not run, or `models/probe.joblib` is missing, the server
  still starts. Intake and metadata checks still run, but there is no AI probability and no claim check, and
  the page says so. If `models/claim_model.joblib` is missing, everything except the claim check runs.
- **First analysis is slow.** The models load on the first request: about 20 seconds on an Apple-silicon Mac
  (CPU), longer on slower machines. Later requests take about 2 seconds.
- **scikit-learn version.** The model files were saved with scikit-learn 1.9.1, and `requirements-web.txt` pins
  that version. The server refuses to load a model saved with a different version, so keep them in step if you
  retrain.
- **Limits.**
  - Uploads: 12 MB and 25 megapixels, JPEG, PNG or WebP only.
  - Claim text: 1,500 characters.
  - Queue: at most 4 jobs waiting or running; a full queue returns HTTP 429.
  - Results expire after 30 minutes.
- **Access token.** Set `DEMO_API_TOKEN=<secret>` before starting the server to require a token. The page then
  shows a token field. API clients send `Authorization: Bearer <secret>`. Set a token before using
  `--host 0.0.0.0` to expose the server beyond your machine.
- **Privacy.** Each upload is written to a temporary folder under `.runtime/` (or `DEMO_TEMP_DIR`) and deleted
  after analysis. Requests to `/api/` from other websites are refused.
- **API.**
  - `POST /api/analyze` (form fields `image`, `claim`, `claim_date`, `order_date`; dates as YYYY-MM-DD) returns a `job_id`.
  - `GET /api/jobs/<job_id>` returns `queued`, `running`, `complete` (with the result) or `failed`.
  - `GET /api/health` reports whether the models are ready.
- The demo is a research tool. It gives a routing recommendation, not a fraud verdict.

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

## Stage 3: AI-image classifier

```bash
scripts/run_step3.sh          # everything below, in order; safe to re-run (cached steps are skipped)
```

| step | command | what it does |
|---|---|---|
| 1 | `python -m pipeline normalize` | Re-encodes every image the same way: RGB, short side 512, JPEG Q90, no metadata. This removes the format/size shortcut (see the audit results below). → `data/normalized/` |
| 2 | `python -m pipeline split` | 70/15/15 train/val/test, grouped by `source_group` so a fake never lands in a different split from its original. → `data/splits.csv` |
| 3 | `python -m pipeline embed --backbone clip-vit-l14 --robustness` | Frozen CLIP embeddings, cached as `.npz`. `--robustness` also embeds the test split after JPEG Q70/Q85, a 0.5× resize, an 80% crop and a screenshot. → `data/embeddings/` |
| 4 | `python -m pipeline train-probe --backbone clip-vit-l14` | Logistic regression on the embeddings. C is picked on val, probabilities are calibrated on val, then it evaluates: test metrics, per generator / category, robustness, leave-one-generator-out retraining, a shortcut check, and the full pipeline (metadata + classifier → route) on the original files. → `runs/<run_id>/` |
| 5 | `python -m pipeline import-preds --name cospy --preds cospy.csv` | Evaluates an outside detector's predictions (columns `image_id,prob`, optionally `prob_<perturbation>`) with the same metrics and reports. Scores are Platt-calibrated on val first, like the probe (`--no-calibrate` to skip). |
| 6 | `python -m pipeline report` | Rebuilds the cross-run index, workbook and summary. |

### Outside detector baseline: CO-SPY (zero-shot, Colab GPU)

CO-SPY needs a GPU, so it runs in Colab on the same normalized pixels the probe sees:

1. `python -m pipeline export-images` zips the val and test images plus the five perturbed test sets, with an
   `index.csv` mapping each file to its `image_id` → `data/export/fraudbench_norm_v2.zip` (~580 MB).
2. Upload the zip to Google Drive under `MyDrive/fraudbench/`, open
   [notebooks/cospy_fraudbench.ipynb](notebooks/cospy_fraudbench.ipynb) in Colab with a T4 GPU, and run all cells.
   The notebook uses CO-SPY's released `sd-v1_4` checkpoint as-is, never trained on FraudBench, and writes `cospy_preds.csv`.
3. `python -m pipeline import-preds --name cospy --preds cospy_preds.csv --notes "CO-SPY sd-v1_4 pretrained, zero-shot"`.

Val is exported only to calibrate the scores and set the 5%-FPR threshold. Add `--splits-to-export train val test` only to fine-tune.

Backbones: `clip-vit-l14` (the UnivFD setup, main model), `clip-vit-b16` (about 4× faster), `dinov2-vitb14`.

**Speed on a Mac:** recent PyTorch builds crash on the Apple GPU (MPS) under macOS 14, so `embed` tests MPS
in a subprocess and falls back to the CPU. On an M2 the CPU runs ViT-B/16 at about 14 img/s and ViT-L/14
at about 3 img/s, so a full ViT-L/14 run with robustness variants takes a bit over an hour. To force a device, set `PIPELINE_DEVICE=cpu|mps|cuda`.

### Analyze any image (no labels, no review needed)

```bash
python -m pipeline analyze photo.jpg other.png                  # uses the latest trained probe
python -m pipeline analyze photo.jpg --claim-date 2026-03-02    # optional: enables the date checks
python -m pipeline analyze photo.jpg --json --custody data/custody/custody_log.jsonl
```

Prints the route (auto-approve / human review / reject), the risk score, the classifier's p(AI) and every piece of evidence that moved the score.

### Where results go

Every `train-probe` or `import-preds` call creates a new folder, so no run overwrites another:

```
runs/
  <run_id>/                    e.g. 20261116-120501_probe_clip-vit-l14
    results.xlsx               one workbook per run. Sheets: Summary, Metrics, Per generator, Per category,
                               Robustness, Leave-one-gen-out, Layer catches, Errors, Predictions, Config
    summary.md                 readable write-up of this run
    predictions.csv            one row per image: split, p(AI), decision, held-out-generator p, perturbed p,
                               metadata route, final pipeline route and score
    metrics.csv                every metric in long format (eval_set, group, metric, value, n, threshold)
    layer_catch.csv            which layer flagged each subclass/generator, and whether the final route was right
    config.json                backbone, C, thresholds, split seed, git commit, counts
    probe.joblib               the trained model (used by `analyze`)
  runs_index.csv               one row per run with headline numbers
  all_runs.xlsx                Runs, Per-generator TPR across runs, All metrics (every run stacked)
  SUMMARY.md                   comparison table across all runs + best run
```

**Metrics.** Fakes outnumber reals about 3:1, so the headline numbers are AUROC and balanced accuracy.
Real-damaged TNR (the share of honest damage photos that pass) gets its own column, because flagging those is the costly mistake.
`test@fpr5` uses a threshold set for 5% false positives on validation reals.
The **layer-catch** table answers what each layer caught even when the final answer was wrong: for every subclass and generator,
it shows the share flagged by metadata only, classifier only, both, or neither, plus "final wrong but a layer flagged it".

## Stage 4: claim consistency (`pipeline/claims.py`)

Stage 4 asks whether the photo shows what the claim says. It catches a *different* fraud from AI images: a claim
that doesn't match its photo, such as "arrived cracked" with an intact item, or a photo of a different product.
An AI fake made to match its own claim is supposed to pass, so Stage 4 complements the classifier.

```bash
python -m pipeline claim-check                                  # train on train pairs, threshold on val, test -> runs/claims/<run_id>/
python -m pipeline analyze photo.jpg --claim "The screen arrived cracked" --risk-config configs/risk_final.json
```

It reuses the cached CLIP ViT-L/14 image embeddings and encodes only the claim text. A small logistic model combines
three similarity features: photo vs claim, photo vs claim relative to claims about other product categories, and
"damaged" vs "intact" prompts. **Only the photo and the claim text are used.** On FraudBench, titles, star ratings
and damage-type labels exist for some subclasses and not others, so using them would give the answer away.

FraudBench has no mismatched claims, so evaluation builds them inside each split:

| pair type | built from | should be |
|---|---|---|
| `honest` | real damaged photo + its own complaint | passed (the threshold flags ≤ 5% of these on val) |
| `consistent_fake` | AI fake + the damage claim it was made to match | passed |
| `no_damage_shown` | the original undamaged photo + the damage claim of a fake made from it | flagged |
| `wrong_item` | a claim + a damaged photo from another product category | flagged |

Stage 4 reaches the route in two ways:

- **A hard flag.** A flagged claim adds the finding `claim.inconsistent`, which blocks auto-approval
  (`route_override="no_auto_approve"`).
- **A graded score.** The risk score also gets `claim_weight · max(0, logit(p_inconsistent))`. The weight is fitted on
  val cases with `python -m pipeline fit-claim-weight --probe-run runs/<probe_run>`; it's 2.21 in `configs/risk_final.json`.
  It's one-sided, so a matching claim earns no credit, because AI fakes are made to match their claims.

**The reject decision ignores Stage 4 completely**, so a claim mismatch can turn an approval into a review but can
never cause a rejection. A mismatch isn't evidence of an AI image. The policy without the claim term is kept in
`configs/risk_final_v1_no_claim.json`.

## Step 5: end-to-end routing evaluation (`pipeline/pipeline_eval.py`)

```bash
python -m pipeline evaluate-pipeline --probe-run runs/<probe_run>      # -> runs/pipeline/<run_id>/
```

This command routes every test photo+claim case through all four stages under `configs/risk_final.json`. The cases are
honest claims, AI fakes with their own claims, intact photos with damage claims, and wrong-item claims. Outcomes are graded on three levels:

| case | auto-approve | human review | reject |
|---|---|---|---|
| honest claim | correct | unnecessary review | **wrongful rejection** |
| fraud | **missed** | caught by review | caught automatically |

**Which steps flagged it, even when the final route was wrong.** Each step's own flag is recorded per case:
intake finding, metadata evidence, classifier p ≥ 0.5, and claim mismatch. The output then reports:

- **Step flags:** how often each step flags each case type (detection on fraud, false alarms on honest claims).
- **Step signal AUROC:** threshold-free. How well each step's raw score ranks each fraud type above honest claims.
- **Wrong but flagged:** for missed fraud, which steps had the right signal; for honest claims sent to review, which step raised the alarm.
- **Unique catches:** caught fraud that only one step flagged.
- **Ablation:** every case re-routed with one step removed.
- **Decided by:** which routing rule (`risk.ROUTING_RULES`) produced each route.
- **Step combinations:** every combination of flags and how those cases ended up.

All tables are written to `summary.md` and to `results.xlsx` (one sheet each, plus every case and the routing rules).

## How the risk score works (`pipeline/risk.py`)

Each check emits **findings** with stable codes (e.g. `provenance.c2pa_ai_generated`) and no weights.
`risk.py` maps each code to a log-likelihood ratio and combines them:

```
logit(risk) = prior_logodds + clip(Σ metadata LLRs, -1, +8) + w · logit(p_classifier)
```

- **Metadata can only lower suspicion a little** (capped at −1), because present metadata is easy to forge and missing metadata proves nothing. `exif.absent` has weight 0.
- **Without the classifier score, nothing is auto-approved.** The route stays `pending_classifier` unless a finding forces `reject` (a C2PA manifest declaring AI generation) or `human_review` (custody hash mismatch, C2PA integrity failure, file won't decode).
- **The classifier alone can't auto-reject.** A score above the reject threshold only rejects when metadata adds at least `min_reject_metadata` (default 1.0 log-odds, i.e. metadata alone puts the odds of fraud at e:1) on its own. Otherwise the image goes to `human_review`, because classifier mistakes land on honest customers. A single weak finding such as editor segments (0.5) also shows up on honest photos, so it doesn't count. Set `classifier_can_reject: true` in a risk config to let the classifier reject alone.
- **Uncalibrated detectors only route to review.** `import-preds` sets `classifier_calibrated: false` when it can't calibrate an outside detector on val. Such a score can then send an image to `human_review` but never auto-approve or auto-reject.
- The classifier's probability is calibrated at a 50/50 prior (balanced Platt scaling on val), so the real-world base rate lives only in `prior_logodds`.
- **Final policy: [configs/risk_final.json](configs/risk_final.json).** These are weights fitted on val for the ViT-L/14 probe, with robust thresholds (approve ≤ 0.06, reject ≥ 0.90). Pass it with `--risk-config configs/risk_final.json` to `analyze`, `screen` or `train-probe`. Without it, the hand-set defaults in `risk.py` are used.
- **Refit:** `python -m pipeline fit-fusion --run runs/<probe_run>` fits the weights on val. Double compression, missing EXIF and C2PA stay locked; suspicious findings get weight ≥ 0 and authenticity findings ≤ 0, each capped at |4|. It then tunes the thresholds against two targets: no val real photo rejected, and at most 2% of val fakes auto-approved. By default it tunes as if every image were re-saved as JPEG at a different size, so the file-format findings (PNG saved as .jpg, lossless, generator resolution) can't buy a fake auto-approval. `--plain-thresholds` tunes on the files as submitted instead. That gives a lower review load, but re-saved fakes get auto-approved at about twice the rate. Each run writes `fusion_comparison.csv` with both scenarios.

## Results on the "All Beauty" slice (230 images)

- **C2PA catches gpt-image-2 and nano-banana-2 outright.** Both attach Content Credentials declaring `trainedAlgorithmicMedia`. That's 56 of 168 fakes rejected on metadata alone, with **no real images flagged**. The signers' certificates aren't on the default trust list (`signingCredential.untrusted`). This is a trust-list problem, not tampering, and an AI self-declaration counts either way.
- **Dataset shortcuts to remove before training:** all real images are 75-quality libjpeg JPEGs with no EXIF. Four of the six generators produced **PNG bytes saved with a `.jpg` extension**, and the fakes are much larger files. A classifier trained on raw files would learn "PNG/large = fake". Re-encode both classes identically (and strip C2PA/XMP) before Stage 3.
- **Double compression is weighted 0.** It fires on 46–85% of real photos (marketplace recompression) and on 0% of fakes. On real refund photos it would mostly flag honest customers.
- None of the images carry EXIF, so the EXIF consistency checks can't be tested on FraudBench. They matter for live submissions that arrive straight from a phone.
