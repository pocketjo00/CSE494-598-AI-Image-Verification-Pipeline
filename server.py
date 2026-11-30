"""HTTP adapter for the research pipeline. Run: python -m uvicorn server:app --port 8000."""
from __future__ import annotations
import asyncio
import importlib.util
import io
import json
import logging
import os
import secrets
import tempfile
import threading
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError

ROOT = Path(__file__).resolve().parent
TEMP_ROOT = Path(os.environ.get('DEMO_TEMP_DIR', str(ROOT / '.runtime')))
TEMP_ROOT.mkdir(parents=True, exist_ok=True)
tempfile.tempdir = str(TEMP_ROOT)
os.environ.setdefault('HF_HOME', str(ROOT / '.model-cache'))
os.environ.setdefault('TORCH_HOME', str(ROOT / '.model-cache' / 'torch'))
from pipeline.intake import intake_file, sniff_format
from pipeline.metadata import ClaimContext, screen_metadata
from pipeline.risk import RiskConfig, assess
from pipeline.signals import StageResult

MAX_BYTES = 12 * 1024 * 1024
MAX_PIXELS = 25_000_000
MAX_PENDING = 4
TTL = 1800
TOKEN = os.environ.get('DEMO_API_TOKEN', '')
Image.MAX_IMAGE_PIXELS = MAX_PIXELS
log = logging.getLogger('evidence-demo')

def authorized(authorization: Annotated[str | None, Header()] = None):
    if TOKEN and not secrets.compare_digest(authorization or '', f'Bearer {TOKEN}'):
        raise HTTPException(401, 'A valid demo access token is required.')

class PipelineEngine:
    def __init__(self):
        self.cfg = RiskConfig.from_json(ROOT / 'configs/risk_final.json')
        self.probe = self.embedder = self.claim_model = None
        self.lock = threading.Lock()
        self.model_error = None

    def readiness(self):
        enabled = importlib.util.find_spec('open_clip') is not None
        cached = (ROOT / '.model-cache' / 'ready.json').is_file()
        ready = enabled and cached and (ROOT / 'models/probe.joblib').is_file()
        return {'classifier_ready': ready, 'classifier_loaded': self.probe is not None,
                'claim_model_available': (ROOT / 'models/claim_model.joblib').is_file(),
                'model': 'CLIP ViT-L/14 + calibrated linear probe',
                'mode': 'full_pipeline' if ready else 'metadata_only',
                'message': self.model_error or (None if ready else 'CLIP setup is incomplete. Metadata checks work; no AI probability will be invented. Run python prepare_models.py on the server.')}

    def _load(self):
        if self.probe is not None:
            return
        import joblib
        from sklearn.exceptions import InconsistentVersionWarning
        from pipeline.classifier.embed import Embedder
        # Only bundled, trusted research artifacts are deserialized, never uploaded files.
        with warnings.catch_warnings():
            warnings.simplefilter('error', InconsistentVersionWarning)
            bundle = joblib.load(ROOT / 'models/probe.joblib')
        embedder = Embedder(bundle['backbone'])
        claim_path = ROOT / 'models/claim_model.joblib'
        with warnings.catch_warnings():
            warnings.simplefilter('error', InconsistentVersionWarning)
            claim_model = joblib.load(claim_path) if claim_path.exists() else None
        self.probe, self.embedder, self.claim_model = bundle['probe'], embedder, claim_model

    def analyze(self, raw: bytes, suffix: str, claim: str, claimed_date: date | None, order_date: date | None):
        started = time.monotonic()
        notices = []
        with tempfile.TemporaryDirectory(prefix='evidence-demo-', dir=TEMP_ROOT) as folder:
            path = Path(folder) / ('submission' + suffix)
            path.write_bytes(raw)
            rec, intake = intake_file(path)
            stages = [intake] + screen_metadata(path, expected_sha256=rec.sha256,
                        ctx=ClaimContext(claim_date=claimed_date, order_date=order_date))
            for stage in list(stages):
                if not stage.ran or stage.error:
                    notices.append(f'{stage.stage} check could not complete.')
                    failure = StageResult(stage='intake', ran=True)
                    failure.add('demo.incomplete_check', f'{stage.stage} check unavailable; approval blocked', route_override='review')
                    stages.append(failure)
            provenance = next((s for s in stages if s.stage == 'provenance'), None)
            if provenance and provenance.features.get('c2pa_reader') == 'none':
                notices.append('No C2PA validator installed: marker presence is not signature verification.')
            p_ai = p_claim = None
            if self.readiness()['classifier_ready'] and rec.decode_ok:
                try:
                    with self.lock:
                        self._load()
                        from pipeline.classifier.preprocess import normalize
                        with Image.open(path) as im:
                            im.load()
                            vec = self.embedder([normalize(im)])
                        p_ai = float(self.probe.predict_proba(vec)[0])
                        stages.append(StageResult(stage='classifier', ran=True, features={'p_ai': p_ai, 'backbone': self.embedder.backbone}))
                        if claim and self.claim_model is not None:
                            model = self.claim_model
                            if model.backbone != self.embedder.backbone:
                                raise ValueError('Claim model and classifier backbones differ')
                            p_claim, flagged = model.score(vec[0], self.embedder.encode_text([claim])[0])
                            cs = StageResult(stage='claim', ran=True, features={'p_inconsistent': p_claim})
                            if flagged:
                                cs.add('claim.inconsistent', 'The photo may not support the claim.', route_override='no_auto_approve')
                            stages.append(cs)
                        elif claim:
                            notices.append('Claim consistency was not run: trained claim model is unavailable.')
                except Exception:
                    log.exception('Inference failed')
                    self.model_error = 'Model inference failed. Check server logs and model dependencies.'
                    notices.append(self.model_error)
                    failed = StageResult(stage='classifier', ran=False, error='Model inference failed')
                    failed.add('demo.inference_failed', 'Incomplete analysis requires human review', route_override='review')
                    stages.append(failed)
            else:
                notices.append(self.readiness()['message'] or 'Classifier was not run.')
                stages.append(StageResult(stage='classifier', ran=False, error='Classifier unavailable'))
            if claim and p_claim is None:
                stages.append(StageResult(stage='claim', ran=False, error='Claim model unavailable'))
                missing = StageResult(stage='intake', ran=True)
                missing.add('demo.claim_unavailable', 'Requested claim check did not run; approval blocked', route_override='review')
                stages.append(missing)
            risk = assess(stages, classifier_prob=p_ai, config=self.cfg, claim_prob=p_claim)
            result = risk.to_dict()
            result.update({'sha256': rec.sha256, 'format': rec.sniffed_format,
                           'width': rec.width, 'height': rec.height, 'size_bytes': rec.size_bytes,
                           'stages': [s.to_dict() for s in stages], 'notices': notices,
                           'elapsed_seconds': round(time.monotonic()-started, 2),
                           'analysis_complete': p_ai is not None and (not claim or p_claim is not None) and all(s.ran and not s.error for s in stages),
                           'claim_probability': p_claim,
                           'model': 'CLIP ViT-L/14 + calibrated probe', 'policy': 'risk_final.json',
                           'privacy': 'Temporary image deleted after processing; results expire after 30 minutes.',
                           'interpretation': 'Research routing recommendation, not proof of fraud or a verified fraud probability.'})
            return result

engine = PipelineEngine()
app = FastAPI(title='Evidence Lab', docs_url=None, redoc_url=None)
jobs = {}
jobs_lock = threading.Lock()
pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='pipeline')

def cleanup():
    now = time.time()
    for key in list(jobs):
        if jobs[key]['status'] in ('complete', 'failed') and now-jobs[key]['updated'] > TTL:
            del jobs[key]

def run_job(key, raw, suffix, claim, claim_date, order_date):
    with jobs_lock:
        jobs[key].update(status='running', updated=time.time())
    try:
        result = engine.analyze(raw, suffix, claim, claim_date, order_date)
        with jobs_lock:
            jobs[key].update(status='complete', result=result, updated=time.time())
    except Exception:
        log.exception('Analysis job failed')
        with jobs_lock:
            jobs[key].update(status='failed', message='Analysis failed. Check server logs and try a supported image.', updated=time.time())

@app.get('/api/health')
def health():
    return {'ok': True, **engine.readiness(), 'max_upload_mb': 12, 'auth_required': bool(TOKEN)}

def parse_date(value):
    try:
        return date.fromisoformat(value) if value else None
    except ValueError:
        raise HTTPException(422, 'Dates must use YYYY-MM-DD.')

@app.post('/api/analyze', status_code=202, dependencies=[Depends(authorized)])
async def analyze(image: UploadFile = File(...), claim: str = Form(''), claim_date: str = Form(''), order_date: str = Form('')):
    if len(claim) > 1500:
        raise HTTPException(422, 'Claim text must be 1,500 characters or fewer.')
    cd, od = parse_date(claim_date), parse_date(order_date)
    with jobs_lock:
        cleanup()
        if sum(j['status'] in ('queued', 'running') for j in jobs.values()) >= MAX_PENDING or len(jobs) >= 200:
            raise HTTPException(429, 'The analysis queue is full. Please try again shortly.')
    # Bounded reads also work for multipart requests without a Content-Length header.
    raw = await image.read(MAX_BYTES+1)
    await image.close()
    if not raw or len(raw) > MAX_BYTES:
        raise HTTPException(413, 'Choose an image smaller than 12 MB.')
    if sniff_format(raw[:32]) not in ('jpeg', 'png', 'webp'):
        raise HTTPException(415, 'Supported image formats: JPEG, PNG and WebP.')
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('error', Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(raw)) as im:
                if im.width*im.height > MAX_PIXELS:
                    raise HTTPException(413, 'Image dimensions exceed the 25 megapixel limit.')
                im.verify()
    except HTTPException:
        raise
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError, Image.DecompressionBombWarning):
        raise HTTPException(422, 'The image is corrupt or its dimensions are too large.')
    suffix = Path(image.filename or '').suffix.lower()
    if suffix not in ('.jpg', '.jpeg', '.png', '.webp'):
        suffix = '.bin'
    key = secrets.token_urlsafe(24)
    with jobs_lock:
        # Re-check after asynchronous upload reading so concurrent requests cannot overfill the queue.
        if sum(j['status'] in ('queued', 'running') for j in jobs.values()) >= MAX_PENDING:
            raise HTTPException(429, 'The analysis queue is full.')
        jobs[key] = {'status': 'queued', 'updated': time.time()}
    pool.submit(run_job, key, raw, suffix, claim.strip(), cd, od)
    return {'job_id': key, 'status': 'queued'}

@app.get('/api/jobs/{key}', dependencies=[Depends(authorized)])
def job(key: str):
    with jobs_lock:
        cleanup()
        if key not in jobs:
            raise HTTPException(404, 'This analysis does not exist or has expired.')
        return dict(jobs[key])

@app.middleware('http')
async def headers(request, call_next):
    # Same-origin browser API prevents arbitrary websites submitting analysis jobs.
    origin = request.headers.get('origin')
    if request.url.path.startswith('/api/') and origin and origin.rstrip('/') != str(request.base_url).rstrip('/'):
        return JSONResponse({'detail': 'Cross-origin requests are not allowed.'}, status_code=403)
    response = await call_next(request)
    response.headers['X-Content-Type-Options'] = 'nosniff'
    response.headers['Referrer-Policy'] = 'no-referrer'
    response.headers['Cache-Control'] = 'no-store'
    response.headers['Content-Security-Policy'] = "default-src 'self'; img-src 'self' blob:; style-src 'self'; script-src 'self'; connect-src 'self'; frame-ancestors 'none'"
    return response

app.mount('/', StaticFiles(directory=ROOT / 'web', html=True), name='web')
