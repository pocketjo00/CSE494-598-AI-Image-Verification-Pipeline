"""Explicit one-time CLIP download, separated from visitor requests."""
import json
import os
import warnings
from pathlib import Path
root=Path(__file__).resolve().parent
os.environ.setdefault('HF_HOME',str(root/'.model-cache'))
os.environ.setdefault('TORCH_HOME',str(root/'.model-cache'/'torch'))
from pipeline.classifier.embed import Embedder
from PIL import Image
import joblib
from sklearn.exceptions import InconsistentVersionWarning
with warnings.catch_warnings():
    warnings.simplefilter('error', InconsistentVersionWarning)
    bundle=joblib.load(root/'models/probe.joblib')
emb=Embedder(bundle['backbone'])
vec=emb([Image.new('RGB',(512,512),'white')])
bundle['probe'].predict_proba(vec)
emb.encode_text(['a damaged product'])
cache=root/'.model-cache';cache.mkdir(exist_ok=True)
(cache/'ready.json').write_text(json.dumps({'backbone':bundle['backbone']}))
print('CLIP and probe inference verified. Restart the web server if it is running.')
