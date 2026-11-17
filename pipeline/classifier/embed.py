"""Frozen-backbone image embeddings, cached on disk.

Embeddings get computed once per (backbone, normalization, perturbation) and
saved as .npz, so training and evaluating the probe afterwards takes seconds.
Reruns compute only the ids that are missing.
"""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image

from .preprocess import NORM_VERSION, load_normalized

BACKBONES = {
    # name: (loader kind, model, pretrained tag)
    # OpenAI's CLIP weights were trained with QuickGELU. The plain "ViT-L-14" config uses
    # standard GELU, which silently degrades the features, so use the -quickgelu configs.
    "clip-vit-l14": ("open_clip", "ViT-L-14-quickgelu", "openai"),   # UnivFD (Ojha et al., CVPR 2023) backbone
    "clip-vit-b16": ("open_clip", "ViT-B-16-quickgelu", "openai"),   # ~4x faster, for quick iterations
    "dinov2-vitb14": ("dinov2", "dinov2_vitb14", None),
}


_MPS_PROBE = """
import torch, torch.nn as nn
m = nn.TransformerEncoderLayer(64, 4, batch_first=True).to("mps").eval()
with torch.no_grad():
    m(torch.randn(2, 10, 64, device="mps"))
torch.mps.synchronize()
"""


def device() -> str:
    """cuda > mps > cpu. Override with PIPELINE_DEVICE=cpu|mps|cuda.

    MPS gets tested in a subprocess first: on macOS 14, recent PyTorch builds
    abort the whole process (an uncaught NSException that try/except can't
    catch) the first time a transformer runs on MPS."""
    import os
    import subprocess
    import sys

    import torch
    forced = os.environ.get("PIPELINE_DEVICE")
    if forced:
        return forced
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        ok = subprocess.run([sys.executable, "-c", _MPS_PROBE], capture_output=True, timeout=120).returncode == 0
        if ok:
            return "mps"
        print("  note: MPS is broken on this macOS/PyTorch combination, using CPU")
    return "cpu"


class Embedder:
    def __init__(self, backbone: str):
        import torch
        kind, arch, tag = BACKBONES[backbone]
        self.backbone, self.device = backbone, device()
        if kind == "open_clip":
            import open_clip
            model, _, preprocess = open_clip.create_model_and_transforms(arch, pretrained=tag)
            self._encode = model.encode_image
            self._tokenizer = open_clip.get_tokenizer(arch)
        else:
            from torchvision import transforms as T
            model = torch.hub.load("facebookresearch/dinov2", arch)
            preprocess = T.Compose([T.Resize(256, interpolation=T.InterpolationMode.BICUBIC), T.CenterCrop(224),
                                    T.ToTensor(), T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])
            self._encode = model
        self.model = model.eval().to(self.device)
        self.preprocess = preprocess

    def __call__(self, images: list[Image.Image]) -> np.ndarray:
        import torch
        x = torch.stack([self.preprocess(im) for im in images]).to(self.device)
        with torch.no_grad():
            f = self._encode(x)
        return f.float().cpu().numpy()

    def encode_text(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        """CLIP text embeddings in the same space as the image embeddings (open_clip backbones only).
        Texts longer than CLIP's 77-token context are truncated by the tokenizer."""
        import torch
        if not hasattr(self, "_tokenizer"):
            raise ValueError(f"{self.backbone} has no text encoder")
        out = []
        with torch.no_grad():
            for k in range(0, len(texts), batch_size):
                tok = self._tokenizer(texts[k:k + batch_size]).to(self.device)
                out.append(self.model.encode_text(tok).float().cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, 0), np.float32)


def cache_path(root: Path, backbone: str, perturbation: str | None) -> Path:
    suffix = f"__{perturbation}" if perturbation else ""
    return root / backbone / f"{NORM_VERSION}{suffix}.npz"


def load_cache(path: Path) -> dict[str, np.ndarray]:
    if not path.exists():
        return {}
    d = np.load(path, allow_pickle=False)
    return dict(zip(d["ids"].tolist(), d["feats"]))


def save_cache(path: Path, cache: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ids = sorted(cache)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, ids=np.array(ids), feats=np.stack([cache[i] for i in ids]).astype(np.float32))
    tmp.replace(path)


def embed_items(embedder: Embedder, items: list[tuple[str, Callable[[], Image.Image]]], path: Path,
                batch_size: int = 16, save_every: int = 1000) -> dict[str, np.ndarray]:
    """items: (image_id, loader). Only ids missing from the cache are computed."""
    cache = load_cache(path)
    todo = [(i, f) for i, f in items if i not in cache]
    if not todo:
        return cache
    print(f"  {embedder.backbone} -> {path.name}: {len(todo)} to embed ({len(cache)} cached) on {embedder.device}")
    t0, done = time.time(), 0
    batches = [todo[k:k + batch_size] for k in range(0, len(todo), batch_size)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        def load(b):
            return list(pool.map(lambda item: item[1](), b))
        # Prefetch exactly one batch ahead. Submitting everything at once would decode
        # the whole dataset into RAM, which an 8 GB machine can't hold.
        with ThreadPoolExecutor(max_workers=1) as prefetch:
            fut = prefetch.submit(load, batches[0])
            for k, b in enumerate(batches):
                imgs = fut.result()
                if k + 1 < len(batches):
                    fut = prefetch.submit(load, batches[k + 1])
                feats = embedder(imgs)
                for (i, _), v in zip(b, feats):
                    cache[i] = v
                done += len(b)
                if done % save_every < batch_size:
                    save_cache(path, cache)
                    rate = done / (time.time() - t0)
                    print(f"    {done}/{len(todo)}  ({rate:.1f} img/s, ~{(len(todo) - done) / rate / 60:.1f} min left)")
    save_cache(path, cache)
    return cache


def clean_items(rows: list[dict], norm_paths: dict[str, str]) -> list[tuple[str, Callable[[], Image.Image]]]:
    def loader(p: str) -> Callable[[], Image.Image]:
        return lambda: Image.open(p).convert("RGB")
    return [(r["image_id"], loader(norm_paths[r["image_id"]])) for r in rows]


def perturbed_items(rows: list[dict], raw_root: Path, perturbation: str) -> list[tuple[str, Callable[[], Image.Image]]]:
    def loader(p: Path) -> Callable[[], Image.Image]:
        return lambda: load_normalized(p, perturbation)
    return [(r["image_id"], loader(raw_root / r["rel_path"])) for r in rows]
